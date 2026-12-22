# Euro area counterpart of the dataset of Smets and Wouters (2007)
#
# Run from any folder with: julia test/data_download/download_EA_data.jl
# Required packages: CSV, DataFrames, XLSX
#
# Output:
#   test/data/EA_SW07_data.csv              observables, named as in the models Smets_Wouters_2007 and Smets_Wouters_2007_linear
#   test/data/EA_SW07_data_shadow_rate.csv  same, with the additional column robs_shadow (not under version control, see helpers.jl)
#
# Sources:
#   Until 1999Q1 (population: 2005Q1): EA_AWM_history.csv, created with test/getEAdata.R on the branch data_download from
#     - Area-Wide Model (AWM) database, awm19up15.csv, https://eabcn.org/data/area-wide-model
#     - hours worked: Conference Board Total Economy Database, annual, interpolated
#     - population aged 15 to 64: Eurostat demo_pjanbroad, annual, interpolated
#   Afterwards: Eurostat (see below)
#   Shadow short rate: LJKmfa, https://www.ljkmfa.com

include("helpers.jl")

using LinearAlgebra
using SparseArrays

# Composition of the euro area. Eurostat publishes the quarterly population only for the current one.
const EURO_AREA = "EA21"

# `key` contains the dimensions of the dataset, + separates several values of one dimension
function download_eurostat_data(dataset::String, key::String)::DataFrame
    file = Downloads.download("https://ec.europa.eu/eurostat/api/dissemination/sdmx/2.1/data/$dataset/$key?format=SDMX-CSV")

    data = CSV.read(file, DataFrame)

    # 1999-Q1 -> 1999-01-01
    data.date = [Dates.Date(parse(Int, period[1:4]), 3 * parse(Int, period[7:7]) - 2) for period in data.TIME_PERIOD]

    return dropmissing!(data, :OBS_VALUE)
end


# Extend `recent` before `splice_date` with the growth rates of `history`
function chain(history::AbstractVector, recent::AbstractVector, dates::AbstractVector, splice_date::Dates.Date)
    splice = findfirst(==(splice_date), dates)

    return [i < splice ? history[i] / history[splice] * recent[splice] : recent[i] for i in eachindex(dates)]
end


# Trend of the Hodrick-Prescott filter: min ∑(y - τ)² + λ ∑(Δ²τ)²
function hp_trend(y::Vector{Float64}, λ::Real)::Vector{Float64}
    n = length(y)

    D = spdiagm(n - 2, n, 0 => ones(n - 2), 1 => fill(-2.0, n - 2), 2 => ones(n - 2)) # second differences

    return (I + λ * D' * D) \ y
end


history = CSV.read(joinpath(@__DIR__, "EA_AWM_history.csv"), DataFrame, missingstring = "NA")

rename!(history, :period => :date)

# national accounts: chain linked volumes (2010) and price indices (2010 = 100), seasonally and calendar adjusted
accounts = download_eurostat_data("namq_10_gdp", "Q.CLV10_MEUR+PD10_EUR.SCA.B1GQ+P31_S14_S15+P51G.$EURO_AREA")

accounts.variable = [Dict(("B1GQ", "CLV10_MEUR") => "gdp",
                        ("B1GQ", "PD10_EUR") => "defgdp",
                        ("P31_S14_S15", "CLV10_MEUR") => "conso",
                        ("P31_S14_S15", "PD10_EUR") => "defconso",
                        ("P51G", "CLV10_MEUR") => "inves",
                        ("P51G", "PD10_EUR") => "definves")[(row.na_item, row.unit)] for row in eachrow(accounts)]

# compensation of employees, current prices
wage = download_eurostat_data("namq_10_a10", "Q.CP_MEUR.SCA.TOTAL.D1.$EURO_AREA")

wage.variable .= "wage"

# total hours worked, domestic concept
hours = download_eurostat_data("namq_10_a10_e", "Q.THS_HW.TOTAL.SCA.EMP_DC.$EURO_AREA")

hours.variable .= "hours"

# 3-month money market rate, percent p.a.
shortrate = download_eurostat_data("irt_st_q", "Q.IRT_M3.EA")

shortrate.variable .= "shortrate"

# population aged 15 to 64, all quarters are available from 2005 on
pop = download_eurostat_data("lfsq_pganws", "Q.THS_PER.T.TOTAL.Y15-64.POP.$EURO_AREA")

pop.variable .= "pop"

columns = [:date, :variable, :OBS_VALUE]

recent = unstack(vcat((d[:, columns] for d in (accounts, wage, hours, shortrate, pop))...), :date, :variable, :OBS_VALUE)

raw = sort!(outerjoin(recent, history, on = :date, renamecols = "" => "_history"), :date)

for name in ["gdp", "defgdp", "conso", "defconso", "inves", "definves", "wage", "hours"]
    raw[!, name] = chain(raw[!, name * "_history"], raw[!, name], raw.date, Dates.Date(1999, 1, 1))
end

# the interest rate is not rescaled
raw.shortrate = ifelse.(raw.date .< Dates.Date(1999, 1, 1), raw.shortrate_history, raw.shortrate)

raw.pop = chain(raw.pop_history, raw.pop, raw.date, Dates.Date(2005, 1, 1))

# smooth population, the labour force survey is not seasonally adjusted and has breaks
observed = findall(!ismissing, raw.pop)

if observed != observed[1]:observed[end]
    error("The population series has gaps.")
end

raw.pop[observed] = hp_trend(Float64.(raw.pop[observed]), 1600)

raw = leftjoin(raw, rename!(download_shadow_short_rate("Euro-area SSR"), :value => :SSR), on = :date)

sort!(raw, :date)

data = DataFrame(date = raw.date)

data.dy = log_growth(raw.gdp ./ raw.pop)

data.dc = log_growth(raw.conso .* raw.defconso ./ raw.defgdp ./ raw.pop)

data.dinve = log_growth(raw.inves .* raw.definves ./ raw.defgdp ./ raw.pop)

hours_worked = log.(raw.hours ./ raw.pop) .* 100

# deviation from the average between 2000Q1 and 2019Q4
data.labobs = hours_worked .- mean(hours_worked[Dates.Date(2000, 1, 1) .<= raw.date .<= Dates.Date(2019, 10, 1)])

data.dlabobs = [missing; diff(data.labobs)]

data.pinfobs = log_growth(raw.defgdp)

# compensation per hour
data.dwobs = log_growth(raw.wage ./ raw.hours ./ raw.defgdp)

data.robs = raw.shortrate ./ 4

data = drop_incomplete_quarters(data)

CSV.write(joinpath(@__DIR__, "..", "data", "EA_SW07_data.csv"), data)

shadow_rate = DataFrame(date = raw.date, robs_shadow = splice_shadow_rate(raw.shortrate, raw.SSR) ./ 4)

CSV.write(joinpath(@__DIR__, "..", "data", "EA_SW07_data_shadow_rate.csv"), leftjoin(data, shadow_rate, on = :date, order = :left))

println("EA data from ", first(data.date), " to ", last(data.date))
