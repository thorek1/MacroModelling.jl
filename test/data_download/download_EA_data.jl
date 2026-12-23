# Euro area counterpart of the dataset of Smets and Wouters (2007)
#
# Run from any folder with: julia test/data_download/download_EA_data.jl
# Required packages: CSV, DataFrames, NLopt, XLSX
#
# Output:
#   test/data/EA_SW07_data.csv              observables, named as in the models Smets_Wouters_2007 and Smets_Wouters_2007_linear
#   test/data/EA_SW07_data_shadow_rate.csv  same, with the additional column robs_shadow (not under version control, see helpers.jl)
#
# Sources:
#   National accounts, wages, and the interest rate
#     - until 1998Q4: Area-Wide Model (AWM) database, https://eabcn.org/data/area-wide-model
#     - from 1999Q1: Eurostat
#   Hours worked
#     - until 1998Q4: Conference Board Total Economy Database, annual, interpolated
#     - from 1999Q1: Eurostat
#   Population aged 15 to 64
#     - until 2004Q4: Eurostat demo_pjanbroad, annual, interpolated
#     - from 2005Q1: Eurostat lfsq_pganws
#   Shadow short rate: LJKmfa, https://www.ljkmfa.com
#
# AWM data: the website does not permit automatic downloads. If test/data/awm19up15.csv exists, it is used.
# Otherwise EA_AWM_history.csv is used, which contains the same series rescaled to the level of Eurostat in 1999Q1.
# Both give the same growth rates.
#
# The steps follow test/getEAdata.R on the branch data_download.

include("helpers.jl")

# Composition of the euro area. Eurostat publishes the quarterly population only for the current one.
const EURO_AREA = "EA21"

# `key` contains the dimensions of the dataset, + separates several values of one dimension
function download_eurostat_data(dataset::String, key::String)::DataFrame
    file = Downloads.download("https://ec.europa.eu/eurostat/api/dissemination/sdmx/2.1/data/$dataset/$key?format=SDMX-CSV")

    data = CSV.read(file, DataFrame)

    # quarterly: 1999-Q1 -> 1999-01-01, annual: 1999 -> 1999-01-01
    data.date = [period isa Integer ? Dates.Date(period) : Dates.Date(parse(Int, period[1:4]), 3 * parse(Int, period[7:7]) - 2) for period in data.TIME_PERIOD]

    return dropmissing!(data, :OBS_VALUE)
end


function awm_data()::DataFrame
    file = joinpath(@__DIR__, "..", "data", "awm19up15.csv")

    if !isfile(file)
        println("AWM data: EA_AWM_history.csv")
        return CSV.read(joinpath(@__DIR__, "EA_AWM_history.csv"), DataFrame)
    end

    println("AWM data: ", file)

    awm = CSV.read(file, DataFrame, missingstring = ["", "NA"])

    # the first column contains the quarter, e.g. 1970Q1
    date = [Dates.Date(parse(Int, quarter[1:4]), 3 * parse(Int, quarter[end:end]) - 2) for quarter in string.(awm[!, 1])]

    return DataFrame(date = date,
                    gdp = awm.YER,       # real GDP
                    defgdp = awm.YED,    # GDP deflator
                    conso = awm.PCR,     # real private consumption
                    defconso = awm.PCD,  # consumption deflator
                    inves = awm.ITR,     # real investment
                    definves = awm.ITD,  # investment deflator
                    wage = awm.WIN,      # compensation of employees, nominal
                    shortrate = awm.STN) # short-term interest rate, percent p.a.
end


# Quarterly values of an annual series: `values` refer to the quarter given by `dates`
function interpolate_annual(dates::Vector{Dates.Date}, values::Vector{Float64})::DataFrame
    quarters = collect(first(dates):Dates.Month(3):last(dates))

    observations = Dict(zip(dates, values))

    return DataFrame(date = quarters, value = smooth_trend([get(observations, quarter, missing) for quarter in quarters]))
end


# Sum over countries. Countries without data at the start of the sample are included from `splice_date` on,
# before that the growth rates of the other countries are used.
function aggregate_countries(data::Matrix, years::Vector{Int}, splice_year::Int)::Vector{Float64}
    complete = [!ismissing(data[country, 1]) for country in axes(data, 1)]

    splice = findfirst(==(splice_year), years)

    # interpolate single missing years, e.g. the population of Malta in 1983
    for country in axes(data, 1), t in 2:size(data, 2)-1
        if (complete[country] || t > splice) && ismissing(data[country, t])
            data[country, t] = (data[country, t-1] + data[country, t+1]) / 2
        end
    end

    narrow = [sum(data[complete, t]) for t in axes(data, 2)]

    total = [t < splice ? narrow[t] / narrow[splice] * sum(data[:, splice]) : sum(data[:, t]) for t in axes(data, 2)]

    return Float64.(total)
end


# Total hours worked of the 19 countries in the AWM database, millions per year, assigned to the third quarter
function conference_board_hours()::DataFrame
    name = "TED---Output-Labor-and-Labor-Productivity-1950-2015.xlsx"

    file = joinpath(@__DIR__, "..", "data", name)

    if !isfile(file)
        file = Downloads.download("https://raw.githubusercontent.com/thorek1/MacroModelling.jl/data_download/test/data/$name", tempname() * ".xlsx")
    end

    sheet = XLSX.readxlsx(file)["Total Hours Worked"][:]

    header, country_column = Tuple(findfirst(isequal("Country"), sheet))

    countries = ["Austria", "Belgium", "Cyprus", "Estonia", "Finland", "France", "Germany", "Greece", "Ireland", "Italy",
                "Latvia", "Lithuania", "Luxembourg", "Malta", "Netherlands", "Portugal", "Slovak Republic", "Slovenia", "Spain"]

    rows = [findfirst(x -> x isa AbstractString && strip(x) == country, sheet[:, country_column]) for country in countries]

    years = collect(1970:2012)

    columns = [findfirst(isequal(year), sheet[header, :]) for year in years]

    data = [sheet[row, column] isa Real ? Float64(sheet[row, column]) : missing for row in rows, column in columns]

    total = aggregate_countries(data, years, 1990)

    return interpolate_annual(Dates.Date.(years, 7), total)
end


# Population aged 15 to 64, annual, assigned to the first quarter
function annual_population()::DataFrame
    countries = ["AT", "BE", "CY", "DE_TOT", "EE", "IE", "EL", "ES", "FX", "IT", "LT", "LV", "LU", "NL", "PT", "SK", "FI", "MT", "SI"]

    data = download_eurostat_data("demo_pjanbroad", "A.NR.Y15-64.T." * join(countries, "+"))

    years = collect(1970:2013)

    observations = Dict((row.geo, Dates.year(row.date)) => row.OBS_VALUE for row in eachrow(data))

    values = [get(observations, (country, year), missing) for country in countries, year in years]

    total = aggregate_countries(values, years, 1982)

    return interpolate_annual(Dates.Date.(years, 1), total)
end


# history, before the splice with the current Eurostat data
history = awm_data()

history = outerjoin(history, rename!(conference_board_hours(), :value => :hours), on = :date)

history = outerjoin(history, rename!(annual_population(), :value => :pop), on = :date)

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
