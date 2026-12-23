# Update of the dataset of Smets and Wouters (2007) for the US (test/data/usmodel.csv)
#
# Run from any folder with: julia test/data_download/download_US_data.jl
# Required packages: CSV, DataFrames, NLopt, XLSX
#
# Output:
#   test/data/US_SW07_data.csv              observables, named as in the models Smets_Wouters_2007 and Smets_Wouters_2007_linear
#   test/data/US_SW07_data_shadow_rate.csv  same, with the additional column robs_shadow (not under version control, see helpers.jl)
#
# Sources and definitions:
#   https://users.cla.umn.edu/~erm/data/sr409/sw_orig/readme.pdf
#   https://fredaccount.stlouisfed.org/public/datalist/803
#   https://www.wiwi.uni-bonn.de/bgsepapers/boncrc/CRCTR224_2022_356.pdf (p. 37)
#   https://www.ecb.europa.eu/pub/pdf/scpwps/ecbwp722.pdf (p. 48)
#   Shadow short rate: LJKmfa, https://www.ljkmfa.com
#
# Differences to the original dataset:
#   - The sample starts in 1948Q2 instead of 1947Q3, because CNP16OV and CE16OV start in January 1948.
#   - The BLS revised hourly compensation (COMPNFB) substantially, the wage series differs for past values.
#   - CNP16OV is not adjusted for new population controls (e.g. January 2012 and January 2025). The original
#     dataset has the same property. Growth rates per capita are too low (or high) in these quarters.

include("helpers.jl")

function download_fred_data(series_names::Vector{String})::DataFrame
    all_data = DataFrame(date = Dates.Date[])

    for series_name in series_names
        file = Downloads.download("https://fred.stlouisfed.org/graph/fredgraph.csv?id=$series_name")

        data = CSV.read(file, DataFrame, missingstring = ["", "."])

        # monthly series are averaged, quarterly series do not change
        quarterly = quarterly_average(data.observation_date, data[!, series_name])

        all_data = outerjoin(all_data, rename!(quarterly, :value => series_name), on = :date)
    end

    return sort!(all_data, :date)
end


series = ["GDPC1",          # real GDP
        "GDPDEF",           # GDP deflator
        "PCEC",             # personal consumption expenditures, nominal
        "FPI",              # fixed private investment, nominal
        "PRS85006023",      # average weekly hours, nonfarm business
        "CE16OV",           # employment, monthly
        "CNP16OV",          # population aged 16 and over, monthly
        "COMPNFB",          # hourly compensation, nonfarm business
        "FEDFUNDS",         # federal funds rate, monthly, starts in July 1954
        "TB3MS"]            # 3-month treasury bill rate, monthly

raw = download_fred_data(series)

raw = leftjoin(raw, rename!(download_shadow_short_rate("US SSR"), :value => :SSR), on = :date)

sort!(raw, :date)

data = DataFrame(date = raw.date)

data.dy = log_growth(raw.GDPC1 ./ raw.CNP16OV)

data.dc = log_growth(raw.PCEC ./ raw.GDPDEF ./ raw.CNP16OV)

data.dinve = log_growth(raw.FPI ./ raw.GDPDEF ./ raw.CNP16OV)

hours_worked = log.(raw.PRS85006023 .* raw.CE16OV ./ raw.CNP16OV) .* 100

# deviation from the average of the original sample
data.labobs = hours_worked .- mean(skipmissing(hours_worked[raw.date .< Dates.Date(2005, 1, 1)]))

data.dlabobs = [missing; diff(data.labobs)]

data.pinfobs = log_growth(raw.GDPDEF)

data.dwobs = log_growth(raw.COMPNFB ./ raw.GDPDEF)

# before the federal funds rate is available, the original dataset contains the treasury bill rate plus 0.1 percentage points
short_rate = coalesce.(raw.FEDFUNDS, raw.TB3MS .+ 0.1)

data.robs = short_rate ./ 4

data = drop_incomplete_quarters(data)

CSV.write(joinpath(@__DIR__, "..", "data", "US_SW07_data.csv"), data)

shadow_rate = DataFrame(date = raw.date, robs_shadow = splice_shadow_rate(short_rate, raw.SSR) ./ 4)

CSV.write(joinpath(@__DIR__, "..", "data", "US_SW07_data_shadow_rate.csv"), leftjoin(data, shadow_rate, on = :date, order = :left))

println("US data from ", first(data.date), " to ", last(data.date))
