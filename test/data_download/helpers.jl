# Functions shared by download_US_data.jl and download_EA_data.jl
#
# Required packages: CSV, DataFrames, XLSX (not dependencies of MacroModelling.jl)

using CSV
using DataFrames
using Downloads
using Statistics
import Dates
import XLSX

# first difference of the logarithm in percent
log_growth(x) = [missing; diff(log.(x)) .* 100]


# Average observations to quarterly frequency. Dates refer to the first day of the quarter.
function quarterly_average(dates::AbstractVector, values::AbstractVector)::DataFrame
    data = DataFrame(date = Dates.firstdayofquarter.(Dates.Date.(dates)), value = values)

    dropmissing!(data)

    return combine(groupby(data, :date, sort = true), :value => mean => :value)
end


# Shadow short rate (SSR) of Leo Krippner, quarterly averages in percent p.a.
# `economy` is the column name in the file, e.g. "US SSR" or "Euro-area SSR".
#
# The numerical data must not be redistributed without permission (https://www.ljkmfa.com/disclaimer-copyright/).
# Do not commit files containing it, and cite LJKmfa as the source when using it.
function download_shadow_short_rate(economy::String)::DataFrame
    # the file name contains the date of the last update, get the current one from the website
    page = read(Downloads.download("https://www.ljkmfa.com/visitors/"), String)

    link = match(r"https://www\.ljkmfa\.com/[^\"]*/SSR_Estimates_\d{8}\.xlsx", page)

    if link === nothing
        error("No link to the shadow short rate file found on https://www.ljkmfa.com/visitors/")
    end

    println("Shadow short rate: ", link.match)

    file = Downloads.download(String(link.match), tempname() * ".xlsx")

    sheet = XLSX.readxlsx(file)["D. Monthly average SSR series"][:]

    header = findfirst(isequal(economy), sheet)

    if header === nothing
        error("Column $economy not found in $(link.match)")
    end

    row, column = Tuple(header)

    # dates are in the column to the left of the first series
    date_column = findfirst(x -> x isa Dates.TimeType, sheet[row + 1, :])

    dates = sheet[row+1:end, date_column]

    observed = [d isa Dates.TimeType for d in dates]

    return quarterly_average(dates[observed], sheet[row+1:end, column][observed])
end


# The shadow rate replaces the short-term rate in quarters in which it is negative
function splice_shadow_rate(short_rate, shadow_short_rate)
    return ifelse.(coalesce.(shadow_short_rate .< 0, false), shadow_short_rate, short_rate)
end


# Keep the quarters for which all series are available, and report the ones which are dropped
function drop_incomplete_quarters(data::DataFrame)::DataFrame
    for row in eachrow(data)
        if any(ismissing, row)
            println("Dropped ", row.date, ", missing: ", join([name for name in names(data) if ismissing(row[name])], ", "))
        end
    end

    complete = dropmissing(data)

    if complete.date != collect(range(first(complete.date), last(complete.date), step = Dates.Month(3)))
        error("The sample has gaps.")
    end

    return complete
end
