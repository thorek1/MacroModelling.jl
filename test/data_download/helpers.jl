# Functions shared by download_US_data.jl and download_EA_data.jl
#
# Required packages: CSV, DataFrames, NLopt, XLSX (not dependencies of MacroModelling.jl)

using CSV
using DataFrames
using Downloads
using LinearAlgebra
using SparseArrays
using Statistics
import Dates
import NLopt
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


# Kalman filter of the local linear trend model
#   y = level + ε,    level′ = level + slope + η,    slope′ = slope + ζ
# `variances` are the ones of η, ζ, and ε
function filter_local_linear_trend(y::AbstractVector, variances::AbstractVector)
    T = [1.0 1.0; 0.0 1.0]

    Z = [1.0, 0.0]

    a = [y[findfirst(!ismissing, y)], 0.0]

    P = Matrix(1e6I, 2, 2) # vague prior, `y` has unit variance

    states, covariances, innovations, innovation_variances, gains = [], [], [], [], []

    loglikelihood = 0.0

    for observation in y
        push!(states, a)
        push!(covariances, P)

        if ismissing(observation)
            v, F, K = 0.0, Inf, zeros(2)
        else
            v = observation - a[1]
            F = P[1,1] + variances[3]
            K = T * P[:,1] / F
            loglikelihood -= (log(F) + v^2 / F) / 2
        end

        push!(innovations, v)
        push!(innovation_variances, F)
        push!(gains, K)

        a = T * a + K * v
        P = T * P * (T - K * Z')' + Diagonal(variances[1:2])
        P = (P + P') / 2
    end

    return loglikelihood, states, covariances, innovations, innovation_variances, gains
end


# Smoothed level of the local linear trend model with maximum likelihood estimates of the variances.
# Missing values are interpolated. Corresponds to `tsSmooth(StructTS(y, type = "trend"))` in R.
function smooth_trend(y::AbstractVector)::Vector{Float64}
    center = mean(skipmissing(y))
    scale = std(skipmissing(y))

    z = (y .- center) ./ scale

    optimiser = NLopt.Opt(:LN_NELDERMEAD, 3)

    NLopt.lower_bounds!(optimiser, fill(-30.0, 3))
    NLopt.upper_bounds!(optimiser, fill(5.0, 3))
    NLopt.xtol_rel!(optimiser, 1e-10)
    NLopt.maxeval!(optimiser, 10_000)
    NLopt.max_objective!(optimiser, (x, gradient) -> first(filter_local_linear_trend(z, exp.(x))))

    # several starting points, the likelihood can have more than one local maximum
    results = [NLopt.optimize(optimiser, start) for start in ([-5.0, -5.0, -5.0], [-20.0, -7.0, -20.0], [-2.0, -10.0, -10.0])]

    log_variances = results[argmax(first.(results))][2]

    _, states, covariances, innovations, innovation_variances, gains = filter_local_linear_trend(z, exp.(log_variances))

    Z = [1.0, 0.0]

    r = zeros(2)

    level = zeros(length(z))

    for t in reverse(eachindex(z))
        r = Z * (innovations[t] / innovation_variances[t]) + ([1.0 1.0; 0.0 1.0] - gains[t] * Z')' * r
        level[t] = states[t][1] + dot(covariances[t][1,:], r)
    end

    return level .* scale .+ center
end
