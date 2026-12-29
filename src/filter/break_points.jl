@stable default_mode = "disable" begin

# Filters for models with break points, i.e. parameters which change at given periods of the
# sample. The model has one solution per regime. At a break point the state variables carry over
# their level, therefore the deviation of the state from the non-stochastic steady state (NSSS)
# shifts by the difference between the NSSS of the previous and the new regime.


# ── Kalman filter ──

add_measurement_error!(F::AbstractMatrix, ::Nothing, idx::Vector{Int}) = F

function add_measurement_error!(F::AbstractMatrix, H::AbstractVector{<:Real}, idx::Vector{Int})
    @views F[ℒ.diagind(F)] .+= H[idx]
    return F
end

function add_measurement_error!(F::AbstractMatrix, H::AbstractMatrix{<:Real}, idx::Vector{Int})
    @views F .+= H[idx, idx]
    return F
end


# Everything the backward pass and the smoother need from one period of the Kalman filter.
struct KalmanPeriod{R <: Real}
    obs_rows::Vector{Int}                   # rows of the state which are observed
    mean::Vector{R}                         # predicted state
    covariance::Matrix{R}                   # covariance of the predicted state
    gain::Matrix{R}                         # K = P * C' / F
    inverse_innovation_covariance::Matrix{R}# F⁻¹
    scaled_innovation::Vector{R}            # F⁻¹ * v
    updated_covariance::Matrix{R}           # P - K * C * P
end


"""
Kalman filter in which the transition matrices depend on the regime. `state_shifts[k]` is added to the updated state before the first
period of regime `k`. `obs_rows` are the rows of the state which correspond to the rows of the data.

Returns the loglikelihood, whether the filter succeeded, and the results by period.
"""
function kalman_filter_with_break_points(𝐀::Vector{Matrix{R}},
                                        𝐁::Vector{Matrix{R}},
                                        state_shifts::Vector{Vector{R}},
                                        regime_per_period::Vector{Int},
                                        obs_rows::Vector{Int},
                                        initial_covariance::Matrix{R},
                                        data_in_deviations::Matrix{R},
                                        obs_idx_per_t::Vector{Vector{Int}};
                                        presample_periods::Int = 0,
                                        measurement_error::Union{Nothing,AbstractVector{<:Real},AbstractMatrix{<:Real}} = nothing)::Tuple{R, Bool, Vector{KalmanPeriod{R}}} where R <: Real
    u = zeros(R, size(initial_covariance, 1))
    P = copy(initial_covariance)

    filtered = KalmanPeriod{R}[]
    loglik = zero(R)
    n_obs_total = 0

    for t in axes(data_in_deviations, 2)
        k = regime_per_period[t]

        if t > 1
            previous = filtered[t - 1]

            u += previous.gain * (data_in_deviations[obs_idx_per_t[t - 1], t - 1] - u[previous.obs_rows])

            if k != regime_per_period[t - 1]
                u += state_shifts[k]
            end

            u = 𝐀[k] * u
            P = 𝐀[k] * previous.updated_covariance * 𝐀[k]' + 𝐁[k]
        end

        idx = obs_idx_per_t[t]
        rows = obs_rows[idx]

        CP = P[rows, :]
        F = add_measurement_error!(CP[:, rows], measurement_error, idx)
        F_lu = ℒ.lu(F, check = false)

        if !ℒ.issuccess(F_lu) || !all(isfinite, u)
            return zero(R), false, filtered
        end

        logabsdetF, signF = ℒ.logabsdet(F_lu)

        if signF <= 0 || logabsdetF < log(eps(Float64))
            return zero(R), false, filtered
        end

        iF = inv(F_lu)
        v = data_in_deviations[idx, t] - u[rows]
        w = iF * v
        K = CP' * iF

        if t > presample_periods
            loglik += logabsdetF + ℒ.dot(v, w)
            n_obs_total += length(idx)
        end

        push!(filtered, KalmanPeriod{R}(rows, u, P, K, iF, w, P - K * CP))
    end

    return -(loglik + n_obs_total * log(2π)) / 2, true, filtered
end


"""
Backward pass of `kalman_filter_with_break_points`. Returns the cotangents of the transition matrices, the covariance of the
innovations, and the state shifts by regime, of the covariance of the first period, and of the data.
"""
function kalman_filter_with_break_points_pullback(𝐀::Vector{Matrix{Float64}},
                                                state_shifts::Vector{Vector{Float64}},
                                                regime_per_period::Vector{Int},
                                                data_in_deviations::Matrix{Float64},
                                                obs_idx_per_t::Vector{Vector{Int}},
                                                filtered::Vector{KalmanPeriod{Float64}};
                                                presample_periods::Int = 0)
    ∂𝐀 = zero.(𝐀)
    ∂𝐁 = zero.(𝐀)
    ∂state_shifts = zero.(state_shifts)
    ∂data_in_deviations = zero(data_in_deviations)

    # cotangents of the predicted state and its covariance
    ∂u = zero(state_shifts[1])
    ∂P = zero(𝐀[1])

    for t in reverse(axes(data_in_deviations, 2))
        period = filtered[t]
        rows = period.obs_rows
        idx = obs_idx_per_t[t]

        if t < size(data_in_deviations, 2)
            k = regime_per_period[t + 1]

            # u⁺ = u + K * v
            u⁺ = period.mean + period.gain * (data_in_deviations[idx, t] - period.mean[rows])

            if k != regime_per_period[t]
                u⁺ += state_shifts[k]
            end

            # P = A * P⁺ * A' + 𝐁, u = A * u⁺
            ∂𝐀[k] .+= ∂u * u⁺' .+ 2 .* (∂P * 𝐀[k] * period.updated_covariance)
            ∂𝐁[k] .+= ∂P

            ∂u = 𝐀[k]' * ∂u
            ∂P = 𝐀[k]' * ∂P * 𝐀[k]

            if k != regime_per_period[t]
                ∂state_shifts[k] .+= ∂u
            end
        end

        K = period.gain
        w = period.scaled_innovation
        scored = t > presample_periods

        # v enters u⁺ = u + K * v and the loglikelihood -v' * F⁻¹ * v / 2
        ∂v = K' * ∂u
        ∂data_in_deviations[idx, t] = scored ? ∂v - w : ∂v

        # ∂u = L' * ∂u⁺ + C' * w, ∂P = L' * ∂P⁺ * L + L' * ∂u⁺ * w' * C + C' * (w * w' - F⁻¹) * C / 2, with L = I - K * C
        ∂u[rows] .-= ∂v
        ∂P[rows, :] .-= K' * ∂P
        ∂P[:, rows] .-= ∂P * K
        ∂P[:, rows] .+= ∂u * w'

        if scored
            ∂P[rows, rows] .+= (w * w' .- period.inverse_innovation_covariance) ./ 2
            ∂u[rows] .+= w
        end

        ∂P = (∂P + ∂P') / 2
    end

    return ∂𝐀, ∂𝐁, ∂state_shifts, ∂P, ∂data_in_deviations
end


"""
Fixed-interval smoother for the output of `kalman_filter_with_break_points`. Returns the smoothed states, their standard
deviations, and the smoothed shocks. `𝐁ᵉ[k]` is the effect of the shocks on the state in regime `k`.
"""
function kalman_smoother_with_break_points(𝐀::Vector{Matrix{Float64}},
                                            𝐁ᵉ::Vector{Matrix{Float64}},
                                            regime_per_period::Vector{Int},
                                            filtered::Vector{KalmanPeriod{Float64}})
    n_states = size(𝐀[1], 1)
    n_periods = length(filtered)

    states = zeros(n_states, n_periods)
    standard_deviations = zeros(n_states, n_periods)
    shocks = zeros(size(𝐁ᵉ[1], 2), n_periods)

    r = zeros(n_states)
    N = zeros(n_states, n_states)

    for t in n_periods:-1:1
        period = filtered[t]
        rows = period.obs_rows
        P = period.covariance

        if t < n_periods
            # L = A * (I - K * C)
            L = copy(𝐀[regime_per_period[t + 1]])
            L[:, rows] .-= 𝐀[regime_per_period[t + 1]] * period.gain

            r = L' * r
            N = L' * N * L
        end

        # r = C' * F⁻¹ * v + L' * r, N = C' * F⁻¹ * C + L' * N * L
        r[rows] .+= period.scaled_innovation
        N[rows, rows] .+= period.inverse_innovation_covariance

        states[:, t] = period.mean + P * r
        standard_deviations[:, t] = sqrt.(abs.(ℒ.diag(P - P * N * P'))) # can go negative
        shocks[:, t] = 𝐁ᵉ[regime_per_period[t]]' * r
    end

    return states, standard_deviations, shocks
end


# ── Loglikelihood ──

# First period of each regime in the trimmed sample
function break_point_regimes(break_points::AbstractVector{Int}, n_regimes::Int, period_range::UnitRange{Int})::Vector{UnitRange{Int}}
    @assert length(break_points) == n_regimes - 1 "`parameter_values` must have one column per regime: one for the periods before the first break point and one per break point. Provided: $n_regimes column(s) and $(length(break_points)) break point(s)."
    @assert issorted(break_points, lt = <=) "Break points must be strictly increasing. Provided: $break_points."
    @assert all(first(period_range) .< break_points .<= last(period_range)) "Break points must be after the first and not after the last period with data (periods $(first(period_range)) and $(last(period_range))). Provided: $break_points."

    starts = vcat(1, break_points .- (first(period_range) - 1))
    ends = vcat(starts[2:end] .- 1, length(period_range))

    return UnitRange.(starts, ends)
end


# Solution of one regime. The matrices are copied because they can alias the caches of the model,
# which the solution of the next regime overwrites.
struct RegimeSolution{R <: Real, 𝒮 <: Union{Matrix{R}, Vector{AbstractMatrix{R}}}}
    SS_and_pars::Vector{R}
    NSSS::Vector{R}
    𝐒::𝒮
    state::Union{Vector{R}, Vector{Vector{R}}}
end

regime_state(state::Vector{<:Real}, ::Type{R}) where R <: Real = convert(Vector{R}, copy(state))
regime_state(state::Vector{<:Vector}, ::Type{R}) where R <: Real = Vector{R}[convert(Vector{R}, copy(s)) for s in state]

# Rows and matrices of the state space used by the Kalman filter: observables and states
function regime_state_space(𝐒::Matrix{R}, obs_and_states::Vector{Int}, constants::constants)::Tuple{Matrix{R}, Matrix{R}} where R <: Real
    T = constants.post_model_macro

    A = zeros(R, length(obs_and_states), length(obs_and_states))
    A[:, indexin(T.past_not_future_and_mixed_idx, obs_and_states)] = 𝐒[obs_and_states, 1:T.nPast_not_future_and_mixed]

    return A, 𝐒[obs_and_states, T.nPast_not_future_and_mixed + 1:end]
end


"""
Loglikelihood with one solution per regime. Returns the loglikelihood (`NaN` if there is no solution or the filter fails) and the
pullback, which maps to the cotangents of the steady states and solution matrices by regime.
"""
@unstable function break_point_loglikelihood(::Val{:kalman},
                                    ::Val{:first_order},
                                    solutions::Vector{<:RegimeSolution{R}},
                                    regimes::Vector{UnitRange{Int}},
                                    data::Matrix{Float64},
                                    obs_idx_per_t::Vector{Vector{Int}},
                                    obs_indices::Vector{Int},
                                    𝓂::ℳ;
                                    warmup_iterations::Int = 0,
                                    presample_periods::Int = 0,
                                    initial_covariance::Union{Symbol,AbstractMatrix{<:Real}} = :theoretical,
                                    measurement_error::Union{Nothing,AbstractVector{<:Real},AbstractMatrix{<:Real}} = nothing,
                                    filter_algorithm::Symbol = :LagrangeNewton,
                                    opts::CalculationOptions = merge_calculation_options()) where R <: Real
    T = 𝓂.constants.post_model_macro
    obs_and_states = sort(union(T.past_not_future_and_mixed_idx, obs_indices))
    obs_rows = convert(Vector{Int}, indexin(obs_indices, obs_and_states))
    state_cols = convert(Vector{Int}, indexin(T.past_not_future_and_mixed_idx, obs_and_states))

    state_spaces = [regime_state_space(solution.𝐒, obs_and_states, 𝓂.constants) for solution in solutions]
    𝐀 = first.(state_spaces)
    𝐁ᵉ = last.(state_spaces)
    𝐁 = [B * B' for B in 𝐁ᵉ]

    state_shifts = [solutions[max(k - 1, 1)].NSSS[obs_and_states] - solutions[k].NSSS[obs_and_states] for k in eachindex(solutions)]
    regime_per_period = reduce(vcat, [fill(k, length(regime)) for (k, regime) in enumerate(regimes)])
    data_in_deviations = data .- reduce(hcat, [solutions[k].SS_and_pars[obs_indices] for k in regime_per_period])

    lyapunov_workspace = ensure_lyapunov_workspace!(𝓂.workspaces, length(obs_and_states), :first_order)

    P₁ = initial_covariance isa AbstractMatrix ?
        convert(Matrix{R}, initial_covariance) :
        convert(Matrix{R}, get_initial_covariance(Val(initial_covariance), 𝐀[1], 𝐁[1], lyapunov_workspace, opts = opts))

    llh, solved, filtered = kalman_filter_with_break_points(𝐀, 𝐁, state_shifts, regime_per_period, obs_rows, P₁, data_in_deviations, obs_idx_per_t;
                                                            presample_periods = presample_periods,
                                                            measurement_error = measurement_error)

    function kalman_break_point_pullback()
        ∂𝐀, ∂𝐁, ∂state_shifts, ∂P₁, ∂data_in_deviations = kalman_filter_with_break_points_pullback(𝐀, state_shifts, regime_per_period, data_in_deviations, obs_idx_per_t, filtered;
                                                                                                presample_periods = presample_periods)

        if initial_covariance == :theoretical
            _, lyapunov_pullback = rrule(solve_lyapunov_equation, 𝐀[1], 𝐁[1], lyapunov_workspace,
                                            lyapunov_algorithm = opts.lyapunov_algorithm,
                                            tol = opts.tol.first_order.ad.lyapunov,
                                            verbose = opts.verbose)

            lyapunov_grads = lyapunov_pullback((∂P₁, NoTangent()))

            ∂𝐀[1] .+= unthunk(lyapunov_grads[2])
            ∂𝐁[1] .+= unthunk(lyapunov_grads[3])
        end

        ∂SS_and_pars = [zero(solution.SS_and_pars) for solution in solutions]
        ∂NSSS = [zero(solution.NSSS) for solution in solutions]
        ∂𝐒 = [zero(solution.𝐒) for solution in solutions]

        for (k, regime) in enumerate(regimes)
            @views ∂SS_and_pars[k][obs_indices] .-= vec(sum(∂data_in_deviations[:, regime], dims = 2))

            ∂NSSS[k][obs_and_states] .-= ∂state_shifts[k]
            ∂NSSS[max(k - 1, 1)][obs_and_states] .+= ∂state_shifts[k]

            ∂𝐒[k][obs_and_states, 1:T.nPast_not_future_and_mixed] = ∂𝐀[k][:, state_cols]
            ∂𝐒[k][obs_and_states, T.nPast_not_future_and_mixed + 1:end] = (∂𝐁[k] + ∂𝐁[k]') * 𝐁ᵉ[k] # 𝐁 = B * B'
        end

        return ∂SS_and_pars, ∂NSSS, ∂𝐒, zero.(solutions[1].state)
    end

    return solved ? llh : R(NaN), kalman_break_point_pullback
end


@unstable function break_point_loglikelihood(::Val{:inversion},
                                    ::Val{algorithm},
                                    solutions::Vector{<:RegimeSolution{R}},
                                    regimes::Vector{UnitRange{Int}},
                                    data::Matrix{Float64},
                                    obs_idx_per_t::Vector{Vector{Int}},
                                    obs_indices::Vector{Int},
                                    𝓂::ℳ;
                                    warmup_iterations::Int = 0,
                                    presample_periods::Int = 0,
                                    initial_covariance::Union{Symbol,AbstractMatrix{<:Real}} = :theoretical,
                                    measurement_error::Union{Nothing,AbstractVector{<:Real},AbstractMatrix{<:Real}} = nothing,
                                    filter_algorithm::Symbol = :LagrangeNewton,
                                    opts::CalculationOptions = merge_calculation_options()) where {algorithm, R <: Real}
    filter_kwargs(k::Int) = (; warmup_iterations = k == 1 ? warmup_iterations : 0,
                                presample_periods = clamp(presample_periods - first(regimes[k]) + 1, 0, length(regimes[k])),
                                filter_algorithm = filter_algorithm,
                                on_failure_loglikelihood = -Inf,
                                opts = opts)

    data_in_deviations = [data[:, regime] .- solution.SS_and_pars[obs_indices] for (regime, solution) in zip(regimes, solutions)]

    starting_states = [solutions[1].state]
    llh = zero(R)

    for (k, solution) in enumerate(solutions)
        final_state = zero.(starting_states[k])

        llh += calculate_loglikelihood_with_missing(Val(:inversion), Val(algorithm), obs_indices, solution.𝐒, data_in_deviations[k], 𝓂.constants,
                                                    starting_states[k], 𝓂.workspaces, obs_idx_per_t[regimes[k]];
                                                    final_state = final_state,
                                                    filter_kwargs(k)...)

        if !isfinite(llh)
            return R(NaN), () -> nothing
        end

        if k < length(solutions)
            push!(starting_states, shift_state(final_state, solution.NSSS - solutions[k + 1].NSSS))
        end
    end

    # The filter runs once more for each regime because the buffers of its backward pass are shared across regimes.
    function inversion_break_point_pullback()
        ∂SS_and_pars = [zero(solution.SS_and_pars) for solution in solutions]
        ∂NSSS = [zero(solution.NSSS) for solution in solutions]
        ∂𝐒 = Any[nothing for _ in solutions]
        ∂state = zero.(solutions[1].state)

        for k in reverse(eachindex(solutions))
            _, filter_pullback = rrule(calculate_loglikelihood_with_missing, Val(:inversion), Val(algorithm), obs_indices, solutions[k].𝐒, data_in_deviations[k], 𝓂.constants,
                                        starting_states[k], 𝓂.workspaces, obs_idx_per_t[regimes[k]];
                                        filter_kwargs(k)...)

            filter_grads = filter_pullback(1.0, ∂state)

            ∂𝐒[k] = deepcopy(filter_grads[5])
            ∂state = filter_grads[8]

            @views ∂SS_and_pars[k][obs_indices] .-= vec(sum(filter_grads[6], dims = 2))

            if k > 1
                # state = final_state + NSSS[k - 1] - NSSS[k], with pruning this is the first order component
                ∂shift = ∂state isa Vector{Float64} ? ∂state : ∂state[1]

                ∂NSSS[k - 1] .+= ∂shift
                ∂NSSS[k] .-= ∂shift
            end
        end

        return ∂SS_and_pars, ∂NSSS, ∂𝐒, ∂state
    end

    return llh, inversion_break_point_pullback
end

# Checks, data, and regimes shared by the loglikelihood and its reverse-mode rule
@unstable function prepare_break_point_loglikelihood(𝓂::ℳ,
                                data::KeyedArray,
                                n_parameters::Int,
                                n_regimes::Int;
                                break_points::AbstractVector{Int},
                                steady_state_function::SteadyStateFunctionType,
                                algorithm::Symbol,
                                filter::Symbol,
                                warmup_iterations::Int,
                                presample_periods::Int,
                                measurement_error::Union{Symbol,Real,AbstractVector{<:Real},AbstractMatrix{<:Real}},
                                opts::CalculationOptions)
    @assert n_parameters == length(𝓂.constants.post_complete_parameters.parameters) "The number of rows of `parameter_values` does not match the number of parameters in the model. Ensure they have the same order as in `get_parameters`."

    filter, _, algorithm, _, _, warmup_iterations = normalize_filtering_options(filter, false, algorithm, false, warmup_iterations)

    @assert filter ∈ (:kalman, :inversion) "Break points are available for the Kalman filter (`filter = :kalman`) and the inversion filter (`filter = :inversion`). Provided: `filter = :$filter`."

    observables = get_and_check_observables(𝓂.constants.post_model_macro, data)

    solve!(𝓂, opts = opts, steady_state_function = steady_state_function, algorithm = algorithm)

    obs_indices = convert(Vector{Int}, indexin(observables, 𝓂.constants.post_complete_parameters.SS_and_pars_names))

    if collect(axiskeys(data, 1)) isa Vector{String}
        data = rekey(data, 1 => axiskeys(data, 1) .|> Meta.parse .|> replace_indices)
    end

    trimmed_data, obs_idx_per_t, _, period_range = trim_informative_sample(missing_data_to_nan(collect(data(observables))); require_informative_periods = true)

    regimes = break_point_regimes(break_points, n_regimes, period_range)

    H = resolve_measurement_error(filter, measurement_error, trimmed_data)

    @assert filter == :kalman || isnothing(H) "`measurement_error` is not supported by the inversion filter. Use `filter = :kalman`."

    return convert(Matrix{Float64}, trimmed_data), obs_idx_per_t, regimes, obs_indices, filter, algorithm, (; warmup_iterations = warmup_iterations,
                                                                                                            presample_periods = normalize_presample_periods(presample_periods, size(trimmed_data, 2)),
                                                                                                            measurement_error = H)
end


@unstable function solve_break_point_regimes(algorithm::Symbol, parameter_values::Matrix{S}, 𝓂::ℳ, opts::CalculationOptions) where S <: Real
    𝒮 = algorithm == :first_order ? Matrix{S} : Vector{AbstractMatrix{S}}

    solutions = RegimeSolution{S, 𝒮}[]

    for k in axes(parameter_values, 2)
        parameters = parameter_values[:, k]

        check_bounds(parameters, 𝓂) && return solutions, false

        _, SS_and_pars, 𝐒, state, solved = get_relevant_steady_state_and_state_update(Val(algorithm), parameters, 𝓂, opts = opts, estimation = true)

        solved || return solutions, false

        NSSS = collect(expand_steady_state(SS_and_pars, 𝓂.constants.post_complete_parameters))

        push!(solutions, RegimeSolution{S, 𝒮}(copy(SS_and_pars), NSSS, deepcopy(𝐒), regime_state(state, S)))
    end

    return solutions, true
end


"""
$(SIGNATURES)
Return the loglikelihood of a model with break points, i.e. with parameters which change at given periods of the sample. Agents do not anticipate break points and take the current parameter values as permanent. State variables carry over their level when the parameters change.

The loglikelihood is available for the Kalman filter (first order solution) and the inversion filter (all solution algorithms) and is differentiable with respect to the parameter values of all regimes.

If occasionally binding constraints are present in the model, they are not taken into account here.

# Arguments
- $MODEL®
- $DATA®
- `parameter_values` [Type: `Matrix`]: Parameter values with parameters in rows (same order as in [`get_parameters`](@ref)) and regimes in columns. The first column applies before the first break point, column `k + 1` from break point `k` onwards.
# Keyword Arguments
- `break_points` [Type: `Vector{Int}`]: periods (columns of the data) from which the next column of `parameter_values` applies, in increasing order.
- $STEADY_STATE_FUNCTION®
- $ALGORITHM®
- `filter` [Default: selector that chooses `:kalman` in case `algorithm = :first_order` and `:inversion` otherwise, Type: `Symbol`]: `:kalman` or `:inversion`.
- $WARMUP_ITERATIONS®
- `presample_periods` [Default: `0`, Type: `Int`]: periods at the beginning of the retained data sample for which the loglikelihood is discarded.
- $INITIAL_COVARIANCE®
- `measurement_error` [Default: `:auto`]: variance of the measurement error of the Kalman filter, either a scalar, one value per observable, or a covariance matrix. `:auto` means no measurement error.
- $ON_FAILURE_LOGLIKELIHOOD®
- $RESCUE_SHOCKS®
- $QME®
- $SYLVESTER®
- $LYAPUNOV®
- $TOLERANCES®
- $VERBOSE®

# Returns
- `<:AbstractFloat` loglikelihood

# Examples
```jldoctest
using MacroModelling

@model RBC begin
    1  /  c[0] = (β  /  c[1]) * (α * exp(z[1]) * k[0]^(α - 1) + (1 - δ))
    c[0] + k[0] = (1 - δ) * k[-1] + q[0]
    q[0] = exp(z[0]) * k[-1]^α
    z[0] = ρ * z[-1] + std_z * eps_z[x]
end

@parameters RBC  begin
    std_z = 0.01
    ρ = 0.2
    δ = 0.02
    α = 0.5
    β = 0.95
end

import Random; Random.seed!(3)

simulated_data = simulate(RBC)

# std_z is 0.01 before and 0.02 from period 20 onwards
parameter_values = hcat(RBC.parameter_values, RBC.parameter_values)
parameter_values[get_parameters(RBC) .== "std_z", 2] .= 0.02

get_loglikelihood(RBC, simulated_data([:k], :, :simulate), parameter_values, break_points = [20])
# output
48.16769462380164
```
"""
function get_loglikelihood(𝓂::ℳ,
                            data::KeyedArray{T},
                            parameter_values::Matrix{S};
                            break_points::AbstractVector{Int},
                            steady_state_function::SteadyStateFunctionType = missing,
                            algorithm::Symbol = DEFAULT_ALGORITHM,
                            filter::Symbol = DEFAULT_FILTER_SELECTOR(algorithm),
                            on_failure_loglikelihood::U = DEFAULT_ON_FAILURE_LOGLIKELIHOOD_SELECTOR(filter),
                            warmup_iterations::Int = DEFAULT_WARMUP_ITERATIONS,
                            presample_periods::Int = DEFAULT_PRESAMPLE_PERIODS,
                            initial_covariance::Union{Symbol,AbstractMatrix{<:Real}} = :theoretical,
                            filter_algorithm::Symbol = :LagrangeNewton,
                            measurement_error::Union{Symbol,Real,AbstractVector{<:Real},AbstractMatrix{<:Real}} = DEFAULT_MEASUREMENT_ERROR,
                            tol::Tolerances = Tolerances(),
                            quadratic_matrix_equation_algorithm::Symbol = DEFAULT_QME_SELECTOR(𝓂),
                            lyapunov_algorithm::Symbol = DEFAULT_LYAPUNOV_ALGORITHM,
                            sylvester_algorithm::Union{Symbol,Vector{Symbol},Tuple{Symbol,Vararg{Symbol}}} = DEFAULT_SYLVESTER_SELECTOR(𝓂),
                            verbose::Bool = DEFAULT_VERBOSE,
                            rescue_shocks::Bool = false)::S where {T <: Union{Float64,Missing,Nothing}, S <: Real, U <: AbstractFloat}
    llh, _ = break_point_loglikelihood_and_solutions(𝓂, data, parameter_values;
                                                    break_points, steady_state_function, algorithm, filter, warmup_iterations, presample_periods, initial_covariance, filter_algorithm, measurement_error,
                                                    opts = break_point_options(𝓂; tol, quadratic_matrix_equation_algorithm, lyapunov_algorithm, sylvester_algorithm, verbose, rescue_shocks))

    return isfinite(llh) ? llh : S(on_failure_loglikelihood)
end


break_point_options(𝓂::ℳ; tol::Tolerances, quadratic_matrix_equation_algorithm::Symbol, lyapunov_algorithm::Symbol, sylvester_algorithm::Union{Symbol,Vector{Symbol},Tuple{Symbol,Vararg{Symbol}}}, verbose::Bool, rescue_shocks::Bool) =
    merge_calculation_options(tol = tol, verbose = verbose,
                                rescue_shocks = rescue_shocks,
                                quadratic_matrix_equation_algorithm = quadratic_matrix_equation_algorithm,
                                sylvester_algorithm² = isa(sylvester_algorithm, Symbol) ? sylvester_algorithm : sylvester_algorithm[1],
                                sylvester_algorithm³ = (isa(sylvester_algorithm, Symbol) || length(sylvester_algorithm) < 2) ? DEFAULT_THIRD_ORDER_SYLVESTER_SELECTOR(𝓂) : sylvester_algorithm[2],
                                lyapunov_algorithm = lyapunov_algorithm)


@unstable function break_point_loglikelihood_and_solutions(𝓂::ℳ, data::KeyedArray, parameter_values::Matrix{S};
                                                            break_points, steady_state_function, algorithm, filter, warmup_iterations, presample_periods, initial_covariance, filter_algorithm, measurement_error, opts) where S <: Real
    trimmed_data, obs_idx_per_t, regimes, obs_indices, filter, algorithm, filter_kwargs = prepare_break_point_loglikelihood(𝓂, data, size(parameter_values)...;
                                                                                                break_points, steady_state_function, algorithm, filter, warmup_iterations, presample_periods, measurement_error, opts)

    solutions, solved = solve_break_point_regimes(algorithm, parameter_values, 𝓂, opts)

    if !solved
        return S(NaN), () -> nothing, solutions, algorithm
    end

    llh, filter_pullback = break_point_loglikelihood(Val(filter), Val(algorithm), solutions, regimes, trimmed_data, obs_idx_per_t, obs_indices, 𝓂;
                                                    initial_covariance, filter_algorithm, opts, filter_kwargs...)

    return llh, filter_pullback, solutions, algorithm
end


# ── Estimates of variables and shocks, shock decomposition ──

"""
Estimate variables and shocks with parameters that change at given periods of the sample.

The shock decomposition is in deviations from the relevant steady state before the first break point. Its columns are the shocks, the
nonlinearities (only with pruning), the break points, the initial values, and the sum of all. The contribution of a shock is the
difference between the paths with and without this shock, both with break points. The contribution of the break points is the path
without shocks which starts in the steady state.
"""
@unstable function filter_data_with_break_points(𝓂::ℳ,
                                data::KeyedArray,
                                break_points::BreakPointType;
                                algorithm::Symbol,
                                filter::Symbol,
                                steady_state_function::SteadyStateFunctionType,
                                data_in_levels::Bool,
                                warmup_iterations::Int,
                                smooth::Bool,
                                initial_covariance::Union{Symbol,AbstractMatrix{<:Real}},
                                measurement_error::Union{Symbol,Real,AbstractVector{<:Real},AbstractMatrix{<:Real}},
                                shock_decomposition::Bool,
                                opts::CalculationOptions)
    @assert filter ∈ (:kalman, :inversion) "Break points are available for the Kalman filter (`filter = :kalman`) and the inversion filter (`filter = :inversion`). Provided: `filter = :$filter`."
    @assert filter == :inversion || smooth "Break points are only available for the Kalman smoother. Use `smooth = true`."
    @assert warmup_iterations == 0 "Warmup iterations are not available with break points."

    warn_unused_measurement_error(filter, measurement_error)

    T = 𝓂.constants.post_model_macro
    pruning = algorithm ∈ (:pruned_second_order, :pruned_third_order)

    # The steady state differs by regime and is subtracted below.
    trimmed_data = prepare_trimmed_data_in_deviations(data, 𝓂, zeros(T.nVars))
    observables = get_and_check_observables(T, trimmed_data)
    obs_idx = convert(Vector{Int}, indexin(observables, T.var))

    period_range = informative_period_range(build_obs_index(missing_data_to_nan(collect(data)))[1])
    n_periods = length(period_range)

    @assert n_periods > 0 "The data contains no observations."

    # Break points up to the first period with data apply to the whole sample.
    all_regimes = parse_break_points(break_points, 𝓂)
    before_sample = first.(all_regimes) .<= first(period_range)
    regimes = vcat(0 => merge(last.(all_regimes[before_sample])...),
                    [period - first(period_range) + 1 => values for (period, values) in all_regimes[.!before_sample]])

    @assert regimes[end][1] <= n_periods "Break points must not be after the last period with data (period $(last(period_range))). Provided: $(all_regimes[end][1])."

    regime_periods = [max(regimes[k][1], 1):(k == length(regimes) ? n_periods : regimes[k + 1][1] - 1) for k in eachindex(regimes)]

    data_in_deviations = copy(trimmed_data)
    variables = zeros(T.nVars, n_periods)
    shocks = zeros(T.nExo, n_periods)
    standard_deviations = zeros(0, 0)

    NSSS_by_regime = Vector{Float64}[]
    reference_steady_states = Vector{Float64}[]
    𝐀 = Matrix{Float64}[]
    𝐁ᵉ = Matrix{Float64}[]
    P₁ = zeros(T.nVars, T.nVars)
    final_states = Any[]

    solve_by_regime(𝓂, regimes; algorithm = algorithm, steady_state_function = steady_state_function, opts = opts) do k
        reference_steady_state, NSSS, SSS_delta = get_relevant_steady_states(𝓂, algorithm, opts = opts)

        push!(reference_steady_states, reference_steady_state)
        push!(NSSS_by_regime, NSSS)

        if data_in_levels
            data_in_deviations[:, regime_periods[k]] .-= NSSS[obs_idx]
        end

        if filter == :kalman
            A, B = regime_state_space(𝓂.caches.first_order_solution_matrix, collect(1:T.nVars), 𝓂.constants)

            push!(𝐀, A)
            push!(𝐁ᵉ, B)

            if k == 1
                P₁ .= initial_covariance isa AbstractMatrix ? initial_covariance :
                    initial_covariance == :diagonal ? 10.0 * ℒ.I(T.nVars) :
                    calculate_covariance(𝓂.parameter_values, 𝓂, opts = opts)[1]
            end
        else
            state = k == 1 ?
                adjust_initial_state(default_initial_state(), algorithm, 𝓂, SSS_delta, reference_steady_state) :
                shift_state(final_states[k - 1], NSSS_by_regime[k - 1] - NSSS)

            _, regime_shocks, _, _ = filter_data_with_model(𝓂, data_in_deviations[:, regime_periods[k]], Val(algorithm), Val(:inversion);
                                                            starting_state = state,
                                                            opts = opts)

            shocks[:, regime_periods[k]] = regime_shocks

            state_update, _ = parse_algorithm_to_state_update(algorithm, 𝓂, false)

            for t in regime_periods[k]
                state = state_update(state, shocks[:, t])
                variables[:, t] = deviation_from_NSSS(state)
            end

            push!(final_states, state)
        end
    end

    if filter == :kalman
        regime_per_period = reduce(vcat, [fill(k, length(regime)) for (k, regime) in enumerate(regime_periods)])
        state_shifts = [NSSS_by_regime[max(k - 1, 1)] - NSSS_by_regime[k] for k in eachindex(regimes)]
        observations = collect(data_in_deviations)

        _, solved, filtered = kalman_filter_with_break_points(𝐀, [B * B' for B in 𝐁ᵉ], state_shifts, regime_per_period, obs_idx, P₁, observations, build_obs_index(observations)[1])

        @assert solved "The Kalman filter stopped in period $(length(filtered) + 1) due to numerical stability issues."

        variables, standard_deviations, shocks = kalman_smoother_with_break_points(𝐀, 𝐁ᵉ, regime_per_period, filtered)
    end

    steady_states = reduce(hcat, [repeat(NSSS, 1, length(regime)) for (NSSS, regime) in zip(NSSS_by_regime, regime_periods)])

    decomposition = shock_decomposition ?
        break_point_shock_decomposition(𝓂, regimes, regime_periods, variables + steady_states .- reference_steady_states[1], shocks, NSSS_by_regime, reference_steady_states[1];
                                        algorithm = algorithm, pruning = pruning, opts = opts) :
        zeros(0, 0, 0)

    return (; variables, shocks, standard_deviations, decomposition, data_in_deviations, steady_states,
            relevant_steady_states = reduce(hcat, [repeat(reference, 1, length(regime)) for (reference, regime) in zip(reference_steady_states, regime_periods)]))
end


# See `filter_data_with_break_points` for the definition of the contributions. `variables` are in
# deviations from the relevant steady state before the first break point (`initial_steady_state`).
@unstable function break_point_shock_decomposition(𝓂::ℳ,
                                regimes,
                                regime_periods::Vector{UnitRange{Int}},
                                variables::Matrix{Float64},
                                shocks::Matrix{Float64},
                                NSSS_by_regime::Vector{Vector{Float64}},
                                initial_steady_state::Vector{Float64};
                                algorithm::Symbol,
                                pruning::Bool,
                                opts::CalculationOptions)
    T = 𝓂.constants.post_model_macro

    # paths with one shock each, without shocks, and with all shocks
    selected_shocks = vcat([[i] for i in 1:T.nExo], [Int[], collect(1:T.nExo)])
    paths = zeros(T.nVars, length(selected_shocks), size(shocks, 2))
    states = Vector{Any}(undef, length(selected_shocks))

    solve_by_regime(𝓂, regimes; algorithm = algorithm, steady_state_function = missing, opts = opts) do k
        if k == 1
            fill!(states, adjust_initial_state(default_initial_state(), algorithm, 𝓂, NSSS_by_regime[1] - initial_steady_state, initial_steady_state))
        else
            for i in eachindex(states)
                states[i] = shift_state(states[i], NSSS_by_regime[k - 1] - NSSS_by_regime[k])
            end
        end

        state_update, _ = parse_algorithm_to_state_update(algorithm, 𝓂, false)

        for t in regime_periods[k], (i, selection) in enumerate(selected_shocks)
            shock = zeros(T.nExo)
            shock[selection] = shocks[selection, t]

            states[i] = state_update(states[i], shock)
            paths[:, i, t] = deviation_from_NSSS(states[i]) + NSSS_by_regime[k] - initial_steady_state
        end
    end

    break_point_path = paths[:, T.nExo + 1:T.nExo + 1, :]
    contributions = paths[:, 1:T.nExo, :] .- break_point_path

    if pruning
        nonlinearities = paths[:, end:end, :] - break_point_path - sum(contributions, dims = 2)
        contributions = cat(contributions, nonlinearities, dims = 2)
    end

    contributions = cat(contributions, break_point_path, dims = 2)
    total = reshape(variables, T.nVars, 1, :)

    return cat(contributions, total - sum(contributions, dims = 2), total, dims = 2)
end


# ── Conditional forecast ──

"""
Conditional forecast regime by regime. `conditions` and `shocks` cover all periods of the forecast. Returns the deviations from the
relevant steady state of the respective regime, the shocks, and this steady state by period.
"""
@unstable function conditional_forecast_with_break_points(𝓂::ℳ,
                                conditions::Matrix{Union{Nothing,Float64}},
                                shocks::Matrix{Union{Nothing,Float64}},
                                break_points::BreakPointType,
                                initial_state::Union{Vector{Vector{Float64}},Vector{Float64}};
                                algorithm::Symbol,
                                steady_state_function::SteadyStateFunctionType,
                                opts::CalculationOptions,
                                forecast_kwargs...)
    T = 𝓂.constants.post_model_macro
    n_periods = size(conditions, 2)

    regimes = parse_break_points(break_points, 𝓂)

    deviations = zeros(T.nVars, n_periods)
    steady_states = zeros(T.nVars, n_periods)
    implied_shocks = zeros(T.nExo, n_periods)
    final_states = Any[]
    NSSS_by_regime = Vector{Float64}[]

    solve_by_regime(𝓂, regimes; algorithm = algorithm, steady_state_function = steady_state_function, opts = opts) do k
        reference_steady_state, NSSS, SSS_delta = get_relevant_steady_states(𝓂, algorithm, opts = opts)

        push!(NSSS_by_regime, NSSS)

        state = k == 1 ?
            adjust_initial_state(initial_state, algorithm, 𝓂, SSS_delta, reference_steady_state) :
            shift_state(final_states[k - 1], NSSS_by_regime[k - 1] - NSSS)

        regime_periods = max(regimes[k][1], 1):(k == length(regimes) ? n_periods : regimes[k + 1][1] - 1)

        if !isempty(regime_periods)
            # A single state vector has to be in levels, the states of a pruned solution in deviations.
            forecast = get_conditional_forecast(𝓂, conditions[:, regime_periods];
                                                shocks = shocks[:, regime_periods],
                                                initial_state = state isa Vector{Float64} ? state + NSSS : state,
                                                periods = 0,
                                                variables = :all,
                                                algorithm = algorithm,
                                                forecast_kwargs...)

            steady_states[:, regime_periods] .= reference_steady_state
            deviations[:, regime_periods] = forecast[1:T.nVars, :]
            implied_shocks[:, regime_periods] = forecast[T.nVars + 1:end, :]

            state_update, _ = parse_algorithm_to_state_update(algorithm, 𝓂, false)

            for t in regime_periods
                state = state_update(state, implied_shocks[:, t])
            end
        end

        push!(final_states, state)
    end

    return deviations, implied_shocks, steady_states
end

# Relevant steady state by period, and the one before the first break point
@unstable function break_point_steady_states(𝓂::ℳ, break_points::BreakPointType, periods::Int; algorithm::Symbol, opts::CalculationOptions)
    regimes = parse_break_points(break_points, 𝓂)
    steady_states = zeros(𝓂.constants.post_model_macro.nVars, periods)
    initial_steady_state = zeros(𝓂.constants.post_model_macro.nVars)

    solve_by_regime(𝓂, regimes; algorithm = algorithm, steady_state_function = missing, opts = opts) do k
        reference_steady_state, _, _ = get_relevant_steady_states(𝓂, algorithm, opts = opts)

        if k == 1
            initial_steady_state .= reference_steady_state
        end

        steady_states[:, max(regimes[k][1], 1):end] .= reference_steady_state
    end

    return steady_states, initial_steady_state
end

end # @stable
