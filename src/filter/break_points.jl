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
period of regime `k`. `obs_rows` are the rows of the state which correspond to the rows of the data. `initial_mean` and
`initial_covariance` belong to the predicted state of the first period.

Returns the loglikelihood, whether the filter succeeded, and the results by period.
"""
function kalman_filter_with_break_points(𝐀::Vector{Matrix{R}},
                                        𝐁::Vector{Matrix{R}},
                                        state_shifts::Vector{Vector{R}},
                                        regime_per_period::Vector{Int},
                                        obs_rows::Vector{Int},
                                        initial_mean::Vector{R},
                                        initial_covariance::Matrix{R},
                                        data_in_deviations::Matrix{R},
                                        obs_idx_per_t::Vector{Vector{Int}};
                                        presample_periods::Int = 0,
                                        measurement_error::Union{Nothing,AbstractVector{<:Real},AbstractMatrix{<:Real}} = nothing)::Tuple{R, Bool, Vector{KalmanPeriod{R}}} where R <: Real
    u = copy(initial_mean)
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

        iF = isempty(rows) ? zeros(R, 0, 0) : inv(F_lu) # Julia 1.10 cannot invert empty matrices
        v = data_in_deviations[idx, t] - u[rows]
        w = iF * v
        K = CP' * iF

        if t > presample_periods
            loglik += logabsdetF + ℒ.dot(v, w)
            n_obs_total += length(idx)
        end

        # rounding errors which are not symmetric grow over time in models with (near) unit roots
        P⁺ = P - K * CP
        P⁺ = (P⁺ + P⁺') / 2

        push!(filtered, KalmanPeriod{R}(rows, u, P, K, iF, w, P⁺))
    end

    return -(loglik + n_obs_total * log(2π)) / 2, true, filtered
end


"""
Backward pass of `kalman_filter_with_break_points`. Returns the cotangents of the transition matrices, the covariance of the
innovations, and the state shifts by regime, of the mean and covariance of the first period, and of the data.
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

    return ∂𝐀, ∂𝐁, ∂state_shifts, ∂u, ∂P, ∂data_in_deviations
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


# Means and standard deviations of the states and the shocks given the data up to the respective period
function kalman_filtered_estimates(𝐁ᵉ::Vector{Matrix{Float64}}, regime_per_period::Vector{Int}, filtered::Vector{KalmanPeriod{Float64}})
    states = reduce(hcat, [period.mean + period.covariance[:, period.obs_rows] * period.scaled_innovation for period in filtered])
    standard_deviations = reduce(hcat, [sqrt.(abs.(ℒ.diag(period.updated_covariance))) for period in filtered]) # can go negative
    shocks = reduce(hcat, [𝐁ᵉ[k][period.obs_rows, :]' * period.scaled_innovation for (k, period) in zip(regime_per_period, filtered)])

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


presample_periods_of_regime(presample_periods::Int, regime::UnitRange{Int}) = clamp(presample_periods - first(regime) + 1, 0, length(regime))


# Solution of one regime. The matrices are copied because they can alias the caches of the model,
# which the solution of the next regime overwrites.
struct RegimeSolution{R <: Real, 𝒮 <: Union{Matrix{R}, Vector{AbstractMatrix{R}}}}
    SS_and_pars::Vector{R}
    NSSS::Vector{R}
    𝐒::𝒮
    state::Union{Vector{R}, Vector{Vector{R}}}
end

# Shift of the states at the start of each regime (the first one is zero)
regime_state_shifts(solutions::Vector{<:RegimeSolution}) = [solutions[max(k - 1, 1)].NSSS - solutions[k].NSSS for k in eachindex(solutions)]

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
                                    solutions::Vector{RegimeSolution{R, Matrix{R}}},
                                    regimes::Vector{UnitRange{Int}},
                                    data::Matrix{Float64},
                                    obs_idx_per_t::Vector{Vector{Int}},
                                    obs_indices::Vector{Int},
                                    𝓂::ℳ;
                                    presample_periods::Int = 0,
                                    initial_covariance::Union{Symbol,AbstractMatrix{<:Real}} = :theoretical,
                                    measurement_error::Union{Nothing,AbstractVector{<:Real},AbstractMatrix{<:Real}} = nothing,
                                    opts::CalculationOptions = merge_calculation_options()) where R <: Real
    T = 𝓂.constants.post_model_macro
    obs_and_states = sort(union(T.past_not_future_and_mixed_idx, obs_indices))
    obs_rows = convert(Vector{Int}, indexin(obs_indices, obs_and_states))
    state_cols = convert(Vector{Int}, indexin(T.past_not_future_and_mixed_idx, obs_and_states))

    state_spaces = [regime_state_space(solution.𝐒, obs_and_states, 𝓂.constants) for solution in solutions]
    𝐀 = first.(state_spaces)
    𝐁ᵉ = last.(state_spaces)
    𝐁 = [B * B' for B in 𝐁ᵉ]

    state_shifts = [state_shift[obs_and_states] for state_shift in regime_state_shifts(solutions)]
    regime_per_period = reduce(vcat, [fill(k, length(regime)) for (k, regime) in enumerate(regimes)])
    data_in_deviations = data .- reduce(hcat, [solutions[k].SS_and_pars[obs_indices] for k in regime_per_period])

    lyapunov_workspace = ensure_lyapunov_workspace!(𝓂.workspaces, length(obs_and_states), :first_order)

    P₁ = initial_covariance isa AbstractMatrix ?
        convert(Matrix{R}, initial_covariance) :
        convert(Matrix{R}, get_initial_covariance(Val(initial_covariance), 𝐀[1], 𝐁[1], lyapunov_workspace, opts = opts))

    state₀ = state_components(solutions[1].state)[1][obs_and_states]

    llh, solved, filtered = kalman_filter_with_break_points(𝐀, 𝐁, state_shifts, regime_per_period, obs_rows, 𝐀[1] * state₀, P₁, data_in_deviations, obs_idx_per_t;
                                                            presample_periods = presample_periods,
                                                            measurement_error = measurement_error)

    function kalman_break_point_pullback()
        ∂𝐀, ∂𝐁, ∂state_shifts, ∂u₁, ∂P₁, ∂data_in_deviations = kalman_filter_with_break_points_pullback(𝐀, state_shifts, regime_per_period, data_in_deviations, obs_idx_per_t, filtered;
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

        ∂𝐀[1] .+= ∂u₁ * state₀'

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

        ∂state = zero.(solutions[1].state)
        state_components(∂state)[1][obs_and_states] = 𝐀[1]' * ∂u₁

        return ∂SS_and_pars, ∂NSSS, ∂𝐒, ∂state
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
                                presample_periods = presample_periods_of_regime(presample_periods, regimes[k]),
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


# ── Quadratic, cubic, and Ivashchenko Kalman filter ──

# The filter of each regime starts from the final mean and covariance of the previous regime. The state z of the quadratic
# and of the cubic filter contains products of the pruned states (x₁, x₂, x₃ are the components by order):
#
#   quadratic: [x₁; x₂; x₁⊗x₁],   cubic: [x₁; x₂; x₃; x₁⊗x₁; x₁⊗x₂; x₁⊗x₁⊗x₁]
#
# A shift of the states by δ is affine in these products, e.g. (xᵢ + δᵢ)(xⱼ + δⱼ) = xᵢxⱼ + δᵢxⱼ + δⱼxᵢ + δᵢδⱼ. Therefore the mean
# and the covariance after the shift are 𝒯 * z + 𝒹 and 𝒯 * P * 𝒯'. There are two kinds of shifts:
#
#   at a break point:       x₁ shifts by the difference between the NSSS of the previous and the new regime
#   before the first one:   the mean of the ergodic distribution shifts to `initial_state`, the covariance of the states stays the same
const HigherOrderKalman = Union{Val{:quadratic_kalman}, Val{:cubic_kalman}, Val{:ivashchenko_kalman}}

is_pruned(algorithm::Symbol) = algorithm ∈ (:pruned_second_order, :pruned_third_order)

higher_order_kalman_system(::Val{:quadratic_kalman}, ::Symbol, 𝐒, obs_indices::Vector{Int}, constants::constants; keep_all_rows::Bool = false) =
    build_quadratic_kalman_system_from_constants(constants, 𝐒[1], 𝐒[2], obs_indices; keep_all_rows = keep_all_rows)

higher_order_kalman_system(::Val{:cubic_kalman}, ::Symbol, 𝐒, obs_indices::Vector{Int}, constants::constants; keep_all_rows::Bool = false) =
    build_cubic_kalman_system_from_constants(constants, 𝐒[1], 𝐒[2], 𝐒[3], obs_indices; keep_all_rows = keep_all_rows)

@unstable higher_order_kalman_system(::Val{:ivashchenko_kalman}, algorithm::Symbol, 𝐒, obs_indices::Vector{Int}, constants::constants; keep_all_rows::Bool = false) =
    is_pruned(algorithm) ?
        build_pruned_ivashchenko_kalman_system_from_constants(constants, 𝐒, obs_indices, algorithm; keep_all_rows = keep_all_rows) :
        build_ivashchenko_kalman_system_from_constants(constants, 𝐒, obs_indices, algorithm; keep_all_rows = keep_all_rows)


# Position in z of the states and of their products. Keys are the sorted indices of the factors: first the states of x₁, then those of
# x₂ and x₃.
const StateProducts = Dict{Vector{Int}, Int}

function state_products(::Val{:quadratic_kalman}, sys)::StateProducts
    products = StateProducts()

    for i in 1:sys.nPast
        products[[i]] = sys.r1[sys.past_positions[i]]
        products[[sys.nPast + i]] = sys.r2[sys.past_positions[i]]

        for j in i:sys.nPast
            products[[i, j]] = sys.rq[quadratic_vech_index(i, j, sys.nPast)]
        end
    end

    return products
end

function state_products(::Val{:cubic_kalman}, sys)::StateProducts
    products = StateProducts()

    for i in 1:sys.nPast
        past_position = sys.noise_state_indices[i]

        products[[i]] = sys.r1[past_position]
        products[[sys.nPast + i]] = sys.r2[past_position]
        products[[2 * sys.nPast + i]] = sys.r3[past_position]

        for j in 1:sys.nPast
            products[[i, sys.nPast + j]] = sys.i12[(i - 1) * sys.nPast + j]
        end
    end

    for (m, ij) in enumerate(sys.can2_ij)
        products[sort!(collect(ij))] = sys.i11[m]
    end

    for (m, ijk) in enumerate(sys.can3_ijk)
        products[sort!(collect(ijk))] = sys.i111[m]
    end

    return products
end

# The Ivashchenko filter has no products in its state.
state_products(::Val{:ivashchenko_kalman}, sys)::StateProducts = StateProducts([i] => i for i in 1:sys.nPast)

n_filter_states(::Val{:ivashchenko_kalman}, sys)::Int = sys.nPast
n_filter_states(::Union{Val{:quadratic_kalman}, Val{:cubic_kalman}}, sys)::Int = sys.nz


# Call `f(row, column, shifted)` for each term of the expanded products which contains elements of δ. The coefficient of the term is
# the product of δ[shifted]. `column` is 0 for terms which only consist of δ.
function foreach_shifted_product(f::F, products::StateProducts) where F <: Function
    for (factors, row) in products, selection in 1:2^length(factors) - 1
        is_shifted = [isodd(selection >> (n - 1)) for n in eachindex(factors)]

        f(row, all(is_shifted) ? 0 : products[factors[.!is_shifted]], factors[is_shifted])
    end
end

# 𝒯 and 𝒹 for the shift δ of the states (of x₁, x₂, and x₃)
function state_shift_map(products::StateProducts, δ::Vector{R}, n_states::Int)::Tuple{Matrix{R}, Vector{R}} where R <: Real
    𝒯 = Matrix{R}(ℒ.I(n_states))
    𝒹 = zeros(R, n_states)

    foreach_shifted_product(products) do row, column, shifted
        if column == 0
            𝒹[row] += prod(δ[shifted])
        else
            𝒯[row, column] += prod(δ[shifted])
        end
    end

    return 𝒯, 𝒹
end

function state_shift_map_pullback(products::StateProducts, δ::Vector{Float64}, ∂𝒯::Matrix{Float64}, ∂𝒹::Vector{Float64})
    ∂δ = zero(δ)

    foreach_shifted_product(products) do row, column, shifted
        ∂coefficient = column == 0 ? ∂𝒹[row] : ∂𝒯[row, column]

        for n in eachindex(shifted)
            ∂δ[shifted[n]] += ∂coefficient * prod(δ[shifted[1:n - 1]]) * prod(δ[shifted[n + 1:end]])
        end
    end

    return ∂δ
end


# Loglikelihood of one regime. Without `initial_state` the filter starts from the ergodic distribution. `final_state` receives the mean
# and covariance after the last period.
function regime_loglikelihood(::Val{:quadratic_kalman}, sys, solution::RegimeSolution, data_in_deviations::Matrix, initial_state, final_state, workspaces::workspaces;
                                presample_periods::Int, initial_covariance, measurement_error, gaussian_closure::Symbol, opts::CalculationOptions)
    return run_quadratic_kalman(sys, data_in_deviations;
                                measurement_error = measurement_error,
                                presample_periods = presample_periods,
                                workspaces = workspaces,
                                lyapunov_algorithm = opts.lyapunov_algorithm,
                                initial_state = initial_state,
                                final_state = final_state,
                                reduce_state = false)
end

function regime_loglikelihood(::Val{:cubic_kalman}, sys, solution::RegimeSolution, data_in_deviations::Matrix, initial_state, final_state, workspaces::workspaces;
                                presample_periods::Int, initial_covariance, measurement_error, gaussian_closure::Symbol, opts::CalculationOptions)
    return run_cubic_kalman(sys, data_in_deviations;
                            measurement_error = measurement_error,
                            presample_periods = presample_periods,
                            workspaces = workspaces,
                            lyapunov_algorithm = opts.lyapunov_algorithm,
                            initial_state = initial_state,
                            final_state = final_state)
end

@unstable function regime_loglikelihood(::Val{:ivashchenko_kalman}, sys, solution::RegimeSolution, data_in_deviations::Matrix, initial_state, final_state, workspaces::workspaces;
                                presample_periods::Int, initial_covariance, measurement_error, gaussian_closure::Symbol, opts::CalculationOptions,
                                record::Bool = false)
    initial_mean, initial_covariance = isnothing(initial_state) ? (ivashchenko_initial_mean(sys, solution.state), initial_covariance) : initial_state

    return ivashchenko_filter_pass(sys, data_in_deviations, initial_mean;
                                    measurement_error = measurement_error,
                                    initial_covariance = initial_covariance,
                                    presample_periods = presample_periods,
                                    workspaces = workspaces,
                                    lyapunov_algorithm = opts.lyapunov_algorithm,
                                    gaussian_closure = gaussian_closure,
                                    final_state = final_state,
                                    record = record)
end

ivashchenko_initial_mean(sys, state) = hasproperty(sys, :original_nPast) ? pruned_ivashchenko_initial_mean(sys, state) : state[sys.past]


# Backward pass of `regime_loglikelihood` for the cotangents of the final mean and covariance. Returns the cotangents of the solution
# matrices, the data, the state of the solution, and the initial mean and covariance.
@unstable function regime_loglikelihood_pullback(::Val{:quadratic_kalman}, sys, solution::RegimeSolution, data_in_deviations::Matrix{Float64}, initial_state, ∂mean::Vector{Float64}, ∂covariance::Matrix{Float64}, workspaces::workspaces;
                                presample_periods::Int, initial_covariance, measurement_error, gaussian_closure::Symbol, opts::CalculationOptions)
    𝒜, c, QH, nz = sys.𝒜, sys.c, sys.QH, sys.nz
    g₀, Λ = quadratic_kalman_affine_G(sys)
    Pz = qkf_Pz(sys)

    if isnothing(initial_state)
        z₀ = (Matrix{Float64}(ℒ.I(nz)) - 𝒜) \ c
        Σ₀, Σ₁ = quadratic_kalman_initial_covariance(sys, z₀, g₀, Λ, Pz; workspaces = workspaces, lyapunov_algorithm = opts.lyapunov_algorithm)
    else
        z₀, Σ₀ = initial_state
        Σ₁ = Σ₀ # only used without `initial_state`
    end

    _, recursion_pullback = rrule(quadratic_kalman_recursion, 𝒜, c, QH, g₀, Λ, measurement_error_matrix(measurement_error, size(data_in_deviations, 1)),
                                    data_in_deviations, sys.𝒞, Pz, z₀, Σ₀, nz, sys.nExo, presample_periods, -Inf)

    _, ∂𝒜, ∂c, ∂QH, ∂g₀, ∂Λ, _, ∂data, _, _, ∂z₀, ∂Σ₀ = recursion_pullback(1.0, ∂mean, ∂covariance)

    ∂A₁, ∂G₁ = zeros(sys.nr, sys.nr), zero(sys.G1)

    if isnothing(initial_state)
        ∂A₁, ∂G₁ = quadratic_kalman_stationary_pullback!(∂𝒜, ∂c, ∂QH, ∂g₀, ∂Λ, copy(∂z₀::Vector{Float64}), ∂Σ₀, sys, g₀, Λ, Pz, z₀, Σ₀, Σ₁; workspaces = workspaces, lyapunov_algorithm = opts.lyapunov_algorithm)
    end

    ∂𝐒 = [zeros(size(S)) for S in solution.𝐒]
    ∂𝐒[1][sys.oas, :], ∂𝐒[2][sys.oas, :] = quadratic_kalman_system_pullback!(zeros(size(sys.PS1)), sys, ∂𝒜, ∂c, ∂QH, ∂g₀, ∂Λ, ∂A₁, ∂G₁)

    return ∂𝐒, ∂data, zero.(solution.state), ∂z₀, ∂Σ₀
end

@unstable function regime_loglikelihood_pullback(::Val{:cubic_kalman}, sys, solution::RegimeSolution, data_in_deviations::Matrix{Float64}, initial_state, ∂mean::Vector{Float64}, ∂covariance::Matrix{Float64}, workspaces::workspaces;
                                presample_periods::Int, initial_covariance, measurement_error, gaussian_closure::Symbol, opts::CalculationOptions)
    ws = cubic_kalman_workspace(sys)
    basis = cubic_noise_basis(sys.nExo)
    𝒜, c, c₀, Λ = build_cubic_kalman_system(sys, basis; ws = ws)
    N, Ψ, nz, noise_state_indices = basis.N, basis.Ψ, sys.nz, sys.noise_state_indices
    Λnoise = Matrix(Λ[:, noise_state_indices])

    z₀ = isnothing(initial_state) ? (Matrix{Float64}(ℒ.I(nz)) - 𝒜) \ c : initial_state[1]
    C₀ = reshape(c₀ + Λ * z₀, nz, N)
    Σ₀ = isnothing(initial_state) ? cubic_kalman_initial_covariance(𝒜, C₀, Λnoise, Ψ, noise_state_indices; workspaces = workspaces, lyapunov_algorithm = opts.lyapunov_algorithm) : initial_state[2]

    n_obs, n_periods = size(data_in_deviations)

    _, tape = cubic_kalman_recursion_taped(𝒜, c, c₀, Λ, Ψ, measurement_error_matrix(measurement_error, n_obs), data_in_deviations, sys.C, z₀, Σ₀, nz, N, presample_periods, -Inf, noise_state_indices)

    ∂𝒜, ∂c, ∂c₀, ∂Λ, _, ∂data, ∂z₀, ∂Σ₀ = cubic_kalman_recursion_pullback(tape, 𝒜, c, c₀, Λ, Ψ, sys.C, nz, N, n_obs, n_periods, presample_periods, 1.0, noise_state_indices;
                                                                            ∂final_mean = ∂mean, ∂final_covariance = ∂covariance)

    if isnothing(initial_state)
        cubic_kalman_stationary_pullback!(∂𝒜, ∂c, ∂c₀, ∂Λ, ∂z₀, ∂Σ₀, 𝒜, Λ, Λnoise, Ψ, C₀, z₀, Σ₀, noise_state_indices; workspaces = workspaces, lyapunov_algorithm = opts.lyapunov_algorithm)
    end

    ∂sys = build_cubic_kalman_system_pullback!(cubic_kalman_cotangents(sys), sys, basis, ∂𝒜, ∂c, ∂c₀, ∂Λ; ws = ws)

    ∂𝐒 = [zeros(size(S)) for S in solution.𝐒]
    ∂𝐒[1][sys.oas, :] = ∂sys.S1
    ∂𝐒[2][sys.oas, :] = ∂sys.S2
    ∂𝐒[3][sys.oas, :] = ∂sys.S3

    return ∂𝐒, ∂data, zero.(solution.state), ∂z₀, ∂Σ₀
end

@unstable function regime_loglikelihood_pullback(filter::Val{:ivashchenko_kalman}, sys, solution::RegimeSolution, data_in_deviations::Matrix{Float64}, initial_state, ∂mean::Vector{Float64}, ∂covariance::Matrix{Float64}, workspaces::workspaces;
                                initial_covariance, opts::CalculationOptions, options...)
    _, tape = regime_loglikelihood(filter, sys, solution, data_in_deviations, initial_state, nothing, workspaces; initial_covariance = initial_covariance, opts = opts, options..., record = true)

    pruned = hasproperty(sys, :original_nPast)

    ∂𝐒, ∂data, ∂state, ∂initial_mean, ∂initial_covariance = ivashchenko_filter_pullback(sys, tape, pruned ? sys.effective_solution : solution.𝐒, 1.0;
                                                                                        final_mean_bar = ∂mean,
                                                                                        final_covariance_bar = ∂covariance,
                                                                                        lyapunov_algorithm = opts.lyapunov_algorithm)

    if pruned
        ∂𝐒 = pruned_ivashchenko_solution_matrix_pullback(sys, ∂𝐒, solution.𝐒)
        ∂state = pruned_ivashchenko_state_pullback(sys, ∂initial_mean, solution.state)
    end

    return ∂𝐒, ∂data, ∂state, ∂initial_mean, ∂initial_covariance
end

measurement_error_matrix(::Nothing, n_obs::Int) = zeros(n_obs, n_obs)
measurement_error_matrix(measurement_error::AbstractVector{<:Real}, n_obs::Int) = Matrix{Float64}(ℒ.Diagonal(measurement_error))
measurement_error_matrix(measurement_error::AbstractMatrix{<:Real}, n_obs::Int) = Matrix{Float64}(measurement_error)


# The state before the sample (no periods) and the regimes, as pairs of regime and periods
start_and_regimes(regimes::Vector{UnitRange{Int}}) = vcat((1, 1:0), collect(enumerate(regimes)))

# Number of components of the state which `initial_state` replaces. Levels only replace the first order component.
function count_given_components(initial_state, state)
    is_default_initial_state(initial_state) && return 0

    return initial_state isa AbstractVector{<:Real} ? 1 : min(length(initial_state), length(state_components(state)))
end

given_past_states(state::Union{Vector{R}, Vector{Vector{R}}}, n_given_components::Int, past_idx::Vector{Int}) where R <: Real =
    reduce(vcat, [component[past_idx] for component in state_components(state)[1:n_given_components]], init = zeros(R, 0))

n_factors(products::StateProducts) = count(factors -> length(factors) == 1, keys(products))

# Shifts of the states which are the factors of the products
function shift_to_given_state(products::StateProducts, given_state::Vector{R}, mean::Vector{R})::Vector{R} where R <: Real
    return [i <= length(given_state) ? given_state[i] - mean[products[[i]]] : zero(R) for i in 1:n_factors(products)]
end

shift_of_first_component(products::StateProducts, shift::Vector{R}) where R <: Real = vcat(shift, zeros(R, n_factors(products) - length(shift)))


@unstable function break_point_loglikelihood(filter::HigherOrderKalman,
                                    ::Val{algorithm},
                                    solutions::Vector{RegimeSolution{R, Vector{AbstractMatrix{R}}}},
                                    regimes::Vector{UnitRange{Int}},
                                    data::Matrix{Float64},
                                    obs_idx_per_t::Vector{Vector{Int}},
                                    obs_indices::Vector{Int},
                                    𝓂::ℳ;
                                    presample_periods::Int = 0,
                                    initial_covariance::Union{Symbol,AbstractMatrix{<:Real}} = :theoretical,
                                    measurement_error::Union{Nothing,AbstractVector{<:Real},AbstractMatrix{<:Real}} = nothing,
                                    gaussian_closure::Symbol = :exact,
                                    n_given_components::Int = 0,
                                    opts::CalculationOptions = merge_calculation_options()) where {algorithm, R <: Real}
    past_idx = 𝓂.constants.post_model_macro.past_not_future_and_mixed_idx

    filter_options(periods::UnitRange{Int}) = (; presample_periods = presample_periods_of_regime(presample_periods, periods),
                                                initial_covariance = initial_covariance,
                                                measurement_error = measurement_error,
                                                gaussian_closure = gaussian_closure,
                                                opts = opts)

    # Regime and periods. The first step has no periods: it only returns the distribution from which the filter starts.
    steps = start_and_regimes(regimes)

    systems = [higher_order_kalman_system(filter, algorithm, solution.𝐒, obs_indices, 𝓂.constants) for solution in solutions]
    products = state_products(filter, systems[1])
    n_states = n_filter_states(filter, systems[1])
    given_state = given_past_states(solutions[1].state, n_given_components, past_idx)
    data_in_deviations = [data[:, periods] .- solutions[k].SS_and_pars[obs_indices] for (k, periods) in steps]

    initial_states = Any[nothing]
    final_states = Tuple{Vector{R}, Matrix{R}}[]
    state_shifts = [zeros(R, 0)]
    shift_maps = [(zeros(R, 0, 0), zeros(R, 0))]
    llh = zero(R)

    for (s, (k, periods)) in enumerate(steps)
        if s > 1
            mean, covariance = final_states[s - 1]

            push!(state_shifts, s == 2 ? shift_to_given_state(products, given_state, mean) : shift_of_first_component(products, (solutions[k - 1].NSSS - solutions[k].NSSS)[past_idx]))
            push!(shift_maps, state_shift_map(products, state_shifts[s], n_states))

            𝒯, 𝒹 = shift_maps[s]

            push!(initial_states, (𝒯 * mean + 𝒹, 𝒯 * covariance * 𝒯'))
        end

        push!(final_states, (zeros(R, n_states), zeros(R, n_states, n_states)))

        llh += regime_loglikelihood(filter, systems[k], solutions[k], data_in_deviations[s], initial_states[s], final_states[s], 𝓂.workspaces; filter_options(periods)...)

        if !isfinite(llh)
            return R(NaN), () -> nothing
        end
    end

    # The filter runs once more for each regime, because it only stores what the backward pass needs when there is one.
    function higher_order_kalman_break_point_pullback()
        ∂SS_and_pars = [zero(solution.SS_and_pars) for solution in solutions]
        ∂NSSS = [zero(solution.NSSS) for solution in solutions]
        ∂𝐒 = [[zeros(size(S)) for S in solution.𝐒] for solution in solutions]
        ∂state = zero.(solutions[1].state)
        ∂given_state = zero(given_state)
        ∂mean = zeros(n_states)
        ∂covariance = zeros(n_states, n_states)

        for (s, (k, periods)) in Iterators.reverse(enumerate(steps))
            ∂𝐒ₛ, ∂data, ∂state, ∂initial_mean, ∂initial_covariance = regime_loglikelihood_pullback(filter, systems[k], solutions[k], data_in_deviations[s], initial_states[s], ∂mean, ∂covariance, 𝓂.workspaces;
                                                                                                    filter_options(periods)...)

            ∂𝐒[k] += ∂𝐒ₛ

            @views ∂SS_and_pars[k][obs_indices] .-= vec(sum(∂data, dims = 2))

            if s > 1
                # z₀ = 𝒯 * z + 𝒹, P₀ = 𝒯 * P * 𝒯'
                𝒯, _ = shift_maps[s]
                mean, covariance = final_states[s - 1]

                ∂𝒯 = ∂initial_mean * mean' + (∂initial_covariance + ∂initial_covariance') * 𝒯 * covariance
                ∂mean = 𝒯' * ∂initial_mean
                ∂covariance = 𝒯' * ∂initial_covariance * 𝒯

                ∂state_shift = state_shift_map_pullback(products, state_shifts[s], ∂𝒯, ∂initial_mean)

                if s == 2
                    for i in eachindex(given_state)
                        ∂given_state[i] = ∂state_shift[i]
                        ∂mean[products[[i]]] -= ∂state_shift[i]
                    end
                else
                    ∂NSSS[k - 1][past_idx] .+= ∂state_shift[1:length(past_idx)]
                    ∂NSSS[k][past_idx] .-= ∂state_shift[1:length(past_idx)]
                end
            end
        end

        for (∂component, ∂given) in zip(state_components(∂state), Iterators.partition(∂given_state, length(past_idx)))
            ∂component[past_idx] .+= ∂given
        end

        return ∂SS_and_pars, ∂NSSS, ∂𝐒, ∂state
    end

    return llh, higher_order_kalman_break_point_pullback
end


# ── Particle filters ──

first_order_matrix(𝐒::Matrix{<:Real}, nPast::Int) = convert(Matrix{Float64}, 𝐒)

# Higher order solutions have a column for the constant after the states
first_order_matrix(𝐒::Vector{<:AbstractMatrix{<:Real}}, nPast::Int) = convert(Matrix{Float64}, 𝐒[1][:, setdiff(axes(𝐒[1], 2), nPast + 1)])

# Regimes after the first one
function particle_regimes(val_algorithm::Val, solutions::Vector{<:RegimeSolution}, regimes::Vector{UnitRange{Int}}, T)::Vector{ParticleRegime}
    state_shifts = regime_state_shifts(solutions)

    return [ParticleRegime(first(regimes[k]),
                            build_particle_transition(val_algorithm, solutions[k].𝐒, T),
                            first_order_matrix(solutions[k].𝐒, T.nPast_not_future_and_mixed),
                            state_shifts[k]) for k in 2:length(solutions)]
end

@unstable function break_point_loglikelihood(::Val{filter},
                                    val_algorithm::Val,
                                    solutions::Vector{<:RegimeSolution{R}},
                                    regimes::Vector{UnitRange{Int}},
                                    data::Matrix{Float64},
                                    obs_idx_per_t::Vector{Vector{Int}},
                                    obs_indices::Vector{Int},
                                    𝓂::ℳ;
                                    filter_options...) where {filter, R <: Real}
    @assert filter ∈ PARTICLE_FILTERS "Break points are not available for `filter = :$filter`."
    @assert R <: AbstractFloat "The particle filters are not differentiable and cannot be used with automatic differentiation. Use a gradient-free sampler (e.g. Pigeons slice sampling or nested sampling)."

    T = 𝓂.constants.post_model_macro

    data_in_deviations = reduce(hcat, [data[:, regime] .- solution.SS_and_pars[obs_indices] for (regime, solution) in zip(regimes, solutions)])

    llh = run_particle_filter(val_algorithm, Val(PARTICLE_FILTER_VARIANT[filter]), obs_indices, solutions[1].𝐒, data_in_deviations, 𝓂.constants, solutions[1].state, 𝓂,
                                filter_options[:measurement_error], obs_idx_per_t, any(length.(obs_idx_per_t) .< length(obs_indices));
                                first_order_solution = first_order_matrix(solutions[1].𝐒, T.nPast_not_future_and_mixed),
                                later_regimes = particle_regimes(val_algorithm, solutions, regimes, T),
                                (key => value for (key, value) in filter_options if key != :measurement_error)...)

    return R(llh), () -> error("The particle filters are not differentiable. Use a gradient-free sampler (e.g. Pigeons slice sampling or nested sampling).")
end


# Data, regimes, and observables shared by the loglikelihoods and their reverse-mode rules. The periods of the regimes count from the first
# period with data, `period_range` are the periods from the first to the last period with data.
@unstable function break_point_sample(𝓂::ℳ,
                                data::KeyedArray,
                                n_parameters::Int,
                                n_regimes::Int;
                                break_points::AbstractVector,
                                steady_state_function::SteadyStateFunctionType,
                                algorithm::Symbol,
                                opts::CalculationOptions)
    @assert n_parameters == length(𝓂.constants.post_complete_parameters.parameters) "The number of rows of `parameter_values` does not match the number of parameters in the model. Ensure they have the same order as in `get_parameters`."

    observables = get_and_check_observables(𝓂.constants.post_model_macro, data)

    solve!(𝓂, opts = opts, steady_state_function = steady_state_function, algorithm = algorithm)

    obs_indices = convert(Vector{Int}, indexin(observables, 𝓂.constants.post_complete_parameters.SS_and_pars_names))

    if collect(axiskeys(data, 1)) isa Vector{String}
        data = rekey(data, 1 => axiskeys(data, 1) .|> Meta.parse .|> replace_indices)
    end

    trimmed_data, obs_idx_per_t, _, period_range = trim_informative_sample(missing_data_to_nan(collect(data(observables))); require_informative_periods = true)

    regimes = break_point_regimes(break_point_period.(break_points, Ref(axiskeys(data, 2))), n_regimes, period_range)

    return convert(Matrix{Float64}, trimmed_data), obs_idx_per_t, regimes, obs_indices, period_range
end


# Sample and options of the filter
@unstable function prepare_break_point_loglikelihood(𝓂::ℳ,
                                data::KeyedArray,
                                n_parameters::Int,
                                n_regimes::Int;
                                break_points::AbstractVector,
                                steady_state_function::SteadyStateFunctionType,
                                algorithm::Symbol,
                                filter::Symbol,
                                warmup_iterations::Int,
                                presample_periods::Int,
                                initial_covariance::Union{Symbol,AbstractMatrix{<:Real}},
                                filter_algorithm::Symbol,
                                measurement_error::Union{Symbol,Real,AbstractVector{<:Real},AbstractMatrix{<:Real}},
                                ivashchenko_gaussian_closure::Symbol,
                                particle_options::NamedTuple,
                                opts::CalculationOptions)
    filter, _, algorithm, _, _, warmup_iterations = normalize_filtering_options(filter, false, algorithm, false, warmup_iterations)

    trimmed_data, obs_idx_per_t, regimes, obs_indices, _ = break_point_sample(𝓂, data, n_parameters, n_regimes; break_points, steady_state_function, algorithm, opts)

    H = resolve_measurement_error(filter, measurement_error, trimmed_data)

    assert_filter_supports_data(filter, H, obs_idx_per_t, length(obs_indices))

    filter_options = (; presample_periods = normalize_presample_periods(presample_periods, size(trimmed_data, 2)),
                        initial_covariance = initial_covariance,
                        measurement_error = H,
                        opts = opts)

    if filter == :inversion
        filter_options = merge(filter_options, (; warmup_iterations, filter_algorithm))
    elseif filter == :ivashchenko_kalman
        filter_options = merge(filter_options, (; gaussian_closure = ivashchenko_gaussian_closure))
    elseif filter ∈ PARTICLE_FILTERS
        filter_options = merge(filter_options, particle_options)
    end

    return trimmed_data, obs_idx_per_t, regimes, obs_indices, filter, algorithm, filter_options
end

function assert_filter_supports_data(filter::Symbol, measurement_error, obs_idx_per_t::Vector{Vector{Int}}, n_obs::Int)
    @assert filter != :inversion || isnothing(measurement_error) "`measurement_error` is not supported by the inversion filter. Use one of the Kalman or particle filters."
    @assert filter ∉ PARTICLE_FILTERS || !isnothing(measurement_error) "The particle filters require measurement error. Set `measurement_error` to a positive variance (scalar, per-observable vector, or covariance matrix), or leave it at `:auto`."
    @assert filter ∉ (:quadratic_kalman, :cubic_kalman) || all(length.(obs_idx_per_t) .== n_obs) "The quadratic and cubic Kalman filters do not yet support missing observations."

    return nothing
end


@unstable function solve_break_point_regimes(algorithm::Symbol, parameter_values::Matrix{S}, 𝓂::ℳ, opts::CalculationOptions) where S <: Real
    𝒮 = algorithm == :first_order ? Matrix{S} : Vector{AbstractMatrix{S}}

    solutions = RegimeSolution{S, 𝒮}[]

    for k in axes(parameter_values, 2)
        parameters = parameter_values[:, k]

        check_bounds(parameters, 𝓂) && return solutions, false

        solution, solved = solve_regime(algorithm, parameters, 𝓂, opts)

        solved || return solutions, false

        push!(solutions, solution)
    end

    return solutions, true
end

@unstable function solve_regime(algorithm::Symbol, parameters::Vector{S}, 𝓂::ℳ, opts::CalculationOptions) where S <: Real
    𝒮 = algorithm == :first_order ? Matrix{S} : Vector{AbstractMatrix{S}}

    _, SS_and_pars, 𝐒, state, solved = get_relevant_steady_state_and_state_update(Val(algorithm), parameters, 𝓂, opts = opts, estimation = true)

    NSSS = collect(expand_steady_state(SS_and_pars, 𝓂.constants.post_complete_parameters))

    return RegimeSolution{S, 𝒮}(copy(SS_and_pars), NSSS, deepcopy(𝐒), regime_state(state, S)), solved
end

# Solution of the first regime with `initial_state` as state at the start of the sample
start_from(solution::RegimeSolution{R, 𝒮}, initial_state, algorithm::Symbol) where {R, 𝒮} =
    RegimeSolution{R, 𝒮}(solution.SS_and_pars, solution.NSSS, solution.𝐒, regime_state(starting_state(initial_state, solution.state, solution.NSSS, algorithm), R))

# Cotangents of the NSSS, the state of the solution, and `initial_state` for the cotangent of the state at the start of the sample
@unstable function start_from_pullback(initial_state, ∂state, algorithm::Symbol)
    is_default_initial_state(initial_state) && return 0.0, ∂state, NoTangent()

    ∂components = state_components(∂state)

    # in levels: initial_state - NSSS, only the second order component of the pruned solution algorithms comes from the solution
    if initial_state isa AbstractVector{<:Real}
        from_solution = is_pruned(algorithm) ? [2] : Int[]

        return -∂components[1], keep_components(∂state, from_solution), ∂components[1]
    end

    ∂initial_state = [i <= length(∂components) ? ∂components[i] : zero(state) for (i, state) in enumerate(initial_state)]

    return 0.0, keep_components(∂state, length(initial_state) + 1:length(∂components)), ∂initial_state
end

keep_components(∂state::Vector{<:Real}, kept) = 1 ∈ kept ? ∂state : zero(∂state)
keep_components(∂state::Vector{<:Vector{<:Real}}, kept) = [i ∈ kept ? ∂state[i] : zero(∂state[i]) for i in eachindex(∂state)]


"""
$(SIGNATURES)
Return the loglikelihood of a model with break points, i.e. with parameters which change at given periods of the sample. Agents do not anticipate break points and take the current parameter values as permanent. State variables carry over their level when the parameters change.

The loglikelihood is available for all filters and is differentiable with respect to the parameter values of all regimes, except for the particle filters.

If occasionally binding constraints are present in the model, they are not taken into account here.

# Arguments
- $MODEL®
- $DATA®
- `parameter_values` [Type: `Matrix`]: Parameter values with parameters in rows (same order as in [`get_parameters`](@ref)) and regimes in columns. The first column applies before the first break point, column `k + 1` from break point `k` onwards.
- $INITIAL_STATE® $INITIAL_STATE_OF_FILTERS®
# Keyword Arguments
- `break_points` [Type: `Vector`]: periods from which the next column of `parameter_values` applies, in increasing order. Either the column of the data (`Int`), a date (the first period of the data at or after the date), or the label of the period in the data.
- $STEADY_STATE_FUNCTION®
- $ALGORITHM®
- $FILTER®
- $WARMUP_ITERATIONS®
- `presample_periods` [Default: `0`, Type: `Int`]: periods at the beginning of the retained data sample for which the loglikelihood is discarded.
- $INITIAL_COVARIANCE®
- $ON_FAILURE_LOGLIKELIHOOD®
- $RESCUE_SHOCKS®
- `ivashchenko_gaussian_closure` [Default: `:exact`, Type: `Symbol`]: Gaussian covariance closure used by `filter = :ivashchenko_kalman`. `:linearized` retains the exact nonlinear mean and effective Jacobian covariance; `:diagonal` additionally retains second-order curvature variances while discarding their cross-covariances.
$PARTICLE_FILTER_KEYWORDS®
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
                            parameter_values::Matrix{S},
                            initial_state::Union{AbstractVector{IT}, AbstractVector{<:AbstractVector{IT}}} = default_initial_state();
                            break_points::AbstractVector,
                            steady_state_function::SteadyStateFunctionType = missing,
                            algorithm::Symbol = DEFAULT_ALGORITHM,
                            filter::Symbol = DEFAULT_FILTER_SELECTOR(algorithm),
                            on_failure_loglikelihood::U = DEFAULT_ON_FAILURE_LOGLIKELIHOOD_SELECTOR(filter),
                            warmup_iterations::Int = DEFAULT_WARMUP_ITERATIONS,
                            presample_periods::Int = DEFAULT_PRESAMPLE_PERIODS,
                            initial_covariance::Union{Symbol,AbstractMatrix{<:Real}} = :theoretical,
                            filter_algorithm::Symbol = :LagrangeNewton,
                            measurement_error::Union{Symbol,Real,AbstractVector{<:Real},AbstractMatrix{<:Real}} = DEFAULT_MEASUREMENT_ERROR,
                            ivashchenko_gaussian_closure::Symbol = :exact,
                            n_particles::Int = DEFAULT_N_PARTICLES,
                            particle_resampling::Symbol = DEFAULT_PARTICLE_RESAMPLING,
                            particle_resampling_threshold::Real = DEFAULT_PARTICLE_RESAMPLING_THRESHOLD,
                            particle_initial_state_scaling::Real = DEFAULT_PARTICLE_INITIAL_STATE_SCALING,
                            particle_rng::Random.AbstractRNG = Random.default_rng(),
                            particle_target_ratio::Real = DEFAULT_PARTICLE_TARGET_RATIO,
                            particle_mh_steps::Int = DEFAULT_PARTICLE_MH_STEPS_SELECTOR(filter),
                            particle_max_stages::Int = DEFAULT_PARTICLE_MAX_STAGES,
                            particle_mh_scale::Real = DEFAULT_PARTICLE_MH_SCALE,
                            tol::Tolerances = Tolerances(),
                            quadratic_matrix_equation_algorithm::Symbol = DEFAULT_QME_SELECTOR(𝓂),
                            lyapunov_algorithm::Symbol = DEFAULT_LYAPUNOV_ALGORITHM,
                            sylvester_algorithm::Union{Symbol,Vector{Symbol},Tuple{Symbol,Vararg{Symbol}}} = DEFAULT_SYLVESTER_SELECTOR(𝓂),
                            verbose::Bool = DEFAULT_VERBOSE,
                            rescue_shocks::Bool = false)::promote_type(S, IT) where {T <: Union{Float64,Missing,Nothing}, S <: Real, IT <: Real, U <: AbstractFloat}
    @enzyme_inference_barrier(promote_type(S, IT), get_loglikelihood, (𝓂, data, parameter_values, initial_state), (break_points, steady_state_function, algorithm, filter, on_failure_loglikelihood, warmup_iterations, presample_periods, initial_covariance, filter_algorithm, measurement_error, ivashchenko_gaussian_closure, n_particles, particle_resampling, particle_resampling_threshold, particle_initial_state_scaling, particle_rng, particle_target_ratio, particle_mh_steps, particle_max_stages, particle_mh_scale, tol, quadratic_matrix_equation_algorithm, lyapunov_algorithm, sylvester_algorithm, verbose, rescue_shocks), parameter_values)

    llh, _ = break_point_loglikelihood_and_solutions(𝓂, data, convert(Matrix{promote_type(S, IT)}, parameter_values), initial_state;
                                                    break_points, steady_state_function, algorithm, filter, warmup_iterations, presample_periods, initial_covariance, filter_algorithm, measurement_error, ivashchenko_gaussian_closure,
                                                    particle_options = (; n_particles, particle_resampling, particle_resampling_threshold, particle_initial_state_scaling, particle_rng, particle_target_ratio, particle_mh_steps, particle_max_stages, particle_mh_scale),
                                                    opts = break_point_options(𝓂; tol, quadratic_matrix_equation_algorithm, lyapunov_algorithm, sylvester_algorithm, verbose, rescue_shocks))

    return isfinite(llh) ? llh : on_failure_loglikelihood
end


break_point_options(𝓂::ℳ; tol::Tolerances, quadratic_matrix_equation_algorithm::Symbol, lyapunov_algorithm::Symbol, sylvester_algorithm::Union{Symbol,Vector{Symbol},Tuple{Symbol,Vararg{Symbol}}}, verbose::Bool, rescue_shocks::Bool) =
    merge_calculation_options(tol = tol, verbose = verbose,
                                rescue_shocks = rescue_shocks,
                                quadratic_matrix_equation_algorithm = quadratic_matrix_equation_algorithm,
                                sylvester_algorithm² = isa(sylvester_algorithm, Symbol) ? sylvester_algorithm : sylvester_algorithm[1],
                                sylvester_algorithm³ = (isa(sylvester_algorithm, Symbol) || length(sylvester_algorithm) < 2) ? DEFAULT_THIRD_ORDER_SYLVESTER_SELECTOR(𝓂) : sylvester_algorithm[2],
                                lyapunov_algorithm = lyapunov_algorithm)


# The pullback returns the cotangents of the solutions and of `initial_state`.
@unstable function break_point_loglikelihood_and_solutions(𝓂::ℳ, data::KeyedArray, parameter_values::Matrix{S}, initial_state;
                                                            opts, options...) where S <: Real
    trimmed_data, obs_idx_per_t, regimes, obs_indices, filter, algorithm, filter_kwargs = prepare_break_point_loglikelihood(𝓂, data, size(parameter_values)...; opts, options...)

    solutions, solved = solve_break_point_regimes(algorithm, parameter_values, 𝓂, opts)

    if !solved
        return S(NaN), () -> nothing, solutions, algorithm
    end

    solutions[1] = start_from(solutions[1], initial_state, algorithm)

    if filter ∈ HIGHER_ORDER_KALMAN_FILTERS
        filter_kwargs = merge(filter_kwargs, (; n_given_components = count_given_components(initial_state, solutions[1].state)))
    end

    llh, filter_pullback = break_point_loglikelihood(Val(filter), Val(algorithm), solutions, regimes, trimmed_data, obs_idx_per_t, obs_indices, 𝓂; filter_kwargs...)

    function break_point_loglikelihood_pullback()
        ∂SS_and_pars, ∂NSSS, ∂𝐒, ∂state = filter_pullback()

        ∂NSSS₁, ∂state, ∂initial_state = start_from_pullback(initial_state, ∂state, algorithm)
        ∂NSSS[1] .+= ∂NSSS₁

        return (∂SS_and_pars, ∂NSSS, ∂𝐒, ∂state), ∂initial_state
    end

    return llh, break_point_loglikelihood_pullback, solutions, algorithm
end


# ── Loglikelihood for given shocks (filter-free) ──

# Transition of the state in one period. Returns the state and the vectors of past states, constant, and shocks, which the backward pass needs.
function filter_free_step(::Val{:first_order}, 𝐒, state, ϵ, past_idx)
    aug = vcat(state[1][past_idx], ϵ)

    return [𝐒 * aug], (; aug)
end

function filter_free_step(::Val{:second_order}, 𝐒, state, ϵ, past_idx)
    aug = vcat(state[past_idx], one(eltype(state)), ϵ)

    return 𝐒[1] * aug + 𝐒[2] * compressed_kron²_power(aug) / 2, (; aug)
end

function filter_free_step(::Val{:third_order}, 𝐒, state, ϵ, past_idx)
    aug = vcat(state[past_idx], one(eltype(state)), ϵ)
    kaug = compressed_kron²_power(aug)

    return 𝐒[1] * aug + 𝐒[2] * kaug / 2 + 𝐒[3] * compressed_kron³_power(aug) / 6, (; aug, kaug)
end

function filter_free_step(::Val{:pruned_second_order}, 𝐒, state, ϵ, past_idx)
    aug₁ = vcat(state[1][past_idx], one(eltype(state[1])), ϵ)
    aug₂ = vcat(state[2][past_idx], zero(eltype(state[2])), zero(ϵ))

    return [𝐒[1] * aug₁, 𝐒[1] * aug₂ + 𝐒[2] * compressed_kron²_power(aug₁) / 2], (; aug₁, aug₂)
end

function filter_free_step(::Val{:pruned_third_order}, 𝐒, state, ϵ, past_idx)
    aug₁ = vcat(state[1][past_idx], one(eltype(state[1])), ϵ)
    aug₁̂ = vcat(state[1][past_idx], zero(eltype(state[1])), ϵ)
    aug₂ = vcat(state[2][past_idx], zero(eltype(state[2])), zero(ϵ))
    aug₃ = vcat(state[3][past_idx], zero(eltype(state[3])), zero(ϵ))
    kaug₁ = compressed_kron²_power(aug₁)

    return [𝐒[1] * aug₁,
            𝐒[1] * aug₂ + 𝐒[2] * kaug₁ / 2,
            𝐒[1] * aug₃ + 𝐒[2] * compressed_kron²(aug₁̂, aug₂) + 𝐒[3] * compressed_kron³_power(aug₁) / 6], (; aug₁, aug₁̂, aug₂, aug₃, kaug₁)
end

# Cotangents of the solution matrices, the previous state, and the shocks for the cotangent of the state (`args` are the positions of the
# past states and the number of rows, past states, and shocks)
@unstable function filter_free_step_pullback(::Val{:first_order}, step, 𝐒, ∂state, args...)
    ∂𝐒, ∂previous_state, ∂ϵ = filter_free_warmup_pullback_1st([step], 𝐒, args..., ∂state[1])
    return [∂𝐒], [∂previous_state], ∂ϵ
end

@unstable function filter_free_step_pullback(::Val{algorithm}, step, 𝐒, ∂state, args...) where algorithm
    step_pullback = algorithm == :second_order ? filter_free_warmup_pullback_2nd :
                    algorithm == :third_order ? filter_free_warmup_pullback_3rd :
                    algorithm == :pruned_second_order ? filter_free_warmup_pullback_pruned2nd :
                    filter_free_warmup_pullback_pruned3rd

    grads = step_pullback([step], 𝐒..., args..., ∂state)

    return collect(grads[1:end-2]), grads[end-1], grads[end]
end

state_components(state::Vector{<:Real}) = [state]
state_components(state::Vector{<:Vector{<:Real}}) = state


# `shocks` has one column per period of the trimmed sample, after `n_warm` columns for the periods before the sample.
@unstable function filter_free_break_point_loglikelihood(val_algorithm::Val,
                                    solutions::Vector{<:RegimeSolution},
                                    regimes::Vector{UnitRange{Int}},
                                    data::Matrix{Float64},
                                    obs_idx_per_t::Vector{Vector{Int}},
                                    obs_indices::Vector{Int},
                                    shocks::AbstractMatrix{<:Real},
                                    measurement_error_std,
                                    n_warm::Int,
                                    𝓂::ℳ)
    T = 𝓂.constants.post_model_macro
    R = promote_type(eltype(solutions[1].NSSS), eltype(shocks), eltype(measurement_error_std))

    # Only the past states and the observables are necessary.
    kept_rows, past_in_kept, obs_in_kept = filter_free_reduction_indices(T.past_not_future_and_mixed_idx, obs_indices)

    𝐒 = [reduce_filter_free_surface(val_algorithm, solution.𝐒, solution.state, kept_rows)[1] for solution in solutions]
    state_shifts = [state_shift[kept_rows] for state_shift in regime_state_shifts(solutions)]
    periods = [(k == 1 ? 1 - n_warm : first(regime)):last(regime) for (k, regime) in enumerate(regimes)]

    state = regime_state(reduce_filter_free_surface(val_algorithm, solutions[1].𝐒, solutions[1].state, kept_rows)[2], R)
    steps = []
    residuals = Vector{R}[]
    llh = zero(R)

    for k in eachindex(solutions)
        if k > 1
            state = shift_state(state, state_shifts[k])
        end

        for t in periods[k]
            state, step = filter_free_step(val_algorithm, 𝐒[k], state, convert(Vector{R}, shocks[:, n_warm + t]), past_in_kept)

            push!(steps, step)

            t < 1 && continue

            idx = obs_idx_per_t[t]

            push!(residuals, data[idx, t] - solutions[k].SS_and_pars[obs_indices[idx]] - deviation_from_NSSS(state)[obs_in_kept[idx]])

            llh += filter_free_obs_logpdf(residuals[t], period_me_std(measurement_error_std, idx, t))
        end
    end

    function filter_free_break_point_pullback()
        ∂SS_and_pars = [zero(solution.SS_and_pars) for solution in solutions]
        ∂NSSS = [zero(solution.NSSS) for solution in solutions]
        ∂𝐒 = [[zeros(size(S)) for S in (solution.𝐒 isa Matrix ? [solution.𝐒] : solution.𝐒)] for solution in solutions]
        ∂shocks = zeros(size(shocks))
        ∂measurement_error_std = zero_me_std(measurement_error_std)
        ∂state = zero.(state)

        for k in reverse(eachindex(solutions))
            for t in reverse(periods[k])
                if t >= 1
                    idx = obs_idx_per_t[t]

                    ∂residual, ∂measurement_error_std = per_period_me_adjoint(measurement_error_std, ∂measurement_error_std, residuals[t], 1.0, idx, t)

                    ∂SS_and_pars[k][obs_indices[idx]] .-= ∂residual

                    for component in state_components(∂state)
                        component[obs_in_kept[idx]] .-= ∂residual
                    end
                end

                ∂𝐒ₜ, ∂state, ∂ϵ = filter_free_step_pullback(val_algorithm, steps[n_warm + t], 𝐒[k], ∂state, past_in_kept, length(kept_rows), T.nPast_not_future_and_mixed, T.nExo)

                for (∂S, ∂Sₜ) in zip(∂𝐒[k], ∂𝐒ₜ)
                    ∂S[kept_rows, :] .+= ∂Sₜ
                end

                ∂shocks[:, n_warm + t] = ∂ϵ
            end

            if k > 1
                ∂state_shift = state_components(∂state)[1]

                ∂NSSS[k - 1][kept_rows] .+= ∂state_shift
                ∂NSSS[k][kept_rows] .-= ∂state_shift
            end
        end

        # The state at the start of the sample in all rows
        ∂first_state = zero.(solutions[1].state)

        for (∂component, component) in zip(state_components(∂first_state), state_components(∂state))
            ∂component[kept_rows] = component
        end

        return ∂SS_and_pars, ∂NSSS, (solutions[1].𝐒 isa Matrix ? only.(∂𝐒) : ∂𝐒), ∂first_state, ∂shocks, ∂measurement_error_std
    end

    return llh, filter_free_break_point_pullback
end


# One value for all observables, per observable, or per observable and period
broadcast_measurement_error_std(measurement_error_std::Real, n_obs::Int, n_periods::Int) = measurement_error_std

function broadcast_measurement_error_std(measurement_error_std::AbstractVector{<:Real}, n_obs::Int, n_periods::Int)
    @assert length(measurement_error_std) ∈ (1, n_obs) "`measurement_error_std` must have one entry per observable ($n_obs) or a single entry. Provided: $(length(measurement_error_std))."

    return length(measurement_error_std) == n_obs ? measurement_error_std : fill(measurement_error_std[1], n_obs)
end

function broadcast_measurement_error_std(measurement_error_std::AbstractMatrix{<:Real}, n_obs::Int, n_periods::Int)
    @assert size(measurement_error_std, 1) ∈ (1, n_obs) && size(measurement_error_std, 2) ∈ (1, n_periods) "`measurement_error_std` must have the dimensions (observables, periods) = ($n_obs, $n_periods), where a dimension of 1 applies to all observables or periods. Provided: $(size(measurement_error_std))."

    return repeat(measurement_error_std, n_obs ÷ size(measurement_error_std, 1), n_periods ÷ size(measurement_error_std, 2))
end


"""
$(SIGNATURES)
Return the loglikelihood of a model with break points for given shocks (filter-free). See the method of [`get_loglikelihood`](@ref) without `break_points` for the filter-free loglikelihood, and the method with `parameter_values` as matrix for break points.

# Arguments
- $MODEL®
- $DATA®
- `parameter_values` [Type: `Matrix`]: Parameter values with parameters in rows (same order as in [`get_parameters`](@ref)) and regimes in columns. The first column applies before the first break point, column `k + 1` from break point `k` onwards.
- `shocks` [Type: `AbstractMatrix`]: values of the shocks with shocks in rows and periods in columns. With `warmup_iterations > 1` the first `warmup_iterations - 1` columns are the periods before the data.
- `measurement_error_std` [Type: `Union{Real, AbstractVector, AbstractMatrix}`]: standard deviation of the measurement error: one value, one per observable, or one per observable and period.
- $INITIAL_STATE®
# Keyword Arguments
- `break_points` [Type: `Vector`]: periods from which the next column of `parameter_values` applies, in increasing order. Either the column of the data (`Int`), a date (the first period of the data at or after the date), or the label of the period in the data.
- $STEADY_STATE_FUNCTION®
- $ALGORITHM®
- $WARMUP_ITERATIONS®
- $ON_FAILURE_LOGLIKELIHOOD®
- $RESCUE_SHOCKS®
- $QME®
- $SYLVESTER®
- $LYAPUNOV®
- $TOLERANCES®
- $VERBOSE®

# Returns
- `<:AbstractFloat` loglikelihood
"""
function get_loglikelihood(𝓂::ℳ,
                            data::KeyedArray{D},
                            parameter_values::Matrix{S},
                            shocks::AbstractMatrix{T},
                            measurement_error_std::Union{T, AbstractVector{T}, AbstractMatrix{T}},
                            initial_state::Union{AbstractVector{IT}, AbstractVector{<:AbstractVector{IT}}} = default_initial_state();
                            break_points::AbstractVector,
                            steady_state_function::SteadyStateFunctionType = missing,
                            algorithm::Symbol = :second_order,
                            warmup_iterations::Int = DEFAULT_WARMUP_ITERATIONS,
                            on_failure_loglikelihood::U = -Inf,
                            tol::Tolerances = Tolerances(),
                            quadratic_matrix_equation_algorithm::Symbol = DEFAULT_QME_SELECTOR(𝓂),
                            lyapunov_algorithm::Symbol = DEFAULT_LYAPUNOV_ALGORITHM,
                            sylvester_algorithm::Union{Symbol,Vector{Symbol},Tuple{Symbol,Vararg{Symbol}}} = DEFAULT_SYLVESTER_SELECTOR(𝓂),
                            verbose::Bool = DEFAULT_VERBOSE,
                            rescue_shocks::Bool = false)::promote_type(S, T, Float64, IT) where {D <: Union{Float64,Missing,Nothing}, S <: Real, T <: Real, IT <: Real, U <: AbstractFloat}
    @enzyme_inference_barrier(promote_type(S, T, Float64, IT), get_loglikelihood, (𝓂, data, parameter_values, shocks, measurement_error_std, initial_state), (break_points, steady_state_function, algorithm, warmup_iterations, on_failure_loglikelihood, tol, quadratic_matrix_equation_algorithm, lyapunov_algorithm, sylvester_algorithm, verbose, rescue_shocks), parameter_values)

    llh, _ = filter_free_break_point_loglikelihood_and_solutions(𝓂, data, convert(Matrix{promote_type(S, IT)}, parameter_values), shocks, measurement_error_std, initial_state;
                                                    break_points, steady_state_function, algorithm, warmup_iterations,
                                                    opts = break_point_options(𝓂; tol, quadratic_matrix_equation_algorithm, lyapunov_algorithm, sylvester_algorithm, verbose, rescue_shocks))

    return isfinite(llh) ? llh : on_failure_loglikelihood
end


# The pullback returns the cotangents of the solutions, and those of `shocks`, `measurement_error_std`, and `initial_state` in the format of the input.
@unstable function filter_free_break_point_loglikelihood_and_solutions(𝓂::ℳ, data::KeyedArray, parameter_values::Matrix{S}, shocks::AbstractMatrix, measurement_error_std, initial_state;
                                                            break_points, steady_state_function, algorithm, warmup_iterations, opts) where S <: Real
    @assert algorithm ∈ (:first_order, :second_order, :pruned_second_order, :third_order, :pruned_third_order) "The loglikelihood for given shocks supports `:first_order`, `:second_order`, `:pruned_second_order`, `:third_order`, and `:pruned_third_order`. Provided: `algorithm = :$algorithm`."
    @assert warmup_iterations >= 0 "`warmup_iterations` must be non-negative."

    trimmed_data, obs_idx_per_t, regimes, obs_indices, period_range = break_point_sample(𝓂, data, size(parameter_values)...; break_points, steady_state_function, algorithm, opts)

    n_warm = max(warmup_iterations - 1, 0)
    n_periods = size(data, 2)

    @assert size(shocks) == (𝓂.constants.post_model_macro.nExo, n_warm + n_periods) "`shocks` must have one row per shock and one column per period of the data and warmup period: $((𝓂.constants.post_model_macro.nExo, n_warm + n_periods)). Provided: $(size(shocks))."

    all_std = broadcast_measurement_error_std(measurement_error_std, length(obs_indices), n_periods)

    solutions, solved = solve_break_point_regimes(algorithm, parameter_values, 𝓂, opts)

    if !solved || !all(x -> isfinite(x) && x > 0, measurement_error_std)
        return S(NaN), () -> nothing, solutions
    end

    solutions[1] = start_from(solutions[1], initial_state, algorithm)

    sample_periods = n_warm .+ collect(period_range)

    llh, sample_pullback = filter_free_break_point_loglikelihood(Val(algorithm), solutions, regimes, trimmed_data, obs_idx_per_t, obs_indices,
                                                                    shocks[:, vcat(1:n_warm, sample_periods)],
                                                                    all_std isa AbstractMatrix ? all_std[:, period_range] : all_std,
                                                                    n_warm, 𝓂)

    function filter_free_pullback()
        ∂SS_and_pars, ∂NSSS, ∂𝐒, ∂state, ∂shocks, ∂std = sample_pullback()

        ∂NSSS₁, ∂state, ∂initial_state = start_from_pullback(initial_state, ∂state, algorithm)
        ∂NSSS[1] .+= ∂NSSS₁

        return (∂SS_and_pars, ∂NSSS, ∂𝐒, ∂state),
                expand_filter_free_shock_cotangent(∂shocks, shocks, sample_periods, n_warm),
                contract_filter_free_me_std_cotangent(expand_filter_free_me_std_cotangent(∂std, all_std, period_range), measurement_error_std),
                ∂initial_state
    end

    return llh, filter_free_pullback, solutions
end


# ── Estimates of variables and shocks, shock decomposition ──

# Variables, shocks, and standard deviations of the filters which work with the solution matrices of all regimes
@unstable function regime_estimates(filter::HigherOrderKalman,
                                ::Val{algorithm},
                                solutions::Vector{RegimeSolution{Float64, Vector{AbstractMatrix{Float64}}}},
                                regimes::Vector{UnitRange{Int}},
                                data_in_deviations::Matrix{Float64},
                                obs_idx::Vector{Int},
                                𝓂::ℳ;
                                n_given_components::Int,
                                options...) where algorithm
    past_idx = 𝓂.constants.post_model_macro.past_not_future_and_mixed_idx

    systems = [higher_order_kalman_system(filter, algorithm, solution.𝐒, obs_idx, 𝓂.constants, keep_all_rows = true) for solution in solutions]
    products = state_products(filter, systems[1])
    n_states = n_filter_states(filter, systems[1])
    given_state = given_past_states(solutions[1].state, n_given_components, past_idx)

    shift_maps = [state_shift_map(products, shift_of_first_component(products, state_shift[past_idx]), n_states) for state_shift in regime_state_shifts(solutions)]

    # Distribution from which the first regime starts, given the one from which the filter starts without `initial_state`
    function start_from_given_state(mean::Vector{Float64}, covariance::Matrix{Float64})
        𝒯, 𝒹 = state_shift_map(products, shift_to_given_state(products, given_state, mean), n_states)

        return 𝒯 * mean + 𝒹, 𝒯 * covariance * 𝒯'
    end

    return estimates_of_systems(filter, algorithm, systems, solutions, regimes, shift_maps, start_from_given_state, data_in_deviations, 𝓂; options...)
end

estimates_of_systems(::Val{:quadratic_kalman}, ::Symbol, systems, solutions, regimes, shift_maps, start, data_in_deviations, 𝓂; smooth, initial_covariance, measurement_error, opts) =
    quadratic_kalman_estimates(systems, regimes, data_in_deviations, measurement_error, 𝓂.workspaces;
                                state_shifts = shift_maps, start = start, initial_covariance = initial_covariance, smooth = smooth, opts = opts)

estimates_of_systems(::Val{:cubic_kalman}, ::Symbol, systems, solutions, regimes, shift_maps, start, data_in_deviations, 𝓂; smooth, initial_covariance, measurement_error, opts) =
    cubic_kalman_estimates(systems, regimes, 𝓂.constants.post_model_macro.nVars, data_in_deviations, measurement_error, 𝓂.workspaces;
                            state_shifts = shift_maps, start = start, initial_covariance = initial_covariance, opts = opts)

@unstable function estimates_of_systems(filter::Val{:ivashchenko_kalman}, algorithm::Symbol, systems, solutions, regimes, shift_maps, start, data_in_deviations, 𝓂; smooth, initial_covariance, measurement_error, opts)
    n_states = n_filter_states(filter, systems[1])
    initial_state = nothing
    final_state = (zeros(n_states), zeros(n_states, n_states))
    tapes = []

    for (s, (k, periods)) in enumerate(start_and_regimes(regimes))
        if s == 2
            initial_state = start(final_state...)
        elseif s > 2
            𝒯, 𝒹 = shift_maps[k]
            initial_state = (𝒯 * final_state[1] + 𝒹, 𝒯 * final_state[2] * 𝒯')
        end

        _, tape = regime_loglikelihood(filter, systems[k], solutions[k], data_in_deviations[:, periods], initial_state, final_state, 𝓂.workspaces;
                                        presample_periods = 0, initial_covariance = initial_covariance, measurement_error = measurement_error, gaussian_closure = :exact, opts = opts, record = true)

        @assert !isnothing(tape) "The Ivashchenko filter stopped between period $(first(regimes[k])) and $(last(regimes[k])) due to numerical stability issues."

        push!(tapes, tape)
    end

    periods = (:post_means, :post_covariances, :predicted_means, :predicted_covariances, :output_means, :output_covariances, :transitions, :shock_loadings, :innovations, :inverse_innovation_covariances, :observed_indices)

    tape = merge(tapes[1], NamedTuple(name => reduce(vcat, getproperty.(tapes, name)) for name in periods))

    return ivashchenko_estimates(systems[1], tape, 𝓂.constants.post_model_macro.nVars, is_pruned(algorithm); smooth = smooth)
end

@unstable function regime_estimates(filter::Val,
                                val_algorithm::Val,
                                solutions::Vector{<:RegimeSolution},
                                regimes::Vector{UnitRange{Int}},
                                data_in_deviations::Matrix{Float64},
                                obs_idx::Vector{Int},
                                𝓂::ℳ;
                                options...)
    T = 𝓂.constants.post_model_macro
    obs_idx_per_t, has_missing = build_obs_index(data_in_deviations)

    return particle_estimates(val_algorithm, filter, solutions[1].𝐒, solutions[1].state, data_in_deviations, obs_idx_per_t, has_missing, obs_idx, 𝓂;
                                first_order_solution = first_order_matrix(solutions[1].𝐒, T.nPast_not_future_and_mixed),
                                later_regimes = particle_regimes(val_algorithm, solutions, regimes, T),
                                options...)[1:3]
end

# The filters take `initial_state` from `filter_data_with_break_points`. Without break points the parameters apply to the whole sample.
@unstable function parameters_for_initial_state(𝓂::ℳ, parameters::Union{ParameterType, BreakPointType}, initial_state::Union{Vector{Vector{Float64}},Vector{Float64}}, filter::Symbol; solve_options...)
    if parameters isa BreakPointType || filter == :filter_free || is_default_initial_state(initial_state)
        return parameters
    end

    solve!(𝓂; parameters = parameters, dynamics = true, solve_options...)

    return NO_BREAK_POINTS
end


"""
Estimate variables and shocks with parameters that change at given periods of the sample.

The shock decomposition is in deviations from the relevant steady state before the first break point. Its columns are the shocks, the
nonlinearities (only with pruning and without `marginal_contribution`), the break points, the initial values, and the sum of all. The contribution of a shock is the
difference between the paths with and without this shock, both with break points. The contribution of the break points is the path
without shocks which starts in the steady state. With `marginal_contribution` the contributions of the shocks are their Aumann-Shapley
values, which include their share of the nonlinearities. The sum of all is then the path which the estimated shocks imply, unless
`filter_free_shocks` or `initial_state` are given.

The model starts in `initial_state`. With `filter = :filter_free` the shocks are given by `filter_free_shocks`. The effects of the
initial state and of the warmup shocks are part of the initial values.

Without break points (`NO_BREAK_POINTS`) the decomposition has no column for them.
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
                                marginal_contribution::Bool,
                                particle_options::NamedTuple,
                                filter_free_shocks::Union{Nothing,AbstractMatrix{<:Real}} = nothing,
                                initial_state::Union{Vector{Vector{Float64}},Vector{Float64}} = default_initial_state(),
                                opts::CalculationOptions)
    warn_unused_measurement_error(filter, measurement_error)

    filter_free = filter == :filter_free

    T = 𝓂.constants.post_model_macro

    # The steady state differs by regime and is subtracted below.
    trimmed_data = prepare_trimmed_data_in_deviations(data, 𝓂, zeros(T.nVars))
    observables = get_and_check_observables(T, trimmed_data)
    obs_idx = convert(Vector{Int}, indexin(observables, T.var))

    period_range = informative_period_range(build_obs_index(missing_data_to_nan(collect(data)))[1])
    n_periods = length(period_range)

    @assert n_periods > 0 "The data contains no observations."

    # Break points up to the first period with data apply to the whole sample.
    all_regimes = parse_break_points(break_points, 𝓂, data_periods = axiskeys(data, 2))
    before_sample = first.(all_regimes) .<= first(period_range)
    regimes = vcat(0 => merge(last.(all_regimes[before_sample])...),
                    [period - first(period_range) + 1 => values for (period, values) in all_regimes[.!before_sample]])

    @assert regimes[end][1] <= n_periods "Break points must not be after the last period with data (period $(last(period_range))). Provided: $(all_regimes[end][1])."

    regime_periods = [max(regimes[k][1], 1):(k == length(regimes) ? n_periods : regimes[k + 1][1] - 1) for k in eachindex(regimes)]

    data_in_deviations = copy(trimmed_data)
    variables = zeros(T.nVars, n_periods)
    shocks = zeros(T.nExo, n_periods)
    standard_deviations = zeros(0, 0)
    warmup_shocks = zeros(T.nExo, filter ∈ (:inversion, :filter_free) ? max(warmup_iterations - 1, 0) : 0)

    if filter_free_shocks !== nothing
        given_shocks = align_filter_free_shocks(filter_free_shocks, T.exo, size(data, 2), period_range, warmup_iterations)
        n_warm = size(warmup_shocks, 2)
        warmup_shocks .= given_shocks[:, 1:n_warm]
        shocks .= given_shocks[:, n_warm + 1:end]
    end

    NSSS_by_regime = Vector{Float64}[]
    reference_steady_states = Vector{Float64}[]
    𝐀 = Matrix{Float64}[]
    𝐁ᵉ = Matrix{Float64}[]
    P₁ = zeros(T.nVars, T.nVars)
    final_states = Any[]
    first_state = nothing

    # solution matrices of all regimes, for the filters and decompositions which need them at the same time
    solutions = RegimeSolution{Float64, algorithm == :first_order ? Matrix{Float64} : Vector{AbstractMatrix{Float64}}}[]

    solve_by_regime(𝓂, regimes; algorithm = algorithm, steady_state_function = steady_state_function, opts = opts) do k
        reference_steady_state, NSSS, SSS_delta = get_relevant_steady_states(𝓂, algorithm, opts = opts)

        push!(reference_steady_states, reference_steady_state)
        push!(NSSS_by_regime, NSSS)

        if data_in_levels
            data_in_deviations[:, regime_periods[k]] .-= NSSS[obs_idx]
        end

        if k == 1
            first_state = filter_free || !is_default_initial_state(initial_state) ?
                filter_free_start(𝓂, Val(algorithm), initial_state, opts)[1] :
                adjust_initial_state(default_initial_state(), algorithm, 𝓂, SSS_delta, reference_steady_state)
        end

        if filter ∉ (:kalman, :inversion, :filter_free) || marginal_contribution
            solution, solved = solve_regime(algorithm, copy(𝓂.parameter_values), 𝓂, opts)

            @assert solved "Could not solve the model for the parameters which apply from period $(regimes[k][1]) onwards."

            push!(solutions, solution)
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
        elseif filter == :inversion || filter_free
            state = k > 1 ? shift_state(final_states[k - 1], NSSS_by_regime[k - 1] - NSSS) : first_state

            if !filter_free
                _, regime_shocks, _, _ = filter_data_with_model(𝓂, data_in_deviations[:, regime_periods[k]], Val(algorithm), Val(:inversion);
                                                                starting_state = state,
                                                                warmup_iterations = k == 1 ? warmup_iterations : 0,
                                                                warmup_shocks_buffer = k == 1 ? warmup_shocks : zeros(0, 0),
                                                                opts = opts)

                shocks[:, regime_periods[k]] = regime_shocks
            end

            state_update, _ = parse_algorithm_to_state_update(algorithm, 𝓂)

            if k == 1
                for shock in eachcol(warmup_shocks)
                    state = state_update(state, collect(shock))
                end
            end

            for t in regime_periods[k]
                state = state_update(state, shocks[:, t])
                variables[:, t] = deviation_from_NSSS(state)
            end

            push!(final_states, state)
        end
    end

    observations = collect(data_in_deviations)

    if filter == :kalman
        regime_per_period = reduce(vcat, [fill(k, length(regime)) for (k, regime) in enumerate(regime_periods)])
        state_shifts = [NSSS_by_regime[max(k - 1, 1)] - NSSS_by_regime[k] for k in eachindex(regimes)]

        _, filter_finished, filtered = kalman_filter_with_break_points(𝐀, [B * B' for B in 𝐁ᵉ], state_shifts, regime_per_period, obs_idx, 𝐀[1] * first_state, P₁, observations, build_obs_index(observations)[1])

        @assert filter_finished "The Kalman filter stopped in period $(length(filtered) + 1) due to numerical stability issues."

        variables, standard_deviations, shocks = smooth ?
            kalman_smoother_with_break_points(𝐀, 𝐁ᵉ, regime_per_period, filtered) :
            kalman_filtered_estimates(𝐁ᵉ, regime_per_period, filtered)
    elseif filter ∉ (:inversion, :filter_free)
        H = resolve_measurement_error(filter, measurement_error, collect(trimmed_data))

        assert_filter_supports_data(filter, H, build_obs_index(observations)[1], length(observables))

        filter_options = merge((; smooth = smooth, initial_covariance = initial_covariance, measurement_error = H, opts = opts),
                                filter ∈ PARTICLE_FILTERS ? particle_options : (; n_given_components = count_given_components(initial_state, solutions[1].state)))

        started_solutions = vcat(start_from(solutions[1], initial_state, algorithm), solutions[2:end])

        variables, shocks, standard_deviations = regime_estimates(Val(filter), Val(algorithm), started_solutions, regime_periods, observations, obs_idx, 𝓂; filter_options...)
    end

    steady_states = reduce(hcat, [repeat(NSSS, 1, length(regime)) for (NSSS, regime) in zip(NSSS_by_regime, regime_periods)])

    decomposition = shock_decomposition ?
        break_point_shock_decomposition(𝓂, regimes, regime_periods, variables + steady_states .- reference_steady_states[1], shocks, NSSS_by_regime, reference_steady_states[1];
                                        algorithm = algorithm, warmup_shocks = filter_free ? zeros(T.nExo, 0) : warmup_shocks,
                                        solutions = marginal_contribution ? solutions : nothing, keep_variables = filter_free || !is_default_initial_state(initial_state), has_break_points = !isempty(break_points), opts = opts) :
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
                                warmup_shocks::Matrix{Float64},
                                solutions::Union{Nothing, Vector{<:RegimeSolution}},
                                keep_variables::Bool,
                                has_break_points::Bool,
                                opts::CalculationOptions)
    T = 𝓂.constants.post_model_macro
    pruning = is_pruned(algorithm)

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

        state_update, _ = parse_algorithm_to_state_update(algorithm, 𝓂)

        # At first order the effect of the shocks before the sample belongs to the initial values.
        if k == 1 && pruning
            for warmup_shock in eachcol(warmup_shocks), (i, selection) in enumerate(selected_shocks)
                shock = zeros(T.nExo)
                shock[selection] = warmup_shock[selection]

                states[i] = state_update(states[i], shock)
            end
        end

        for t in regime_periods[k], (i, selection) in enumerate(selected_shocks)
            shock = zeros(T.nExo)
            shock[selection] = shocks[selection, t]

            states[i] = state_update(states[i], shock)
            paths[:, i, t] = deviation_from_NSSS(states[i]) + NSSS_by_regime[k] - initial_steady_state
        end
    end

    break_point_path = paths[:, T.nExo + 1:T.nExo + 1, :]
    contributions = paths[:, 1:T.nExo, :] .- break_point_path

    if !isnothing(solutions)
        implied_path = paths[:, end, :]
        contributions = marginal_shock_contributions(algorithm, solutions, regime_periods, shocks, warmup_shocks, implied_path, NSSS_by_regime, initial_steady_state, T, opts)

        # The estimates of most filters are not on a path of the model. The decomposition is then of the path which the shocks imply.
        # For given shocks or a given initial state the estimates are kept and the difference belongs to the initial values.
        if !keep_variables variables = implied_path end
    elseif pruning
        nonlinearities = paths[:, end:end, :] - break_point_path - sum(contributions, dims = 2)
        contributions = cat(contributions, nonlinearities, dims = 2)
    end

    if has_break_points
        contributions = cat(contributions, break_point_path, dims = 2)
    end

    total = reshape(variables, T.nVars, 1, :)

    return cat(contributions, total - sum(contributions, dims = 2), total, dims = 2)
end


# Aumann-Shapley values of the shocks. `implied_variables` is the path with all shocks in deviations from `initial_steady_state`.
@unstable function marginal_shock_contributions(algorithm::Symbol, solutions, regime_periods, shocks, warmup_shocks, implied_variables, NSSS_by_regime, initial_steady_state, T, opts::CalculationOptions)
    deviations = copy(implied_variables)

    for (NSSS, periods) in zip(NSSS_by_regime, regime_periods)
        deviations[:, periods] .-= NSSS - initial_steady_state
    end

    later_regimes = [(first(periods), solution.𝐒, state_shift) for (periods, solution, state_shift) in zip(regime_periods, solutions, regime_state_shifts(solutions))][2:end]

    decomposition = zeros(T.nVars, T.nExo + 2, size(shocks, 2))

    decompose! = algorithm == :pruned_second_order ? aumann_shapley_shock_decomposition_pruned_2nd_order! : aumann_shapley_shock_decomposition_pruned_3rd_order!

    decompose!(decomposition, deviations, shocks, solutions[1].state, solutions[1].𝐒, T, T.nExo;
                later_regimes = later_regimes,
                warmup_shocks = warmup_shocks,
                verbose = opts.verbose)

    return decomposition[:, 1:T.nExo, :]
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

            state_update, _ = parse_algorithm_to_state_update(algorithm, 𝓂)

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
