@stable default_mode = "disable" begin

# Filter-free estimates: the structural shock path is given (e.g. draws or
# posterior means from filter-free estimation), so the estimates of the
# variables follow from simulating the model forward along that path. This is
# the counterpart for the estimates of the filter-free `get_loglikelihood`
# method and it follows the same conventions for shocks, warmup, initial state,
# and measurement error standard deviations.

# Options for functions which accept a shock path instead of a filter. A given
# shock path needs no filter. It has the same options as the inversion filter:
# all algorithms, warmup, and no smoothing.
function normalize_estimation_options(filter::Symbol,
                                        smooth::Bool,
                                        algorithm::Symbol,
                                        shock_decomposition::Bool,
                                        warmup_iterations::Int,
                                        filter_free_shocks::Union{Nothing,AbstractMatrix{<:Real}},
                                        initial_state::Union{Vector{Vector{Float64}},Vector{Float64}})
    filter_free = !isnothing(filter_free_shocks)

    if !filter_free && !is_default_initial_state(initial_state)
        @info "`initial_state` is only used together with `filter_free_shocks`. Ignoring input." maxlog = DEFAULT_MAXLOG
    end

    filter, smooth, algorithm, shock_decomposition, pruning, warmup_iterations = normalize_filtering_options(filter_free ? :inversion : filter, !filter_free && smooth, algorithm, shock_decomposition, warmup_iterations)

    return filter_free ? :filter_free : filter, smooth, algorithm, shock_decomposition, pruning, warmup_iterations
end

# Keyword arguments of `filter_data_with_model` for a given shock path.
@unstable function filter_free_keywords(𝓂::ℳ,
                                data::KeyedArray,
                                filter_free_shocks::AbstractMatrix{<:Real},
                                initial_state::Union{Vector{Vector{Float64}},Vector{Float64}},
                                warmup_iterations::Int)
    period_range = informative_period_range(missing_data_to_nan(data))

    return (; structural_shocks = align_filter_free_shocks(filter_free_shocks, 𝓂.constants.post_model_macro.exo, size(data, 2), period_range, warmup_iterations), initial_state)
end

row_labels(x::AbstractArray) = collect(axes(x, 1))
row_labels(x::Union{KeyedArray,NamedDimsArray{<:Any,<:Any,<:Any,<:KeyedArray}}) = collect(axiskeys(x, 1))

# Rows of a labelled input in the order of `names`. The labels are used if they
# are the same names in any order. All other inputs are taken in the given order.
function align_rows_by_name(input::AbstractMatrix{Float64}, labels::AbstractVector, names::AbstractVector)::Matrix{Float64}
    normalize_name(name) = replace(string(name), "◖" => "{", "◗" => "}", "₍ₓ₎" => "")

    input_names = normalize_name.(labels)
    target_names = normalize_name.(names)

    if input_names != target_names && allunique(input_names) && issetequal(input_names, target_names)
        return input[[findfirst(==(name), input_names)::Int for name in target_names], :]
    end

    return Matrix{Float64}(input)
end

# Check the shock path against the full sample and align it with the retained
# sample. The leading warmup columns are always kept.
function align_filter_free_shocks(shocks::AbstractMatrix{<:Real},
                                    exo::AbstractVector,
                                    n_periods::Int,
                                    period_range::UnitRange{Int},
                                    warmup_iterations::Int)::Matrix{Float64}
    @assert warmup_iterations >= 0 "`warmup_iterations` must be non-negative."
    n_warm = max(warmup_iterations - 1, 0)
    nExo = length(exo)

    @assert size(shocks, 1) == nExo "`filter_free_shocks` must have one row per exogenous shock (got $(size(shocks, 1)), expected $nExo)."
    @assert size(shocks, 2) == n_periods + n_warm "`filter_free_shocks` must have $(n_periods + n_warm) columns: $n_periods data periods plus $n_warm warmup periods (got $(size(shocks, 2)))."
    @assert all(isfinite, shocks) "`filter_free_shocks` must contain only finite entries."

    return align_rows_by_name(Matrix{Float64}(collect(shocks)), row_labels(shocks), exo)[:, vcat(1:n_warm, n_warm .+ period_range)]
end

# Expand a scalar, per-observable, or per-observable-and-period standard
# deviation to one entry per observable and retained period.
function expand_measurement_error_std(measurement_error_std::Union{Real,AbstractVector{<:Real},AbstractMatrix{<:Real}},
                                        observables::AbstractVector,
                                        n_periods::Int,
                                        period_range::UnitRange{Int})::Matrix{Float64}
    n_obs = length(observables)
    std_matrix = measurement_error_std isa Real ? fill(Float64(measurement_error_std), 1, 1) : Float64.(reshape(collect(measurement_error_std), size(measurement_error_std, 1), :))

    @assert size(std_matrix, 1) ∈ (1, n_obs) && size(std_matrix, 2) ∈ (1, n_periods) "`measurement_error_std` must be a scalar, a vector with one entry per observable ($n_obs), or a matrix with dimensions (n_observables, n_periods) = ($n_obs, $n_periods); got size $(size(measurement_error_std)). A singleton dimension is broadcast."
    @assert all(x -> isfinite(x) && x > 0, std_matrix) "`measurement_error_std` entries must be finite and positive."

    if !(measurement_error_std isa Real)
        std_matrix = align_rows_by_name(std_matrix, row_labels(measurement_error_std), observables)
    end

    return (std_matrix .* ones(n_obs, n_periods))[:, period_range]
end

# State before the first period (including warmup periods), with the solution matrices and the
# relevant steady state of the current parameters. Same conventions as the filter-free likelihood:
# one vector is in levels, a vector of vectors holds the (pruned) states in deviations.
@unstable function filter_free_start(𝓂::ℳ,
                                ::Val{algo},
                                initial_state::Union{Vector{Vector{Float64}},Vector{Float64}},
                                opts::CalculationOptions) where algo
    _, SS_and_pars, 𝐒, steady_state, solved = get_relevant_steady_state_and_state_update(Val(algo), 𝓂.parameter_values, 𝓂, opts = opts)

    @assert solved "No solution for these parameters."

    state = starting_state(initial_state, steady_state, SS_and_pars[1:𝓂.constants.post_model_macro.nVars], algo)

    return algo == :first_order ? (state[1], 𝐒, steady_state[1]) : (state, 𝐒, steady_state)
end

# State at the start of the sample in deviations from the NSSS: `initial_state` replaces the state of the solution (`steady_state`). It
# contains levels (one vector) or deviations from the NSSS (one vector per component of the state).
@unstable function starting_state(initial_state, steady_state, NSSS::Vector{<:Real}, algorithm::Symbol)
    is_default_initial_state(initial_state) && return steady_state

    nVars = length(NSSS)

    state = if initial_state isa AbstractVector{<:Real}
        @assert length(initial_state) == nVars "initial_state must have length equal to the total number of variables ($nVars, see `show(model)`), got $(length(initial_state))."
        adjust_initial_state(initial_state, algorithm, nVars, is_pruned(algorithm) ? -state_components(steady_state)[2] : zeros(nVars), NSSS)
    else
        @assert !isempty(initial_state) && all(v -> length(v) == nVars, initial_state) "Each vector in initial_state must have length equal to the total number of variables ($nVars, see `show(model)`), got lengths $(length.(initial_state))."
        is_pruned(algorithm) ? merge_initial_state(steady_state, initial_state, promote_type(eltype(NSSS), eltype(initial_state[1]))) : initial_state[1]
    end

    return algorithm == :first_order ? [state] : state
end

@unstable function filter_data_with_model(𝓂::ℳ,
                                data_in_deviations::KeyedArray{Float64},
                                ::Val{algo}, # algo
                                ::Val{:filter_free}; # filter
                                structural_shocks::Matrix{Float64},
                                initial_state::Union{Vector{Vector{Float64}},Vector{Float64}} = default_initial_state(),
                                warmup_iterations::Int = 0,
                                smooth::Bool = false,
                                marginal_contribution::Bool = false,
                                opts::CalculationOptions = merge_calculation_options()) where algo
    T = initialise_constants!(𝓂).post_model_macro

    nT = size(data_in_deviations, 2)
    n_warm = max(warmup_iterations - 1, 0)
    pruning = algo ∈ (:pruned_second_order, :pruned_third_order)

    state, 𝐒, steady_state = filter_free_start(𝓂, Val(algo), initial_state, opts)

    state_update, _ = parse_algorithm_to_state_update(algo, 𝓂)

    for t in 1:n_warm
        state = state_update(state, structural_shocks[:, t])
    end

    shocks = structural_shocks[:, n_warm + 1:end]
    variables = zeros(T.nVars, nT)

    for t in 1:nT
        state = state_update(state, shocks[:, t])
        variables[:, t] .= pruning ? sum(state) : state
    end

    decomposition = zeros(T.nVars, T.nExo + (pruning && !marginal_contribution ? 3 : 2), nT)

    # The shock contributions start from the relevant steady state. The effects of
    # `initial_state` and of the warmup shocks are part of the initial value.
    if pruning
        sequential_pruned_shock_decomposition!(decomposition, variables, shocks,
                                                steady_state, 𝐒, T, T.nExo;
                                                third_order = algo == :pruned_third_order,
                                                marginal_contribution = marginal_contribution,
                                                verbose = opts.verbose)

        if marginal_contribution
            decomposition[:, end - 1, :] .+= variables .- decomposition[:, end, :]
        end
    elseif algo == :first_order
        for i in 1:T.nExo
            shock_state = steady_state
            single_shock = zeros(T.nExo)
            for t in 1:nT
                single_shock[i] = shocks[i, t]
                shock_state = state_update(shock_state, single_shock)
                decomposition[:, i, t] .= shock_state
            end
        end

        decomposition[:, end - 1, :] .= variables .- dropdims(sum(decomposition, dims = 2), dims = 2)
    end

    decomposition[:, end, :] .= variables

    return variables, shocks, zeros(0,0), decomposition
end

end # dispatch_doctor

# The shock path can also be given as positional argument after the data.
for f in (:get_shock_decomposition, :get_estimated_shocks, :get_estimated_variables, :get_model_estimates)
    @eval $f(𝓂::ℳ, data::KeyedArray, filter_free_shocks::AbstractMatrix{<:Real}; kwargs...) = $f(𝓂, data; filter_free_shocks = filter_free_shocks, kwargs...)
end
