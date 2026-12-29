@stable default_mode = "disable" begin

# Normalise a `shocks` argument (String names and KeyedArray String keys to Symbols).
@unstable function normalize_shocks_input(shocks)
    shocks = shocks isa KeyedArray ? axiskeys(shocks,1) isa Vector{String} ? rekey(shocks, 1 => axiskeys(shocks,1) .|> Meta.parse .|> replace_indices) : shocks : shocks

    return shocks isa String_input ? shocks .|> Meta.parse .|> replace_indices : shocks
end

# Shock history (nExo x periods) and shock indices for an IRF from a normalised `shocks`
# argument: a shock matrix, a KeyedArray of shocks (with `keyed_periods` columns), or a
# shock selection.
function shock_history_from_input(shocks, constants::constants, periods::Int, keyed_periods::Int)
    T = constants.post_model_macro

    if shocks isa Matrix{Float64}
        @assert size(shocks)[1] == T.nExo "Number of rows of provided shock matrix does not correspond to number of shocks. Please provide matrix with as many rows as there are shocks in the model (model has $(T.nExo) shocks)."

        shock_history = zeros(T.nExo, periods)

        shock_history[:,1:size(shocks)[2]] = shocks

        shock_idx = Int[1]
    elseif shocks isa KeyedArray{Float64}
        shock_input = map(x->Symbol(replace(string(x),"₍ₓ₎" => "")),axiskeys(shocks)[1])

        @assert length(setdiff(shock_input, T.exo)) == 0 "Provided shocks are not part of the model. Use `get_shocks(𝓂)` to list valid shock names."

        shock_history = zeros(T.nExo, keyed_periods)

        shock_history[indexin(shock_input,T.exo),1:size(shocks)[2]] = shocks

        shock_idx = Int[1]
    else
        raw_idx = parse_shocks_input_to_index(shocks,constants)
        shock_idx = raw_idx isa Integer ? Int[raw_idx] : collect(Int, raw_idx)
        shock_history = zeros(T.nExo, periods)
    end

    return shock_history, shock_idx
end




@unstable function compute_irf_responses(𝓂::ℳ,
                                state_update::Function,
                                initial_state::Union{Vector{Vector{Float64}},Vector{Float64}},
                                level::Vector{Float64};
                                periods::Int,
                                shocks::Union{Symbol_input,String_input,Matrix{Float64},KeyedArray{Float64}},
                                variables::Union{Symbol_input,String_input},
                                shock_size::Real,
                                negative_shock::Bool,
                                generalised_irf::Bool,
                                generalised_irf_warmup_iterations::Int,
                                generalised_irf_draws::Int,
                                enforce_obc::Bool,
                                algorithm::Symbol)

    if enforce_obc
        obc_update = (present_states, present_shocks, state_update) -> obc_state_update(present_states, present_shocks, state_update, 𝓂, algorithm)

        if generalised_irf
            return girf(state_update,
                        obc_update,
                        initial_state,
                        level,
                        𝓂.constants;
                        periods = periods,
                        shocks = shocks,
                        shock_size = shock_size,
                        variables = variables,
                        negative_shock = negative_shock,
                        warmup_periods = generalised_irf_warmup_iterations,
                        draws = generalised_irf_draws)
        else
            return irf(state_update,
                        obc_update,
                        initial_state,
                        level,
                        𝓂.constants;
                        periods = periods,
                        shocks = shocks,
                        shock_size = shock_size,
                        variables = variables,
                        negative_shock = negative_shock)
        end
    else
        if generalised_irf
            return girf(state_update,
                        initial_state,
                        level,
                        𝓂.constants;
                        periods = periods,
                        shocks = shocks,
                        shock_size = shock_size,
                        variables = variables,
                        negative_shock = negative_shock,
                        warmup_periods = generalised_irf_warmup_iterations,
                        draws = generalised_irf_draws)
        else
            return irf(state_update,
                        initial_state,
                        level,
                        𝓂.constants;
                        periods = periods,
                        shocks = shocks,
                        shock_size = shock_size,
                        variables = variables,
                        negative_shock = negative_shock)
        end
    end
end


# Period of a break point as a count of the periods. `data_periods` are the labels of the periods in the data.
break_point_period(period::Integer, data_periods)::Int = period

# The first period of the data at or after the date
function break_point_period(date::Dates.TimeType, data_periods)::Int
    @assert eltype(data_periods) <: Dates.TimeType "Break points can only be dates if the periods of the data are dates. Provided break point: $date."

    period = findfirst(>=(date), data_periods)

    @assert !isnothing(period) "Break points must not be after the last period of the data ($(last(data_periods))). Provided: $date."

    return period
end

function break_point_period(label, data_periods)::Int
    period = findfirst(isequal(label), data_periods)

    @assert !isnothing(period) "Break points must be integers or labels of the periods in the data. Provided break point: $(repr(label))."

    return period
end


# Break points as (period, parameter values) pairs in chronological order. The first entry is
# always period 0, i.e. the parameters which apply before the first break point.
@unstable function parse_break_points(break_points::BreakPointType; data_periods = Int[])
    values_by_period = Dict{Int, Dict{Symbol, Float64}}(0 => Dict{Symbol, Float64}())

    if break_points isa KeyedArray
        @assert ndims(break_points) == 2 "Break points must have two dimensions: parameters in rows and periods in columns."

        entries = [label => [name => break_points[i, t] for (i, name) in enumerate(axiskeys(break_points, 1))] for (t, label) in enumerate(axiskeys(break_points, 2))]
    else
        entries = [label => (values isa Pair ? [values] : collect(values)) for (label, values) in sort!(collect(break_points), by = first)]
    end

    for (label, values) in entries
        period = break_point_period(label, data_periods)

        @assert period >= 0 "Break points must not have negative periods. Provided period: $period."

        for value in values
            @assert value isa Pair "Break points must be given as pairs of parameter name and value (e.g. `Dict(5 => :α => 0.4)`)."

            (isnothing(value[2]) || ismissing(value[2]) || isnan(value[2])) && continue

            get!(values_by_period, period, Dict{Symbol, Float64}())[replace_indices(string(value[1]))] = value[2]
        end
    end

    return sort!(collect(values_by_period), by = first)
end


# Break points of a specific model
@unstable function parse_break_points(break_points::BreakPointType, 𝓂::ℳ; data_periods = Int[])
    @assert isempty(𝓂.constants.post_complete_parameters.missing_parameters) "Define all parameters before using break points. Missing: $(𝓂.constants.post_complete_parameters.missing_parameters)."

    regimes = parse_break_points(break_points, data_periods = data_periods)

    unknown_parameters = setdiff(union(keys.(last.(regimes))...), 𝓂.constants.post_complete_parameters.parameters)

    @assert isempty(unknown_parameters) "Break points contain names which are not parameters of the model: $(replace_indices_in_symbol.(unknown_parameters)). Use `get_parameters(𝓂)` to list valid parameter names."

    return regimes
end


# Solve the model for one regime after the other and call `f(k)` while the model holds the solution
# of regime `k`. The parameter values of the model are the same before and after the call.
@unstable function solve_by_regime(f::Function,
                                𝓂::ℳ,
                                regimes;
                                algorithm::Symbol,
                                steady_state_function::SteadyStateFunctionType,
                                opts::CalculationOptions,
                                obc::Bool = false)
    model_parameters = 𝓂.constants.post_complete_parameters.parameters

    initial_parameter_values = copy(𝓂.parameter_values)

    try
        for (k, (period, values)) in enumerate(regimes)
            solve!(𝓂,
                    parameters = values,
                    steady_state_function = k == 1 ? steady_state_function : missing,
                    opts = opts,
                    dynamics = true,
                    algorithm = algorithm,
                    obc = obc)

            @assert all(𝓂.parameter_values[findfirst(==(name), model_parameters)] == value for (name, value) in values) "Parameter values of the break point in period $period are out of bounds."

            f(k)
        end
    finally
        copyto!(𝓂.parameter_values, initial_parameter_values)
    end

    return nothing
end


# Keep the level of the variables when the non-stochastic steady state changes. With pruning
# only the first order component changes, the higher order components carry over.
shift_state(state::Vector{<:Real}, ΔNSSS::Vector{<:Real}) = state + ΔNSSS

shift_state(state::Vector{<:Vector{<:Real}}, ΔNSSS::Vector{<:Real}) = [state[1] + ΔNSSS, state[2:end]...]

# Deviation of the variables from the non-stochastic steady state for a given state
deviation_from_NSSS(state::Vector{<:Real}) = state

deviation_from_NSSS(state::Vector{<:Vector{<:Real}}) = sum(state)


"""
Simulate the model with parameters that change at given periods. The model is solved and
simulated regime by regime, because enforcing occasionally binding constraints relies on the
solution cached in the model.

Generalised IRFs are the average over random draws of the difference between the path with
shocks and break points and the path without both.

Returns the deviations from the relevant steady state of the respective regime (variables,
periods, shocks), this steady state (variables, periods), and the relevant steady state before
the first break point.
"""
@unstable function compute_break_point_responses(𝓂::ℳ,
                                break_points::BreakPointType,
                                initial_state::Union{Vector{<:Vector{<:Real}},Vector{<:Real}};
                                periods::Int,
                                shocks::Union{Symbol_input,String_input,Matrix{Float64},KeyedArray{Float64}},
                                shock_idx,
                                shock_history::Matrix{Float64},
                                shock_size::Real,
                                negative_shock::Bool,
                                generalised_irf::Bool,
                                generalised_irf_warmup_iterations::Int,
                                generalised_irf_draws::Int,
                                enforce_obc::Bool,
                                obc_shocks_included::Bool,
                                algorithm::Symbol,
                                steady_state_function::SteadyStateFunctionType,
                                opts::CalculationOptions)
    @assert !obc_shocks_included || enforce_obc || algorithm == :first_order "Occasionally binding constraint shocks without enforcing the constraint is only compatible with first order perturbation solutions."

    T = 𝓂.constants.post_model_macro

    regimes = parse_break_points(break_points, 𝓂)

    provided_shock_periods = shocks isa AbstractMatrix{Float64} ? size(shocks, 2) : 0

    total_periods = periods + max(provided_shock_periods, regimes[end][1])

    is_obc_shock = contains.(string.(T.exo), "ᵒᵇᶜ")

    if shocks isa AbstractMatrix{Float64}
        shock_histories = [hcat(shock_history[:, 1:provided_shock_periods], zeros(T.nExo, total_periods - provided_shock_periods))]
    elseif shocks == :simulate
        shock_histories = [randn(T.nExo, total_periods) * shock_size .* .!is_obc_shock]
    elseif shocks == :none
        shock_histories = [zeros(T.nExo, total_periods)]
    else
        shock_histories = [zeros(T.nExo, total_periods) for _ in shock_idx]

        for (history, idx) in zip(shock_histories, shock_idx)
            history[idx, 1] = negative_shock ? -shock_size : shock_size
        end
    end

    draws = generalised_irf ? generalised_irf_draws : 1

    # The random shocks of a draw hit the paths with and without shocks and break points alike.
    noise = [generalised_irf ? randn(T.nExo, total_periods) .* .!is_obc_shock : zeros(T.nExo, total_periods) for _ in 1:draws]
    baselines = [zeros(T.nVars, total_periods) for _ in 1:draws]

    deviations = fill(NaN, T.nVars, total_periods, length(shock_histories), draws)
    solved = fill(true, length(shock_histories), draws)
    states = Matrix{Any}(undef, length(shock_histories), draws)

    steady_states = zeros(T.nVars, total_periods)
    initial_steady_state = zeros(T.nVars)
    previous_NSSS = zeros(T.nVars)

    solve_by_regime(𝓂, regimes; algorithm = algorithm, steady_state_function = steady_state_function, opts = opts, obc = enforce_obc || obc_shocks_included) do k
        reference_steady_state, NSSS, SSS_delta = get_relevant_steady_states(𝓂, algorithm, opts = opts)

        state_update, _ = parse_algorithm_to_state_update(algorithm, 𝓂, enforce_obc || obc_shocks_included)

        function advance(state, shock)
            if enforce_obc
                next_state, _, success = obc_state_update(state, shock, state_update, 𝓂, algorithm)
            else
                next_state = state_update(state, shock)
                success = !generalised_irf || all(isfinite, deviation_from_NSSS(next_state))
            end

            return next_state, success
        end

        if k == 1
            initial_steady_state .= reference_steady_state

            for d in 1:draws
                state = adjust_initial_state(initial_state, algorithm, 𝓂, SSS_delta, reference_steady_state)
                success = true

                if generalised_irf
                    for _ in 1:generalised_irf_warmup_iterations + 1
                        state, success = advance(state, randn(T.nExo) .* .!is_obc_shock)
                        success || break
                    end
                end

                states[:, d] .= Ref(state)

                if generalised_irf
                    for t in 1:total_periods
                        success || break
                        state, success = advance(state, noise[d][:, t])
                        baselines[d][:, t] = deviation_from_NSSS(state) + SSS_delta
                    end
                end

                solved[:, d] .= success
            end
        else
            for i in eachindex(states)
                states[i] = shift_state(states[i], previous_NSSS - NSSS)
            end
        end

        previous_NSSS .= NSSS

        for t in max(regimes[k][1], 1):(k == length(regimes) ? total_periods : regimes[k + 1][1] - 1)
            steady_states[:, t] = reference_steady_state

            for d in 1:draws, (i, history) in enumerate(shock_histories)
                solved[i, d] || continue

                states[i, d], solved[i, d] = advance(states[i, d], history[:, t] + noise[d][:, t])

                if !solved[i, d]
                    generalised_irf || @warn "No solution in period: $t"
                    continue
                end

                deviations[:, t, i, d] = deviation_from_NSSS(states[i, d]) + SSS_delta - baselines[d][:, t]
            end
        end
    end

    if !generalised_irf
        return deviations[:, :, :, 1], steady_states, initial_steady_state
    end

    if !all(solved)
        @info "$(minimum(sum(solved, dims = 2))) of $draws draws accepted."
    end

    average_deviations = [sum(deviations[:, :, i, solved[i, :]], dims = 3)[:, :, 1] / sum(solved[i, :]) for i in eachindex(shock_histories)]

    return cat(average_deviations..., dims = 3), steady_states, initial_steady_state
end


function irf(state_update::Function, 
    obc_state_update::Function,
    initial_state::Union{Vector{Vector{Float64}},Vector{Float64}}, 
    level::Vector{Float64},
    constants::constants; 
    periods::Int = 40, 
    shocks::Union{Symbol_input,String_input,Matrix{Float64},KeyedArray{Float64}} = :all, 
    variables::Union{Symbol_input,String_input} = :all, 
    shock_size::Real = 1,
    negative_shock::Bool = false)::Union{KeyedArray{Float64, 3, NamedDimsArray{(:Variables, :Periods, :Shocks), Float64, 3, Array{Float64, 3}}, Tuple{Vector{String},UnitRange{Int},Vector{String}}},   KeyedArray{Float64, 3, NamedDimsArray{(:Variables, :Periods, :Shocks), Float64, 3, Array{Float64, 3}}, Tuple{Vector{String},UnitRange{Int},Vector{Symbol}}},   KeyedArray{Float64, 3, NamedDimsArray{(:Variables, :Periods, :Shocks), Float64, 3, Array{Float64, 3}}, Tuple{Vector{Symbol},UnitRange{Int},Vector{Symbol}}},   KeyedArray{Float64, 3, NamedDimsArray{(:Variables, :Periods, :Shocks), Float64, 3, Array{Float64, 3}}, Tuple{Vector{Symbol},UnitRange{Int},Vector{String}}}}
    T = constants.post_model_macro

    pruning = initial_state isa Vector{Vector{Float64}}

    shocks = normalize_shocks_input(shocks)

    shock_history, shock_idx = shock_history_from_input(shocks, constants, periods, periods)

    var_idx = parse_variables_input_to_index(variables, constants) |> sort

    axis1 = T.var[var_idx]
        
    axis1 = display_names(axis1)

    always_solved = true

    if shocks == :simulate
        shock_history = randn(T.nExo,periods) * shock_size

        shock_history[contains.(string.(T.exo),"ᵒᵇᶜ"),:] .= 0

        Y = zeros(T.nVars,periods,1)

        past_states = initial_state
        
        for t in 1:periods
            past_states, past_shocks, solved  = obc_state_update(past_states, shock_history[:,t], state_update)

            if !solved @warn "No solution in period: $t" end#. Possible reasons: 1. infeasability 2. too long spell of binding constraint. To address the latter try setting max_obc_horizon to a larger value (default: 40): @model <name> max_obc_horizon=40 begin ... end" end

            always_solved = always_solved && solved

            if !always_solved break end

            Y[:,t,1] = pruning ? sum(past_states) : past_states

            shock_history[:,t] = past_shocks
        end

        return KeyedArray(Y[var_idx,:,:] .+ level[var_idx];  Variables = axis1, Periods = 1:periods, Shocks = [:simulate])
    elseif shocks == :none
        Y = zeros(T.nVars,periods,1)

        shck = T.nExo == 0 ? Vector{Float64}(undef, 0) : zeros(T.nExo)
        
        past_states = initial_state
        
        for t in 1:periods
            past_states, _, solved  = obc_state_update(past_states, shck, state_update)

            if !solved @warn "No solution in period: $t" end#. Possible reasons: 1. infeasability 2. too long spell of binding constraint. To address the latter try setting max_obc_horizon to a larger value (default: 40): @model <name> max_obc_horizon=40 begin ... end" end

            always_solved = always_solved && solved

            if !always_solved break end

            Y[:,t,1] = pruning ? sum(past_states) : past_states
        end

        return KeyedArray(Y[var_idx,:,:] .+ level[var_idx];  Variables = axis1, Periods = 1:periods, Shocks = [:none])
    else
        Y = zeros(T.nVars,periods,length(shock_idx))

        for (i,ii) in enumerate(shock_idx)
            if shocks ∉ [:simulate, :none] && shocks isa Union{Symbol_input,String_input}
                shock_history = zeros(T.nExo,periods)
                shock_history[ii,1] = negative_shock ? -shock_size : shock_size
            end

            past_states = initial_state
            
            for t in 1:periods
                past_states, past_shocks, solved = obc_state_update(past_states, shock_history[:,t], state_update)

                if !solved @warn "No solution in period: $t" end#. Possible reasons: 1. infeasability 2. too long spell of binding constraint. To address the latter try setting max_obc_horizon to a larger value (default: 40): @model <name> max_obc_horizon=40 begin ... end" end

                always_solved = always_solved && solved

                if !always_solved break end

                Y[:,t,i] = pruning ? sum(past_states) : past_states

                shock_history[:,t] = past_shocks
            end
        end

        axis2 = shocks isa Union{Symbol_input,String_input} ? T.exo[shock_idx] : [:Shock_matrix]

        axis2 = display_names(axis2)
    
        return KeyedArray(Y[var_idx,:,:] .+ level[var_idx];  Variables = axis1, Periods = 1:periods, Shocks = axis2)
    end
end




@unstable function irf(state_update::Function, 
    initial_state::Union{Vector{Vector{Float64}},Vector{Float64}}, 
    level::Vector{Float64},
    constants::constants; 
    periods::Int = 40, 
    shocks::Union{Symbol_input,String_input,Matrix{Float64},KeyedArray{Float64}} = :all, 
    variables::Union{Symbol_input,String_input} = :all, 
    shock_size::Real = 1,
    negative_shock::Bool = false)::Union{KeyedArray{Float64, 3, NamedDimsArray{(:Variables, :Periods, :Shocks), Float64, 3, Array{Float64, 3}}, Tuple{Vector{String},UnitRange{Int},Vector{String}}},   KeyedArray{Float64, 3, NamedDimsArray{(:Variables, :Periods, :Shocks), Float64, 3, Array{Float64, 3}}, Tuple{Vector{String},UnitRange{Int},Vector{Symbol}}},   KeyedArray{Float64, 3, NamedDimsArray{(:Variables, :Periods, :Shocks), Float64, 3, Array{Float64, 3}}, Tuple{Vector{Symbol},UnitRange{Int},Vector{Symbol}}},   KeyedArray{Float64, 3, NamedDimsArray{(:Variables, :Periods, :Shocks), Float64, 3, Array{Float64, 3}}, Tuple{Vector{Symbol},UnitRange{Int},Vector{String}}}}
    T = constants.post_model_macro

    pruning = initial_state isa Vector{Vector{Float64}}

    shocks = normalize_shocks_input(shocks)

    shock_history, shock_idx = shock_history_from_input(shocks, constants, periods, periods)

    var_idx = parse_variables_input_to_index(variables, constants) |> sort

    axis1 = T.var[var_idx]
        
    axis1 = display_names(axis1)

    if shocks == :simulate
        shock_history = randn(T.nExo,periods) * shock_size

        shock_history[contains.(string.(T.exo),"ᵒᵇᶜ"),:] .= 0

        Y = zeros(T.nVars,periods,1)

        initial_state = state_update(initial_state,shock_history[:,1])

        Y[:,1,1] = pruning ? sum(initial_state) : initial_state

        for t in 1:periods-1
            initial_state = state_update(initial_state,shock_history[:,t+1])

            Y[:,t+1,1] = pruning ? sum(initial_state) : initial_state
        end

        return KeyedArray(Y[var_idx,:,:] .+ level[var_idx];  Variables = axis1, Periods = 1:periods, Shocks = [:simulate])
    elseif shocks == :none
        Y = zeros(T.nVars,periods,1)

        shck = T.nExo == 0 ? Vector{Float64}(undef, 0) : zeros(T.nExo)

        initial_state = state_update(initial_state, shck)

        Y[:,1,1] = pruning ? sum(initial_state) : initial_state

        for t in 1:periods-1
            initial_state = state_update(initial_state, shck)

            Y[:,t+1,1] = pruning ? sum(initial_state) : initial_state
        end

        return KeyedArray(Y[var_idx,:,:] .+ level[var_idx];  Variables = axis1, Periods = 1:periods, Shocks = [:none])
    else
        Y = zeros(T.nVars,periods,length(shock_idx))

        for (i,ii) in enumerate(shock_idx)
            initial_state_copy = deepcopy(initial_state)
            
            if shocks ∉ [:simulate, :none] && shocks isa Union{Symbol_input,String_input}
                shock_history = zeros(T.nExo,periods)
                shock_history[ii,1] = negative_shock ? -shock_size : shock_size
            end

            initial_state_copy = state_update(initial_state_copy, shock_history[:,1])

            Y[:,1,i] = pruning ? sum(initial_state_copy) : initial_state_copy

            for t in 1:periods-1
                initial_state_copy = state_update(initial_state_copy, shock_history[:,t+1])

                Y[:,t+1,i] = pruning ? sum(initial_state_copy) : initial_state_copy
            end
        end

        axis2 = shocks isa Union{Symbol_input,String_input} ? T.exo[shock_idx] : [:Shock_matrix]
        
        axis2 = display_names(axis2)
    
        return KeyedArray(Y[var_idx,:,:] .+ level[var_idx];  Variables = axis1, Periods = 1:periods, Shocks = axis2)
    end
end



function girf(state_update::Function,
    initial_state::Union{Vector{Vector{Float64}},Vector{Float64}}, 
    level::Vector{Float64}, 
    constants::constants; 
    periods::Int = 40, 
    shocks::Union{Symbol_input,String_input,Matrix{Float64},KeyedArray{Float64}} = :all, 
    variables::Union{Symbol_input,String_input} = :all, 
    shock_size::Real = 1,
    negative_shock::Bool = false, 
    warmup_periods::Int = 100, 
    draws::Int = 50)::Union{KeyedArray{Float64, 3, NamedDimsArray{(:Variables, :Periods, :Shocks), Float64, 3, Array{Float64, 3}}, Tuple{Vector{String},UnitRange{Int},Vector{String}}},   KeyedArray{Float64, 3, NamedDimsArray{(:Variables, :Periods, :Shocks), Float64, 3, Array{Float64, 3}}, Tuple{Vector{String},UnitRange{Int},Vector{Symbol}}},   KeyedArray{Float64, 3, NamedDimsArray{(:Variables, :Periods, :Shocks), Float64, 3, Array{Float64, 3}}, Tuple{Vector{Symbol},UnitRange{Int},Vector{Symbol}}},   KeyedArray{Float64, 3, NamedDimsArray{(:Variables, :Periods, :Shocks), Float64, 3, Array{Float64, 3}}, Tuple{Vector{Symbol},UnitRange{Int},Vector{String}}}}
    T = constants.post_model_macro

    pruning = initial_state isa Vector{Vector{Float64}}

    shocks = normalize_shocks_input(shocks)

    if shocks == :simulate
        shock_history = randn(T.nExo,periods) * shock_size


        shock_idx = Int[1]
    else
        shock_history, shock_idx = shock_history_from_input(shocks, constants, periods, periods + 1)
    end

    var_idx = parse_variables_input_to_index(variables, constants) |> sort

    Y = zeros(T.nVars, periods + 1, length(shock_idx))

    for (i,ii) in enumerate(shock_idx)
        initial_state_copy = deepcopy(initial_state)

        accepted_draws = 0

        for draw in 1:draws
            ok = true

            initial_state_copy² = deepcopy(initial_state_copy)

            for i in 1:warmup_periods
                initial_state_copy² = state_update(initial_state_copy², randn(T.nExo))
                if any(!isfinite, [x for v in initial_state_copy² for x in v])
                    # @warn "No solution in warmup period: $i"
                    ok = false
                    break
                end
            end
            
            if !ok continue end

            Y₁ = zeros(T.nVars, periods + 1)
            Y₂ = zeros(T.nVars, periods + 1)

            baseline_noise = randn(T.nExo)

            if shocks ∉ [:simulate, :none] && shocks isa Union{Symbol_input,String_input}
                shock_history = zeros(T.nExo,periods)
                shock_history[ii,1] = negative_shock ? -shock_size : shock_size
            end

            initial_state₁ = initial_state_copy
            initial_state₂ = initial_state_copy

            if pruning
                initial_state_copy² = state_update(initial_state_copy², baseline_noise)
                
                initial_state₁ = deepcopy(initial_state_copy²)
                initial_state₂ = deepcopy(initial_state_copy²)

                if any(!isfinite, [x for v in initial_state_copy² for x in v]) continue end

                Y₁[:,1] = initial_state_copy² |> sum
                Y₂[:,1] = initial_state_copy² |> sum
            else
                Y₁[:,1] = state_update(initial_state_copy², baseline_noise)
                
                if any(!isfinite, Y₁[:,1]) continue end

                Y₂[:,1] = state_update(initial_state_copy², baseline_noise)
                
                if any(!isfinite, Y₂[:,1]) continue end
            end

            for t in 1:periods
                baseline_noise = randn(T.nExo)

                if pruning
                    initial_state₁ = state_update(initial_state₁, baseline_noise)
                
                    if any(!isfinite, [x for v in initial_state₁ for x in v])
                        ok = false
                        break
                    end

                    initial_state₂ = state_update(initial_state₂, baseline_noise + shock_history[:,t])
                
                    if any(!isfinite, [x for v in initial_state₂ for x in v])
                        ok = false
                        break
                    end

                    Y₁[:,t+1] = initial_state₁ |> sum
                    Y₂[:,t+1] = initial_state₂ |> sum
                else
                    Y₁[:,t+1] = state_update(Y₁[:,t],baseline_noise)

                    if any(!isfinite, Y₁[:,t+1])
                        ok = false
                        break
                    end

                    Y₂[:,t+1] = state_update(Y₂[:,t],baseline_noise + shock_history[:,t])

                    if any(!isfinite, Y₂[:,t+1])
                        ok = false
                        break
                    end
                end
            end

            if !ok continue end

            Y[:,:,i] += Y₂ - Y₁

            accepted_draws += 1
        end
        
        if accepted_draws == 0
            @warn "No draws accepted. Results are empty."
        elseif accepted_draws < draws
            # average over accepted draws, if desired
            @info "$accepted_draws of $draws draws accepted for shock: $(shocks ∉ [:simulate, :none] && shocks isa Union{Symbol_input, String_input} ? T.exo[ii] : :Shock_matrix)"
            Y[:, :, i] ./= accepted_draws
        else
            Y[:, :, i] ./= accepted_draws
        end
    end
    
    axis1 = T.var[var_idx]
        
    axis1 = display_names(axis1)

    axis2 = shocks isa Union{Symbol_input,String_input} ? T.exo[shock_idx] : [:Shock_matrix]

    axis2 = display_names(axis2)

    return KeyedArray(Y[var_idx,2:end,:] .+ level[var_idx];  Variables = axis1, Periods = 1:periods, Shocks = axis2)
end


function girf(state_update::Function,
    obc_state_update::Function,
    initial_state::Union{Vector{Vector{Float64}},Vector{Float64}}, 
    level::Vector{Float64}, 
    constants::constants; 
    periods::Int = 40, 
    shocks::Union{Symbol_input,String_input,Matrix{Float64},KeyedArray{Float64}} = :all, 
    variables::Union{Symbol_input,String_input} = :all, 
    shock_size::Real = 1,
    negative_shock::Bool = false, 
    warmup_periods::Int = 100, 
    draws::Int = 50)::Union{KeyedArray{Float64, 3, NamedDimsArray{(:Variables, :Periods, :Shocks), Float64, 3, Array{Float64, 3}}, Tuple{Vector{String},UnitRange{Int},Vector{String}}},   KeyedArray{Float64, 3, NamedDimsArray{(:Variables, :Periods, :Shocks), Float64, 3, Array{Float64, 3}}, Tuple{Vector{String},UnitRange{Int},Vector{Symbol}}},   KeyedArray{Float64, 3, NamedDimsArray{(:Variables, :Periods, :Shocks), Float64, 3, Array{Float64, 3}}, Tuple{Vector{Symbol},UnitRange{Int},Vector{Symbol}}},   KeyedArray{Float64, 3, NamedDimsArray{(:Variables, :Periods, :Shocks), Float64, 3, Array{Float64, 3}}, Tuple{Vector{Symbol},UnitRange{Int},Vector{String}}}}
    T = constants.post_model_macro

    pruning = initial_state isa Vector{Vector{Float64}}

    shocks = normalize_shocks_input(shocks)

    if shocks == :simulate
        shock_history = randn(T.nExo,periods) * shock_size
        
        shock_history[contains.(string.(T.exo),"ᵒᵇᶜ"),:] .= 0


        shock_idx = Int[1]
    else
        shock_history, shock_idx = shock_history_from_input(shocks, constants, periods, periods + 1)
    end

    var_idx = parse_variables_input_to_index(variables, constants) |> sort

    Y = zeros(T.nVars, periods + 1, length(shock_idx))

    for (i,ii) in enumerate(shock_idx)
        initial_state_copy = deepcopy(initial_state)

        accepted_draws = 0

        for draw in 1:draws
            ok = true

            initial_state_copy² = deepcopy(initial_state_copy)

            warmup_shocks = randn(T.nExo)
            warmup_shocks[contains.(string.(T.exo), "ᵒᵇᶜ")] .= 0

            # --- warmup ---
            for i_w in 1:warmup_periods
                initial_state_copy², _, solved = obc_state_update(initial_state_copy², warmup_shocks, state_update)
                if !solved
                    # @warn "No solution in warmup period: $i_w"
                    ok = false
                    break
                end
            end
            
            if !ok continue end

            Y₁ = zeros(T.nVars, periods + 1)
            Y₂ = zeros(T.nVars, periods + 1)

            baseline_noise = randn(T.nExo)
            baseline_noise[contains.(string.(T.exo), "ᵒᵇᶜ")] .= 0

            if shocks ∉ [:simulate, :none] && shocks isa Union{Symbol_input, String_input}
                shock_history = zeros(T.nExo, periods)
                shock_history[ii, 1] = negative_shock ? -shock_size : shock_size
            end

            initial_state₁ = initial_state_copy
            initial_state₂ = initial_state_copy

            # --- period 1 ---
            if pruning
                initial_state_copy², _, solved = obc_state_update(initial_state_copy², baseline_noise, state_update)

                initial_state₁ = deepcopy(initial_state_copy²)
                initial_state₂ = deepcopy(initial_state_copy²)

                if !solved continue end

                Y₁[:, 1] = initial_state_copy² |> sum
                Y₂[:, 1] = initial_state_copy² |> sum
            else
                Y₁[:, 1], _, solved = obc_state_update(initial_state_copy², baseline_noise, state_update)
                if !solved continue end

                Y₂[:, 1], _, solved = obc_state_update(initial_state_copy², baseline_noise, state_update)
                if !solved continue end
            end

            # --- remaining periods ---
            for t in 1:periods
                baseline_noise = randn(T.nExo)
                baseline_noise[contains.(string.(T.exo), "ᵒᵇᶜ")] .= 0

                if pruning
                    initial_state₁, _, solved = obc_state_update(initial_state₁, baseline_noise, state_update)
                    if !solved
                        # @warn "No solution in period: $t"
                        ok = false
                        break
                    end

                    initial_state₂, _, solved = obc_state_update(initial_state₂, baseline_noise + shock_history[:, t], state_update)
                    if !solved
                        # @warn "No solution in period: $t"
                        ok = false
                        break
                    end

                    Y₁[:, t + 1] = initial_state₁ |> sum
                    Y₂[:, t + 1] = initial_state₂ |> sum
                else
                    Y₁[:, t + 1], _, solved = obc_state_update(Y₁[:, t], baseline_noise, state_update)
                    if !solved
                        # @warn "No solution in period: $t"
                        ok = false
                        break
                    end

                    Y₂[:, t + 1], _, solved = obc_state_update(Y₂[:, t], baseline_noise + shock_history[:, t], state_update)
                    if !solved
                        # @warn "No solution in period: $t"
                        ok = false
                        break
                    end
                end
            end

            if !ok continue end

            # Note: replace `i` if your outer scope uses another index
            Y[:, :, i] .+= (Y₂ .- Y₁)
            accepted_draws += 1
        end

        if accepted_draws == 0
            @warn "No draws accepted. Results are empty."
        elseif accepted_draws < draws
            # average over accepted draws, if desired
            @info "$accepted_draws of $draws draws accepted for shock: $(shocks ∉ [:simulate, :none] && shocks isa Union{Symbol_input, String_input} ? T.exo[ii] : :Shock_matrix)"
            Y[:, :, i] ./= accepted_draws
        else
            Y[:, :, i] ./= accepted_draws
        end
    end
    
    axis1 = T.var[var_idx]
        
    axis1 = display_names(axis1)

    axis2 = shocks isa Union{Symbol_input,String_input} ? T.exo[shock_idx] : [:Shock_matrix]

    axis2 = display_names(axis2)

    return KeyedArray(Y[var_idx,2:end,:] .+ level[var_idx];  Variables = axis1, Periods = 1:periods, Shocks = axis2)
end


end # @stable
