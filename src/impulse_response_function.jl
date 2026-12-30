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

    # The state update returns the new state and whether it is a solution.
    update = if enforce_obc
        piecewise_obc_state_update(𝓂, algorithm)
    else
        (states, shocks) -> (state_update(states, shocks), true)
    end

    if generalised_irf
        return girf(update,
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
        return irf(update,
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


# `state_update` takes the states and shocks and returns the new states and whether
# they are a solution. The response stops at the first period without a solution.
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

    if shocks == :simulate
        shock_history = randn(T.nExo,periods) * shock_size
    end

    var_idx = parse_variables_input_to_index(variables, constants) |> sort

    Y = zeros(T.nVars,periods,length(shock_idx))

    for (i,ii) in enumerate(shock_idx)
        if shocks ∉ [:simulate, :none] && shocks isa Union{Symbol_input,String_input}
            shock_history = zeros(T.nExo,periods)
            shock_history[ii,1] = negative_shock ? -shock_size : shock_size
        end

        states = initial_state

        for t in 1:periods
            states, solved = state_update(states, shock_history[:,t])

            if !solved
                @warn "No solution in period: $t"
                break
            end

            Y[:,t,i] = pruning ? sum(states) : states
        end
    end

    axis1 = display_names(T.var[var_idx])

    axis2 = if shocks ∈ [:simulate, :none]
        [shocks]
    elseif shocks isa Union{Symbol_input,String_input}
        display_names(T.exo[shock_idx])
    else
        [:Shock_matrix]
    end

    return KeyedArray(Y[var_idx,:,:] .+ level[var_idx];  Variables = axis1, Periods = 1:periods, Shocks = axis2)
end


# Average difference between paths with and without the shock (see `irf` for
# `state_update`). Draws without a solution or with a path that is not finite do
# not count.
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

    Y = zeros(T.nVars, periods, length(shock_idx))

    is_valid = states -> all(isfinite, pruning ? sum(states) : states)

    for (i,ii) in enumerate(shock_idx)
        if shocks ∉ [:simulate, :none] && shocks isa Union{Symbol_input,String_input}
            shock_history = zeros(T.nExo,periods)
            shock_history[ii,1] = negative_shock ? -shock_size : shock_size
        end

        accepted_draws = 0

        for draw in 1:draws
            ok = true

            states = initial_state

            # The last of these periods is the one before the shock.
            for _ in 1:warmup_periods + 1
                states, solved = state_update(states, randn(T.nExo))
                ok = solved && is_valid(states)
                ok || break
            end

            ok || continue

            states₁ = states # without the shock
            states₂ = states # with the shock

            Y₁ = zeros(T.nVars, periods)
            Y₂ = zeros(T.nVars, periods)

            for t in 1:periods
                baseline_noise = randn(T.nExo)

                states₁, solved₁ = state_update(states₁, baseline_noise)
                states₂, solved₂ = state_update(states₂, baseline_noise + shock_history[:,t])

                ok = solved₁ && solved₂ && is_valid(states₁) && is_valid(states₂)
                ok || break

                Y₁[:,t] = pruning ? sum(states₁) : states₁
                Y₂[:,t] = pruning ? sum(states₂) : states₂
            end

            ok || continue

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

    return KeyedArray(Y[var_idx,:,:] .+ level[var_idx];  Variables = axis1, Periods = 1:periods, Shocks = axis2)
end


end # @stable
