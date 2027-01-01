@stable default_mode = "disable" begin

# ── Errors of the model equations under a perturbation solution ──────────────
#
# A perturbation solution does not solve the equations of the model exactly away
# from the steady state. With today's variables and those of the next period from
# the solution, the error of an equation is what is left of it, with the
# expectation over the shocks of the next period taken by quadrature:
#
#     E[f(xₜ₋₁, xₜ, xₜ₊₁, 0)],   xₜ = g(xₜ₋₁, 0),   xₜ₊₁ = g(xₜ, ε).
#
# This residual is in the units of the equation. The dimensionless error (Judd,
# 1992) is the relative change of one variable of the present period with which
# the equation holds, with the variables of the next period unchanged. For an
# Euler equation and consumption it is the error in consumption units.
#
# The error has two parts. The approximation error is the error without risk: no
# shocks in the next period and a solution without its risk terms. The error due
# to risk is the rest.

# Largest number of nodes of the product rule that `:auto` selects.
const LARGEST_AUTOMATIC_QUADRATURE = 729


"""
    normal_quadrature(n, nodes_per_shock)

Nodes (shocks in rows) and weights for the expectation over `n` independent
standard normal shocks: the product of Gauss-Hermite rules with `nodes_per_shock`
nodes. `:auto` takes the product rule with the most nodes (3 to 15 per shock) that
has at most $(LARGEST_AUTOMATIC_QUADRATURE) nodes. For more shocks it takes the rule
of Stroud, which is exact for polynomials of degree 5 and has at most `2n² + 1` nodes.
"""
function normal_quadrature(n::Int, nodes_per_shock::Union{Symbol,Int})::Tuple{Matrix{Float64}, Vector{Float64}}
    @assert nodes_per_shock == :auto || (nodes_per_shock isa Int && nodes_per_shock > 0) "`quadrature_nodes` must be a positive integer or :auto."

    n == 0 && return zeros(0, 1), [1.0]

    if nodes_per_shock isa Symbol
        # 3⁶ = 729
        n > 6 && return stroud_quadrature(n)

        nodes_per_shock = findlast(k -> k^n <= LARGEST_AUTOMATIC_QUADRATURE, 1:15)::Int
    end

    # Golub-Welsch: eigenvalues and vectors of the Jacobi matrix
    points, vectors = ℒ.eigen(ℒ.SymTridiagonal(zeros(nodes_per_shock), sqrt.(1.0:nodes_per_shock - 1)))
    probabilities = abs2.(vectors[1, :])

    combinations = vec(collect(Iterators.product(ntuple(_ -> 1:nodes_per_shock, n)...)))

    nodes = [points[c[i]] for i in 1:n, c in combinations]
    weights = [prod(probabilities[k] for k in c) for c in combinations]

    return nodes, weights
end


function stroud_quadrature(n::Int)::Tuple{Matrix{Float64}, Vector{Float64}}
    columns = [zeros(n)]
    weights = [2 / (n + 2)]

    for i in 1:n, s in (1, -1)
        node = zeros(n)
        node[i] = s * sqrt(n + 2)
        push!(columns, node)
        push!(weights, (4 - n) / (2 * (n + 2)^2))
    end

    for i in 1:n, j in i+1:n, sᵢ in (1, -1), sⱼ in (1, -1)
        node = zeros(n)
        node[i] = sᵢ * sqrt((n + 2) / 2)
        node[j] = sⱼ * sqrt((n + 2) / 2)
        push!(columns, node)
        push!(weights, 1 / (n + 2)^2)
    end

    return reduce(hcat, columns), weights
end


# Function `f!(residuals, parameters, future, present, past, shocks)` of the dynamic
# equations. `parameters` are the parameters, the calibrated parameters, and the
# steady state of the variables.
@unstable function dynamic_equations_function(𝓂::ℳ)
    T = 𝓂.constants.post_model_macro

    names = [vcat(𝓂.constants.post_complete_parameters.parameters,
                    𝓂.equations.calibration_parameters,
                    Symbol.(T.var, "₍ₛₛ₎")),
                Symbol.(T.var, "₍₁₎"),
                Symbol.(T.var, "₍₀₎"),
                Symbol.(T.var, "₍₋₁₎"),
                Symbol.(T.exo, "₍ₓ₎")]

    arguments = [symbolic_placeholders(prefix, length(n)) for (prefix, n) in zip(("𝔓", "𝔉", "𝔙", "𝔏", "𝔈"), names)]

    placeholders = Dict{Symbol, Symbol}(reduce(vcat, names) .=> reduce(vcat, arguments))

    equations = to_symbolic_equations(𝓂.equations.dynamic, placeholders, 𝓂.equations.calibration_no_var)

    return build_symbolic_function(equations, arguments)
end


# For every dynamic equation the variables of the present period in it, ordered by the
# change of the equation if the variable changes by 100 % of its steady state, or by one
# unit if it is zero there. The first one is the variable of the dimensionless error. `relative` marks the variables for
# which this error is a relative change. It is a change in levels for variables that are
# zero in the steady state, and for the auxiliary variables of occasionally binding
# constraints.
function dynamic_equation_variables(𝓂::ℳ, SS_and_pars::Vector{Float64})::Tuple{Vector{Vector{Int}}, Vector{Bool}}
    T = 𝓂.constants.post_model_macro

    ∇₁ = calculate_jacobian(𝓂.parameter_values, SS_and_pars, 𝓂.caches, 𝓂.functions.jacobian, 𝓂.workspaces)

    # Columns of the jacobian: [leads; present; lags; shocks]
    ∇₀ = ∇₁[:, T.nFuture_not_past_and_mixed .+ (1:T.nVars)]

    relative = [abs(SS_and_pars[v]) > 1e-8 && !startswith(string(T.var[v]), "χᵒᵇᶜ") for v in 1:T.nVars]
    present = Dict(Symbol.(T.var, "₍₀₎") .=> 1:T.nVars)

    variables = map(enumerate(𝓂.equations.dynamic)) do (i, equation)
        in_equation = sort!(Int[present[s] for s in get_symbols(equation) if haskey(present, s)])

        # Of variables with the same effect the one with a relative change comes first,
        # then the one that is not a state, then the one in expectations.
        sort!(in_equation, by = v -> (-round(abs(∇₀[i, v]) * (relative[v] ? abs(SS_and_pars[v]) : 1.0), sigdigits = 8),
                                        !relative[v],
                                        v in T.past_not_future_and_mixed_idx,
                                        v ∉ T.future_not_past_and_mixed_idx))
    end

    return variables, relative
end


"""
    solution_errors(𝓂, algorithm, past_states; dimensionless, risk, ignore_obc, quadrature_nodes)

Errors of the dynamic equations (rows, in the order of `get_dynamic_equations`) under
the perturbation solution, for each of `past_states` (columns). The states are in the
format of the state update of `algorithm`: deviations from the non-stochastic steady
state, one vector per order for pruned solutions. There are no shocks in the present
period. With `dimensionless = true` the error of an equation is how far one of its
variables of the present period is above the value with which the equation holds,
relative to its value (see `dynamic_equation_variables`). Otherwise it is the residual
of the equation. With `risk = false` there are no shocks in the next period and the
solution is used without its risk terms: this is the approximation error. The rest of
the error with `risk = true` is due to risk. Errors are `NaN` if there is no solution, an equation cannot
be evaluated, or no change of a variable makes it hold. The model must be solved for
`algorithm`.
"""
@unstable function solution_errors(𝓂::ℳ,
                                    algorithm::Symbol,
                                    past_states::Vector;
                                    dimensionless::Bool = DEFAULT_DIMENSIONLESS_FLAG,
                                    risk::Bool = true,
                                    ignore_obc::Bool = DEFAULT_IGNORE_OBC,
                                    quadrature_nodes::Union{Symbol,Int} = DEFAULT_QUADRATURE_NODES,
                                    opts::CalculationOptions = merge_calculation_options())::Matrix{Float64}
    T = 𝓂.constants.post_model_macro

    SS_and_pars = 𝓂.caches.non_stochastic_steady_state
    _, NSSS, _ = get_relevant_steady_states(𝓂, algorithm, opts = opts)

    _, enforce_obc = process_ignore_obc_flag(ignore_obc, 𝓂)

    @assert risk || !enforce_obc || algorithm == :first_order "The error cannot be split into approximation and risk for higher order solutions with occasionally binding constraints enforced. Use `ignore_obc = true` or `algorithm = :first_order`."

    # The state update returns the new state and whether it is a solution.
    update = if enforce_obc
        piecewise_obc_state_update(𝓂, algorithm)
    else
        state_update = risk ? first(parse_algorithm_to_state_update(algorithm, 𝓂)) : risk_free_state_update(𝓂, algorithm)
        (states, shocks) -> (state_update(states, shocks), true)
    end

    nodes, weights = risk ? normal_quadrature(T.nExo, quadrature_nodes) : (zeros(T.nExo, 1), [1.0])

    variables, relative = dimensionless ? dynamic_equation_variables(𝓂, SS_and_pars) : (nothing, Bool[])

    return expected_equation_errors(dynamic_equations_function(𝓂),
                                    update,
                                    past_states,
                                    [𝓂.parameter_values; SS_and_pars[T.nVars + 1:end]; NSSS],
                                    NSSS,
                                    length(𝓂.equations.dynamic),
                                    collect.(eachcol(nodes)),
                                    weights,
                                    variables,
                                    relative)
end


# State update of `algorithm` without the risk terms of the solution: the terms in the
# perturbation parameter, which is the constant after the states. The first order
# solution has no such terms.
@unstable function risk_free_state_update(𝓂::ℳ, algorithm::Symbol)
    algorithm == :first_order && return first(parse_algorithm_to_state_update(algorithm, 𝓂))

    T = 𝓂.constants.post_model_macro
    past_idx = T.past_not_future_and_mixed_idx
    nPast = T.nPast_not_future_and_mixed

    S₁ = 𝓂.caches.first_order_solution_matrix
    𝐒₁ = [S₁[:,1:nPast] zeros(T.nVars) S₁[:,nPast+1:end]]

    # Zero for the products of the augmented state which contain the perturbation parameter
    without_σ = ones(nPast + 1 + T.nExo)
    without_σ[nPast + 1] = 0

    𝐒₂ = 𝓂.caches.second_order_solution .* (compressed_kron²_power(without_σ) .> 0)'

    algorithm == :second_order && return second_order_state_update_function(𝐒₁, 𝐒₂, past_idx)
    algorithm == :pruned_second_order && return pruned_second_order_state_update_function(𝐒₁, 𝐒₂, past_idx, T.nVars)

    𝐒₃ = 𝓂.caches.third_order_solution .* (compressed_kron³_power(without_σ) .> 0)'

    algorithm == :third_order && return third_order_state_update_function(𝐒₁, 𝐒₂, 𝐒₃, past_idx)

    return pruned_third_order_state_update_function(𝐒₁, 𝐒₂, 𝐒₃, past_idx, T.nVars)
end


# Levels of the variables from a state of the state update.
state_levels(state::Vector{Float64}, NSSS::Vector{Float64}) = state + NSSS
state_levels(states::Vector{Vector{Float64}}, NSSS::Vector{Float64}) = sum(states) + NSSS


@unstable function expected_equation_errors(equations!::Function,
                                            update::Function,
                                            past_states::Vector,
                                            parameters::Vector{Float64},
                                            NSSS::Vector{Float64},
                                            n_equations::Int,
                                            nodes::Vector{Vector{Float64}},
                                            weights::Vector{Float64},
                                            variables::Union{Nothing,Vector{Vector{Int}}},
                                            relative::Vector{Bool})::Matrix{Float64}
    errors = fill(NaN, n_equations, length(past_states))
    residuals = zeros(n_equations)
    expected = zeros(n_equations)
    next_levels = [similar(NSSS) for _ in nodes]
    no_shocks = zeros(length(nodes[1]))

    for (i, past_state) in enumerate(past_states)
        state, solved = update(past_state, no_shocks)
        solved || continue

        past = state_levels(past_state, NSSS)
        present = state_levels(state, NSSS)

        for (node, next_level) in zip(nodes, next_levels)
            next_state, solved = update(state, node)
            solved || break

            next_level .= state_levels(next_state, NSSS)
        end

        solved || continue

        expectation!(out, present_levels) = begin
            fill!(out, 0.0)

            for (next_level, weight) in zip(next_levels, weights)
                equations!(residuals, parameters, next_level, present_levels, past, no_shocks)

                # out += weight * residuals
                ℒ.axpy!(weight, residuals, out)
            end

            return out
        end

        expectation!(expected, present)

        errors[:, i] = isnothing(variables) ? expected : relative_changes(expectation!, expected, present, variables, relative)
    end

    return errors
end


# For every equation how far one of its variables of the present period is above the value
# with which the expected value of the equation is zero, relative to the size of the
# variable if `relative` marks it. The next variable of the equation is taken if there is
# no such change of the first one.
@unstable function relative_changes(expectation!::Function,
                                    residual::Vector{Float64},
                                    present::Vector{Float64},
                                    variables::Vector{Vector{Int}},
                                    relative::Vector{Bool})::Vector{Float64}
    errors = [iszero(r) ? 0.0 : NaN for r in residual]

    for k in 1:maximum(length, variables, init = 0)
        open_equations = [i for i in eachindex(errors) if isnan(errors[i]) && isfinite(residual[i]) && k <= length(variables[i])]

        for group in independent_groups(open_equations, variables, k)
            changed = [variables[i][k] for i in group]
            sizes = [relative[v] && !iszero(present[v]) ? abs(present[v]) : 1.0 for v in changed]

            errors[group] = -implied_changes(expectation!, residual, present, group, changed, sizes) ./ sizes
        end
    end

    return errors
end


# Groups of equations such that the `k`th variable of an equation is in no other equation of
# its group. The variables of a group can be changed at the same time.
function independent_groups(equations::Vector{Int}, variables::Vector{Vector{Int}}, k::Int)::Vector{Vector{Int}}
    groups = Vector{Int}[]

    for i in equations
        g = findfirst(group -> all(j -> variables[i][k] ∉ variables[j] && variables[j][k] ∉ variables[i], group), groups)

        isnothing(g) ? push!(groups, [i]) : push!(groups[g], i)
    end

    return groups
end


# Changes of the variables `changed` of `present` with which the equations `group` are
# zero, by the secant method. `sizes` are the sizes of the variables. `NaN` where there is none.
@unstable function implied_changes(expectation!::Function,
                                    residual::Vector{Float64},
                                    present::Vector{Float64},
                                    group::Vector{Int},
                                    changed::Vector{Int},
                                    sizes::Vector{Float64})::Vector{Float64}
    n = length(group)

    changes = fill(NaN, n)
    previous = zeros(n)
    previous_value = residual[group]
    current = 1e-7 .* sizes
    active = trues(n)

    trial = copy(present)
    value = similar(residual)

    for iteration in 1:50
        trial[changed] .= present[changed] .+ current

        expectation!(value, trial)

        for j in findall(active)
            v = value[group[j]]

            # Outside of the domain of the equation: take half of the step.
            if !isfinite(v)
                current[j] = (current[j] + previous[j]) / 2
                continue
            end

            slope = (v - previous_value[j]) / (current[j] - previous[j])

            if iszero(slope) || !isfinite(slope)
                # The variable has no effect, or the equation holds up to rounding.
                iteration > 1 && abs(v) <= 1e-10 * abs(residual[group[j]]) && (changes[j] = current[j])
                active[j] = false
                continue
            end

            step = -v / slope
            previous[j] = current[j]
            previous_value[j] = v
            current[j] += step

            if abs(step) <= 1e-8 * abs(current[j]) + 1e-14 * sizes[j]
                changes[j] = current[j]
                active[j] = false
            end
        end

        any(active) || break
    end

    return changes
end


end # @stable
