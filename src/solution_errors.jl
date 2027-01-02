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
# With Euler errors the perturbation solution gives only as many variables as there
# are equations with expectations. The other variables of the present and the next
# period follow exactly from the equations without expectations, so that the whole
# error is in the equations with expectations.
#
# The error has two parts. The approximation error is the error without risk: no
# shocks in the next period and a solution without its risk terms. The error due
# to risk is the rest.

# Largest number of nodes of the product rule that `:auto` selects.
const LARGEST_AUTOMATIC_QUADRATURE = 729

# Largest probability of next period shocks at which an equation cannot be evaluated. This
# happens for extreme shocks, where the perturbation solution is far off.
const LARGEST_LEFT_OUT_WEIGHT = 1e-2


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


# Positions of the equations with variables of the next period.
expectation_equations(𝓂::ℳ)::Vector{Int} = findall(equation -> any(s -> endswith(string(s), "₍₁₎"), get_symbols(equation)), 𝓂.equations.dynamic)


# Positions of the equations selected by `equations` (see `plot_solution_error`).
@unstable function solution_error_equations(equations::Union{Symbol,String,Int,AbstractVector{Int}}, euler_errors::Bool, 𝓂::ℳ)::Vector{Int}
    dynamic = get_dynamic_equations(𝓂)

    if equations == :all
        euler_errors || return collect(eachindex(dynamic))

        selected = expectation_equations(𝓂)
        @assert !isempty(selected) "The model has no equations with expectations. Use `euler_errors = false`."
        return selected
    end

    if equations isa Union{Symbol,String}
        name, pattern = parse_filter_term(equations)
        selected = findall(equation -> expr_contains(equation, name, pattern), dynamic)
        @assert !isempty(selected) "No equation contains $equations. Use `get_dynamic_equations` to list the equations."
        euler_errors || return selected

        # Equations without expectations are solved exactly for Euler errors.
        with_expectations = intersect(selected, expectation_equations(𝓂))
        @assert !isempty(with_expectations) "No equation with expectations contains $equations. Use `euler_errors = false`."
        return with_expectations
    end

    selected = unique(vcat(equations))
    @assert !isempty(selected) && all(in(eachindex(dynamic)), selected) "Invalid equations. Choose from 1 to $(length(dynamic)). Use `get_dynamic_equations` to list the equations."
    return selected
end


# The equations without expectations and the variables of the present period they are
# solved for. These are, as far as the equations allow it, the variables which are not in
# an equation with expectations, then those which are not in expectations, then the
# states, such that the solution gives the forward looking decisions.
function static_equations(𝓂::ℳ, SS_and_pars::Vector{Float64})::Tuple{Vector{Int}, Vector{Int}}
    T = 𝓂.constants.post_model_macro

    forward = expectation_equations(𝓂)
    rows = setdiff(eachindex(𝓂.equations.dynamic), forward)

    ∇₁ = calculate_jacobian(𝓂.parameter_values, SS_and_pars, 𝓂.caches, 𝓂.functions.jacobian, 𝓂.workspaces)
    ∇₀ = Matrix(∇₁[rows, T.nFuture_not_past_and_mixed .+ (1:T.nVars)])

    index = Dict([Symbol.(T.var, "₍₀₎") .=> 1:T.nVars; Symbol.(T.var, "₍₁₎") .=> 1:T.nVars])
    in_forward = Set(index[s] for i in forward for s in get_symbols(𝓂.equations.dynamic[i]) if haskey(index, s))

    priority(v) = v ∉ in_forward ? 1 :
                    v ∉ T.future_not_past_and_mixed_idx ? 2 :
                        v ∈ T.past_not_future_and_mixed_idx ? 3 : 4

    # Columns of the jacobian which are linearly independent, in the order of the priority
    columns = Int[]
    basis = Vector{Float64}[]

    for v in sort(1:T.nVars, by = priority)
        length(columns) == length(rows) && break

        column = ∇₀[:, v]
        remainder = copy(column)

        for _ in 1:2, q in basis
            # remainder -= (q ⋅ remainder) q
            ℒ.axpy!(-ℒ.dot(q, remainder), q, remainder)
        end

        if ℒ.norm(remainder) > 1e-8 * ℒ.norm(column)
            push!(basis, remainder / ℒ.norm(remainder))
            push!(columns, v)
        end
    end

    @assert length(columns) == length(rows) "The equations without expectations do not determine as many variables. Use `euler_errors = false`."

    return collect(rows), columns
end


# Solves the equations `rows` for the variables `columns` of `levels` by Newton's method.
# The jacobian is computed again only if the convergence is slow. Returns `false` and
# leaves `levels` unspecified if there is no convergence.
@unstable function solve_static_equations!(levels::Vector{Float64},
                                            equations!::Function,
                                            parameters::Vector{Float64},
                                            past::Vector{Float64},
                                            shocks::Vector{Float64},
                                            rows::Vector{Int},
                                            columns::Vector{Int},
                                            residuals::Vector{Float64})::Bool
    isempty(rows) && return true

    # Residuals of the equations `rows` at the values `x` of the variables `columns`.
    function values!(out, x)
        levels[columns] .= x
        equations!(residuals, parameters, levels, levels, past, shocks)

        return @views out .= residuals[rows]
    end

    x = levels[columns]
    f = values!(similar(x), x)
    shifted = similar(x)
    trial = similar(x)
    step = similar(x)
    jacobian = zeros(length(rows), length(columns))
    factor = nothing
    new_jacobian = false
    converged = false

    for _ in 1:50
        all(isfinite, f) || return false

        if all(iszero, f)
            converged = true
            break
        end

        if isnothing(factor)
            shifted .= x

            for j in eachindex(columns)
                h = 1e-7 * max(abs(x[j]), 1.0)
                shifted[j] = x[j] + h
                column = values!(view(jacobian, :, j), shifted)
                column .= (column .- f) ./ h
                shifted[j] = x[j]
            end

            factor = ℒ.lu(jacobian, check = false)
            ℒ.issuccess(factor) || return false
            new_jacobian = true
        end

        ℒ.ldiv!(step, factor, f)

        if is_negligible(step, x)
            x .-= step
            converged = true
            break
        end

        trial .= x .- step
        value = values!(similar(x), trial)

        if all(isfinite, value) && ℒ.norm(value) < ℒ.norm(f) / 2
            x .= trial
            f = value
            new_jacobian = false
        elseif new_jacobian
            # Take a shorter step.
            fraction = 1.0

            while !(all(isfinite, value) && ℒ.norm(value) < ℒ.norm(f))
                fraction > 1e-3 || return false
                fraction /= 2
                trial .= x .- fraction .* step
                values!(value, trial)
            end

            x .= trial
            f = value
            factor = nothing
        else
            factor = nothing
        end
    end

    levels[columns] .= x

    return converged
end


# Whether the step of Newton's method is too small to change the values `x`.
function is_negligible(step::Vector{Float64}, x::Vector{Float64})::Bool
    for (s, v) in zip(step, x)
        abs(s) <= 1e-10 * max(abs(v), 1.0) || return false
    end

    return true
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
    solution_errors(𝓂, algorithm, past_states; euler_errors, dimensionless, risk, ignore_obc, quadrature_nodes)

Errors of the dynamic equations (rows, in the order of `get_dynamic_equations`) under
the perturbation solution, for each of `past_states` (columns). The states are in the
format of the state update of `algorithm`: deviations from the non-stochastic steady
state, one vector per order for pruned solutions. There are no shocks in the present
period. With `euler_errors = true` the solution gives only as many variables as there
are equations with expectations, and the other variables follow from the equations
without expectations (see `static_equations`). With `dimensionless = true` the error of an equation is how far one of its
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
                                    euler_errors::Bool = DEFAULT_EULER_ERRORS_FLAG,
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
                                    relative,
                                    euler_errors ? static_equations(𝓂, SS_and_pars) : (Int[], Int[]))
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


# State of the state update with the levels changed by `change`.
shift_state(state::Vector{Float64}, change::Vector{Float64}) = state + change
shift_state(states::Vector{Vector{Float64}}, change::Vector{Float64}) = [states[1:end-1]; [states[end] + change]]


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
                                            relative::Vector{Bool},
                                            static::Tuple{Vector{Int}, Vector{Int}})::Matrix{Float64}
    errors = fill(NaN, n_equations, length(past_states))
    residuals = zeros(n_equations)
    expected = zeros(n_equations)
    next_levels = [similar(NSSS) for _ in nodes]
    evaluated_weight = zeros(n_equations)
    no_shocks = zeros(length(nodes[1]))
    static_rows, static_columns = static

    solve_static!(levels, past, shocks) = solve_static_equations!(levels, equations!, parameters, past, shocks, static_rows, static_columns, residuals)

    for (i, past_state) in enumerate(past_states)
        state, solved = update(past_state, no_shocks)
        solved || continue

        past = state_levels(past_state, NSSS)
        present = state_levels(state, NSSS)

        if !isempty(static_rows)
            if !solve_static!(present, past, no_shocks)
                # Start again from the values of the previous period.
                present[static_columns] .= view(past, static_columns)
                solve_static!(present, past, no_shocks) || continue
            end
            # The next period starts from the exact values.
            state = shift_state(state, present - state_levels(state, NSSS))
        end

        for (node, next_level) in zip(nodes, next_levels)
            next_state, solved = update(state, node)
            solved || break

            next_level .= state_levels(next_state, NSSS)
            # Newton's method starts from the values of this period: the perturbation solution
            # can be far off for extreme shocks.
            next_level[static_columns] .= view(present, static_columns)

            # Where there is no solution of the equations without expectations the values
            # of the perturbation solution are used.
            if !solve_static!(next_level, present, node)
                next_level .= state_levels(next_state, NSSS)
            end
        end

        solved || continue

        expectation!(out, present_levels) = begin
            fill!(out, 0.0)
            fill!(evaluated_weight, 0.0)

            for (next_level, weight) in zip(next_levels, weights)
                equations!(residuals, parameters, next_level, present_levels, past, no_shocks)

                # Shocks at which an equation cannot be evaluated are left out.
                for k in eachindex(out)
                    isfinite(residuals[k]) || continue

                    out[k] += weight * residuals[k]
                    evaluated_weight[k] += weight
                end
            end

            for k in eachindex(out)
                out[k] = 1 - evaluated_weight[k] <= LARGEST_LEFT_OUT_WEIGHT ? out[k] / evaluated_weight[k] : NaN
            end

            return out
        end

        expectation!(expected, present)
        # Solved exactly
        expected[static_rows] .= 0.0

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


# Largest (`:largest`), mean or median absolute error over the equations (rows) for each
# column of `errors`.
function summarise_errors(errors::AbstractMatrix{Float64}, statistic::Symbol)::Vector{Float64}
    statistic == :largest && return vec(maximum(abs, errors, dims = 1))
    statistic == :mean && return vec(sum(abs, errors, dims = 1)) ./ size(errors, 1)

    return map(eachcol(errors)) do column
        any(isnan, column) && return NaN
        sorted = sort(abs.(column))
        n = length(sorted)
        (sorted[(n + 1) ÷ 2] + sorted[n ÷ 2 + 1]) / 2
    end
end


"""
$(SIGNATURES)
Errors of the model equations under the perturbation solution of the model over states of a simulation, which represent the ergodic distribution. The errors are the same as in [`plot_solution_error`](@ref): see there for `euler_errors`, `dimensionless` and `error_type`.

The model is simulated with the solution of `algorithm`, starting from the non-stochastic steady state, and the first `warmup_iterations` periods are discarded. For each of the following `periods` states the error of every selected equation is computed. The errors are absolute values. With `dimensionless = true` an error of 0.01 is an error of 1 % (the literature often reports their logarithm to base 10).

# Arguments
- $MODEL®
# Keyword Arguments
- $PARAMETERS®
- $ALGORITHM®
- `equations` [Default: `:all`, Type: `Union{Symbol, String, Int, AbstractVector{Int}}`]: equations for which to compute the errors (see [`plot_solution_error`](@ref)). With `:all` these are the equations with expectations, or all equations with `euler_errors = false`, without those which the solution solves exactly.
- `euler_errors` [Default: `true`, Type: `Bool`]: compute the variables which the equations without expectations determine exactly, so that the whole error is in the equations with expectations. Where these equations have no solution for the shocks of the next period, the values of the solution are used.
- `dimensionless` [Default: `true`, Type: `Bool`]: errors that are free of units (the relative change of one variable with which the equation holds). With `false`, residuals of the equations.
- `error_type` [Default: `:total`, Type: `Symbol`]: `:total`, `:approximation` (the error without risk), or `:risk` (the rest of the total error).
- `periods` [Default: `1000`, Type: `Int`]: number of simulated states at which the errors are computed.
- `warmup_iterations` [Default: `500`, Type: `Int`]: number of periods simulated before the states are collected.
- `rng` [Default: `Random.default_rng()`, Type: `Random.AbstractRNG`]: random number generator for the shocks of the simulation.
- `quadrature_nodes` [Default: `:auto`, Type: `Union{Symbol, Int}`]: number of Gauss-Hermite nodes per shock for the expectation over the shocks of the next period (see [`plot_solution_error`](@ref)).
- $STEADY_STATE_FUNCTION®
- $IGNORE_OBC®
- $QME®
- $SYLVESTER®
- $LYAPUNOV®
- $TOLERANCES®
- $VERBOSE®

# Returns
- `KeyedArray` with the equations in rows and the mean, median and maximum of their errors over the states in columns. The last row, `"All"`, pools the errors of all equations in the other rows.

# Examples
```julia
using MacroModelling

@model RBC begin
    1/c[0] = β/c[1] * (α * exp(z[1]) * k[0]^(α - 1) + 1 - δ)
    c[0] + k[0] = (1 - δ) * k[-1] + q[0]
    q[0] = exp(z[0]) * k[-1]^α
    z[0] = ρ * z[-1] + std_z * eps_z[x]
end

@parameters RBC begin
    std_z = 0.01
    ρ = 0.2
    δ = 0.02
    α = 0.5
    β = 0.95
end

get_solution_error(RBC)
```
"""
@unstable function get_solution_error(𝓂::ℳ;
                                        parameters::ParameterType = nothing,
                                        algorithm::Symbol = DEFAULT_ALGORITHM,
                                        equations::Union{Symbol,String,Int,AbstractVector{Int}} = DEFAULT_EQUATION_SELECTION,
                                        euler_errors::Bool = DEFAULT_EULER_ERRORS_FLAG,
                                        dimensionless::Bool = DEFAULT_DIMENSIONLESS_FLAG,
                                        error_type::Symbol = DEFAULT_ERROR_TYPE,
                                        periods::Int = DEFAULT_SOLUTION_ERROR_PERIODS,
                                        warmup_iterations::Int = DEFAULT_SOLUTION_ERROR_WARMUP,
                                        rng::Random.AbstractRNG = Random.default_rng(),
                                        quadrature_nodes::Union{Symbol,Int} = DEFAULT_QUADRATURE_NODES,
                                        steady_state_function::SteadyStateFunctionType = missing,
                                        ignore_obc::Bool = DEFAULT_IGNORE_OBC,
                                        verbose::Bool = DEFAULT_VERBOSE,
                                        tol::Tolerances = Tolerances(),
                                        quadratic_matrix_equation_algorithm::Symbol = DEFAULT_QME_ALGORITHM,
                                        sylvester_algorithm::Union{Symbol,Vector{Symbol},Tuple{Symbol,Vararg{Symbol}}} = DEFAULT_SYLVESTER_SELECTOR(𝓂),
                                        lyapunov_algorithm::Symbol = DEFAULT_LYAPUNOV_ALGORITHM,
                                        caching::Bool = DEFAULT_CACHING,
                                        use_workspaces::Bool = DEFAULT_USE_WORKSPACES)
    @assert error_type ∈ [:total, :approximation, :risk] "Invalid error type. Choose one of: :total, :approximation, :risk"
    @assert periods > 0 && warmup_iterations >= 0 "`periods` must be positive and `warmup_iterations` non-negative."

    if !caching invalidate_cache_validity!(𝓂) end
    orig_ws = 𝓂.workspaces
    if !use_workspaces 𝓂.workspaces = fresh_workspaces(orig_ws) end

    opts = merge_calculation_options(tol = tol, verbose = verbose,
                        quadratic_matrix_equation_algorithm = quadratic_matrix_equation_algorithm,
                        sylvester_algorithm² = isa(sylvester_algorithm, Symbol) ? sylvester_algorithm : sylvester_algorithm[1],
                        sylvester_algorithm³ = (isa(sylvester_algorithm, Symbol) || length(sylvester_algorithm) < 2) ? DEFAULT_THIRD_ORDER_SYLVESTER_SELECTOR(𝓂) : sylvester_algorithm[2],
                        lyapunov_algorithm = lyapunov_algorithm)

    selected = solution_error_equations(equations, euler_errors, 𝓂)

    ignore_obc, enforce_obc = process_ignore_obc_flag(ignore_obc, 𝓂)

    solve!(𝓂, opts = opts, algorithm = algorithm, dynamics = true, parameters = parameters, steady_state_function = steady_state_function)

    states = simulated_states(𝓂, algorithm, enforce_obc, periods, warmup_iterations, rng)

    errors_of(risk) = solution_errors(𝓂, algorithm, states, euler_errors = euler_errors, dimensionless = dimensionless, risk = risk, ignore_obc = ignore_obc, quadrature_nodes = quadrature_nodes, opts = opts)[selected, :]

    errors = error_type == :total ? errors_of(true) :
                error_type == :approximation ? errors_of(false) :
                    errors_of(true) - errors_of(false)

    errors .= abs.(errors)

    complete = [!any(isnan, column) for column in eachcol(errors)]

    if !all(complete)
        @warn "The errors cannot be computed for $(count(!, complete)) of $periods states, because there is no solution or an equation cannot be evaluated. These states are left out."
    end

    errors = errors[:, complete]

    # Equations which are solved exactly say nothing about the accuracy.
    if equations == :all
        inexact = [any(>(EXACT_SOLUTION_ERROR), row) for row in eachrow(errors)]
        errors = errors[inexact, :]
        selected = selected[inexact]
    end

    statistics(sample) = isempty(sample) ? fill(NaN, 3) : [sum(sample) / length(sample), only(summarise_errors(reshape(sample, :, 1), :median)), maximum(sample)]

    table = [statistics(errors[i, :]) for i in axes(errors, 1)]
    push!(table, statistics(vec(errors)))

    if !use_workspaces 𝓂.workspaces = orig_ws end

    return KeyedArray(permutedims(reduce(hcat, table));
                        Equations = [get_dynamic_equations(𝓂)[selected]; "All"],
                        Statistics = [:Mean, :Median, :Max])
end


# States of a simulation of the solution, in the format of the state update.
@unstable function simulated_states(𝓂::ℳ,
                                    algorithm::Symbol,
                                    enforce_obc::Bool,
                                    periods::Int,
                                    warmup_iterations::Int,
                                    rng::Random.AbstractRNG)::Vector
    T = 𝓂.constants.post_model_macro

    update = if enforce_obc
        piecewise_obc_state_update(𝓂, algorithm)
    else
        state_update = first(parse_algorithm_to_state_update(algorithm, 𝓂))
        (states, shocks) -> (state_update(states, shocks), true)
    end

    state = algorithm == :pruned_second_order ? [zeros(T.nVars), zeros(T.nVars)] :
                algorithm == :pruned_third_order ? [zeros(T.nVars), zeros(T.nVars), zeros(T.nVars)] :
                    zeros(T.nVars)

    states = typeof(state)[]

    for t in 1:warmup_iterations + periods
        state, solved = update(state, randn(rng, T.nExo))

        @assert solved && all(isfinite, state_levels(state, zeros(T.nVars))) "The simulation of the model has no solution in period $t. Use a pruned algorithm."

        t > warmup_iterations && push!(states, state)
    end

    return states
end

end # @stable
