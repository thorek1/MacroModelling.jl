@stable default_mode = "disable" begin

# ── Errors of the model equations under a perturbation solution ──────────────
#
# A perturbation solution does not solve the equations of the model exactly away
# from the steady state. With today's variables and those of the next period from
# the solution, the error of an equation is what is left of it, with the
# expectation over the shocks of the next period taken by quadrature:
#
#     E[f(xₜ₋₁, xₜ, xₜ₊₁, 0)],   xₜ = g(xₜ₋₁, 0),   xₜ₊₁ = g(xₜ, ε).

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


# Scale of every dynamic equation: the largest change of the equation when one of
# its variables changes by 100 % of its steady state, or by one unit if all of its
# variables are zero in the steady state.
function dynamic_equation_scales(𝓂::ℳ, SS_and_pars::Vector{Float64})::Vector{Float64}
    T = 𝓂.constants.post_model_macro

    ∇₁ = calculate_jacobian(𝓂.parameter_values, SS_and_pars, 𝓂.caches, 𝓂.functions.jacobian, 𝓂.workspaces)

    # Columns of the jacobian: [leads; present; lags; shocks]
    variables = [T.future_not_past_and_mixed_idx; 1:T.nVars; T.past_not_future_and_mixed_idx]

    return map(axes(∇₁, 1)) do i
        partials = abs.(∇₁[i, eachindex(variables)])
        level = maximum(partials .* abs.(SS_and_pars[variables]))
        unit = maximum(partials)

        level > 1e-8 * unit ? level : unit > 0 ? unit : 1.0
    end
end


"""
    solution_errors(𝓂, algorithm, past_states; ignore_obc, quadrature_nodes)

Errors of the dynamic equations (rows, in the order of `get_dynamic_equations`) under
the perturbation solution, for each of `past_states` (columns). The states are in the
format of the state update of `algorithm`: deviations from the non-stochastic steady
state, one vector per order for pruned solutions. There are no shocks in the present
period. The errors are absolute values relative to the scale of the equation (see
`dynamic_equation_scales`). They are `NaN` if there is no solution or an equation
cannot be evaluated. The model must be solved for `algorithm`.
"""
@unstable function solution_errors(𝓂::ℳ,
                                    algorithm::Symbol,
                                    past_states::Vector;
                                    ignore_obc::Bool = DEFAULT_IGNORE_OBC,
                                    quadrature_nodes::Union{Symbol,Int} = DEFAULT_QUADRATURE_NODES,
                                    opts::CalculationOptions = merge_calculation_options())::Matrix{Float64}
    T = 𝓂.constants.post_model_macro

    SS_and_pars = 𝓂.caches.non_stochastic_steady_state
    _, NSSS, _ = get_relevant_steady_states(𝓂, algorithm, opts = opts)

    _, enforce_obc = process_ignore_obc_flag(ignore_obc, 𝓂)

    # The state update returns the new state and whether it is a solution.
    update = if enforce_obc
        piecewise_obc_state_update(𝓂, algorithm)
    else
        state_update, _ = parse_algorithm_to_state_update(algorithm, 𝓂)
        (states, shocks) -> (state_update(states, shocks), true)
    end

    nodes, weights = normal_quadrature(T.nExo, quadrature_nodes)

    return expected_equation_errors(dynamic_equations_function(𝓂),
                                    update,
                                    past_states,
                                    [𝓂.parameter_values; SS_and_pars[T.nVars + 1:end]; NSSS],
                                    NSSS,
                                    dynamic_equation_scales(𝓂, SS_and_pars),
                                    collect.(eachcol(nodes)),
                                    weights)
end


# Levels of the variables from a state of the state update.
state_levels(state::Vector{Float64}, NSSS::Vector{Float64}) = state + NSSS
state_levels(states::Vector{Vector{Float64}}, NSSS::Vector{Float64}) = sum(states) + NSSS


@unstable function expected_equation_errors(equations!::Function,
                                            update::Function,
                                            past_states::Vector,
                                            parameters::Vector{Float64},
                                            NSSS::Vector{Float64},
                                            scales::Vector{Float64},
                                            nodes::Vector{Vector{Float64}},
                                            weights::Vector{Float64})::Matrix{Float64}
    errors = fill(NaN, length(scales), length(past_states))
    residuals = zeros(length(scales))
    expected = zeros(length(scales))
    no_shocks = zeros(length(nodes[1]))

    for (i, past_state) in enumerate(past_states)
        state, solved = update(past_state, no_shocks)
        solved || continue

        past = state_levels(past_state, NSSS)
        present = state_levels(state, NSSS)

        fill!(expected, 0.0)

        for (node, weight) in zip(nodes, weights)
            next_state, solved = update(state, node)
            solved || break

            equations!(residuals, parameters, state_levels(next_state, NSSS), present, past, no_shocks)

            # expected += weight * residuals
            ℒ.axpy!(weight, residuals, expected)
        end

        solved || continue

        errors[:, i] = abs.(expected) ./ scales
    end

    return errors
end


end # @stable
