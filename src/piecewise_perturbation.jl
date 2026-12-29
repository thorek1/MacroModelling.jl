@stable default_mode = "disable" begin

# ── Piecewise perturbation solution for occasionally binding constraints ─────
#
# The method of Guerrieri and Iacoviello (2015, "OccBin") with perturbation
# policies of order 1 to 3 (port of `higher_order/piecewise.rs` and
# `higher_order/korder/regimes.rs` of the Rust version).
#
# Every constraint has two regimes. The parser writes a constraint as
# `Χ[0] = max(χˡ[0], χʳ[0])` with `Χ[0] = 0`, so that one of the two arguments is
# zero in every period. One argument is zero at the steady state (the slack
# regime, whose policy is the solution of the model). In the other regime the
# equation of the constraint reads `Χ[0] = χ[0]` with the other argument.
#
# Agents expect a sequence of regimes. After the last period in which a
# constraint binds, the policy of the model holds for ever. The policies of the
# periods before follow backwards. With the policy of the next period known,
# every order solves
#
#     M 𝐒ₖ = -Rₖ,     M = ∇₀(regime) + ∇₊ 𝐒₁′₊[:, states],
#
# with one matrix `M` and no Sylvester equation. The sequence is right if the
# expected path under these policies is on the correct side of every constraint.
#
# The other argument is not zero at the steady state. Its distance counts as one
# order and is carried by the perturbation parameter σ (the constant 1 of the
# augmented state `[states; 1; shocks]`). The σ column of 𝐒₁ and the terms of 𝐒₂
# in the states and σ, zero in the solution of a model, are not zero here.
#
# The policies contain the effect of risk under the expected regimes. They do
# not contain the risk that a constraint binds on another path.

# Distances to a bound below this times the scale of the constraint count as zero.
const PIECEWISE_OBC_TOLERANCE = 1e-10

# Policies of order 2 and 3 are truncated, so that two sequences of regimes do
# not meet exactly and a short interval of states can belong to neither. The
# regimes with the smallest violation are then taken, up to this violation
# relative to the largest distance to the constraint on the path.
const PIECEWISE_OBC_LARGEST_MISFIT = 0.1

const PIECEWISE_OBC_MAX_ITERATIONS = 100

# Bytes of the policies that are kept. All are dropped when they need more.
const PIECEWISE_OBC_MEMORY = 2^28


function evaluate_model_expression(ex, values::Dict{Symbol, Float64})::Float64
    ex isa Real && return Float64(ex)
    ex isa Symbol && return values[ex]
    return Float64(getfield(@__MODULE__, ex.args[1])((evaluate_model_expression(a, values) for a in ex.args[2:end])...))
end


# Value of `v` at which `F(v) = 0`, by secant steps from `v₀`, where `F` has the
# derivative `slope`. A step is halved until `F` is closer to zero. `nothing` if
# the steps do not reach zero.
function piecewise_obc_bound(F::Function, v₀::Float64, slope::Float64)
    v = v₀
    err = F(v)

    for _ in 1:100
        abs(err) <= eps() && break

        step = -err / slope
        v⁺ = v + step
        err⁺ = F(v⁺)

        while !(isfinite(err⁺) && abs(err⁺) < abs(err)) && v⁺ != v
            step /= 2
            v⁺ = v + step
            err⁺ = v⁺ == v ? err : F(v⁺)
        end

        v⁺ == v && break

        slope = (err⁺ - err) / (v⁺ - v)
        v, err = v⁺, err⁺
    end

    return abs(err) <= 1e-12 * (1 + abs(v₀)) ? v : nothing
end


# Full pair columns `(a - 1) * m + b` of a matrix on packed pairs.
function unpack_pair_columns(Y::AbstractMatrix, m::Int)
    return Y[:, [packed2(a, b) for a in 1:m for b in 1:m]]
end


# Powers of the augmented state that a policy reads: one column for the unpruned
# system, one column per order for the components of a pruned state.
function piecewise_obc_powers(states::Vector{Vector{Float64}}, shocks::Vector{Float64}, order::Int)
    pruned = length(states) > 1
    m = length(states[1]) + 1 + length(shocks)

    A = zeros(m, length(states))
    A[:, 1] = [states[1]; 1.0; shocks]
    for c in 2:length(states)
        A[1:length(states[c]), c] = states[c]
    end

    Q = zeros(order > 1 ? m * (m + 1) ÷ 2 : 0, length(states))
    C = zeros(order > 2 ? packed3_length(m) : 0, length(states))

    if order > 1
        Q[:, pruned ? 2 : 1] = compressed_kron²_power(A[:, 1]) / 2
    end

    if order > 2
        if pruned
            Q[:, 3] = compressed_kron²(A[:, 1], A[:, 2])
        end
        C[:, pruned ? 3 : 1] = compressed_kron³_power(A[:, 1]) / 6
    end

    return A, Q, C
end

function evaluate_policy(𝐒::NTuple{3, Matrix{Float64}}, powers::NTuple{3, Matrix{Float64}})
    Y = 𝐒[1] * powers[1]

    for k in 2:3
        if size(𝐒[k], 2) > 0
            ℒ.mul!(Y, 𝐒[k], powers[k], 1, 1) # Y = 𝐒ₖ * powersₖ + Y
        end
    end

    return Y
end


function PiecewiseObcPolicy(sol::PiecewiseObcSolution, 𝐒::NTuple{3, Matrix{Float64}})
    # Rows of the expected path: the states, the distance to every constraint
    # where it binds and where it is slack. The path has no shocks, and the
    # columns without shocks come first in the packed layouts.
    m = length(sol.state_rows) + 1
    widths = (m, sol.order > 1 ? m * (m + 1) ÷ 2 : 0, sol.order > 2 ? packed3_length(m) : 0)

    path = map(𝐒, widths) do 𝐒ₖ, width
        P = 𝐒ₖ[:, 1:width]
        [P[sol.state_rows, :]
         reduce(vcat, [c.sign * P[c.active:c.active, :] for c in sol.constraints])
         reduce(vcat, [c.slack_slope * P[c.slack_row:c.slack_row, :] for c in sol.constraints])]
    end

    return PiecewiseObcPolicy(𝐒, path, Dict{UInt64, PiecewiseObcPolicy}())
end


"""
    piecewise_obc_solution(𝓂, order; linear)

Set up the piecewise perturbation solution of order `order` from the cached
derivatives and perturbation solutions of `𝓂` at the current parameters.
`linear` is the solution of order 1, which gives the first guess of the regimes.
"""
function piecewise_obc_solution(𝓂::ℳ, order::Int; linear::Union{Nothing, PiecewiseObcSolution} = nothing)
    T = 𝓂.constants.post_model_macro
    SS_and_pars = 𝓂.caches.non_stochastic_steady_state
    parameters = 𝓂.parameter_values

    n₊, n, n₋, nₑ = T.nFuture_not_past_and_mixed, T.nVars, T.nPast_not_future_and_mixed, T.nExo
    σ = n₋ + 1

    # The anticipated constraint shocks and the variables that carry them are
    # always zero here. They leave the system.
    is_obc_shock = x -> startswith(string(x), "ϵᵒᵇᶜ")

    vars = findall(!is_obc_shock, T.var)
    exos = findall(!is_obc_shock, T.exo)
    past = findall(!is_obc_shock, T.past_not_future_and_mixed)

    @assert !any(is_obc_shock, T.future_not_past_and_mixed) "The constraint shocks cannot enter with a lead."

    row_of = zeros(Int, n)
    row_of[vars] = eachindex(vars)

    lead_rows = row_of[T.future_not_past_and_mixed_idx]
    state_rows = row_of[T.past_not_future_and_mixed_idx[past]]

    # Arguments of the equations: [leads; present; lags; shocks]
    arguments = [1:n₊; n₊ .+ vars; n₊ + n .+ past; n₊ + n + n₋ .+ exos]

    ∇₁ = calculate_jacobian(parameters, SS_and_pars, 𝓂.caches, 𝓂.functions.jacobian, 𝓂.workspaces)

    eqs = findall(vec(any(!iszero, ∇₁[:, arguments], dims = 2)))

    @assert length(eqs) == length(vars) "The equations of the occasionally binding constraints cannot be separated from those of the constraint shocks."

    # Reduced columns: [states; σ; shocks]
    columns = [past; σ; σ .+ exos]
    m, ns = length(columns), length(past)
    pairs = [packed2(columns[a], columns[b]) for a in 1:m for b in 1:a]

    𝐒₁ = 𝓂.caches.first_order_solution_matrix
    root = (Matrix{Float64}([𝐒₁[vars, past] zeros(length(vars)) 𝐒₁[vars, n₋ .+ exos]]),
            order > 1 ? Matrix{Float64}(𝓂.caches.second_order_solution[vars, pairs]) : zeros(length(vars), 0),
            order > 2 ? Matrix{Float64}(𝓂.caches.third_order_solution[vars, [packed3(columns[a], columns[b], columns[c]) for a in 1:m for b in 1:a for c in 1:b]]) : zeros(length(vars), 0))

    N = length(arguments)

    ∇₂ = if order > 1
        H = calculate_hessian(parameters, SS_and_pars, 𝓂.caches, 𝓂.functions.hessian, 𝓂.workspaces)
        H[eqs, [packed2(arguments[a], arguments[b]) for a in 1:N for b in 1:a]]
    else
        spzeros(length(eqs), 0)
    end

    ∇₃ = if order > 2
        D = calculate_third_order_derivatives(parameters, SS_and_pars, 𝓂.caches, 𝓂.functions.third_order_derivatives, 𝓂.workspaces)
        D[eqs, [packed3(arguments[a], arguments[b], arguments[c]) for a in 1:N for b in 1:a for c in 1:b]]
    else
        spzeros(length(eqs), 0)
    end

    J = ∇₁[eqs, arguments]
    present = n₊ .+ eachindex(vars)

    ∇₋ₑ = zeros(length(eqs), m)
    ∇₋ₑ[:, 1:ns] = J[:, n₊ + length(vars) .+ (1:ns)]
    ∇₋ₑ[:, ns + 2:end] = J[:, n₊ + length(vars) + ns + 1:end]

    constraints = piecewise_obc_constraints(𝓂, order, vars, row_of, eqs, J, ∇₂, ∇₃, n₊)

    sol = PiecewiseObcSolution(order,
                                vars, exos, lead_rows, state_rows,
                                Matrix{Float64}(J[:, 1:n₊]), Matrix{Float64}(J[:, present]), ∇₋ₑ,
                                ∇₂, order > 2 ? unpack_pair_columns(∇₂, N) : spzeros(length(eqs), 0), ∇₃,
                                constraints,
                                T.max_obc_horizon + 1,
                                Ref{PiecewiseObcPolicy}(),
                                linear,
                                Ref(0))

    sol.root[] = PiecewiseObcPolicy(sol, root)

    return sol
end


# The constraints of the model on the reduced system (see `PiecewiseObcConstraint`).
function piecewise_obc_constraints(𝓂::ℳ, order::Int, vars::Vector{Int}, row_of::Vector{Int}, eqs::Vector{Int},
                                    J::AbstractMatrix, ∇₂::SparseMatrixCSC, ∇₃::SparseMatrixCSC, n₊::Int)::Vector{PiecewiseObcConstraint}
    T = 𝓂.constants.post_model_macro
    SS_and_pars = 𝓂.caches.non_stochastic_steady_state
    dynamic = 𝓂.equations.dynamic

    maxima = filter(i -> check_for_minmax(dynamic[i]), eqs)
    info = 𝓂.functions.obc_constraint_info

    @assert length(maxima) == length(info) "Both arguments of an occasionally binding constraint must depend on endogenous variables."
    @assert length(info) <= 64 "The piecewise solution takes at most 64 occasionally binding constraints."

    values = Dict{Symbol, Float64}()
    for (name, value) in zip(𝓂.constants.post_complete_parameters.parameters, 𝓂.parameter_values)
        values[name] = value
    end
    for (i, name) in enumerate(𝓂.constants.post_complete_parameters.SS_and_pars_names)
        if i > T.nVars
            values[name] = SS_and_pars[i]
        end
    end
    for (i, name) in enumerate(T.var)
        values[Symbol(name, "₍₀₎")] = SS_and_pars[i]
        values[Symbol(name, "₍ₛₛ₎")] = SS_and_pars[i]
    end
    # Parameters defined by other parameters
    for definition in 𝓂.equations.calibration_no_var
        values[definition.args[1]] = evaluate_model_expression(definition.args[2], values)
    end

    return map(info) do (left, right, sign)
        # The equation `Χ[0] = max(χˡ[0], χʳ[0])`. Its derivatives take the
        # argument that holds at the steady state.
        eq = findfirst(i -> i in maxima && Symbol(T.var[left], "₍₀₎") in get_symbols(dynamic[i]), eqs)::Int
        row = J[eq, :]
        active, inactive = iszero(row[n₊ + row_of[left]]) ? (right, left) : (left, right)
        value = SS_and_pars[inactive]

        plain = PiecewiseObcConstraint(eq, row_of[only(filter(v -> v ∉ (left, right) && !iszero(row[n₊ + row_of[v]]), vars))],
                                        row_of[active], row_of[inactive], sign,
                                        sign * SS_and_pars[active],
                                        [value; zeros(order - 1)],
                                        row_of[inactive], -sign, -sign * value,
                                        1 + abs(value))

        # Where the argument is a function `F` of one present variable `v`, the
        # constraint keeps `v` at a constant. With `d` the distance of `v` to it
        # at the steady state, order `k` takes `F⁽ᵏ⁾ dᵏ / k!` in place of the
        # value of `F`. The binding regime then puts `v` on the bound at every
        # order, without truncation error.
        definition = findfirst(i -> dynamic[i] isa Expr && dynamic[i].args[2] == Symbol(T.var[inactive], "₍₀₎"), eqs)
        isnothing(definition) && return plain

        F = dynamic[eqs[definition]].args[3]
        dynamic_symbols = filter(s -> occursin(r"₍(₁|₀|₋₁|ₓ)₎$", string(s)), collect(get_symbols(F)))
        (length(dynamic_symbols) == 1 && endswith(string(only(dynamic_symbols)), "₍₀₎")) || return plain

        name = only(dynamic_symbols)
        variable = findfirst(==(Symbol(replace(string(name), "₍₀₎" => ""))), T.var)
        isnothing(variable) && return plain

        a = n₊ + row_of[variable]
        # The equation is `χ[0] - F(v[0])`.
        F′ = [-J[definition, a]]
        order > 1 && push!(F′, -∇₂[definition, packed2(a, a)])
        order > 2 && push!(F′, -∇₃[definition, packed3(a, a, a)])
        iszero(F′[1]) && return plain

        v = SS_and_pars[variable]
        bound = piecewise_obc_bound(x -> evaluate_model_expression(F, merge(values, Dict(name => x))), v, F′[1])
        isnothing(bound) && return plain

        d = bound - v

        return PiecewiseObcConstraint(plain.equation, plain.maximum, plain.active, plain.inactive, sign,
                                        plain.binding_constant,
                                        [-F′[k] * d^k / factorial(k) for k in 1:order],
                                        row_of[variable], -sign * F′[1], sign * F′[1] * d,
                                        plain.scale)
    end
end


# Adds `R[:, w]` to the coefficients of `σ² w` on packed triples (three
# placements of `w` for `w = σ`).
function add_risk_slopes!(X::Matrix{Float64}, R::Matrix{Float64}, σ::Int)
    for w in axes(R, 2)
        column = packed3(max(σ, w), σ, min(σ, w))
        X[:, column] .+= (w == σ ? 3 : 1) .* view(R, :, w)
    end

    return X
end


"""
    policy_before(sol, next, regimes)

The policy of a period in which the constraints of `regimes` (one bit each)
bind and that is followed by a period with the policy `next`; `nothing` if it is
not unique.
"""
function policy_before(sol::PiecewiseObcSolution, next::PiecewiseObcPolicy, regimes::UInt64)
    haskey(next.before, regimes) && return next.before[regimes]

    𝐒 = policy_before_coefficients(sol, next.𝐒, regimes)

    isnothing(𝐒) && return nothing

    policy = PiecewiseObcPolicy(sol, 𝐒)

    size = sum(sizeof, policy.𝐒) + sum(sizeof, policy.path)
    if sol.kept[] + size > PIECEWISE_OBC_MEMORY
        empty!(sol.root[].before)
        sol.kept[] = 0
    end
    sol.kept[] += size

    next.before[regimes] = policy

    return policy
end

function policy_before_coefficients(sol::PiecewiseObcSolution, 𝐒′::NTuple{3, Matrix{Float64}}, regimes::UInt64)
    n, m = size(𝐒′[1])
    ns = length(sol.state_rows)
    n₊ = length(sol.lead_rows)
    σ = ns + 1
    shocks = σ + 1:m
    σσ = packed2(σ, σ)
    order = sol.order
    ∇₊ = sol.∇₊

    binding = [c for (i, c) in enumerate(sol.constraints) if isodd(regimes >> (i - 1))]

    𝐒₁₊ = 𝐒′[1][sol.lead_rows, :]

    # ── First order ──
    M = copy(sol.∇₀)
    R = copy(sol.∇₋ₑ)

    for c in binding
        # Χ[0] = χ[0] with the argument that does not hold at the steady state
        M[c.equation, :] .= 0
        M[c.equation, c.maximum] = 1
        M[c.equation, c.inactive] = -1
        R[c.equation, σ] = -c.constants[1]
    end

    M[:, sol.state_rows] += ∇₊ * 𝐒₁₊[:, 1:ns]
    R[:, σ] += ∇₊ * 𝐒₁₊[:, σ]

    ws, _, solved, _ = factorize_lu!(Val(:FastLapack), M, nothing, (0, 0))

    solved || return nothing

    𝐒₁ = -solve_lu_left!(M, R, ws, nothing)

    all(isfinite, 𝐒₁) || return nothing

    order == 1 && return (𝐒₁, zeros(n, 0), zeros(n, 0))

    # Derivatives of next period's augmented state [states; σ; shocks] and of the
    # arguments [leads; present; lags; shocks] in [states; σ; shocks]
    A = zeros(m, m)
    A[1:ns, :] = 𝐒₁[sol.state_rows, :]
    A[σ, σ] = 1

    Z = [𝐒₁₊ * A
         𝐒₁
         ℒ.I(m)[[1:ns; shocks], :]]

    # Covariance of the leads due to next period's shocks
    𝐒₁₊ₑ = 𝐒₁₊[:, shocks]
    V = 𝐒₁₊ₑ * 𝐒₁₊ₑ'

    # ── Second order ──
    𝐒₂₊ = 𝐒′[2][sol.lead_rows, :]

    # Second derivatives of the leads without the response to 𝐒₂ of the period
    W = second_order_hessian_forcing(sparse(𝐒₂₊), A)
    for e in shocks
        W[:, σσ] += 𝐒₂₊[:, packed2(e, e)]
    end

    R = second_order_hessian_forcing(sol.∇₂, Z)
    ℒ.mul!(R, ∇₊, W, 1, 1) # R = ∇₊ * W + R

    risk = sigma_contractions(sol, V)
    R[:, σσ] += risk[1]

    for c in binding
        R[c.equation, σσ] -= 2 * c.constants[2]
    end

    𝐒₂ = -solve_lu_left!(M, R, ws, nothing)

    all(isfinite, 𝐒₂) || return nothing

    order == 2 && return (𝐒₁, 𝐒₂, zeros(n, 0))

    # ── Third order ──
    𝐒₃₊ = 𝐒′[3][sol.lead_rows, :]
    𝐒₂₊ᶠ = unpack_pair_columns(𝐒₂₊, m)

    A₂ = zeros(m, size(𝐒₂, 2))
    A₂[1:ns, :] = 𝐒₂[sol.state_rows, :]

    Z₂ = [W + 𝐒₁₊[:, 1:ns] * A₂[1:ns, :]
          𝐒₂
          zeros(m - 1, size(𝐒₂, 2))]

    # Leads: 𝐒₃₊ (A ⊗ A ⊗ A) + 𝐒₂₊ (A ⊗ A₂) over all placements, and risk
    Wᵗ = zeros(packed3_length(m), n₊)
    add_sym_pair_term!(Wᵗ, sparse(𝐒₂₊ᶠ), A, A₂)
    W = permutedims(Wᵗ) + packed_kron3_right(𝐒₃₊, A)

    lead_risk = zeros(n₊, m)
    for w in 1:m, e in shocks
        lead_risk[:, w] += view(𝐒₃₊, :, packed3(max(e, w), e, min(e, w)))
    end
    add_risk_slopes!(W, lead_risk * A, σ)

    Rᵗ = zeros(packed3_length(m), n)
    add_sym_pair_term!(Rᵗ, sol.∇₂ᶠ, Z, Z₂)
    add_kron3_term!(Rᵗ, sol.∇₃, Z)
    R = permutedims(Rᵗ)
    ℒ.mul!(R, ∇₊, W, 1, 1) # R = ∇₊ * W + R

    # Slopes of the risk term: ∇₃ (V ⊗ Z) + 2 ∇₂ (𝐒₁₊ₑ ⊗ ∂𝐒₁₊ₑ)
    slopes = risk[2] * Z
    ∂V = zeros(n₊ * n₊, m)
    for (i, e) in enumerate(shocks)
        ∂𝐒₁₊ₑ = 𝐒₂₊ᶠ[:, (e - 1) * m .+ (1:m)] * A
        for w in 1:m, b in 1:n₊, a in 1:n₊
            ∂V[(b - 1) * n₊ + a, w] += 𝐒₁₊ₑ[b, i] * ∂𝐒₁₊ₑ[a, w]
        end
    end
    N = size(Z, 1)
    slopes += 2 * sol.∇₂ᶠ[:, [(b - 1) * N + a for b in 1:n₊ for a in 1:n₊]] * ∂V
    add_risk_slopes!(R, slopes, σ)

    for c in binding
        R[c.equation, packed3(σ, σ, σ)] -= 6 * c.constants[3]
    end

    𝐒₃ = -solve_lu_left!(M, R, ws, nothing)

    all(isfinite, 𝐒₃) || return nothing

    return (𝐒₁, 𝐒₂, 𝐒₃)
end


# ∇₂ and ∇₃ with the covariance `V` of the leads in two of their arguments: a
# vector over the equations, and a matrix over the equations and arguments.
function sigma_contractions(sol::PiecewiseObcSolution, V::Matrix{Float64})
    n₊ = size(V, 1)
    n = size(sol.∇₂, 1)
    N = n₊ + n + length(sol.state_rows) + length(sol.exos)

    level = zeros(n)
    rows, nz = SparseArrays.rowvals(sol.∇₂), SparseArrays.nonzeros(sol.∇₂)
    for a in 1:n₊, b in 1:a
        for q in SparseArrays.nzrange(sol.∇₂, packed2(a, b))
            level[rows[q]] += (a == b ? 1 : 2) * nz[q] * V[a, b]
        end
    end

    slopes = zeros(n, sol.order > 2 ? N : 0)
    if sol.order > 2
        rows, nz = SparseArrays.rowvals(sol.∇₃), SparseArrays.nonzeros(sol.∇₃)
        for w in 1:N, a in 1:n₊, b in 1:a
            i, j, k = w >= a ? (w, a, b) : w >= b ? (a, w, b) : (a, b, w)
            for q in SparseArrays.nzrange(sol.∇₃, packed3(i, j, k))
                slopes[rows[q], w] += (a == b ? 1 : 2) * nz[q] * V[a, b]
            end
        end
    end

    return level, slopes
end


"""
    piecewise_obc_step(sol, state, shocks, guess)

One period from the deviations of all variables from the non-stochastic steady
state in the period before (one vector, or one per order for a pruned state).
Returns the components of the new state on the reduced system (one column each),
the regimes that are expected from this period on, and the misfit (see
`PIECEWISE_OBC_LARGEST_MISFIT`); `nothing` if no guess of the regimes agrees with
its path. The search starts from the regimes `guess` if there are any, or from
those of the piecewise linear solution.
"""
function piecewise_obc_step(sol::PiecewiseObcSolution,
                            state::Vector{Vector{Float64}},
                            shocks::Vector{Float64},
                            guess::Union{Nothing, Vector{UInt64}})
    horizon = sol.horizon
    nc = length(sol.constraints)
    ns = length(sol.state_rows)
    past = sol.vars[sol.state_rows]

    regimes = zeros(UInt64, horizon)
    if !isnothing(guess)
        regimes[1:length(guess)] = guess
    elseif !isnothing(sol.linear)
        first_guess = piecewise_obc_step(sol.linear, [sum(state)], shocks, nothing)
        if !isnothing(first_guess)
            regimes[1:length(first_guess[2])] = first_guess[2]
        end
    end

    powers = piecewise_obc_powers([s[past] for s in state], shocks[sol.exos], sol.order)

    # At first order the regimes meet exactly.
    largest = sol.order > 1 ? PIECEWISE_OBC_LARGEST_MISFIT : 0.0

    seen = Vector{UInt64}[]
    best = nothing
    best_misfit = Inf
    # After a cycle only the last violation moves (Murty's rule, which ends
    # wherever every guess of binding periods has one solution).
    single = false

    for _ in 1:PIECEWISE_OBC_MAX_ITERATIONS
        # Backwards from the last period in which a constraint binds
        bound = something(findlast(!iszero, regimes), 0)
        policies = Vector{PiecewiseObcPolicy}(undef, bound)
        next = sol.root[]
        for t in bound:-1:1
            policy = policy_before(sol, next, regimes[t])
            isnothing(policy) && return nothing
            policies[t] = policy
            next = policy
        end

        today = evaluate_policy(next.𝐒, powers)
        X = today[sol.state_rows, :]

        wanted = copy(regimes)
        last_violation = (0, 0)
        wrong = zeros(nc)
        largest_distance = [abs(c.slack_constant) for c in sol.constraints]

        for t in 1:horizon
            distances = zeros(0)
            if t > 1
                policy = t <= bound ? policies[t] : sol.root[]
                Y = evaluate_policy(policy.path, piecewise_obc_powers([X[:, c] for c in axes(X, 2)], Float64[], sol.order))
                X = Y[1:ns, :]
                distances = vec(sum(Y[ns + 1:end, :], dims = 2))
            end

            for (i, c) in enumerate(sol.constraints)
                binds = isodd(regimes[t] >> (i - 1))

                distance = if binds
                    c.binding_constant + (t > 1 ? distances[i] : c.sign * sum(view(today, c.active, :)))
                else
                    c.slack_constant + (t > 1 ? distances[nc + i] : c.slack_slope * sum(view(today, c.slack_row, :)))
                end

                # The expected path diverges.
                isfinite(distance) || return nothing

                largest_distance[i] = max(largest_distance[i], abs(distance))

                if binds ? distance > PIECEWISE_OBC_TOLERANCE * c.scale : distance < -PIECEWISE_OBC_TOLERANCE * c.scale
                    wanted[t] ⊻= UInt64(1) << (i - 1)
                    last_violation = (t, i)
                    wrong[i] = max(wrong[i], abs(distance))
                end
            end
        end

        misfit = maximum(i -> wrong[i] > 0 ? wrong[i] / largest_distance[i] : 0.0, 1:nc)

        if misfit < best_misfit
            best = (today, regimes[1:bound])
            best_misfit = misfit
        end

        last_violation == (0, 0) && break

        t, i = last_violation

        push!(seen, copy(regimes))

        if single
            regimes[t] ⊻= UInt64(1) << (i - 1)
        else
            regimes = wanted
        end

        if regimes in seen
            (single || best_misfit <= largest) && break

            single = true
            # The same guess again, with one change
            regimes = copy(seen[end])
            regimes[t] ⊻= UInt64(1) << (i - 1)
        end
    end

    best_misfit <= largest || return nothing

    return best[1], best[2], best_misfit
end


# Cached piecewise solution for the current parameters.
function get_piecewise_obc_solution!(𝓂::ℳ, algorithm::Symbol)::PiecewiseObcSolution
    order = algorithm == :first_order ? 1 : algorithm ∈ (:second_order, :pruned_second_order) ? 2 : 3
    solutions = 𝓂.caches.piecewise_obc_solutions

    if !cache_valid_for_parameters(𝓂.caches.valid_for.piecewise_obc_solutions, 𝓂.parameter_values)
        empty!(solutions)
        𝓂.caches.valid_for.piecewise_obc_solutions = copy(𝓂.parameter_values)
    end

    for k in unique((1, order))
        if !haskey(solutions, k)
            solutions[k] = piecewise_obc_solution(𝓂, k, linear = k == 1 ? nothing : solutions[1])
        end
    end

    return solutions[order]
end


"""
    piecewise_obc_state_update(𝓂, algorithm)

State update with the occasionally binding constraints enforced by the piecewise
perturbation solution. The function takes the same arguments and returns the same
values as `obc_state_update`; the constraint shocks stay at zero.
"""
function piecewise_obc_state_update(𝓂::ℳ, algorithm::Symbol)
    sol = get_piecewise_obc_solution!(𝓂, algorithm)
    nVars = 𝓂.constants.post_model_macro.nVars

    # The last state and the regimes that are expected after it. Without a new
    # shock the expected path goes on.
    last_state = Ref{Any}(nothing)
    expected = Ref(UInt64[])

    return function (present_states::S, present_shocks::Vector{Float64}, state_update) where S
        state = present_states isa Vector{Vector{Float64}} ? present_states : [present_states]

        guess = present_states === last_state[] && all(iszero, present_shocks) ? expected[] : nothing

        step = piecewise_obc_step(sol, state, present_shocks, guess)

        isnothing(step) && return present_states, present_shocks, false

        today, regimes, _ = step

        new_state = map(axes(today, 2)) do c
            component = zeros(nVars)
            component[sol.vars] = view(today, :, c)
            component
        end

        next_states = (present_states isa Vector{Vector{Float64}} ? new_state : new_state[1])::S

        last_state[] = next_states
        expected[] = regimes[2:end]

        return next_states, present_shocks, all(isfinite, today)
    end
end


end # @stable
