module ForwardDiffExt

# ForwardDiff Dual number specializations for forward-mode automatic differentiation
#
# Strategy for each function:
#   1. Extract Float64 values from Dual numbers using ℱ.value.(...)
#   2. Compute the function result on Float64 values
#   3. Compute partials using implicit differentiation or chain rule
#   4. Reconstruct Dual numbers by combining values and partials

import MacroModelling
import MacroModelling:
    # Types
    ℳ, constants, workspaces, caches, CalculationOptions,
    higher_order_workspace, sylvester_workspace, lyapunov_workspace,
    SolverTolerances, AdTolerances,
    # Constructors / factories
    Higher_order_workspace, merge_calculation_options,
    # Functions being specialized
    sparse_preallocated!, solve_stochastic_steady_state_newton,
    get_NSSS_and_parameters, calculate_first_order_solution,
    calculate_jacobian, calculate_hessian, calculate_third_order_derivatives,
    jacobian_functions, hessian_functions, third_order_derivatives_functions,
    solve_quadratic_matrix_equation, solve_sylvester_equation,
    solve_lyapunov_equation, calculate_loglikelihood, calculate_loglikelihood_with_missing, primal,
    # Internal helpers
    initialise_constants!, ensure_computational_constants!,
    ensure_model_structure_constants!, ensure_first_order_constants!,
    ensure_first_order_workspace_buffers!, ensure_sylvester_krylov_buffers!,
    ensure_sylvester_doubling_buffers!, open_power_capture!, close_power_capture!, dense_solution, ensure_qme_doubling_workspace!,
    ensure_lyapunov_workspace!, evaluate_custom_steady_state_function,
    solve_nsss_wrapper, update_ss_counter!, factorize_lu!, solve_lu_left!,
    get_initial_covariance, find_shocks, normalize_presample_periods,
    compressed_kron²!, compressed_kron²_power!, compressed_kron³!,
    compressed_kron³_power!, compressed_kron², compressed_kron³,
    compressed_kron²_power, compressed_kron³_power,
    compressed_pair_hessian!, compressed_triple_hessian!,
    ensure_sss_kron_buffers!, lu_cache, solve_linear_cache!,
    # Constants
    DEFAULT_SOLVER_PARAMETERS, DEFAULT_QME_ALGORITHM

import ForwardDiff
const ℱ = ForwardDiff

import LinearAlgebra as ℒ
import SparseArrays
import SparseArrays: SparseMatrixCSC, SparseVector, AbstractSparseMatrix, sparse, sparsevec, spzeros

# ── Extend primal() for ForwardDiff.Dual ──
MacroModelling.primal(x::ℱ.Dual) = ℱ.value(x)


# ── model derivatives (Jacobian, Hessian, third-order derivatives) ──
# The generated derivative functions are only compiled for Float64. Evaluating
# them on Dual numbers would compile a second, much larger specialisation for
# every chunk size (about 15 s for the SW07 Jacobian). The partials follow from
# the chain rule with the Float64 sensitivity functions that the rrules use:
#   d∇ = ∂∇/∂parameters ⋅ dparameters + ∂∇/∂SS_and_pars ⋅ dSS_and_pars.

# Add the partials of one sensitivity matrix to D (stored entry × partial).
# `lin_rows`: the sensitivity rows are linear indices into ∇ (else its columns are).
function _fd_add_sensitivity_partials!(D::Matrix{Float64}, sens::SparseMatrixCSC{Float64, Int},
                                        P::Matrix{Float64}, lin_rows::Bool, lin_idx::Vector{Int})
    rows = SparseArrays.rowvals(sens)
    vals = SparseArrays.nonzeros(sens)
    N = size(D, 2)
    @inbounds for c in axes(sens, 2), k in SparseArrays.nzrange(sens, c)
        a = vals[k]
        iszero(a) && continue
        l, p = lin_rows ? (rows[k], c) : (c, rows[k])
        pos = searchsortedfirst(lin_idx, l)
        (pos <= length(lin_idx) && lin_idx[pos] == l) || continue
        for j in 1:N
            D[pos, j] += a * P[p, j]
        end
    end
    return D
end

# Dense sensitivity buffers are used for small models (see `prepare_sensitivity_buffer`).
function _fd_add_sensitivity_partials!(D::Matrix{Float64}, sens::Matrix{Float64},
                                        P::Matrix{Float64}, lin_rows::Bool, lin_idx::Vector{Int})
    N = size(D, 2)
    @inbounds for c in axes(sens, 2), r in axes(sens, 1)
        a = sens[r, c]
        iszero(a) && continue
        l, q = lin_rows ? (r, c) : (c, r)
        pos = searchsortedfirst(lin_idx, l)
        (pos <= length(lin_idx) && lin_idx[pos] == l) || continue
        for j in 1:N
            D[pos, j] += a * P[q, j]
        end
    end
    return D
end

# Linear indices of the entries that the generated function writes.
_fd_written_linear_indices(buffer::SparseMatrixCSC) = Int[(j - 1) * size(buffer, 1) + SparseArrays.rowvals(buffer)[k] for j in axes(buffer, 2) for k in SparseArrays.nzrange(buffer, j)]
_fd_written_linear_indices(buffer::AbstractMatrix) = collect(1:length(buffer))

function _fd_partials_matrix(x::Vector{ℱ.Dual{Z,Float64,N}}) where {Z,N}
    P = Matrix{Float64}(undef, length(x), N)
    @inbounds for i in eachindex(x), j in 1:N
        P[i, j] = ℱ.partials(x[i], j)
    end
    return P
end

function _fd_derivative_duals(f, f_parameters, f_SS_and_pars, buffer, parameters_buffer, SS_and_pars_buffer,
                              lin_rows::Bool,
                              parameters::Vector{ℱ.Dual{Z,Float64,N}},
                              SS_and_pars::Vector{ℱ.Dual{Z,Float64,N}}) where {Z,N}
    pv = ℱ.value.(parameters)
    sv = ℱ.value.(SS_and_pars)
    vals = copy(buffer)
    f(vals, pv, sv)
    f_parameters(parameters_buffer, pv, sv)
    f_SS_and_pars(SS_and_pars_buffer, pv, sv)
    lin_idx = _fd_written_linear_indices(vals)
    D = zeros(length(lin_idx), N)
    _fd_add_sensitivity_partials!(D, parameters_buffer, _fd_partials_matrix(parameters), lin_rows, lin_idx)
    _fd_add_sensitivity_partials!(D, SS_and_pars_buffer, _fd_partials_matrix(SS_and_pars), lin_rows, lin_idx)
    DT = ℱ.Dual{Z,Float64,N}
    if vals isa SparseMatrixCSC
        nz = SparseArrays.nonzeros(vals)
        out_nz = DT[DT(nz[k], ℱ.Partials(ntuple(j -> D[k, j], Val(N)))) for k in eachindex(nz)]
        return SparseMatrixCSC(size(vals, 1), size(vals, 2), copy(vals.colptr), copy(SparseArrays.rowvals(vals)), out_nz)
    else
        out = Matrix{DT}(undef, size(vals))
        @inbounds for k in eachindex(vals)
            out[k] = DT(vals[k], ℱ.Partials(ntuple(j -> D[k, j], Val(N))))
        end
        return out
    end
end

function MacroModelling.calculate_jacobian(parameters::Vector{ℱ.Dual{Z,Float64,N}},
                                            SS_and_pars::Vector{ℱ.Dual{Z,Float64,N}},
                                            caches_obj::caches,
                                            jacobian_funcs::jacobian_functions,
                                            workspaces::workspaces;
                                            caching::Bool = true)::Matrix{ℱ.Dual{Z,Float64,N}} where {Z,N}
    return _fd_derivative_duals(jacobian_funcs.f, jacobian_funcs.f_parameters, jacobian_funcs.f_SS_and_pars,
                                caches_obj.jacobian, caches_obj.jacobian_parameters, caches_obj.jacobian_SS_and_pars,
                                false, parameters, SS_and_pars)
end

function MacroModelling.calculate_hessian(parameters::Vector{ℱ.Dual{Z,Float64,N}},
                                           SS_and_pars::Vector{ℱ.Dual{Z,Float64,N}},
                                           caches_obj::caches,
                                           hessian_funcs::hessian_functions,
                                           workspaces::workspaces;
                                           caching::Bool = true)::SparseMatrixCSC{ℱ.Dual{Z,Float64,N}, Int} where {Z,N}
    S = ℱ.Dual{Z,Float64,N}
    if eltype(workspaces.second_order.Ŝ) != S
        workspaces.second_order = Higher_order_workspace(S)
    end
    return _fd_derivative_duals(hessian_funcs.f, hessian_funcs.f_parameters, hessian_funcs.f_SS_and_pars,
                                caches_obj.hessian, caches_obj.hessian_parameters, caches_obj.hessian_SS_and_pars,
                                true, parameters, SS_and_pars)
end

function MacroModelling.calculate_third_order_derivatives(parameters::Vector{ℱ.Dual{Z,Float64,N}},
                                                           SS_and_pars::Vector{ℱ.Dual{Z,Float64,N}},
                                                           caches_obj::caches,
                                                           third_order_derivatives_funcs::third_order_derivatives_functions,
                                                           workspaces::workspaces;
                                                           caching::Bool = true)::SparseMatrixCSC{ℱ.Dual{Z,Float64,N}, Int} where {Z,N}
    S = ℱ.Dual{Z,Float64,N}
    if eltype(workspaces.third_order.Ŝ) != S
        workspaces.third_order = Higher_order_workspace(S)
    end
    return _fd_derivative_duals(third_order_derivatives_funcs.f, third_order_derivatives_funcs.f_parameters, third_order_derivatives_funcs.f_SS_and_pars,
                                caches_obj.third_order_derivatives, caches_obj.third_order_derivatives_parameters, caches_obj.third_order_derivatives_SS_and_pars,
                                true, parameters, SS_and_pars)
end


# ── state-block Schur solve at second and third order ──
# X = A X B(s) + C with A = Ā E₊ᵀ. The values use the Float64 Schur solver;
# each partial dX solves the same equation with the right side
#   dC + dĀ Z + Ā X₊ dB,   Z = X₊ B(s),
# on the same Schur forms, so B is never formed.
function MacroModelling.schur_perturbation_solve_dual(::Val{O}, Ā::AbstractMatrix{ℱ.Dual{Z,Float64,N}},
                                    s::AbstractMatrix, C::AbstractMatrix{ℱ.Dual{Z,Float64,N}},
                                    i₊::AbstractVector{Int}, n₋::Int, nₑ::Int;
                                    tol::Float64 = 1e-10, stein_algorithm::Symbol = :schur) where {O,Z,N}
    Āv = Matrix{Float64}(ℱ.value.(Ā))
    Cv = Matrix{Float64}(ℱ.value.(C))
    sv = Matrix{Float64}(ℱ.value.(s))
    nₑ₋ = n₋ + 1 + nₑ
    SE = [collect(1:n₋); collect(n₋ + 2:nₑ₋)]
    # Schur forms are computed once and reused for every partial. If a
    # non-Schur inner solver fails on the values, all partials use the Schur
    # kernel too.
    alg = stein_algorithm
    red = MacroModelling.stein_reduction(Āv[i₊, :], sv[1:n₋, 1:n₋], alg)
    solve(R) = O == 2 ?
        MacroModelling.second_order_schur_solve_inner(Āv, sv, R, i₊, n₋, nₑ, tol = tol, stein_algorithm = alg, reduction = red) :
        MacroModelling.third_order_schur_solve_inner(Āv, sv, R, i₊, n₋, nₑ, tol = tol, stein_algorithm = alg, reduction = red)

    Xv, ok, Zv = solve(Cv)
    if !ok && !MacroModelling.uses_schur_forms(alg)
        alg = :schur
        red = MacroModelling.stein_reduction(Āv[i₊, :], sv[1:n₋, 1:n₋], alg)
        Xv, ok, Zv = solve(Cv)
    end
    ok || return C, false

    X₊ = Xv[i₊, :]
    G = sv[1:n₋, SE]
    s_dual = eltype(s) <: ℱ.Dual
    dX = Vector{Matrix{Float64}}(undef, N)
    for k in 1:N
        R = Matrix{Float64}(ℱ.partials.(C, k))
        dĀ = Matrix{Float64}(ℱ.partials.(Ā, k))
        any(!iszero, dĀ) && ℒ.mul!(R, dĀ, Zv, 1.0, 1.0)
        if s_dual
            dG = Matrix{Float64}(ℱ.partials.(s[1:n₋, SE], k))
            if any(!iszero, dG)
                dZ = O == 2 ? MacroModelling.second_order_schur_dZ(X₊, G, dG, n₋, nₑ) :
                              MacroModelling.third_order_schur_dZ(X₊, G, dG, n₋, nₑ)
                ℒ.mul!(R, Āv, dZ, 1.0, 1.0)
            end
        end
        dXk, okk, _ = solve(R)
        okk || return C, false
        dX[k] = dXk
    end

    X = Matrix{ℱ.Dual{Z,Float64,N}}(undef, size(Xv))
    @inbounds for idx in eachindex(Xv)
        X[idx] = ℱ.Dual{Z,Float64,N}(Xv[idx], ℱ.Partials(ntuple(k -> dX[k][idx], Val(N))))
    end
    return X, true
end


# ── structured pruned third-order covariance ──
# Values with the Float64 algorithm; each partial solves the linearised
# Sylvester equation for Σ_HG (same doubling powers) and the Lyapunov equation
# for Σ_HH (Dual method of solve_lyapunov_equation). All products use BLAS on
# values and partials.
_fd_value(M::SparseMatrixCSC{<:ℱ.Dual}) = SparseMatrixCSC(size(M, 1), size(M, 2), M.colptr, M.rowval, ℱ.value.(M.nzval))
_fd_value(M::AbstractMatrix{<:ℱ.Dual}) = Matrix{Float64}(ℱ.value.(M))
_fd_value(M::AbstractMatrix) = M
_fd_partial(M::SparseMatrixCSC{<:ℱ.Dual}, k) = SparseMatrixCSC(size(M, 1), size(M, 2), M.colptr, M.rowval, ℱ.partials.(M.nzval, k))
_fd_partial(M::AbstractMatrix{<:ℱ.Dual}, k) = Matrix{Float64}(ℱ.partials.(M, k))
_fd_partial(M::SparseMatrixCSC, k) = spzeros(Float64, size(M)...)
_fd_partial(M::AbstractMatrix, k) = zeros(Float64, size(M))

# (v, d) pairs: value matrix and one matrix per partial
_fd_pair(M, N) = (Matrix{Float64}(_fd_value(M)), [Matrix{Float64}(_fd_partial(M, k)) for k in 1:N])
function _fd_mul(P, Q)
    v = P[1] * Q[1]
    d = [P[2][k] * Q[1] + P[1] * Q[2][k] for k in eachindex(P[2])]
    return (v, d)
end
_fd_add(P, Q) = (P[1] + Q[1], [P[2][k] + Q[2][k] for k in eachindex(P[2])])
_fd_t(P) = (Matrix(P[1]'), [Matrix(d') for d in P[2]])
function _fd_dual(::Type{ℱ.Dual{Z,Float64,N}}, v::AbstractMatrix, d) where {Z,N}
    out = Matrix{ℱ.Dual{Z,Float64,N}}(undef, size(v))
    _fd_fill!(out, axes(v, 1), axes(v, 2), v, d)
    return out
end

# out[rows, cols] .= Dual(v, d), without temporaries
function _fd_fill!(out::AbstractMatrix{ℱ.Dual{Z,Float64,N}}, rows, cols, v::AbstractMatrix{Float64},
                   d::Vector{Matrix{Float64}}) where {Z,N}
    @inbounds for (jj, j) in enumerate(cols), (ii, i) in enumerate(rows)
        out[i, j] = ℱ.Dual{Z,Float64,N}(v[ii, jj], ℱ.Partials(ntuple(k -> d[k][ii, jj], Val(N))))
    end
    return out
end

# value and partials of a product of sparse/dense factors with Float64 BLAS/sparse
# kernels: d(F₁ ⋯ F_m) = Σᵢ (F₁ ⋯ Fᵢ₋₁) dFᵢ (Fᵢ₊₁ ⋯ F_m). Prefix and suffix
# products are formed once; the partials of the outer factors are stacked so
# that one sparse product covers all N partials.
function _fd_add_sparse_block!(D::Matrix{Float64}, Y::SparseMatrixCSC{Float64}, roff::Int, coff::Int,
                               nr::Int, nc::Int)
    rv = SparseArrays.rowvals(Y)
    nz = SparseArrays.nonzeros(Y)
    @inbounds for j in (coff + 1):(coff + nc), p in SparseArrays.nzrange(Y, j)
        r = rv[p] - roff
        1 <= r <= nr && (D[r, j - coff] += nz[p])
    end
    return D
end
_fd_add_sparse_block!(D::Matrix{Float64}, Y::AbstractMatrix, roff::Int, coff::Int, nr::Int, nc::Int) =
    (D .+= view(Y, (roff + 1):(roff + nr), (coff + 1):(coff + nc)); D)

# Julia's sparse × dense kernel is slow for large dense operands; use the
# transposed dense × sparse kernel instead
_fd_mm(P::SparseMatrixCSC, Q::Matrix) = permutedims(permutedims(Q) * sparse(transpose(P)))
_fd_mm(P, Q) = P * Q

# sparse factors with many nonzeros are faster as dense BLAS operands
_fd_densify(M::SparseMatrixCSC) = SparseArrays.nnz(M) > 0.05 * length(M) ? Matrix(M) : M
_fd_densify(M) = M

function _fd_prod_pair(N::Int, factors...)
    m = length(factors)
    vals = map(F -> _fd_densify(_fd_value(F)), factors)
    pre = Vector{Any}(undef, m)
    suf = Vector{Any}(undef, m)
    for i in 2:m
        pre[i] = i == 2 ? vals[1] : _fd_mm(pre[i - 1], vals[i - 1])
    end
    for i in (m - 1):-1:1
        suf[i] = i == m - 1 ? vals[m] : _fd_mm(vals[i + 1], suf[i + 1])
    end
    v = Matrix{Float64}(_fd_mm(pre[m], vals[m]))
    nr, nc = size(v)
    d = [zeros(nr, nc) for _ in 1:N]
    for i in 1:m
        eltype(factors[i]) <: ℱ.Dual || continue
        dF = [_fd_densify(_fd_partial(factors[i], k)) for k in 1:N]
        if i == 1
            Y = _fd_mm(reduce(vcat, dF), suf[1])
            for k in 1:N
                _fd_add_sparse_block!(d[k], Y, (k - 1) * nr, 0, nr, nc)
            end
        elseif i == m
            Y = pre[m] * reduce(hcat, dF)
            for k in 1:N
                _fd_add_sparse_block!(d[k], Y, 0, (k - 1) * nc, nr, nc)
            end
        else
            # (pre dFₖ) is a cheap dense-times-sparse product; one GEMM then covers all k
            Y = _fd_mm(reduce(vcat, [Matrix{Float64}(_fd_mm(pre[i], dF[k])) for k in 1:N]), suf[i])
            for k in 1:N
                _fd_add_sparse_block!(d[k], Y, (k - 1) * nr, 0, nr, nc)
            end
        end
    end
    return (v, d)
end

function MacroModelling.solve_pruned_third_order_covariance_structured(ŝ_to_ŝ₃::AbstractMatrix{ℱ.Dual{Z,Float64,N}},
                                    ê_to_ŝ₃::AbstractMatrix, Γ₃::AbstractMatrix, Eᴸᶻ::AbstractMatrix,
                                    s_to_s₁::AbstractMatrix, Σ̂ᶻ₁::AbstractMatrix, Σ̂ᶻ₂::AbstractMatrix,
                                    n::Int,
                                    D₂::SparseMatrixCSC{Float64, Int}, L₂::SparseMatrixCSC{Float64, Int},
                                    D₃::SparseMatrixCSC{Float64, Int}, L₃::SparseMatrixCSC{Float64, Int},
                                    𝓂_workspaces::workspaces, opts::CalculationOptions;
                                    has_unit_roots::Bool = false,
                                    max_iter::Int = 100) where {Z,N}
    DT = ℱ.Dual{Z,Float64,N}
    fail = (zeros(DT, 0, 0), false)
    apply_GT = MacroModelling.apply_gaussian_transition_right
    apply_GT_dS = MacroModelling.apply_gaussian_transition_right_dS
    n₂ = size(D₂, 2)
    n₃ = size(D₃, 2)
    Nz = size(ŝ_to_ŝ₃, 1)
    Nz == 3 * n + n₂ + n^2 + n₃ || return fail

    G = vcat(1:n, (2 * n + 1):(2 * n + n₂), (Nz - n₃ + 1):Nz)
    H = vcat((n + 1):(2 * n), (2 * n + n₂ + 1):(Nz - n₃))

    S = _fd_pair(s_to_s₁, N)
    maximum(abs, ℒ.eigvals(S[1])) < 1 - 1e-8 || return fail

    d₂ = MacroModelling.single_entry_row_columns(D₂)
    l₂ = MacroModelling.single_entry_row_columns(L₂)
    d₃ = MacroModelling.single_entry_row_columns(D₃)
    l₃ = MacroModelling.single_entry_row_columns(L₃)
    (isempty(d₂) || isempty(l₂) || isempty(d₃) || isempty(l₃)) && return fail

    # Gaussian blocks: closed form, evaluated directly in Dual numbers
    Σ_GG_dual = MacroModelling.gaussian_block_covariance(Matrix{DT}(Σ̂ᶻ₁), Matrix{DT}(Σ̂ᶻ₂), n, L₂, L₃)
    Σ_GG = _fd_pair(Σ_GG_dual, N)
    Σ_GG_dual = nothing

    A = ŝ_to_ŝ₃ isa SparseMatrixCSC ? ŝ_to_ŝ₃ : sparse(ŝ_to_ŝ₃)
    A_HH = _fd_pair(A[H, H], N)
    A_HG = _fd_pair(A[H, G], N)

    # rows H of C = ê Γ êᵀ + ê Eᴸᶻ Aᵀ + A Eᴸᶻᵀ êᵀ (sparse Dual products)
    ê_H = ê_to_ŝ₃[H, :]
    êt = sparse(transpose(ê_to_ŝ₃))
    C_H = _fd_add(_fd_add(_fd_prod_pair(N, ê_H, Γ₃, êt), _fd_prod_pair(N, ê_H, Eᴸᶻ, sparse(transpose(A)))),
                  _fd_prod_pair(N, A[H, :], sparse(transpose(Eᴸᶻ)), êt))
    C_HG = (C_H[1][:, G], [d[:, G] for d in C_H[2]])
    C_HH = (C_H[1][:, H], [d[:, H] for d in C_H[2]])
    C_H = nothing

    A_HG_Σ_GG = _fd_mul(A_HG, Σ_GG)

    # values: Σ_HG by doubling, keeping the powers for the partials
    tol = opts.tol.third_order.lyapunov.atol
    Sv = S[1]
    R = apply_GT(A_HG_Σ_GG[1], Sv, n, d₂, l₂, d₃, l₃) + C_HG[1]
    X = copy(R)
    Aₖ = A_HH[1]
    Sₖ = Sv
    powers = Tuple{Matrix{Float64}, Matrix{Float64}}[]
    converged = false
    for it in 1:max_iter
        push!(powers, (Aₖ, Sₖ))
        Y = Aₖ * apply_GT(X, Sₖ, n, d₂, l₂, d₃, l₃)
        X .+= Y
        if ℒ.norm(Y) <= max(tol, eps()) * ℒ.norm(X)
            converged = true
            break
        end
        Aₖ = Aₖ * Aₖ
        Sₖ = Sₖ * Sₖ
    end
    converged || return fail

    # partials: dX = A_HH dX A_GGᵀ + R̃ₖ
    XA = apply_GT(X, Sv, n, d₂, l₂, d₃, l₃)
    dX = Vector{Matrix{Float64}}(undef, N)
    for k in 1:N
        dS = S[2][k]
        Rk = apply_GT(A_HG_Σ_GG[2][k], Sv, n, d₂, l₂, d₃, l₃) + C_HG[2][k]
        if any(!iszero, dS)
            Rk .+= apply_GT_dS(A_HG_Σ_GG[1], Sv, dS, n, d₂, l₂, d₃, l₃)
            Rk .+= A_HH[1] * apply_GT_dS(X, Sv, dS, n, d₂, l₂, d₃, l₃)
        end
        ℒ.mul!(Rk, A_HH[2][k], XA, 1.0, 1.0)
        Xk = copy(Rk)
        ok = false
        j = 0
        while j < max_iter
            j += 1
            if j > length(powers)
                Aₗ, Sₗ = powers[end]
                push!(powers, (Aₗ * Aₗ, Sₗ * Sₗ))
            end
            Aⱼ, Sⱼ = powers[j]
            Y = Aⱼ * apply_GT(Xk, Sⱼ, n, d₂, l₂, d₃, l₃)
            Xk .+= Y
            if ℒ.norm(Y) <= max(tol, eps()) * max(ℒ.norm(Xk), ℒ.norm(X))
                ok = true
                break
            end
        end
        ok || return fail
        dX[k] = Xk
    end
    Σ_HG = (X, dX)

    tmp = _fd_mul(_fd_mul(A_HH, Σ_HG), _fd_t(A_HG))
    C̃ = _fd_add(_fd_add(C_HH, _fd_mul(A_HG_Σ_GG, _fd_t(A_HG))), _fd_add(tmp, _fd_t(tmp)))
    C̃ = ((C̃[1] + C̃[1]') / 2, [(d + d') / 2 for d in C̃[2]])

    lyap_ws = MacroModelling.ensure_lyapunov_workspace!(𝓂_workspaces, length(H), :block)
    Σ_HH, info = MacroModelling.solve_lyapunov_equation(_fd_dual(DT, A_HH...), _fd_dual(DT, C̃...), lyap_ws,
                                         lyapunov_algorithm = opts.lyapunov_algorithm,
                                         tol = opts.tol.third_order.lyapunov,
                                         verbose = opts.verbose,
                                         has_unit_roots = has_unit_roots)
    info || return fail

    Σᶻ₃ = Matrix{DT}(undef, Nz, Nz)
    _fd_fill!(Σᶻ₃, G, G, Σ_GG...)
    _fd_fill!(Σᶻ₃, H, G, Σ_HG...)
    _fd_fill!(Σᶻ₃, G, H, _fd_t(Σ_HG)...)
    Σᶻ₃[H, H] = Σ_HH
    return Σᶻ₃, true
end


# ── sparse_preallocated! ──

function MacroModelling.sparse_preallocated!(Ŝ::Matrix{ℱ.Dual{Z,S,N}}; ℂ::higher_order_workspace = Higher_order_workspace()) where {Z,S,N}
    sparse(Ŝ)
end


# ── solve_stochastic_steady_state_newton (2nd order) ──

function MacroModelling.solve_stochastic_steady_state_newton(::Val{:second_order}, 
                                              𝐒₁::Matrix{ℱ.Dual{Z,S,N}}, 
                                              𝐒₂::AbstractSparseMatrix{ℱ.Dual{Z,S,N}}, 
                                              x::Vector{ℱ.Dual{Z,S,N}},
                                              𝓂::ℳ;
                                              tol::AbstractFloat = 1e-14)::Tuple{Vector{ℱ.Dual{Z,S,N}}, Bool} where {Z,S,N}

    𝐒₁̂ = ℱ.value.(𝐒₁)
    𝐒₂̂ = ℱ.value.(𝐒₂)
    x̂ = ℱ.value.(x)
    
    # Get cached computational constants
    constants = initialise_constants!(𝓂)
    so = constants.second_order
    cc = ensure_computational_constants!(constants)
    ℂ = 𝓂.workspaces.second_order
    T = constants.post_model_macro
    I_nPast = T.I_nPast

    nPast = length(x̂)
    n_state_aug = nPast + 1
    n_state_pair = n_state_aug * (n_state_aug + 1) ÷ 2
    # Pre-sliced by the caller (see the primal method in
    # `steady_state/stochastic_steady_state.jl`).
    A = 𝐒₁̂
    B = 𝐒₂̂
    B̂ = B
 
    # Allocate or reuse workspace for partials and SSS kron buffers.
    # NOTE: when this overload is called from a higher-level ForwardDiff path,
    # `ℂ` may have been mutated to a `Dual`-typed workspace by the upstream
    # perturbation solver. Since the SSS Newton iter here is intentionally
    # carried out on the primal (`S`) values only, we allocate fresh `S`-typed
    # local buffers whenever the cached ones are not `S`-typed.
    ensure_sss_kron_buffers!(ℂ, nPast; third_order=false)
    if size(ℂ.∂x_second_order) != (nPast, N) || eltype(ℂ.∂x_second_order) !== S
        ℂ.∂x_second_order = zeros(S, nPast, N)
    else
        fill!(ℂ.∂x_second_order, zero(S))
    end
    ∂x̄ = ℂ.∂x_second_order
    n_aug = nPast + 1
    n_aug2 = n_aug * (n_aug + 1) ÷ 2
    if eltype(ℂ.x_aug_buf) === S && length(ℂ.kron_x_aug_xx) == n_aug2 && size(ℂ.kron_x_aug_I) == (n_aug2, nPast)
        x_aug = ℂ.x_aug_buf
        kron_x_aug = ℂ.kron_x_aug_xx
        kron_x_aug_I = ℂ.kron_x_aug_I
    else
        x_aug = zeros(S, n_aug)
        kron_x_aug = zeros(S, n_aug2)
        kron_x_aug_I = zeros(S, n_aug2, nPast)
    end
    state_identity = @view cc.I_state_vol[:, 1:nPast]
    x_aug[end] = one(S)

    max_iters = 100
    for i in 1:max_iters
        copyto!(x_aug, 1, x̂, 1, nPast)
        compressed_kron²!(kron_x_aug_I, x_aug, state_identity)
        ∂x = (A + B * kron_x_aug_I - I_nPast)

        compressed_kron²_power!(kron_x_aug, x_aug)
        Δx = A * x̂ + B̂ * kron_x_aug / 2 - x̂
        ∂x_lu = ℒ.lu(∂x, check = false)
        ℒ.issuccess(∂x_lu) || break
        Δx = ∂x_lu \ Δx

        if i > 5 && isapprox(A * x̂ + B̂ * kron_x_aug / 2, x̂, rtol = tol)
            break
        end
        
        ℒ.axpy!(-1, Δx, x̂)
    end

    copyto!(x_aug, 1, x̂, 1, nPast)
    compressed_kron²_power!(kron_x_aug, x_aug)
    compressed_kron²!(kron_x_aug_I, x_aug, state_identity)
    solved = isapprox(A * x̂ + B̂ * kron_x_aug / 2, x̂, rtol = tol)

    if solved
        TMP = A + B * kron_x_aug_I - I_nPast
        for i in 1:N
            ∂𝐒₁ = ℱ.partials.(𝐒₁, i)
            ∂𝐒₂ = ℱ.partials.(𝐒₂, i)

            ∂A = ∂𝐒₁
            ∂B̂ = ∂𝐒₂

            tmp = ∂A * x̂ + ∂B̂ * kron_x_aug / 2

            ∂x̄[:,i] = -TMP \ tmp
        end
    end
    
    return reshape(map(x̂, eachrow(∂x̄)) do v, p
        ℱ.Dual{Z}(v, p...) # Z is the tag
    end, size(x̂)), solved
end


# ── solve_stochastic_steady_state_newton (3rd order) ──

function MacroModelling.solve_stochastic_steady_state_newton(::Val{:third_order}, 
                                              𝐒₁::Matrix{ℱ.Dual{Z,S,N}}, 
                                              𝐒₂::AbstractSparseMatrix{ℱ.Dual{Z,S,N}}, 
                                              𝐒₃::AbstractSparseMatrix{ℱ.Dual{Z,S,N}},
                                              x::Vector{ℱ.Dual{Z,S,N}},
                                              𝓂::ℳ;
                                              tol::AbstractFloat = 1e-14)::Tuple{Vector{ℱ.Dual{Z,S,N}}, Bool} where {Z,S,N}
    𝐒₁̂ = ℱ.value.(𝐒₁)
    𝐒₂̂ = ℱ.value.(𝐒₂)
    𝐒₃̂ = ℱ.value.(𝐒₃)
    x̂ = ℱ.value.(x)
    
    # Get cached computational constants
    so = ensure_computational_constants!(𝓂.constants)
    T = 𝓂.constants.post_model_macro
    ℂ = 𝓂.workspaces.third_order
    I_nPast = T.I_nPast

    nPast = length(x̂)
    n_state_aug = nPast + 1
    n_state_pair = n_state_aug * (n_state_aug + 1) ÷ 2
    n_state_triple = n_state_aug * (n_state_aug + 1) * (n_state_aug + 2) ÷ 6
    # Pre-sliced by the caller, as at second order.
    A = 𝐒₁̂
    B = 𝐒₂̂
    B̂ = B
    C = 𝐒₃̂
    Ĉ = C

    if size(ℂ.∂x_third_order) != (nPast, N) || eltype(ℂ.∂x_third_order) !== S
        ℂ.∂x_third_order = zeros(S, nPast, N)
    else
        fill!(ℂ.∂x_third_order, zero(S))
    end
    ∂x̄ = ℂ.∂x_third_order
    n_aug = nPast + 1
    x_aug = zeros(S, n_aug)
    x_aug[end] = one(S)
    Bs = SparseMatrixCSC{Float64, Int}(B)
    Cs = SparseMatrixCSC{Float64, Int}(C)
    x_new = zeros(S, nPast)
    ∂x = zeros(S, nPast, nPast)

    max_iters = 100
    for i in 1:max_iters
        copyto!(x_aug, 1, x̂, 1, nPast)
        MacroModelling.third_order_sss_map!(x_new, ∂x, A, Bs, Cs, x_aug, nPast)

        if i > 5 && isapprox(x_new, x̂, rtol = tol)
            break
        end

        ∂x_lu = ℒ.lu(∂x, check = false)
        ℒ.issuccess(∂x_lu) || break
        Δx = ∂x_lu \ (x_new - x̂)

        ℒ.axpy!(-1, Δx, x̂)
    end

    copyto!(x_aug, 1, x̂, 1, nPast)
    kron_x_aug = MacroModelling.compressed_kron²_power(x_aug)
    kron_x_kron = MacroModelling.compressed_kron³_power(x_aug)
    MacroModelling.third_order_sss_map!(x_new, ∂x, A, Bs, Cs, x_aug, nPast)
    solved = isapprox(x_new, x̂, rtol = tol)

    if solved
        TMP = ∂x
        for i in 1:N
            ∂𝐒₁ = ℱ.partials.(𝐒₁, i)
            ∂𝐒₂ = ℱ.partials.(𝐒₂, i)
            ∂𝐒₃ = ℱ.partials.(𝐒₃, i)

            ∂A = ∂𝐒₁
            ∂B̂ = ∂𝐒₂
            ∂Ĉ = ∂𝐒₃

            tmp = ∂A * x̂ + ∂B̂ * kron_x_aug / 2 + ∂Ĉ * kron_x_kron / 6

            ∂x̄[:,i] = -TMP \ tmp
        end
    end
    
    return reshape(map(x̂, eachrow(∂x̄)) do v, p
        ℱ.Dual{Z}(v, p...) # Z is the tag
    end, size(x̂)), solved
end


# ── get_NSSS_and_parameters ──

function MacroModelling.get_NSSS_and_parameters(𝓂::ℳ, 
                                parameter_values_dual::Vector{ℱ.Dual{Z,S,N}}; 
                                opts::CalculationOptions = merge_calculation_options(),
                                cold_start::Bool = false,
                                estimation::Bool = false,
                                caching::Bool = true)::Tuple{Vector{ℱ.Dual{Z,S,N}}, Tuple{S, Int}} where {Z, S <: AbstractFloat, N}
    parameter_values = ℱ.value.(parameter_values_dual)
    ensure_model_structure_constants!(𝓂.constants, 𝓂.equations.calibration_parameters)
    ms = 𝓂.constants.post_complete_parameters
    T = 𝓂.constants.post_model_macro
    qme_ws = 𝓂.workspaces.first_order

    if 𝓂.functions.NSSS_custom isa Function
        vars_in_ss_equations = ms.vars_in_ss_equations
        expected_length = length(vars_in_ss_equations) + length(𝓂.equations.calibration_parameters)

        SS_and_pars_tmp = evaluate_custom_steady_state_function(
            𝓂,
            parameter_values,
            expected_length,
            length(𝓂.constants.post_complete_parameters.parameters),
        )

        residual = 𝓂.workspaces.nsss_solver.check_residual
        fill!(residual, 0.0)
        
        𝓂.functions.NSSS_check(residual, parameter_values, SS_and_pars_tmp)
        
        solution_error = ℒ.norm(residual)

        iters = 0

        X = ms.custom_ss_expand_matrix
        SS_and_pars = X * SS_and_pars_tmp
    else
        fastest_idx = 𝓂.constants.post_complete_parameters.nsss_fastest_solver_parameter_idx
        preferred_solver_parameter_idx = fastest_idx < 1 || fastest_idx > length(DEFAULT_SOLVER_PARAMETERS) ? 1 : fastest_idx
        SS_and_pars, (solution_error, iters) = solve_nsss_wrapper(parameter_values, 𝓂, opts.tol, opts.verbose, cold_start, DEFAULT_SOLVER_PARAMETERS, preferred_solver_parameter_idx = preferred_solver_parameter_idx)
    end
    
    # Allocate or reuse workspace for partials
    if size(qme_ws.∂SS_and_pars) != (length(SS_and_pars), N)
        qme_ws.∂SS_and_pars = zeros(S, length(SS_and_pars), N)
    else
        fill!(qme_ws.∂SS_and_pars, zero(S))
    end
    ∂SS_and_pars = qme_ws.∂SS_and_pars

    if solution_error > opts.tol.nsss.acceptance_tol || isnan(solution_error)
        if opts.verbose println("Failed to find NSSS") end

        # Update failed counter
        update_ss_counter!(𝓂.counters, false, estimation = estimation)

        solution_error = S(10.0)
    else
        # Update success counter
        update_ss_counter!(𝓂.counters, true, estimation = estimation)

        custom_ss_expand_matrix = ms.custom_ss_expand_matrix
        

        ∂ = parameter_values
        C = SS_and_pars[ms.SS_and_pars_no_exo_idx]

        if eltype(𝓂.caches.NSSS_∂equations_∂parameters) != eltype(parameter_values)
            if 𝓂.caches.NSSS_∂equations_∂parameters isa SparseMatrixCSC
                jac_cache = similar(𝓂.caches.NSSS_∂equations_∂parameters, eltype(parameter_values))
                jac_cache.nzval .= 0
            else
                jac_cache = zeros(eltype(parameter_values), size(𝓂.caches.NSSS_∂equations_∂parameters))
            end
        else
            jac_cache = 𝓂.caches.NSSS_∂equations_∂parameters
            if jac_cache isa SparseMatrixCSC
                jac_cache.nzval .= 0
            else
                fill!(jac_cache, zero(eltype(jac_cache)))
            end
        end

        𝓂.functions.NSSS_∂equations_∂parameters(jac_cache, ∂, C)

        ∂SS_equations_∂parameters = jac_cache

        
        if eltype(𝓂.caches.NSSS_∂equations_∂SS_and_pars) != eltype(parameter_values)
            if 𝓂.caches.NSSS_∂equations_∂SS_and_pars isa SparseMatrixCSC
                jac_cache = similar(𝓂.caches.NSSS_∂equations_∂SS_and_pars, eltype(SS_and_pars))
                jac_cache.nzval .= 0
            else
                jac_cache = zeros(eltype(SS_and_pars), size(𝓂.caches.NSSS_∂equations_∂SS_and_pars))
            end
        else
            jac_cache = 𝓂.caches.NSSS_∂equations_∂SS_and_pars
            if jac_cache isa SparseMatrixCSC
                jac_cache.nzval .= 0
            else
                fill!(jac_cache, zero(eltype(jac_cache)))
            end
        end

        𝓂.functions.NSSS_∂equations_∂SS_and_pars(jac_cache, ∂, C)

        ∂SS_equations_∂SS_and_pars = jac_cache

        if ∂SS_equations_∂SS_and_pars isa SparseMatrixCSC
            rhs_n_rows = size(∂SS_equations_∂SS_and_pars, 1)
            rhs_n_cols = size(∂SS_equations_∂parameters, 2)

            if length(qme_ws.nsss_sparse_rhs) != rhs_n_rows
                qme_ws.nsss_sparse_rhs = zeros(eltype(SS_and_pars), rhs_n_rows)
            end

            if size(qme_ws.nsss_jvp_rhs) != (rhs_n_rows, rhs_n_cols)
                qme_ws.nsss_jvp_rhs = zeros(eltype(SS_and_pars), rhs_n_rows, rhs_n_cols)
            end

            if size(qme_ws.nsss_sparse_lu_buffer.A) != (rhs_n_rows, rhs_n_rows)
                qme_ws.nsss_sparse_lu_buffer = lu_cache(∂SS_equations_∂SS_and_pars, qme_ws.nsss_sparse_rhs)
            else
                qme_ws.nsss_sparse_lu_buffer.A = ∂SS_equations_∂SS_and_pars
            end

            sparse_solved = true
            for j in 1:rhs_n_cols
                @views copyto!(qme_ws.nsss_sparse_rhs, ∂SS_equations_∂parameters[:, j])
                qme_ws.nsss_sparse_lu_buffer.b = qme_ws.nsss_sparse_rhs
                sparse_sol = solve_linear_cache!(qme_ws.nsss_sparse_lu_buffer)

                if !sparse_sol
                    sparse_solved = false
                    break
                end

                @views copyto!(qme_ws.nsss_jvp_rhs[:, j], qme_ws.nsss_sparse_lu_buffer.u)
            end

            if !sparse_solved
                if opts.verbose println("Failed to calculate implicit derivative of NSSS") end
                solution_error = S(10.0)
            else
                ℒ.rmul!(qme_ws.nsss_jvp_rhs, -1)
                jvp_no_exo = custom_ss_expand_matrix * qme_ws.nsss_jvp_rhs
                for i in 1:N
                    parameter_values_partials = ℱ.partials.(parameter_values_dual, i)
                    @view(∂SS_and_pars[:,i]) .= jvp_no_exo * parameter_values_partials
                end
            end
        else
            qme_ws.fast_lu_ws_nsss, qme_ws.fast_lu_dims_nsss, solved_nsss, nsss_lu = factorize_lu!(Val(:FastLapack), ∂SS_equations_∂SS_and_pars,
                                                                                                     qme_ws.fast_lu_ws_nsss,
                                                                                                     qme_ws.fast_lu_dims_nsss)

            if !solved_nsss
                if opts.verbose println("Failed to calculate implicit derivative of NSSS") end
                solution_error = S(10.0)
            else
                rhs_dense = ∂SS_equations_∂parameters isa Matrix ? ∂SS_equations_∂parameters : Matrix(∂SS_equations_∂parameters)

                if size(qme_ws.nsss_jvp_rhs) != size(rhs_dense)
                    qme_ws.nsss_jvp_rhs = zeros(eltype(rhs_dense), size(rhs_dense))
                end
                copyto!(qme_ws.nsss_jvp_rhs, rhs_dense)

                solve_lu_left!(∂SS_equations_∂SS_and_pars,
                               qme_ws.nsss_jvp_rhs,
                               qme_ws.fast_lu_ws_nsss,
                               nsss_lu)

                ℒ.rmul!(qme_ws.nsss_jvp_rhs, -1)
                jvp_no_exo = custom_ss_expand_matrix * qme_ws.nsss_jvp_rhs
                for i in 1:N
                    parameter_values_partials = ℱ.partials.(parameter_values_dual, i)
                    @view(∂SS_and_pars[:,i]) .= jvp_no_exo * parameter_values_partials
                end
            end
        end
    end
    
    # Cache write: store NSSS result and stamp (using Float64 values)
    if caching
        cache_ss = 𝓂.caches.non_stochastic_steady_state
        if length(cache_ss) != length(SS_and_pars)
            resize!(cache_ss, length(SS_and_pars))
        end
        copyto!(cache_ss, SS_and_pars)
        solved = !(solution_error > opts.tol.nsss.acceptance_tol)
        if solved
            𝓂.caches.valid_for.non_stochastic_steady_state = Float64.(parameter_values)
        else
            𝓂.caches.valid_for.non_stochastic_steady_state = Float64[]
        end
    end

    return reshape(map(SS_and_pars, eachrow(∂SS_and_pars)) do v, p
        ℱ.Dual{Z}(v, p...) # Z is the tag
    end, size(SS_and_pars)), (solution_error, iters)
end


# ── calculate_first_order_solution ──

function MacroModelling.calculate_first_order_solution(∇₁::Matrix{ℱ.Dual{Z,S,N}},
                                        constants::constants,
                                        workspaces::workspaces,
                                        cache::caches;
                                        opts::CalculationOptions = merge_calculation_options(),
                                        use_fastlapack_lu::Bool = true,
                                        initial_guess::AbstractMatrix{<:Real} = zeros(0,0),
                                        parameter_values::AbstractVector{<:Real} = Float64[],
                                        caching::Bool = true)::Tuple{Matrix{ℱ.Dual{Z,S,N}}, Matrix{Float64}, Bool} where {Z,S,N}
    T = constants.post_model_macro
    ensure_first_order_constants!(constants)
    idx_constants = constants.post_complete_parameters
    qme_ws = workspaces.first_order
    sylv_ws = workspaces.sylvester_1st_order
    ensure_first_order_workspace_buffers!(qme_ws, T, length(idx_constants.dyn_index), length(idx_constants.comb))
    ensure_sylvester_krylov_buffers!(qme_ws.sylvester, T.nVars, T.nVars)
    ensure_sylvester_doubling_buffers!(qme_ws.sylvester, T.nVars, T.nVars)

    if size(qme_ws.p_tmp) != size(∇₁)
        qme_ws.p_tmp = zeros(S, size(∇₁, 1), size(∇₁, 2))
    end
    ∇̂₁ = qme_ws.p_tmp
    @inbounds for j in axes(∇₁, 2), i in axes(∇₁, 1)
        ∇̂₁[i, j] = ℱ.value(∇₁[i, j])
    end

    expand_future = idx_constants.expand_future
    expand_past = idx_constants.expand_past

    A = qme_ws.𝐀₀
    B = qme_ws.∇₀
    X = qme_ws.sylvester.tmp
    AXB = qme_ws.sylvester.𝐗
    AA = qme_ws.sylvester.𝐂
    X² = qme_ws.sylvester.𝐀
    dA = qme_ws.sylvester.𝐀¹
    dB = qme_ws.sylvester.𝐁
    dC = qme_ws.sylvester.𝐁¹
    CC = qme_ws.sylvester.𝐂_dbl
    tmp = qme_ws.sylvester.𝐂¹
    B_sylv = qme_ws.sylvester.𝐂B

    initial_guess_value = if length(initial_guess) == 0
        zeros(eltype(∇̂₁), 0, 0)
    elseif eltype(initial_guess) <: AbstractFloat
        initial_guess isa Matrix{eltype(∇̂₁)} ? initial_guess : Matrix{eltype(∇̂₁)}(initial_guess)
    else
        ℱ.value.(initial_guess)
    end

    𝐒₁, qme_sol, solved = calculate_first_order_solution(∇̂₁, constants, workspaces, cache; opts = opts, initial_guess = initial_guess_value, caching = caching)

    if !solved 
        return ∇₁, qme_sol, false
    end

    ℒ.mul!(A, @view(∇̂₁[:,1:T.nFuture_not_past_and_mixed]), expand_future)
    copyto!(B, @view(∇̂₁[:,idx_constants.nabla_zero_cols]))

    ℒ.mul!(X, @view(𝐒₁[:,1:end-T.nExo]), expand_past)

    copyto!(AXB, B)
    ℒ.mul!(AXB, A, X, 1, 1)

    qme_ws.fast_lu_ws_nabla0, qme_ws.fast_lu_dims_nabla0, solved_AXB, AXBfact = factorize_lu!((use_fastlapack_lu ? Val(:FastLapack) : Val(:Julia)), AXB,
                                                                                                 qme_ws.fast_lu_ws_nabla0,
                                                                                                 qme_ws.fast_lu_dims_nabla0)

    if !solved_AXB
        return ∇₁, qme_sol, false
    end

    copyto!(AA, A)
    solve_lu_left!(AXB, AA, qme_ws.fast_lu_ws_nabla0, AXBfact;
                   use_fastlapack_lu = use_fastlapack_lu)

    ℒ.mul!(X², X, X)

    # Allocate or reuse workspace for partials
    if size(qme_ws.X̃_first_order) != (length(𝐒₁[:,1:end-T.nExo]), N)
        qme_ws.X̃_first_order = zeros(length(𝐒₁[:,1:end-T.nExo]), N)
    else
        fill!(qme_ws.X̃_first_order, zero(eltype(qme_ws.X̃_first_order)))
    end
    X̃ = qme_ws.X̃_first_order

    p = ∇̂₁

    copyto!(B_sylv, X)
    ℒ.rmul!(B_sylv, -1)

    initial_guess = zeros(eltype(X), size(X, 1), size(X, 2))

    open_power_capture!(sylv_ws, transposed = false)

    # https://arxiv.org/abs/2011.11430  
    for i in 1:N
        p .= ℱ.partials.(∇₁, i)

        ℒ.mul!(dA, @view(p[:,1:T.nFuture_not_past_and_mixed]), expand_future)
        copyto!(dB, @view(p[:,idx_constants.nabla_zero_cols]))
        ℒ.mul!(dC, @view(p[:,idx_constants.nabla_minus_cols]), expand_past)

        copyto!(CC, dC)
        ℒ.mul!(tmp, dA, X²)
        CC .+= tmp
        ℒ.mul!(tmp, dB, X)
        CC .+= tmp

        solve_lu_left!(AXB, CC, qme_ws.fast_lu_ws_nabla0, AXBfact;
                       use_fastlapack_lu = use_fastlapack_lu)

        if ℒ.norm(CC) < eps() continue end

        ℒ.rmul!(CC, -1)

        dX, slvd = solve_sylvester_equation(AA, B_sylv, CC, sylv_ws,
                                                initial_guess = initial_guess,
                                                sylvester_algorithm = opts.sylvester_algorithm²,
                                                preconditioner = opts.sylvester_preconditioner,
                                                tol = opts.tol.first_order.ad.sylvester,
                                                verbose = opts.verbose)
    
        sylv_ws.pow_capture = false  # the first solve captured the powers; the next ones replay them

        if !slvd
            fill!(view(X̃, :, i), NaN)
            solved = false
            continue
        end

        # initial_guess = dX

        @views copyto!(X̃[:,i],dX[:,T.past_not_future_and_mixed_idx])
    end
    close_power_capture!(sylv_ws)

    x = reshape(map(𝐒₁[:,1:end-T.nExo], eachrow(X̃)) do v, p
            ℱ.Dual{Z}(v, p...) # Z is the tag
        end, size(𝐒₁[:,1:end-T.nExo]))

    Jm = expand_past
    
    ∇₊ = ∇₁[:,1:T.nFuture_not_past_and_mixed] * expand_future
    ∇₀ = ∇₁[:,idx_constants.nabla_zero_cols]
    ∇ₑ = ∇₁[:,idx_constants.nabla_e_start:end]

    B = -((∇₊ * x * Jm + ∇₀) \ ∇ₑ)

    S₁ = hcat(x, B)

    S₁_value = ℱ.value.(S₁)
    S₁_existing = cache.first_order_solution_matrix
    if S₁_existing isa Matrix{S} && size(S₁_existing) == size(S₁_value)
        copyto!(S₁_existing, S₁_value)
    else
        cache.first_order_solution_matrix = S₁_value
    end

    if !isempty(parameter_values)
        cache.valid_for.first_order_solution = Float64.(MacroModelling.primal.(parameter_values))
    end

    return S₁, qme_sol, solved
end


# ── solve_quadratic_matrix_equation ──

function MacroModelling.solve_quadratic_matrix_equation(A::AbstractMatrix{ℱ.Dual{Z,S,N}}, 
                                        B::AbstractMatrix{ℱ.Dual{Z,S,N}}, 
                                        C::AbstractMatrix{ℱ.Dual{Z,S,N}}, 
                                        constants::constants,
                                        workspaces::workspaces,
                                        cache::caches;
                                        initial_guess::AbstractMatrix{<:Real} = zeros(0,0),
                                        tol::AdTolerances = AdTolerances(), 
                                        quadratic_matrix_equation_algorithm::Symbol = DEFAULT_QME_ALGORITHM,
                                        verbose::Bool = false,
                                        caching::Bool = true) where {Z,S,N}
    T = constants.post_model_macro
    # unpack: AoS -> SoA
    Â = ℱ.value.(A)
    B̂ = ℱ.value.(B)
    Ĉ = ℱ.value.(C)

    initial_guess_value = if length(initial_guess) == 0
        zeros(eltype(Â), 0, 0)
    elseif eltype(initial_guess) <: AbstractFloat
        initial_guess isa Matrix{eltype(Â)} ? initial_guess : Matrix{eltype(Â)}(initial_guess)
    else
        ℱ.value.(initial_guess)
    end

    qme_ws = ensure_qme_doubling_workspace!(workspaces,
                                            T.nVars - T.nPresent_only)

    X, solved = solve_quadratic_matrix_equation(Â, B̂, Ĉ,
                                                constants,
                                                workspaces,
                                                cache;
                                                tol = tol.qme,
                                                initial_guess = initial_guess_value,
                                                quadratic_matrix_equation_algorithm = quadratic_matrix_equation_algorithm,
                                                verbose = verbose,
                                                caching = caching)

    AXB = Â * X + B̂
    
    AXBfact = ℒ.lu(AXB, check = false)

    if !ℒ.issuccess(AXBfact)
        AXBfact = ℒ.svd(AXB)
    end

    invAXB = inv(AXBfact)

    AA = invAXB * Â

    X² = X * X

    # Allocate or reuse workspace for partials
    if size(qme_ws.X̃) != (length(X), N)
        qme_ws.X̃ = zeros(length(X), N)
    else
        fill!(qme_ws.X̃, zero(eltype(qme_ws.X̃)))
    end
    X̃ = qme_ws.X̃

    sws = qme_ws.sylvester
    open_power_capture!(sws, transposed = false)

    # https://arxiv.org/abs/2011.11430  
    for i in 1:N
        dA = ℱ.partials.(A, i)
        dB = ℱ.partials.(B, i)
        dC = ℱ.partials.(C, i)
    
        CC = invAXB * (dA * X² + dB * X + dC)

        if ℒ.norm(CC) < eps() continue end
    
        dX, slvd = solve_sylvester_equation(AA, -X, -CC, qme_ws.sylvester,
                            sylvester_algorithm = :doubling,
                            tol = tol.sylvester)

        sws.pow_capture = false  # the first solve captured the powers; the next ones replay them

        solved = Bool(solved) && Bool(slvd)

        if !slvd
            fill!(view(X̃, :, i), NaN)
            continue
        end

        X̃[:,i] = vec(dX)
    end
    close_power_capture!(sws)
    
    return reshape(map(X, eachrow(X̃)) do v, p
        ℱ.Dual{Z}(v, p...) # Z is the tag
    end, size(X)), solved
end


# ── solve_sylvester_equation ──

function MacroModelling.solve_sylvester_equation(  A::AbstractMatrix{ℱ.Dual{Z,S,N}},
                                    B::AbstractMatrix{ℱ.Dual{Z,S,N}},
                                    C::AbstractMatrix{ℱ.Dual{Z,S,N}},
                                    𝕊ℂ::sylvester_workspace;
                                    initial_guess::AbstractMatrix{<:Real} = zeros(0,0),
                                    sylvester_algorithm::Symbol = :doubling,
                                    preconditioner::Symbol = :ilu,
                                    tol::SolverTolerances = SolverTolerances(),
                                    verbose::Bool = false)::Tuple{Matrix{ℱ.Dual{Z,S,N}}, Bool} where {Z,S,N}
    # Extract Float64 values from Dual numbers
    Â = ℱ.value.(A)
    B̂ = ℱ.value.(B)
    Ĉ = ℱ.value.(C)

    initial_guess_value = if length(initial_guess) == 0
        zeros(eltype(Â), 0, 0)
    elseif eltype(initial_guess) <: AbstractFloat
        initial_guess isa Matrix{eltype(Â)} ? initial_guess : Matrix{eltype(Â)}(initial_guess)
    else
        ℱ.value.(initial_guess)
    end

    # Capture A^(2^k), B^(2^k) sequence from primal so the partial-loop solves can replay them.
    open_power_capture!(𝕊ℂ, transposed = false)

    P̂_any_format, solved = solve_sylvester_equation(Â, B̂, Ĉ, 𝕊ℂ,
                                        sylvester_algorithm = sylvester_algorithm, 
                                        preconditioner = preconditioner,
                                        tol = tol, 
                                        verbose = verbose, 
                                        initial_guess = initial_guess_value)

    𝕊ℂ.pow_capture = false
    P̂ = dense_solution(P̂_any_format)


    # Allocate or reuse workspaces for temporary copies
    if size(𝕊ℂ.Ã_fd) != size(Â)
        𝕊ℂ.Ã_fd = copy(Â)
    else
        copyto!(𝕊ℂ.Ã_fd, Â)
    end
    Ã = 𝕊ℂ.Ã_fd
    
    if size(𝕊ℂ.B̃_fd) != size(B̂)
        𝕊ℂ.B̃_fd = copy(B̂)
    else
        copyto!(𝕊ℂ.B̃_fd, B̂)
    end
    B̃ = 𝕊ℂ.B̃_fd
    
    if size(𝕊ℂ.C̃_fd) != size(Ĉ)
        𝕊ℂ.C̃_fd = copy(Ĉ)
    else
        copyto!(𝕊ℂ.C̃_fd, Ĉ)
    end
    C̃ = 𝕊ℂ.C̃_fd
    
    # Allocate or reuse workspace for partials
    if size(𝕊ℂ.P̃) != (length(P̂), N)
        𝕊ℂ.P̃ = zeros(S, length(P̂), N)
    else
        fill!(𝕊ℂ.P̃, zero(S))
    end
    P̃ = 𝕊ℂ.P̃
    
    for i in 1:N
        Ã .= ℱ.partials.(A, i)
        B̃ .= ℱ.partials.(B, i)
        C̃ .= ℱ.partials.(C, i)

        X = Ã * P̂ * B̂ + Â * P̂ * B̃ + C̃
        
        if ℒ.norm(X) < eps() continue end

        P, slvd = solve_sylvester_equation(Â, B̂, X, 𝕊ℂ,
                                            sylvester_algorithm = sylvester_algorithm, 
                                            preconditioner = preconditioner,
                                            tol = tol, 
                                            verbose = verbose)

        solved = solved && slvd

        if !slvd
            fill!(view(P̃, :, i), NaN)
            continue
        end

        P̃[:,i] = vec(P)
    end
    close_power_capture!(𝕊ℂ)
    
    return reshape(map(P̂, eachrow(P̃)) do v, p
        ℱ.Dual{Z}(v, p...) # Z is the tag
    end, size(P̂)), solved
end


# ── solve_lyapunov_equation ──

function MacroModelling.solve_lyapunov_equation(  A::AbstractMatrix{ℱ.Dual{Z,S,N}},
                                    C::AbstractMatrix{ℱ.Dual{Z,S,N}},
                                    workspace::lyapunov_workspace;
                                    initial_guess::AbstractMatrix{<:Real} = zeros(0,0),
                                    lyapunov_algorithm::Symbol = :doubling,
                                    tol::SolverTolerances = SolverTolerances(atol = 1e-14,
                                                                                rtol = 1e-14,
                                                                              initial_guess_acceptance_tol = 1e-12,
                                                                              acceptance_tol = 1e-12),
                                                                        verbose::Bool = false,
                                                                        has_unit_roots::Bool = false)::Tuple{Matrix{ℱ.Dual{Z,S,N}}, Bool} where {Z,S,N}
    # Extract Float64 values from Dual numbers
    Â = ℱ.value.(A)
    Ĉ = ℱ.value.(C)

    initial_guess_value = if length(initial_guess) == 0
        zeros(eltype(Â), 0, 0)
    elseif eltype(initial_guess) <: AbstractFloat
        initial_guess isa Matrix{eltype(Â)} ? initial_guess : Matrix{eltype(Â)}(initial_guess)
    else
        ℱ.value.(initial_guess)
    end

    # Capture A^(2^k) sequence from primal so the partial-loop solves can replay them.
    open_power_capture!(workspace, transposed = false)

    P̂_any_format, solved = solve_lyapunov_equation(Â, Ĉ, workspace;
                                        lyapunov_algorithm = lyapunov_algorithm,
                                        initial_guess = initial_guess_value,
                                        tol = tol,
                                        verbose = verbose,
                                        has_unit_roots = has_unit_roots)

    workspace.pow_capture = false
    P̂ = dense_solution(P̂_any_format)


    # Allocate or reuse workspaces for temporary copies
    if size(workspace.Ã_fd) != size(Â)
        workspace.Ã_fd = copy(Â)
    else
        copyto!(workspace.Ã_fd, Â)
    end
    Ã = workspace.Ã_fd
    
    if size(workspace.C̃_fd) != size(Ĉ)
        workspace.C̃_fd = copy(Ĉ)
    else
        copyto!(workspace.C̃_fd, Ĉ)
    end
    C̃ = workspace.C̃_fd
    
    # Allocate or reuse workspace for partials
    if size(workspace.P̃) != (length(P̂), N)
        workspace.P̃ = zeros(length(P̂), N)
    else
        fill!(workspace.P̃, zero(eltype(workspace.P̃)))
    end
    P̃ = workspace.P̃
    
    # https://arxiv.org/abs/2011.11430  
    for i in 1:N
        Ã .= ℱ.partials.(A, i)
        C̃ .= ℱ.partials.(C, i)

        X = Ã * P̂ * Â' + Â * P̂ * Ã' + C̃

        if ℒ.norm(X) < eps() continue end

        P, slvd = solve_lyapunov_equation(Â, X, workspace;
                lyapunov_algorithm = lyapunov_algorithm,
                tol = tol,
                verbose = verbose,
                has_unit_roots = has_unit_roots)
        
        solved = solved && slvd

        if !slvd
            fill!(view(P̃, :, i), NaN)
            continue
        end

        P̃[:,i] = vec(P)
    end
    close_power_capture!(workspace)
    
    return reshape(map(P̂, eachrow(P̃)) do v, p
        ℱ.Dual{Z}(v, p...) # Z is the tag
    end, size(P̂)), solved
end


# ── calculate_loglikelihood (Kalman filter for Dual numbers) ──

function MacroModelling.calculate_loglikelihood(::Val{:kalman},
                                ::Val,
                                observables_index::Vector{Int},
                                𝐒::Union{Matrix{ℱ.Dual{Z,S,N}},Vector{AbstractMatrix{ℱ.Dual{Z,S,N}}}},
                                data_in_deviations::Matrix{R},
                                constants::constants,
                                state,
                                workspaces::workspaces;
                                warmup_iterations::Int = 0,
                                presample_periods::Int = 0,
                                initial_covariance::Symbol = :theoretical,
                                filter_algorithm::Symbol = :LagrangeNewton,
                                lyapunov_algorithm::Symbol = :doubling,
                                on_failure_loglikelihood::U = -Inf,
                                measurement_error::Union{Nothing,AbstractVector{<:Real},AbstractMatrix{<:Real}} = nothing,
                                opts::CalculationOptions = merge_calculation_options())::ℱ.Dual{Z,S,N} where {Z,S,N,R <: Real, U <: AbstractFloat}
    return kalman_loglikelihood_dual(observables_index, 𝐒, data_in_deviations, fill(collect(1:size(data_in_deviations, 1)), size(data_in_deviations, 2)), constants, state, workspaces,
                                     presample_periods = presample_periods,
                                     initial_covariance = initial_covariance,
                                     on_failure_loglikelihood = on_failure_loglikelihood,
                                     measurement_error = measurement_error,
                                     opts = opts)
end


function MacroModelling.calculate_loglikelihood_with_missing(::Val{:kalman},
                                ::Val,
                                observables_index::Vector{Int},
                                𝐒::Union{Matrix{ℱ.Dual{Z,S,N}},Vector{AbstractMatrix{ℱ.Dual{Z,S,N}}}},
                                data_in_deviations::Matrix{R},
                                constants::constants,
                                state,
                                workspaces::workspaces,
                                obs_idx_per_t::Vector{Vector{Int}};
                                warmup_iterations::Int = 0,
                                presample_periods::Int = 0,
                                initial_covariance::Symbol = :theoretical,
                                filter_algorithm::Symbol = :LagrangeNewton,
                                lyapunov_algorithm::Symbol = :doubling,
                                on_failure_loglikelihood::U = -Inf,
                                measurement_error::Union{Nothing,AbstractVector{<:Real},AbstractMatrix{<:Real}} = nothing,
                                opts::CalculationOptions = merge_calculation_options())::ℱ.Dual{Z,S,N} where {Z,S,N,R <: Real, U <: AbstractFloat}
    return kalman_loglikelihood_dual(observables_index, 𝐒, data_in_deviations, obs_idx_per_t, constants, state, workspaces,
                                     presample_periods = presample_periods,
                                     initial_covariance = initial_covariance,
                                     on_failure_loglikelihood = on_failure_loglikelihood,
                                     measurement_error = measurement_error,
                                     opts = opts)
end


# Both methods above: obs_idx_per_t[t] lists the observables with data in period t
function kalman_loglikelihood_dual(observables_index::Vector{Int},
                                𝐒::Union{Matrix{ℱ.Dual{Z,S,N}},Vector{AbstractMatrix{ℱ.Dual{Z,S,N}}}},
                                data_in_deviations::Matrix{R},
                                obs_idx_per_t::Vector{Vector{Int}},
                                constants::constants,
                                state,
                                workspaces::workspaces;
                                presample_periods::Int,
                                initial_covariance::Symbol,
                                on_failure_loglikelihood::U,
                                measurement_error::Union{Nothing,AbstractVector{<:Real},AbstractMatrix{<:Real}},
                                opts::CalculationOptions)::ℱ.Dual{Z,S,N} where {Z,S,N,R <: Real, U <: AbstractFloat}
    presample_periods = normalize_presample_periods(presample_periods, size(data_in_deviations, 2))
                                                
    T = constants.post_model_macro
    idx_constants = constants.post_complete_parameters

    observables_and_states = sort(union(T.past_not_future_and_mixed_idx, observables_index))
    # sized to the filtered states (the Lyapunov solve is on A), so the workspace is not rebuilt per call
    lyap_ws = ensure_lyapunov_workspace!(workspaces, length(observables_and_states), :first_order)
    observables_sorted = sort(observables_index)
    I_nVars = idx_constants.diag_nVars

    A = @views 𝐒[observables_and_states,1:T.nPast_not_future_and_mixed] * I_nVars[T.past_not_future_and_mixed_idx, observables_and_states]
    B = @views 𝐒[observables_and_states,T.nPast_not_future_and_mixed+1:end]

    C = @views I_nVars[observables_sorted, observables_and_states]
    𝐁 = B * B'

    P = get_initial_covariance(Val(initial_covariance), A, 𝐁, lyap_ws, opts = opts)

    if !(eltype(P) <: ℱ.Dual)
        dual_zero = zero(A[1])
        P_float = P
        P = similar(A, size(P_float, 1), size(P_float, 2))
        @inbounds for i in eachindex(P)
            P[i] = dual_zero + S(P_float[i])
        end
    end

    # Initial mean: honour `state[1]` (set by the get_loglikelihood
    # `initial_state` override). Pre-edit this was unconditionally zero, which
    # silently dropped ForwardDiff Duals supplied via `initial_state`.
    DT = eltype(A)
    u_raw = state[1][observables_and_states]
    u = u_raw isa Vector{DT} ? copy(u_raw) : convert(Vector{DT}, u_raw)
    z = C * u
    n_obs_total = 0
    loglik = zero(eltype(A))

    # Pre-allocate Dual-typed loop buffers
    ns = size(A, 1)
    no = size(C, 1)
    v_buf = zeros(DT, no)
    CP_buf = zeros(DT, no, ns)
    F_buf = zeros(DT, no, no)
    PCt_buf = zeros(DT, ns, no)
    K_buf = zeros(DT, ns, no)
    KC = zeros(DT, ns, ns)
    PmKCP = zeros(DT, ns, ns)
    AP = zeros(DT, ns, ns)
    Kv = zeros(DT, ns)
    uKv = zeros(DT, ns)
    w_buf = zeros(DT, no)

    for t in 1:size(data_in_deviations, 2)
        if !all(isfinite.(z))
            if opts.verbose println("KF not finite at step $t") end
            return on_failure_loglikelihood
        end

        idx = obs_idx_per_t[t]
        m = length(idx)

        # Without observations: v, F, and K have no elements, only the prediction step remains
        Cₜ  = @view C[idx, :]
        v   = @view v_buf[1:m]
        w   = @view w_buf[1:m]
        CP  = @view CP_buf[1:m, :]
        F   = @view F_buf[1:m, 1:m]
        PCt = @view PCt_buf[:, 1:m]
        K   = @view K_buf[:, 1:m]

        @views v .= data_in_deviations[idx, t] .- z[idx]
        ℒ.mul!(CP, Cₜ, P)
        ℒ.mul!(F, CP, Cₜ')

        # Add the measurement-error covariance H: F = C P C' + H (a vector of
        # per-observable variances, or a full covariance matrix).
        if measurement_error !== nothing
            if measurement_error isa AbstractMatrix
                @inbounds for j in 1:m, i in 1:m
                    F[i, j] += measurement_error[idx[i], idx[j]]
                end
            else
                @inbounds for i in 1:m
                    F[i, i] += measurement_error[idx[i]]
                end
            end
        end

        luF = ℒ.lu(F, check = false)
        if !ℒ.issuccess(luF)
            if opts.verbose println("KF factorisation failed step $t") end
            return on_failure_loglikelihood
        end

        Fdet = ℒ.det(luF)
        if Fdet < eps(Float64)
            if opts.verbose println("KF factorisation failed step $t") end
            return on_failure_loglikelihood
        end

        if t > presample_periods
            ℒ.ldiv!(w, luF, v)
            loglik += log(Fdet) + ℒ.dot(v, w)
            n_obs_total += m
        end

        invF = inv(luF)
        ℒ.mul!(PCt, P, Cₜ')
        ℒ.mul!(K, PCt, invF)

        # P = A * (P - K * C * P) * A' + 𝐁
        ℒ.mul!(KC, K, Cₜ)
        ℒ.mul!(PmKCP, KC, P)
        ℒ.axpby!(1, P, -1, PmKCP)
        ℒ.mul!(AP, A, PmKCP)
        ℒ.mul!(P, AP, A')
        ℒ.axpy!(1, 𝐁, P)

        # u = A * (u + K * v)
        ℒ.mul!(Kv, K, v)
        copyto!(uKv, u)
        ℒ.axpy!(1, Kv, uKv)
        ℒ.mul!(u, A, uKv)
        ℒ.mul!(z, C, u)
    end

    return -(loglik + n_obs_total * log(2π)) / 2
end


# ── find_shocks (LagrangeNewton, 2nd order) for Dual numbers ──
# Iterative solvers diverge with Dual numbers due to generic LU vs LAPACK
# numerical differences. Solve with Float64 primals, then compute partials
# via the implicit function theorem.

function MacroModelling.find_shocks(::Val{:LagrangeNewton},
                    initial_guess::Vector{ℱ.Dual{Z,V,N}},
                    kron_buffer::Vector{ℱ.Dual{Z,V,N}},
                    kron_buffer2::AbstractMatrix{ℱ.Dual{Z,V,N}},
                    J::ℒ.Diagonal{Bool, Vector{Bool}},
                    𝐒ⁱ::AbstractMatrix{ℱ.Dual{Z,V,N}},
                    𝐒ⁱ²ᵉ::AbstractMatrix{ℱ.Dual{Z,V,N}},
                    shock_independent::Vector{ℱ.Dual{Z,V,N}};
                    kwargs...) where {Z,V,N}

    # Extract Float64 primals
    ig_f   = ℱ.value.(initial_guess)
    kb_f   = ℱ.value.(kron_buffer)
    kb2_f  = ℱ.value.(kron_buffer2)
    Si_f   = ℱ.value.(𝐒ⁱ)
    Si2e_f = ℱ.value.(𝐒ⁱ²ᵉ)
    si_f   = ℱ.value.(shock_independent)

    # Solve the primal LagrangeNewton on Float64.
    x_f, matched = find_shocks(Val(:LagrangeNewton),
        ig_f, kb_f, kb2_f, J, Si_f, Si2e_f, si_f; kwargs...)

    if !matched
        return ℱ.Dual{Z,V,N}.(x_f), false
    end

    # Propagate partials through the linearised KKT system at the optimum.
    # Implicit differentiation through the linearised KKT block.
    # Build  fXλp = [A tmp'; -tmp 0]  once, factor it, and solve for each
    # parameter direction. RHS is differentiation of the KKT residual:
    #   g_x = tmp'·λ - 2x   →  d g_x = (d_Si + 2·d_Si2e·kron(I,x))' · λ
    #   g_λ = si - Si·x - Si2e·kron(x,x)
    # 𝐒ⁱ²ᵉ lives in the compressed shock-pair basis, so the shock kron terms
    # must be compressed too (mirrors the primal find_shocks).
    n_x = length(x_f)
    n_obs = size(Si_f, 1)
    kIx = compressed_kron²(x_f, J)
    tmp = Si_f + 2 * Si2e_f * kIx
    λ = tmp' \ (2 .* x_f)
    A_mat = zeros(V, n_x, n_x)
    compressed_pair_hessian!(A_mat, 2 .* (Si2e_f' * λ))
    # The KKT block's -2I: a loop over the diagonal, not `2 .* Matrix(I(n_x))`,
    # which materialised an n_x x n_x dense identity and a second temporary for
    # no reason. Nothing about `V` required it — this works for `Dual` too.
    @inbounds for i in 1:n_x
        A_mat[i, i] -= 2
    end
    kxx = compressed_kron²_power(x_f)

    fXλp = [A_mat   tmp';
            -tmp    zeros(V, n_obs, n_obs)]
    fXλp_lu = ℒ.lu(fXλp, check = false)
    if !ℒ.issuccess(fXλp_lu)
        return ℱ.Dual{Z,V,N}.(x_f), false
    end

    partials_matrix = zeros(V, n_x, N)

    for k in 1:N
        d_si   = V[ℱ.partials(shock_independent[i])[k] for i in eachindex(shock_independent)]
        d_Si   = V[ℱ.partials(𝐒ⁱ[i])[k]                for i in eachindex(𝐒ⁱ)]
        d_Si2e = V[ℱ.partials(𝐒ⁱ²ᵉ[i])[k]              for i in eachindex(𝐒ⁱ²ᵉ)]

        d_Si_mat   = reshape(d_Si,   size(Si_f))
        d_Si2e_mat = reshape(d_Si2e, size(Si2e_f))

        dtmp = d_Si_mat + 2 * d_Si2e_mat * kIx
        d_g_x = dtmp' * λ
        d_g_λ = d_si - d_Si_mat * x_f - d_Si2e_mat * kxx

        sol = fXλp_lu \ vcat(-d_g_x, -d_g_λ)
        partials_matrix[:, k] = sol[1:n_x]
    end

    x_dual = Vector{ℱ.Dual{Z,V,N}}(undef, n_x)
    for i in 1:n_x
        x_dual[i] = ℱ.Dual{Z,V,N}(x_f[i],
            ℱ.Partials{N,V}(NTuple{N,V}(partials_matrix[i, k] for k in 1:N)))
    end

    return x_dual, matched
end


# ── find_shocks (LagrangeNewton, 3rd order) for Dual numbers ──
# Same implicit-differentiation strategy as the 2nd-order variant.
# Residual: g(x) = si - Si*x - Si2e*kron(x,x) - Si3e*kron(x,kron(x,x)) = 0
# Jacobian: Si + 2*Si2e*kron(I,x) + 3*Si3e*kron(I,kron(x,x))

function MacroModelling.find_shocks(::Val{:LagrangeNewton},
                    initial_guess::Vector{ℱ.Dual{Z,V,N}},
                    kron_buffer::Vector{ℱ.Dual{Z,V,N}},
                    kron_buffer²::Vector{ℱ.Dual{Z,V,N}},
                    kron_buffer2::AbstractMatrix{ℱ.Dual{Z,V,N}},
                    kron_buffer3::AbstractMatrix{ℱ.Dual{Z,V,N}},
                    kron_buffer4::AbstractMatrix{ℱ.Dual{Z,V,N}},
                    J::ℒ.Diagonal{Bool, Vector{Bool}},
                    𝐒ⁱ::AbstractMatrix{ℱ.Dual{Z,V,N}},
                    𝐒ⁱ²ᵉ::AbstractMatrix{ℱ.Dual{Z,V,N}},
                    𝐒ⁱ³ᵉ::AbstractMatrix{ℱ.Dual{Z,V,N}},
                    shock_independent::Vector{ℱ.Dual{Z,V,N}};
                    kwargs...) where {Z,V,N}

    # Extract Float64 primals
    ig_f   = ℱ.value.(initial_guess)
    kb_f   = ℱ.value.(kron_buffer)
    kb²_f  = ℱ.value.(kron_buffer²)
    kb2_f  = ℱ.value.(kron_buffer2)
    kb3_f  = ℱ.value.(kron_buffer3)
    kb4_f  = ℱ.value.(kron_buffer4)
    Si_f   = ℱ.value.(𝐒ⁱ)
    Si2e_f = ℱ.value.(𝐒ⁱ²ᵉ)
    Si3e_f = ℱ.value.(𝐒ⁱ³ᵉ)
    si_f   = ℱ.value.(shock_independent)

    x_f, matched = find_shocks(Val(:LagrangeNewton),
        ig_f, kb_f, kb²_f, kb2_f, kb3_f, kb4_f, J, Si_f, Si2e_f, Si3e_f, si_f; kwargs...)

    if !matched
        return ℱ.Dual{Z,V,N}.(x_f), false
    end

    # Implicit differentiation through the linearised KKT block.
    # fXλp = [A tmp'; -tmp 0] with
    #   A = reshape((2·Si2e + 6·Si3e·kron(I,kIx))'·λ, n_x, n_x) - 2I
    #   tmp = Si + 2·Si2e·kron(I,x) + 3·Si3e·kron(I,kron(x,x))
    # 𝐒ⁱ²ᵉ/𝐒ⁱ³ᵉ live in the compressed shock pair/triple bases, so the shock
    # kron terms must be compressed too (mirrors the primal find_shocks).
    n_x = length(x_f)
    n_obs = size(Si_f, 1)
    kxx  = compressed_kron²_power(x_f)
    kxxx = compressed_kron³_power(x_f)
    kIx  = compressed_kron²(x_f, J)
    kIxx = compressed_kron³(x_f, x_f, J)

    tmp = Si_f + 2 * Si2e_f * kIx + 3 * Si3e_f * kIxx
    λ = tmp' \ (2 .* x_f)
    A_mat = zeros(V, n_x, n_x)
    compressed_pair_hessian!(A_mat, 2 .* (Si2e_f' * λ))
    compressed_triple_hessian!(A_mat, 6 .* (Si3e_f' * λ), x_f)
    # The KKT block's -2I: a loop over the diagonal, not `2 .* Matrix(I(n_x))`,
    # which materialised an n_x x n_x dense identity and a second temporary for
    # no reason. Nothing about `V` required it — this works for `Dual` too.
    @inbounds for i in 1:n_x
        A_mat[i, i] -= 2
    end

    fXλp = [A_mat   tmp';
            -tmp    zeros(V, n_obs, n_obs)]
    fXλp_lu = ℒ.lu(fXλp, check = false)
    if !ℒ.issuccess(fXλp_lu)
        return ℱ.Dual{Z,V,N}.(x_f), false
    end

    partials_matrix = zeros(V, n_x, N)

    for k in 1:N
        d_si   = V[ℱ.partials(shock_independent[i])[k] for i in eachindex(shock_independent)]
        d_Si   = V[ℱ.partials(𝐒ⁱ[i])[k]                for i in eachindex(𝐒ⁱ)]
        d_Si2e = V[ℱ.partials(𝐒ⁱ²ᵉ[i])[k]              for i in eachindex(𝐒ⁱ²ᵉ)]
        d_Si3e = V[ℱ.partials(𝐒ⁱ³ᵉ[i])[k]              for i in eachindex(𝐒ⁱ³ᵉ)]

        d_Si_mat   = reshape(d_Si,   size(Si_f))
        d_Si2e_mat = reshape(d_Si2e, size(Si2e_f))
        d_Si3e_mat = reshape(d_Si3e, size(Si3e_f))

        dtmp = d_Si_mat + 2 * d_Si2e_mat * kIx + 3 * d_Si3e_mat * kIxx
        d_g_x = dtmp' * λ
        d_g_λ = d_si - d_Si_mat * x_f - d_Si2e_mat * kxx - d_Si3e_mat * kxxx

        sol = fXλp_lu \ vcat(-d_g_x, -d_g_λ)
        partials_matrix[:, k] = sol[1:n_x]
    end

    x_dual = Vector{ℱ.Dual{Z,V,N}}(undef, n_x)
    for i in 1:n_x
        x_dual[i] = ℱ.Dual{Z,V,N}(x_f[i],
            ℱ.Partials{N,V}(NTuple{N,V}(partials_matrix[i, k] for k in 1:N)))
    end

    return x_dual, matched
end


end # module ForwardDiffExt
