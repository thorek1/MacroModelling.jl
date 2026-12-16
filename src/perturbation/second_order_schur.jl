# State-block Schur solver for the second-order perturbation solution.
#
# The second-order Sylvester equation is  X = A X B + C  with
#   A = Ā E₊ᵀ        (Ā = A[:, i₊], only the forward-looking columns are nonzero),
#   B = 𝐔₂ (s⊗s + 𝛔) 𝐂₂ (compressed pairs of [past states; 1; shocks]),
#   s = [hx 0 hu; 0 1 0; 0 0 0].
#
# In the full (uncompressed, symmetric) pair space the equation splits into blocks:
#   (x,x):  Y = Ā₊ Y (hx⊗hx) + C₊          Stein equation on the n₊ × n₋² future block,
#   (x,1):  Y = Ā₊ Y hx + C₊               Stein equation on the n₊ × n₋ future block,
#   (1,1):  (I - Ā₊) Y = Ā₊ Σᵢ Y(eᵢ,eᵢ) + C₊,
#   every pair with a shock is explicit once the (x,x) block is known.
# The two Stein equations are solved on complex Schur forms of Ā₊ and hx
# (LAPACK), with BLAS products for the Kronecker structure. The full n × n
# Sylvester operator is never formed.

@inline second_order_pair_index(i::Int, k::Int) = i ≥ k ? (i * (i - 1)) ÷ 2 + k : (k * (k - 1)) ÷ 2 + i

"""
    kron_right(Y, F, G)

Return `Y * kron(F, G)` without forming the Kronecker product. The columns of
`Y` are indexed as `(c - 1) * size(G, 1) + d`, with `c` a row of `F` and `d` a
row of `G`.
"""
function kron_right(Y::AbstractMatrix, F::AbstractMatrix, G::AbstractMatrix)
    p = size(Y, 1)
    mF, kF = size(F)
    mG, kG = size(G)
    @assert size(Y, 2) == mF * mG
    R = promote_type(eltype(Y), eltype(F), eltype(G))
    Yd = Y isa Matrix{R} ? Y : Matrix{R}(Y)
    Y3 = reshape(Yd, p, mG, mF)
    T1 = Array{R}(undef, p, kG, mF)
    @inbounds for c in 1:mF
        mul_dense!(view(T1, :, :, c), view(Y3, :, :, c), G)
    end
    out = Matrix{R}(undef, p, kG * kF)
    mul_dense!(reshape(out, p * kG, kF), reshape(T1, p * kG, mF), F)
    return out
end

# Solve (I - λ T) y = y in place for upper triangular T (column oriented).
@inline function stein_backsubstitute!(y::AbstractVector{ComplexF64}, T::Matrix{ComplexF64}, λ::ComplexF64)
    p = length(y)
    @inbounds for j in p:-1:1
        yj = y[j] / (1 - λ * T[j, j])
        y[j] = yj
        λyj = λ * yj
        for i in 1:j-1
            y[i] += λyj * T[i, j]
        end
    end
    return y
end

# Triangular kernels on complex Schur forms (Tm, Th upper triangular).

# Ŷ = μ Tm Ŷ Th + R̂ for Ŷ (p × m), in place.
function kron1_triangular!(Ŷ::AbstractMatrix{ComplexF64}, Tm::Matrix{ComplexF64}, Th::Matrix{ComplexF64},
                            R̂::AbstractMatrix{ComplexF64}, μ::ComplexF64)
    p, m = size(Ŷ)
    Tm_up = ℒ.UpperTriangular(Tm)
    w = zeros(ComplexF64, p)
    @inbounds for b in 1:m
        y = view(Ŷ, :, b)
        if b > 1
            mul_dense!(w, view(Ŷ, :, 1:b - 1), view(Th, 1:b - 1, b))
            ℒ.lmul!(Tm_up, w)
            y .= view(R̂, :, b) .+ μ .* w
        else
            copyto!(y, view(R̂, :, b))
        end
        stein_backsubstitute!(y, Tm, μ * Th[b, b])
    end
    return Ŷ
end

# Ŷ = μ Tm Ŷ (Th ⊗ Th) + R̂ for Ŷ (p × m²), in place. Ŷ must be a Matrix.
function kron2_triangular!(Ŷ::Matrix{ComplexF64}, Tm::Matrix{ComplexF64}, Th::Matrix{ComplexF64},
                            R̂::AbstractMatrix{ComplexF64}, μ::ComplexF64)
    p = size(Ŷ, 1)
    m = size(Th, 1)
    Tm_up = ℒ.UpperTriangular(Tm)
    Ŷ3 = reshape(Ŷ, p, m, m)
    Ŷmat = reshape(Ŷ, p * m, m)   # an Array, so its column views stay BLAS-compatible
    P = zeros(ComplexF64, p, m)
    PT = zeros(ComplexF64, p, m)
    RHS = zeros(ComplexF64, p, m)
    @inbounds for a in 1:m
        # P[:, d] = Σ_{c<a} Ŷ(c, d) Th[c, a]
        if a > 1
            mul_dense!(vec(P), view(Ŷmat, :, 1:a - 1), view(Th, 1:a - 1, a))
        else
            fill!(P, zero(ComplexF64))
        end
        mul_dense!(PT, P, Th)
        mul_dense!(RHS, Tm_up, PT)
        RHS .*= μ
        RHS .+= view(R̂, :, (a - 1) * m + 1:a * m)
        kron1_triangular!(view(Ŷ3, :, :, a), Tm, Th, RHS, μ * Th[a, a])
    end
    return Ŷ
end

# Ŷ = μ Tm Ŷ (Th ⊗ Th ⊗ Th) + R̂ for Ŷ (p × m³), in place.
function kron3_triangular!(Ŷ::Matrix{ComplexF64}, Tm::Matrix{ComplexF64}, Th::Matrix{ComplexF64},
                            R̂::AbstractMatrix{ComplexF64}, μ::ComplexF64)
    p = size(Ŷ, 1)
    m = size(Th, 1)
    m2 = m * m
    Tm_up = ℒ.UpperTriangular(Tm)
    Ŷmat = reshape(Ŷ, p * m2, m)
    P = zeros(ComplexF64, p, m2)
    RHS = zeros(ComplexF64, p, m2)
    Yb = zeros(ComplexF64, p, m2)
    @inbounds for a in 1:m
        if a > 1
            mul_dense!(vec(P), view(Ŷmat, :, 1:a - 1), view(Th, 1:a - 1, a))
            mul_dense!(RHS, Tm_up, kron_right(P, Th, Th))
            RHS .*= μ
        else
            fill!(RHS, zero(ComplexF64))
        end
        RHS .+= view(R̂, :, (a - 1) * m2 + 1:a * m2)
        fill!(Yb, zero(ComplexF64))
        kron2_triangular!(Yb, Tm, Th, RHS, μ * Th[a, a])
        copyto!(view(Ŷ, :, (a - 1) * m2 + 1:a * m2), Yb)
    end
    return Ŷ
end

"""
    kron_right3(Y, F, G, H)

Return `Y * kron(F, kron(G, H))` without forming the Kronecker product.
"""
function kron_right3(Y::AbstractMatrix, F::AbstractMatrix, G::AbstractMatrix, H::AbstractMatrix)
    p = size(Y, 1)
    mF, kF = size(F)
    mG, kG = size(G)
    mH, kH = size(H)
    @assert size(Y, 2) == mF * mG * mH
    R = promote_type(eltype(Y), eltype(F), eltype(G), eltype(H))
    Yd = Y isa Matrix{R} ? Y : Matrix{R}(Y)
    T1 = Array{R}(undef, p, kG * kH, mF)
    @inbounds for c in 1:mF
        T1[:, :, c] = kron_right(Yd[:, (c - 1) * mG * mH + 1:c * mG * mH], G, H)
    end
    out = Matrix{R}(undef, p, kF * kG * kH)
    mul_dense!(reshape(out, p * kG * kH, kF), reshape(T1, p * kG * kH, mF), F)
    return out
end

# ── Inner Stein solvers ──────────────────────────────────────────────────────
#
# After the block split, the structured solve needs the Stein equations
#   Y = M Y H^{⊗k} + R,   k = 1, 2, 3,
# with M = Ā₊ (n₊ × n₊) and H = hx (n₋ × n₋). `sylvester_algorithm` chooses
# how they are solved:
#   :schur, :bartels_stewart  complex Schur forms of M and H and triangular
#                             back-substitution on the Kronecker structure
#                             (Bartels-Stewart without forming H^{⊗k}),
#   :doubling                 Y ← Y + M_j Y H_j^{⊗k}, M_j ← M_j², H_j ← H_j²,
#                             with H^{⊗k} applied as mode products,
#   :bicgstab, :gmres, :dqgmres  matrix-free Krylov solve of
#                             vec(Y) - vec(M Y H^{⊗k}) = vec(R).
# H^{⊗k} is never formed.

const STRUCTURED_STEIN_ALGORITHMS = (:schur, :bartels_stewart, :doubling, :bicgstab, :gmres, :dqgmres)

@inline uses_schur_forms(algorithm::Symbol) = algorithm === :schur || algorithm === :bartels_stewart

# Y * H^{⊗k}
function kron_power_right(Y::AbstractMatrix, H::AbstractMatrix, k::Int)
    k == 1 && return Y * H
    k == 2 && return kron_right(Y, H, H)
    return kron_right3(Y, H, H, H)
end

# Relative residual of Y = M Y kron(H, H) + R on two rank-one probes x ⊗ y,
# using kron(H, H) (x ⊗ y) = (H x) ⊗ (H y). Costs O(p m²) instead of a full
# residual.
function kron_stein_probe_residual(Y::Matrix{Float64}, M::Matrix{Float64}, H::Matrix{Float64}, R::Matrix{Float64})
    m = size(H, 1)
    worst = 0.0
    for probe in 1:2
        x = [sin(1.3 * i + probe) for i in 1:m]
        y = [cos(0.7 * i + 2 * probe) for i in 1:m]
        v = kron(x, y)
        Kv = kron(H * x, H * y)
        Yv = Y * v
        r = Yv - M * (Y * Kv) - R * v
        scale = max(ℒ.norm(Yv), ℒ.norm(R * v), eps())
        worst = max(worst, ℒ.norm(r) / scale)
    end
    return worst
end

# Same with probes x ⊗ y ⊗ z for Y = M Y kron(H, H, H) + R.
function kron3_stein_probe_residual(Y::Matrix{Float64}, M::Matrix{Float64}, H::Matrix{Float64}, R::Matrix{Float64})
    m = size(H, 1)
    worst = 0.0
    for probe in 1:2
        x = [sin(1.3 * i + probe) for i in 1:m]
        y = [cos(0.7 * i + 2 * probe) for i in 1:m]
        z = [sin(0.4 * i + 3 * probe) for i in 1:m]
        v = kron(x, kron(y, z))
        Kv = kron(H * x, kron(H * y, H * z))
        Yv = Y * v
        r = Yv - M * (Y * Kv) - R * v
        worst = max(worst, ℒ.norm(r) / max(ℒ.norm(Yv), ℒ.norm(R * v), eps()))
    end
    return worst
end

function stein_residual(Y::Matrix{Float64}, M::Matrix{Float64}, H::Matrix{Float64}, R::Matrix{Float64}, k::Int)
    if k == 1
        res = Y - M * Y * H - R
        return ℒ.norm(res) / max(ℒ.norm(Y), ℒ.norm(R), eps())
    elseif k == 2
        return kron_stein_probe_residual(Y, M, H, R)
    else
        return kron3_stein_probe_residual(Y, M, H, R)
    end
end

# Schur kernel (also used for :bartels_stewart).
function stein_schur(M::Matrix{Float64}, H::Matrix{Float64}, R::Matrix{Float64}, k::Int;
                        schur_M = nothing, schur_H = nothing)
    p = size(M, 1)
    m = size(H, 1)
    SM = schur_M === nothing ? complexified_schur(M) : schur_M
    SH = schur_H === nothing ? complexified_schur(H) : schur_H
    U, Tm = SM.Z, SM.T
    Q, Th = SH.Z, SH.T
    if k == 1
        R̂ = U' * R * Q
        Ŷ = zeros(ComplexF64, p, m)
        kron1_triangular!(Ŷ, Tm, Th, R̂, one(ComplexF64))
        return real.(U * Ŷ * Q')
    elseif k == 2
        R̂ = kron_right(U' * R, Q, Q)
        Ŷ = zeros(ComplexF64, p, m * m)
        kron2_triangular!(Ŷ, Tm, Th, R̂, one(ComplexF64))
        return real.(U * kron_right(Ŷ, Q', Q'))
    else
        R̂ = kron_right3(U' * R, Q, Q, Q)
        Ŷ = zeros(ComplexF64, p, m^3)
        kron3_triangular!(Ŷ, Tm, Th, R̂, one(ComplexF64))
        Qa = Matrix(Q')
        return real.(U * kron_right3(Ŷ, Qa, Qa, Qa))
    end
end

# B = Y * H^{⊗k} for square H (m × m), Y p × mᵏ, as mode products, in place.
# A is a work array of the same size as Y. Columns are ordered with the last
# Kronecker factor fastest, as in `kron_right` / `kron_right3`.
function kron_power_right!(B::Matrix{Float64}, Y::Matrix{Float64}, H::Matrix{Float64}, k::Int, A::Matrix{Float64})
    p = size(Y, 1)
    m = size(H, 1)
    if k == 1
        mul_dense!(B, Y, H)
        return B
    end
    # fastest mode: each p × m slice times H
    nslices = m^(k - 1)
    Yv = reshape(Y, p, m, nslices)
    Av = reshape(A, p, m, nslices)
    @inbounds for c in 1:nslices
        mul_dense!(view(Av, :, :, c), view(Yv, :, :, c), H)
    end
    if k == 2
        # slowest mode
        mul_dense!(reshape(B, p * m, m), reshape(A, p * m, m), H)
        return B
    end
    # k == 3: middle mode, then slowest mode
    Av4 = reshape(A, p * m, m, m)
    Bv4 = reshape(B, p * m, m, m)
    @inbounds for c in 1:m
        mul_dense!(view(Bv4, :, :, c), view(Av4, :, :, c), H)
    end
    mul_dense!(reshape(A, p * m * m, m), reshape(B, p * m * m, m), H)
    copyto!(B, A)
    return B
end

# Doubling: after j steps Y = Σ_{i < 2^j} Mⁱ R (H^{⊗k})ⁱ. Two work arrays of
# the size of Y; no allocation per step apart from the small M, H squares.
function stein_doubling(M::Matrix{Float64}, H::Matrix{Float64}, R::Matrix{Float64}, k::Int;
                        maxiter::Int = 64)
    Y = copy(R)
    A = similar(Y)
    B = similar(Y)
    Mj = copy(M)
    Hj = copy(H)
    for _ in 1:maxiter
        kron_power_right!(B, Y, Hj, k, A)     # B = Y Hj^{⊗k}
        mul_dense!(A, Mj, B)                      # A = Mj Y Hj^{⊗k}
        Y .+= A
        nΔ = ℒ.norm(A)
        (nΔ ≤ eps() * max(ℒ.norm(Y), eps()) || !isfinite(nΔ)) && break
        Mj = Mj * Mj
        Hj = Hj * Hj
    end
    return Y
end

# Matrix-free Krylov solve of vec(Y) - vec(M Y H^{⊗k}) = vec(R).
function stein_krylov(M::Matrix{Float64}, H::Matrix{Float64}, R::Matrix{Float64}, k::Int,
                        algorithm::Symbol; tol::Float64 = 1e-10)
    p, nc = size(R)
    N = p * nc
    function stein_operator!(out, v)
        Y = reshape(v, p, nc)
        copyto!(out, v)
        out .-= vec(M * kron_power_right(Y, H, k))
        return out
    end
    op = matrix_free_operator(Float64, N, stein_operator!)
    b = vec(copy(R))
    rtol = min(tol / 100, 1e-12)
    itmax = min(5000, max(500, round(Int, sqrt(N * 10))))
    x, _ = if algorithm == :bicgstab
        Krylov.bicgstab(op, b, rtol = rtol, atol = 0.0, itmax = itmax)
    elseif algorithm == :gmres
        Krylov.gmres(op, b, rtol = rtol, atol = 0.0, itmax = itmax, memory = min(N, 100))
    else
        Krylov.dqgmres(op, b, rtol = rtol, atol = 0.0, itmax = itmax, memory = min(N, 100))
    end
    return Matrix{Float64}(reshape(x, p, nc))
end

# ── Rank reduction (ported from the Rust dsge-core higher-order solver) ─────
#
# M (p × p) and H (m × m) are often rank-deficient: several leads enter
# through the same equations (M = Ā₊; NAWM rank 31 of 47, SW07 13 of 22), and
# lagged variables are combinations of others (H = hx; NAWM rank 62 of 106,
# SW07 17 of 26). With M = Cm Dm (e = rank M) and H = L Nᵀ (r = rank H) and
#   σ = Dm Y L^{⊗k}                                  (e × rᵏ),
# the Stein equation Y = M Y H^{⊗k} + R becomes
#   σ = F σ K^{⊗k} + Dm R L^{⊗k},   F = Dm Cm (e × e),   K = Nᵀ L (r × r),
#   Y = R + Cm σ (Nᵀ)^{⊗k}.
# Exact up to the dropped singular directions (pivoted QR, relative 1e-13 as
# in Rust). The inner solver works on σ; the residual is checked on Y.

const STEIN_RANK_REDUCTION = Ref(true)
const STEIN_RANK_TOLERANCE = 1e-13

# A ≈ C D with C = Q[:, 1:r] (n × r), D (r × n) from a pivoted QR, r the
# numerical rank. Returns (C, D, r).
function low_rank_factor(A::Matrix{Float64}; rtol::Float64 = STEIN_RANK_TOLERANCE)
    n1, n2 = size(A)
    F = ℒ.qr(A, ℒ.ColumnNorm())
    d = abs.(ℒ.diag(F.R))
    r = isempty(d) || d[1] == 0 ? 0 : count(>(rtol * d[1]), d)
    C = Matrix(F.Q)[:, 1:r]
    D = zeros(r, n2)
    D[:, F.p] = F.R[1:r, :]
    return C, D, r
end

# complex Schur form built from the real one (see `complexified_schur`)
struct ComplexifiedSchur
    Z::Matrix{ComplexF64}           # complex Schur vectors Q W
    T::Matrix{ComplexF64}           # upper triangular
    Q::Matrix{Float64}              # real Schur vectors
    W::Matrix{ComplexF64}           # block-diagonal 2x2 rotations
    blocks::Vector{UnitRange{Int}}
end

struct SteinReduction
    reduce_M::Bool
    reduce_H::Bool
    Cm::Matrix{Float64}      # p × e
    Dm::Matrix{Float64}      # e × p
    L::Matrix{Float64}       # m × r
    Nt::Matrix{Float64}      # r × m   (H = L * Nt)
    F::Matrix{Float64}       # e × e   (M if not reduced)
    K::Matrix{Float64}       # r × r   (H if not reduced)
    schur_F::Union{Nothing, ComplexifiedSchur}   # complex Schur forms of F and K (from the real ones)
    schur_K::Union{Nothing, ComplexifiedSchur}
end

"""
    stein_reduction(M, H, algorithm)

Rank factors of `M` and `H` for `solve_stein_structured`, and the complex
Schur forms of the reduced matrices when `algorithm` uses them. Compute once
and pass to every Stein solve with the same `M` and `H`.
"""
function stein_reduction(M::Matrix{Float64}, H::Matrix{Float64}, algorithm::Symbol)
    p = size(M, 1)
    m = size(H, 1)
    reduce_M = false; reduce_H = false
    Cm = zeros(0, 0); Dm = zeros(0, 0); L = zeros(0, 0); Nt = zeros(0, 0)
    F = M; K = H
    if STEIN_RANK_REDUCTION[] && p > 0 && m > 0
        Cm_, Dm_, e = low_rank_factor(M)
        if e < p
            reduce_M = true; Cm = Cm_; Dm = Dm_
        end
        L_, Nt_, r = low_rank_factor(H)
        if r < m
            reduce_H = true; L = L_; Nt = Nt_
        end
        F = reduce_M ? Dm * Cm : M
        K = reduce_H ? Nt * L : H
    end
    schur_based = uses_schur_forms(algorithm) && size(F, 1) > 0 && size(K, 1) > 0
    SF = schur_based ? complexified_schur(F) : nothing
    SK = schur_based ? complexified_schur(K) : nothing
    return SteinReduction(reduce_M, reduce_H, Cm, Dm, L, Nt, F, K, SF, SK)
end

# Y * Fᵏ-Kronecker for a rectangular F (columns of Y in blocks of size(F, 1)).
function kron_power_right_rect(Y::AbstractMatrix, F::AbstractMatrix, k::Int)
    k == 1 && return Y * F
    k == 2 && return kron_right(Y, F, F)
    return kron_right3(Y, F, F, F)
end

function stein_inner_solve(F::Matrix{Float64}, K::Matrix{Float64}, R::Matrix{Float64}, k::Int,
                            algorithm::Symbol, SF, SK, tol::Float64)
    (size(F, 1) == 0 || size(K, 1) == 0) && return zeros(size(F, 1), size(K, 1)^k)
    if uses_schur_forms(algorithm)
        return stein_schur(F, K, R, k, schur_M = SF, schur_H = SK)
    elseif algorithm == :doubling
        return stein_doubling(F, K, R, k)
    else
        # Krylov Stein solves are chosen by the user only: compile them on first use.
        return Base.inferencebarrier(stein_krylov)(F, K, R, k, algorithm, tol = tol)::Matrix{Float64}
    end
end

"""
    solve_stein_structured(M, H, R, k; algorithm, reduction, tol)

Solve `Y = M * Y * H^{⊗k} + R` (`k` = 1, 2 or 3) for `Y` (size p × mᵏ) with
the inner solver `algorithm` (see `STRUCTURED_STEIN_ALGORITHMS`), on the rank
factors of `M` and `H` (see `stein_reduction`; computed here if not given).
Returns `(Y, relative_residual)`.
"""
function solve_stein_structured(M::Matrix{Float64}, H::Matrix{Float64}, R::Matrix{Float64}, k::Int;
                                algorithm::Symbol = :schur, reduction::Union{Nothing, SteinReduction} = nothing,
                                tol::Float64 = 1e-10)
    p = size(M, 1)
    m = size(H, 1)
    if m == 0 || p == 0
        return zeros(p, m^k), 0.0
    end
    red = reduction === nothing ? stein_reduction(M, H, algorithm) : reduction
    Y = if !red.reduce_M && !red.reduce_H
        stein_inner_solve(M, H, R, k, algorithm, red.schur_F, red.schur_K, tol)
    else
        # σ right side: Dm R L^{⊗k}
        RL = red.reduce_H ? kron_power_right_rect(R, red.L, k) : R
        R̃ = red.reduce_M ? red.Dm * RL : RL
        RL = nothing
        σ = stein_inner_solve(red.F, red.K, Matrix{Float64}(R̃), k, algorithm, red.schur_F, red.schur_K, tol)
        R̃ = nothing
        # Y = R + Cm σ (Nᵀ)^{⊗k}; with only H reduced Y = R + M σ (Nᵀ)^{⊗k},
        # with only M reduced Y = R + Cm σ H^{⊗k}
        σN = kron_power_right_rect(σ, red.reduce_H ? red.Nt : H, k)
        Yr = red.reduce_M ? red.Cm * σN : M * σN
        Yr .+= R
        Yr
    end
    all(isfinite, Y) || return Y, Inf
    return Y, stein_residual(Y, M, H, R, k)
end

"""
    solve_kron_stein(M, H, R; algorithm)

Solve `Y = M * Y * kron(H, H) + R` for `Y` (size p × m²). Returns `(Y, relative_residual)`.
"""
solve_kron_stein(M::Matrix{Float64}, H::Matrix{Float64}, R::Matrix{Float64}; kwargs...) =
    solve_stein_structured(M, H, R, 2; kwargs...)

"""
    solve_kron3_stein(M, H, R; algorithm)

Solve `Y = M * Y * kron(H, H, H) + R` for `Y` (size p × m³). Returns `(Y, relative_residual)`.
"""
solve_kron3_stein(M::Matrix{Float64}, H::Matrix{Float64}, R::Matrix{Float64}; kwargs...) =
    solve_stein_structured(M, H, R, 3; kwargs...)

"""
    solve_stein(M, H, R; algorithm)

Solve `Y = M * Y * H + R` for `Y` (size p × m). Returns `(Y, relative_residual)`.
"""
solve_stein(M::Matrix{Float64}, H::Matrix{Float64}, R::Matrix{Float64}; kwargs...) =
    solve_stein_structured(M, H, R, 1; kwargs...)

"""
    second_order_schur_solve_inner(Ā, s, C, i₊, n₋, nₑ; tol, stein_algorithm)

Solve the compressed second-order equation `X = A X B + C` (see the file
header) for `X` (n × compressed pairs). `Ā = A[:, i₊]`, `s = 𝐒₁₋╱𝟏ₑ`.
Returns `(X, solved, Z)` with `Z = X[i₊, :] * B` (used by the pullback).
"""
function second_order_schur_solve_inner(Ā::Matrix{Float64}, s::AbstractMatrix{Float64}, C::Matrix{Float64},
                                    i₊::AbstractVector{Int}, n₋::Int, nₑ::Int; tol::Float64 = 1e-10, stein_algorithm::Symbol = :schur,
                                    reduction::Union{Nothing, SteinReduction} = nothing)
    pidx = second_order_pair_index
    nₑ₋ = n₋ + 1 + nₑ
    n₊ = length(i₊)
    c0 = n₋ + 1
    nc = size(C, 2)
    @assert nc == nₑ₋ * (nₑ₋ + 1) ÷ 2

    Ā₊ = Ā[i₊, :]
    C₊ = C[i₊, :]
    sd = Matrix{Float64}(s)
    hx = sd[1:n₋, 1:n₋]
    SE = [collect(1:n₋); collect(n₋ + 2:nₑ₋)]
    nSE = length(SE)
    G = sd[1:n₋, SE]

    # (x,x) block
    Cxx = Matrix{Float64}(undef, n₊, n₋ * n₋)
    @inbounds for a in 1:n₋, b in 1:n₋
        copyto!(view(Cxx, :, (a - 1) * n₋ + b), view(C₊, :, pidx(a, b)))
    end
    red = reduction === nothing ? stein_reduction(Ā₊, hx, stein_algorithm) : reduction
    Yxx, res_xx = solve_kron_stein(Ā₊, hx, Cxx, reduction = red, algorithm = stein_algorithm, tol = tol)

    # (x,1) block
    Cx1 = C₊[:, [pidx(c0, a) for a in 1:n₋]]
    Yx1, res_x1 = solve_stein(Ā₊, hx, Cx1, reduction = red, algorithm = stein_algorithm, tol = tol)

    if !(res_xx < tol) || !(res_x1 < tol)
        return C, false, zeros(0, 0)
    end

    W = kron_right(Yxx, G, G)
    W1 = Yx1 * G

    pos(i) = i ≤ n₋ ? i : i - 1

    Z = zeros(n₊, nc)
    @inbounds for i in 1:nₑ₋, k in 1:i
        j = pidx(i, k)
        if i == c0 && k == c0
            continue
        elseif i == c0 || k == c0
            o = i == c0 ? k : i
            copyto!(view(Z, :, j), view(W1, :, pos(o)))
        else
            copyto!(view(Z, :, j), view(W, :, (pos(i) - 1) * nSE + pos(k)))
        end
    end

    # (1,1) block: (I - Ā₊) Y₁₁ = Ā₊ Σ Y(e,e) + C₊₁₁, Y(e,e) = Ā₊ Z(e,e) + C₊(e,e)
    zee = zeros(n₊)
    cee = zeros(n₊)
    @inbounds for e in n₋ + 2:nₑ₋
        j = pidx(e, e)
        zee .+= view(Z, :, j)
        cee .+= view(C₊, :, j)
    end
    Σee = Ā₊ * zee + cee
    j11 = pidx(c0, c0)
    lhs = -Ā₊
    @inbounds for i in 1:n₊
        lhs[i, i] += 1
    end
    lu11 = ℒ.lu!(lhs, check = false)
    if !ℒ.issuccess(lu11)
        return C, false, zeros(0, 0)
    end
    Y11 = lu11 \ (Ā₊ * Σee + view(C₊, :, j11))
    Z[:, j11] .= Y11 .+ Σee

    X = Ā * Z
    X .+= C
    return X, all(isfinite, X), Z
end

"""
    second_order_schur_adjoint_inner(Ā, s, Gc, i₊, n₋, nₑ; tol, stein_algorithm)

Solve the adjoint compressed equation `∂C = Aᵀ ∂C Bᵀ + Gc` with the same block
structure as `second_order_schur_solve`. Returns `(∂C, solved)`.
"""
function second_order_schur_adjoint_inner(Ā::Matrix{Float64}, s::AbstractMatrix{Float64}, Gc::AbstractMatrix{Float64},
                                    i₊::AbstractVector{Int}, n₋::Int, nₑ::Int; tol::Float64 = 1e-10, stein_algorithm::Symbol = :schur)
    pidx = second_order_pair_index
    nₑ₋ = n₋ + 1 + nₑ
    n₊ = length(i₊)
    c0 = n₋ + 1
    nc = size(Gc, 2)
    @assert nc == nₑ₋ * (nₑ₋ + 1) ÷ 2

    Ā₊t = Matrix(transpose(Ā[i₊, :]))
    sd = Matrix{Float64}(s)
    hxt = Matrix(transpose(sd[1:n₋, 1:n₋]))
    hut = Matrix(transpose(sd[1:n₋, n₋ + 2:nₑ₋]))
    SE = [collect(1:n₋); collect(n₋ + 2:nₑ₋)]
    nSE = length(SE)
    Gt = Matrix(transpose(sd[1:n₋, SE]))

    # The compressed adjoint equals the full-space adjoint with the symmetric
    # forcing Gs (off-diagonal pairs split in half), read back with weight 2
    # on off-diagonal pairs.
    Gs = Matrix{Float64}(Gc)
    @inbounds for i in 1:nₑ₋, k in 1:i - 1
        view(Gs, :, pidx(i, k)) .*= 0.5
    end
    F = transpose(Ā) * Gs   # n₊ × nc

    j11 = pidx(c0, c0)
    lhs = -Ā₊t
    @inbounds for i in 1:n₊
        lhs[i, i] += 1
    end
    lu11 = ℒ.lu!(lhs, check = false)
    if !ℒ.issuccess(lu11)
        return Gc, false
    end
    Q11 = lu11 \ F[:, j11]
    AQ11 = Ā₊t * Q11

    # Known Q on (SE × SE) pairs that contain a shock
    Qk = zeros(n₊, nSE * nSE)
    @inbounds for α in 1:nSE, β in 1:nSE
        i = SE[α]
        k = SE[β]
        (i ≤ n₋ && k ≤ n₋) && continue
        col = view(Qk, :, (α - 1) * nSE + β)
        copyto!(col, view(F, :, pidx(i, k)))
        if i == k
            col .+= AQ11
        end
    end
    rest = kron_right(Qk, Gt, Gt)   # n₊ × n₋²

    Fxx = Matrix{Float64}(undef, n₊, n₋ * n₋)
    @inbounds for a in 1:n₋, b in 1:n₋
        copyto!(view(Fxx, :, (a - 1) * n₋ + b), view(F, :, pidx(a, b)))
    end
    red = stein_reduction(Ā₊t, hxt, stein_algorithm)
    Qxx, res_xx = solve_kron_stein(Ā₊t, hxt, Ā₊t * rest + Fxx, reduction = red, algorithm = stein_algorithm, tol = tol)

    QE1 = F[:, [pidx(c0, e) for e in n₋ + 2:nₑ₋]]
    Fx1 = F[:, [pidx(c0, a) for a in 1:n₋]]
    QE1hu = QE1 * hut
    Qx1, res_x1 = solve_stein(Ā₊t, hxt, Ā₊t * QE1hu + Fx1, reduction = red, algorithm = stein_algorithm, tol = tol)

    if !(res_xx < tol) || !(res_x1 < tol)
        return Gc, false
    end

    Vxx = kron_right(Qxx, hxt, hxt)
    Vxx .+= rest
    Vx1 = Qx1 * hxt
    Vx1 .+= QE1hu

    ∂C = Matrix{Float64}(Gc)
    @inbounds for a in 1:n₋, b in 1:a
        j = pidx(a, b)
        f = a == b ? 1.0 : 2.0
        for (r, ir) in enumerate(i₊)
            ∂C[ir, j] += f * Vxx[r, (a - 1) * n₋ + b]
        end
    end
    @inbounds for a in 1:n₋
        j = pidx(c0, a)
        for (r, ir) in enumerate(i₊)
            ∂C[ir, j] += 2.0 * Vx1[r, a]
        end
    end
    @inbounds for (r, ir) in enumerate(i₊)
        ∂C[ir, j11] += Q11[r]
    end
    @inbounds for e in n₋ + 2:nₑ₋
        j = pidx(e, e)
        for (r, ir) in enumerate(i₊)
            ∂C[ir, j] += Q11[r]
        end
    end
    return ∂C, all(isfinite, ∂C)
end

"""
    kron_right_pullback!(∂F, ∂G, L, Y, F, G)

Add the gradients of `⟨L, Y * kron(F, G)⟩` with respect to `F` and `G` to
`∂F` and `∂G` (they may be the same array). Same column layout as `kron_right`.
"""
function kron_right_pullback!(∂F::AbstractMatrix, ∂G::AbstractMatrix, L::AbstractMatrix,
                                Y::AbstractMatrix, F::AbstractMatrix, G::AbstractMatrix)
    p = size(Y, 1)
    mF, kF = size(F)
    mG, kG = size(G)
    R = promote_type(eltype(Y), eltype(L), eltype(F), eltype(G))
    Yd = Y isa Matrix{R} ? Y : Matrix{R}(Y)
    Ld = L isa Matrix{R} ? L : Matrix{R}(L)
    Y3 = reshape(Yd, p, mG, mF)
    L3 = reshape(Ld, p, kG, kF)
    Gt = Matrix{R}(transpose(G))
    # ∂F[c, a] = Σ_{p,d} Y[p, (c,d)] Σ_b L[p, (a,b)] G[d, b]
    M = Array{R}(undef, p, mG, kF)
    @inbounds for a in 1:kF
        mul_dense!(view(M, :, :, a), view(L3, :, :, a), Gt)
    end
    mul_dense!(∂F, transpose(reshape(Yd, p * mG, mF)), reshape(M, p * mG, kF), true, true)
    # ∂G[d, b] = Σ_{p,c} Y[p, (c,d)] Σ_a L[p, (a,b)] F[c, a]
    N3 = reshape(reshape(Ld, p * kG, kF) * transpose(F), p, kG, mF)
    @inbounds for c in 1:mF
        mul_dense!(∂G, transpose(view(Y3, :, :, c)), view(N3, :, :, c), true, true)
    end
    return ∂F, ∂G
end

"""
    second_order_hessian_forcing(∇₂, M)

Return `∇₂ * compressed_kron²(M)` as a dense matrix, built equation by
equation: row `r` is the lower triangle of `M' H_r M`, with `H_r` the
symmetric Hessian of equation `r` on its own support. `∇₂` uses the
compressed pair columns `(i, k)`, `i ≥ k`.
"""
function second_order_hessian_forcing(∇₂::SparseMatrixCSC{Float64}, M::AbstractMatrix{Float64})
    n = size(∇₂, 1)
    N, q = size(M)
    @assert size(∇₂, 2) == N * (N + 1) ÷ 2
    nc = q * (q + 1) ÷ 2
    Md = Matrix{Float64}(M)
    ∇₂t = sparse(transpose(∇₂))
    outT = zeros(nc, n)
    slot = zeros(Int, N)
    supp = Int[]
    us = Int[]
    vs = Int[]
    Cr = zeros(q, q)
    # Row-local Hessian blocks reuse buffers that grow to the largest support
    # seen; `buffer_matrix` gives contiguous (BLAS-ready) matrices on them.
    Hbuf = Float64[]
    Msbuf = Float64[]
    Tbuf = Float64[]
    @inbounds for r in 1:n
        rng = ∇₂t.colptr[r]:∇₂t.colptr[r + 1] - 1
        isempty(rng) && continue
        empty!(supp); empty!(us); empty!(vs)
        for idx in rng
            j = ∇₂t.rowval[idx]
            i = (isqrt(8 * j - 7) + 1) ÷ 2
            k = j - (i * (i - 1)) ÷ 2
            push!(us, i); push!(vs, k)
            if slot[i] == 0
                push!(supp, i); slot[i] = length(supp)
            end
            if slot[k] == 0
                push!(supp, k); slot[k] = length(supp)
            end
        end
        s = length(supp)
        Hr = buffer_matrix(Hbuf, s, s)
        fill!(Hr, 0.0)
        for (t_, idx) in enumerate(rng)
            a = slot[us[t_]]
            b = slot[vs[t_]]
            v = ∇₂t.nzval[idx]
            Hr[a, b] = v
            Hr[b, a] = v
        end
        Ms = buffer_matrix(Msbuf, s, q)
        for c in 1:q, a in 1:s
            Ms[a, c] = Md[supp[a], c]
        end
        T = buffer_matrix(Tbuf, s, q)
        mul_dense!(T, Hr, Ms)
        mul_dense!(Cr, transpose(Ms), T)
        col = view(outT, :, r)
        for i in 1:q
            base = (i * (i - 1)) ÷ 2
            for k in 1:i
                col[base + k] = Cr[k, i]
            end
        end
        for i in supp
            slot[i] = 0
        end
    end
    return Matrix(transpose(outT))
end

"""
    schur_perturbation_solve_dual(order, Ā, s, C, i₊, n₋, nₑ; tol, stein_algorithm)

State-block Schur solve of the second (`Val(2)`) or third (`Val(3)`) order
equation for AD number types. ForwardDiffExt adds the method for
`ForwardDiff.Dual`; this fallback returns `(C, false)`, so the caller uses
the generic Sylvester solver.
"""
schur_perturbation_solve_dual(::Val, Ā, s, C, i₊, n₋::Int, nₑ::Int; tol::Float64 = 1e-10, stein_algorithm::Symbol = :schur) = (C, false)

"""
    second_order_schur_dZ(X₊, G, dG, n₋, nₑ)

Directional derivative of `Z = X₊ B(s)` in the state rows `G = s[1:n₋, SE]`
of `s`, along `dG`, with `X₊` fixed (compressed pair columns).
"""
function second_order_schur_dZ(X₊::Matrix{Float64}, G::Matrix{Float64}, dG::Matrix{Float64}, n₋::Int, nₑ::Int)
    pidx = second_order_pair_index
    nₑ₋ = n₋ + 1 + nₑ
    c0 = n₋ + 1
    p = size(X₊, 1)
    nSE = nₑ₋ - 1
    nc = nₑ₋ * (nₑ₋ + 1) ÷ 2
    Yxx = Matrix{Float64}(undef, p, n₋ * n₋)
    @inbounds for a in 1:n₋, b in 1:n₋
        copyto!(view(Yxx, :, (a - 1) * n₋ + b), view(X₊, :, pidx(a, b)))
    end
    Yx1 = X₊[:, [pidx(c0, a) for a in 1:n₋]]
    T = kron_right(Yxx, dG, G)
    dW1 = Yx1 * dG
    pos(i) = i ≤ n₋ ? i : i - 1
    dZ = zeros(p, nc)
    @inbounds for i in 1:nₑ₋, k in 1:i
        j = pidx(i, k)
        if i == c0 && k == c0
            continue
        elseif i == c0 || k == c0
            o = i == c0 ? k : i
            copyto!(view(dZ, :, j), view(dW1, :, pos(o)))
        else
            α = pos(i); β = pos(k)
            view(dZ, :, j) .= view(T, :, (α - 1) * nSE + β) .+ view(T, :, (β - 1) * nSE + α)
        end
    end
    return dZ
end

# ── Entry points with retry ──────────────────────────────────────────────────
# The block split is always used. `stein_algorithm` chooses the inner Stein
# solver. If it fails, the Schur kernel and then doubling are tried before
# the caller falls back to the full Sylvester equation.

"""
    second_order_schur_solve(Ā, s, C, i₊, n₋, nₑ; tol, stein_algorithm)

Structured solve of the compressed second-order equation `X = A X B + C`
(see `second_order_schur_solve_inner`). `stein_algorithm` is one of
`STRUCTURED_STEIN_ALGORITHMS`. Returns `(X, solved, Z)`.
"""
function second_order_schur_solve(Ā::Matrix{Float64}, s::AbstractMatrix{Float64}, C::Matrix{Float64},
                                    i₊::AbstractVector{Int}, n₋::Int, nₑ::Int; tol::Float64 = 1e-10,
                                    stein_algorithm::Symbol = :schur, reduction::Union{Nothing, SteinReduction} = nothing)
    X, solved, Z = second_order_schur_solve_inner(Ā, s, C, i₊, n₋, nₑ, tol = tol, stein_algorithm = stein_algorithm,
                                                    reduction = reduction)
    # retry with the Schur kernel, then with doubling
    for alg in (:schur, :doubling)
        (solved || alg == stein_algorithm || (alg == :schur && uses_schur_forms(stein_algorithm))) && continue
        @debug "Structured Stein solve with $stein_algorithm failed, retrying with $alg"
        X, solved, Z = second_order_schur_solve_inner(Ā, s, C, i₊, n₋, nₑ, tol = tol, stein_algorithm = alg)
    end
    return X, solved, Z
end

"""
    second_order_schur_adjoint(Ā, s, Gc, i₊, n₋, nₑ; tol, stein_algorithm)

Structured adjoint solve (see `second_order_schur_adjoint_inner`). Returns `(∂C, solved)`.
"""
function second_order_schur_adjoint(Ā::Matrix{Float64}, s::AbstractMatrix{Float64}, Gc::AbstractMatrix{Float64},
                                    i₊::AbstractVector{Int}, n₋::Int, nₑ::Int; tol::Float64 = 1e-10,
                                    stein_algorithm::Symbol = :schur)
    ∂C, solved = second_order_schur_adjoint_inner(Ā, s, Gc, i₊, n₋, nₑ, tol = tol, stein_algorithm = stein_algorithm)
    for alg in (:schur, :doubling)
        (solved || alg == stein_algorithm || (alg == :schur && uses_schur_forms(stein_algorithm))) && continue
        @debug "Structured Stein adjoint solve with $stein_algorithm failed, retrying with $alg"
        ∂C, solved = second_order_schur_adjoint_inner(Ā, s, Gc, i₊, n₋, nₑ, tol = tol, stein_algorithm = alg)
    end
    return ∂C, solved
end
