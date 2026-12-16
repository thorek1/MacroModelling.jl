@stable default_mode = "disable" begin

# Pruned third-order covariance in closed form (Gaussian shocks), ported from
# the Rust dsge-core `higher_order/moments3.rs`.
#
# With ξₜ = [x_{t-1}; εₜ] (first-order part, Γ = E[ξξᵀ] = diag(Σx, I),
# P = [hx hε]), the second-order state part S (centred, mean m) and the
# third-order state part R, the pruned policy is y = y_even + O with
#
#   O_t = α ξ_t + ξ_tᵀ E S_{t-1} + ⅙ G3 :ξ_t³: + gx R_{t-1},
#   R_t = hx R_{t-1} + (same innovation functional for the states, without P ξ),
#   α   = [gx gε] + ½ Γy + E m + ½ G3:Γ          (Wick: ⅙G3ξ³ = ⅙G3:ξ³: + ½(G3:Γ)ξ).
#
# O is odd and y_even even, so Var(y) = Σʸ₂ - Σʸ₁ + Var(O). O splits into the
# first and third Wiener chaos, which are uncorrelated. Each is
# Π_y X_t + gx R_{t-1} for a linear system X' = 𝒜X + ν:
#   chaos 1: X = (ξ, M),        M = P₁[x_{t-1} ⊗ S_{t-1}] (nx × nx),
#            M' = (hx⊗hx) M + D ξ,  D[(u,c), :] = (P Γ H_c)[u, :];
#   chaos 3: X = (W, Z_x, Z_ε), W = :ξ³:, Z = P₃[ξ_t ⊗ S_{t-1}],
#            Z_x' = (hx⊗hx) Z_x + (hε⊗hx) Z_ε + ½ (P⊗H) W,  Z_ε an innovation.
# For each part
#   Var(O) = Π_y V Π_yᵀ + gx Σ_R gxᵀ + Π_y K gxᵀ + gx Kᵀ Π_yᵀ,
#   K = Cov(X_t, R_{t-1}) = 𝒜 (V Π_xᵀ + K hxᵀ),
#   Σ_R = hx Σ_R hxᵀ + Π_x V Π_xᵀ + hx (Π_x K)ᵀ + (Π_x K) hxᵀ.
# V enters only through V Πᵀ: closed forms by Isserlis, Cov(M, x) = V_c from the
# second-order moments, and Stein equations with hx on every mode for Var(M),
# Var(Z_x) (nx⁴) and the K blocks (nx³, nx⁴).
#
# Index conventions (column-major, first index fastest):
#   G[a, b, i]      second-order curvature of row i on ξ (symmetric),
#   G3[a, b, d, i]  third-order curvature of row i on ξ (symmetric), y ∋ ⅙ G3 ξ³,
#   Γy[a, i]        risk slope, y ∋ ½ Γy ξ,
#   V3[u, b, c]     V_c[u, b] = Cov(S_c, x_u x_b),
#   matrices over (u, c) pairs use u fastest.

const PRUNED_THIRD_ORDER_CLOSED_FORM = Ref(true)
const PRUNED_THIRD_ORDER_CLOSED_FORM_MAX_NX4 = Ref(60_000_000)
const PRUNED_THIRD_ORDER_SCHUR_MAX_NX4 = Ref(2_000_000)

# X ×ₘ A: (X ×ₘ A)[…, i, …] = Σₖ A[i, k] X[…, k, …].
function modemul(X::Array{Float64, N}, A::AbstractMatrix{Float64}, m::Int) where N
    sz = size(X)
    r = size(A, 1)
    if m == 1
        return reshape(A * reshape(X, sz[1], :), ntuple(k -> k == 1 ? r : sz[k], N))
    elseif m == N
        return reshape(reshape(X, :, sz[N]) * transpose(A), ntuple(k -> k == N ? r : sz[k], N))
    else
        pre = prod(sz[1:m-1])
        post = prod(sz[m+1:N])
        X3 = reshape(X, pre, sz[m], post)
        out = Array{Float64}(undef, pre, r, post)
        At = transpose(A)
        @inbounds for k in 1:post
            mul_dense!(view(out, :, :, k), view(X3, :, :, k), At)
        end
        return reshape(out, ntuple(k -> k == m ? r : sz[k], N))
    end
end

# Gradient of ⟨Λ, X ×ₘ A⟩ with respect to A.
function modemul_gradA(Λ::Array{Float64, N}, X::Array{Float64, N}, m::Int) where N
    sz = size(X)
    szΛ = size(Λ)
    if m == 1
        return reshape(Λ, szΛ[1], :) * transpose(reshape(X, sz[1], :))
    elseif m == N
        return transpose(reshape(Λ, :, szΛ[N])) * reshape(X, :, sz[N])
    else
        pre = prod(sz[1:m-1])
        post = prod(sz[m+1:N])
        Λ3 = reshape(Λ, pre, szΛ[m], post)
        X3 = reshape(X, pre, sz[m], post)
        out = zeros(szΛ[m], sz[m])
        @inbounds for k in 1:post
            mul_dense!(out, transpose(view(Λ3, :, :, k)), view(X3, :, :, k), 1.0, 1.0)
        end
        return out
    end
end

# X = X ×₁ hx ×₂ hx … ×_K hx + R for a K-mode tensor (every mode nx).
struct HxStein
    hx::Matrix{Float64}
    hxᵗ::Matrix{Float64}
    SM::Union{Nothing, ComplexifiedSchur}
    SH::Union{Nothing, ComplexifiedSchur}
end

function HxStein(hx::Matrix{Float64}; use_schur::Bool = true)
    hxᵗ = Matrix(hx')
    if use_schur
        return HxStein(hx, hxᵗ, complexified_schur(hx), complexified_schur(hxᵗ))
    else
        return HxStein(hx, hxᵗ, nothing, nothing)
    end
end

function hx_stein_solve(S::HxStein, R::Array{Float64, N}; adjoint::Bool = false) where N
    nx = size(S.hx, 1)
    Rm = reshape(R, nx, :)
    M, H = adjoint ? (S.hxᵗ, S.hx) : (S.hx, S.hxᵗ)
    SM, SH = adjoint ? (S.SH, S.SM) : (S.SM, S.SH)
    k = N - 1
    X = if SM !== nothing && SH !== nothing
        stein_schur(M, H, Matrix{Float64}(Rm), k, schur_M = SM, schur_H = SH)
    else
        stein_doubling(M, H, Matrix{Float64}(Rm), k)
    end
    return reshape(X, size(R)), stein_residual(X, M, H, Matrix{Float64}(Rm), k)
end

# ∂hx of ⟨Λ, X ×₁ hx … ×_K hx⟩.
function hx_stein_gradient(Λ::Array{Float64, N}, X::Array{Float64, N}, hx::Matrix{Float64}) where N
    ∂hx = zeros(size(hx))
    for m in 1:N
        Y = X
        for i in 1:N
            i == m && continue
            Y = modemul(Y, hx, i)
        end
        ∂hx .+= modemul_gradA(Λ, Y, m)
    end
    return ∂hx
end

# T[u, c, u', c'] = Σ_b K[u, b, c'] R[b, u', c] as an nx² × nx² matrix.
function swapped_product(K::Array{Float64, 3}, R::Array{Float64, 3})
    nx, w, _ = size(K)
    Km = reshape(permutedims(K, (1, 3, 2)), nx * nx, w)      # [(u, c'), b]
    Rm = reshape(R, w, nx * nx)                               # [b, (u', c)]
    M = reshape(Km * Rm, nx, nx, nx, nx)                      # [u, c', u', c]
    return reshape(permutedims(M, (1, 4, 3, 2)), nx * nx, nx * nx)
end

function swapped_product_adjoint(∂T::Matrix{Float64}, K::Array{Float64, 3}, R::Array{Float64, 3})
    nx, w, _ = size(K)
    ∂M = reshape(permutedims(reshape(∂T, nx, nx, nx, nx), (1, 4, 3, 2)), nx * nx, nx * nx)
    Km = reshape(permutedims(K, (1, 3, 2)), nx * nx, w)
    Rm = reshape(R, w, nx * nx)
    ∂Km = ∂M * Rm'
    ∂Rm = Km' * ∂M
    ∂K = permutedims(reshape(∂Km, nx, nx, w), (1, 3, 2))
    return ∂K, reshape(∂Rm, w, nx, nx)
end

# Var(O) of one chaos part from Π_y V Π_yᵀ, Π_y K, Π_x V Π_xᵀ, Π_x K.
function chaos_combine(pvp::Matrix{Float64}, pk::Matrix{Float64}, xvx::Matrix{Float64}, xk::Matrix{Float64},
                       hx::Matrix{Float64}, gx::Matrix{Float64}, lyap_ws::lyapunov_workspace;
                       lyapunov_algorithm::Symbol, tol::SolverTolerances, verbose::Bool)
    hk = hx * xk'
    C = xvx + hk + hk'
    C = (C + C') ./ 2
    Σ_raw, info = solve_lyapunov_equation(hx, C, lyap_ws, lyapunov_algorithm = lyapunov_algorithm, tol = tol, verbose = verbose)
    ΣR = Matrix{Float64}(Σ_raw)
    pkg = pk * gx'
    out = pvp + gx * ΣR * gx' + pkg + pkg'
    return out, ΣR, info
end

# Symmetric cubic curvature and risk slope of 𝐒₃ (n × nz³, full Kronecker
# columns of z = [states; volatility; shocks], y₃ = 𝐒₃ (z⊗z⊗z) / 6).
function pruned_cubic_curvatures(𝐒₃f::AbstractMatrix{Float64}, nx::Int, nᵉ::Int)
    n = size(𝐒₃f, 1)
    nz = nx + 1 + nᵉ
    ns = nx + nᵉ
    G3 = zeros(ns, ns, ns, n)
    Γy = zeros(ns, n)
    S = 𝐒₃f isa SparseMatrixCSC{Float64, Int} ? 𝐒₃f : sparse(𝐒₃f)
    rows = SparseArrays.rowvals(S)
    vals = SparseArrays.nonzeros(S)
    σ = nx + 1
    pos(p) = p <= nx ? p : p - 1
    @inbounds for k in 1:size(S, 2)
        p, rest = divrem(k - 1, nz * nz)
        q, r = divrem(rest, nz)
        p += 1; q += 1; r += 1
        nσ = (p == σ) + (q == σ) + (r == σ)
        if nσ == 0
            a, b, d = pos(p), pos(q), pos(r)
            for idx in SparseArrays.nzrange(S, k)
                v = vals[idx] / 6
                i = rows[idx]
                G3[a, b, d, i] += v; G3[a, d, b, i] += v
                G3[b, a, d, i] += v; G3[b, d, a, i] += v
                G3[d, a, b, i] += v; G3[d, b, a, i] += v
            end
        elseif nσ == 2
            a = p != σ ? pos(p) : (q != σ ? pos(q) : pos(r))
            for idx in SparseArrays.nzrange(S, k)
                Γy[a, rows[idx]] += vals[idx] / 3
            end
        end
    end
    return G3, Γy
end

function pruned_cubic_curvatures_adjoint(∂G3::AbstractArray{Float64, 4}, ∂Γy::AbstractMatrix{Float64}, nx::Int, nᵉ::Int)
    n = size(∂G3, 4)
    nz = nx + 1 + nᵉ
    σ = nx + 1
    pos(p) = p <= nx ? p : p - 1
    ∂S = zeros(n, nz^3)
    @inbounds for r in 1:nz, q in 1:nz, p in 1:nz
        k = (p - 1) * nz * nz + (q - 1) * nz + r
        nσ = (p == σ) + (q == σ) + (r == σ)
        if nσ == 0
            a, b, d = pos(p), pos(q), pos(r)
            for i in 1:n
                ∂S[i, k] = (∂G3[a, b, d, i] + ∂G3[a, d, b, i] + ∂G3[b, a, d, i] +
                            ∂G3[b, d, a, i] + ∂G3[d, a, b, i] + ∂G3[d, b, a, i]) / 6
            end
        elseif nσ == 2
            a = p != σ ? pos(p) : (q != σ ? pos(q) : pos(r))
            for i in 1:n
                ∂S[i, k] = ∂Γy[a, i] / 3
            end
        end
    end
    return ∂S
end

# Adjoint of `chaos_combine` for the cotangent D of `out`.
function chaos_combine_adjoint(D::Matrix{Float64}, pk::Matrix{Float64}, ΣR::Matrix{Float64}, xk::Matrix{Float64},
                               hx::Matrix{Float64}, gx::Matrix{Float64}, lyap_ws::lyapunov_workspace;
                               lyapunov_algorithm::Symbol, tol::SolverTolerances, verbose::Bool)
    Ds = D + D'
    ∂pvp = copy(D)
    ∂pk = Ds * gx
    ∂gx = Ds * pk + Ds * (gx * ΣR)
    ∂ΣR = gx' * D * gx
    ∂ΣR = (∂ΣR + ∂ΣR') ./ 2
    λ_raw, _ = solve_lyapunov_equation(Matrix(hx'), ∂ΣR, lyap_ws, lyapunov_algorithm = lyapunov_algorithm, tol = tol, verbose = verbose)
    λ = Matrix{Float64}(λ_raw)
    λ = (λ + λ') ./ 2
    ∂hx = 2 .* (λ * hx * ΣR) + 2 .* (λ * xk)
    ∂xk = 2 .* (λ * hx)
    return ∂pvp, ∂pk, λ, ∂xk, ∂gx, ∂hx
end

# Adjoint of Y = X ×ₘ₁ A ×ₘ₂ B (applied in that order): returns ∂X, adds to ∂A, ∂B.
function modemul2_adjoint!(∂A::Matrix{Float64}, ∂B::Matrix{Float64}, ∂Y::Array{Float64, N}, X::Array{Float64, N},
                           A::Matrix{Float64}, B::Matrix{Float64}, m1::Int, m2::Int) where N
    Y1 = modemul(X, A, m1)
    ∂Y1 = modemul(∂Y, Matrix(B'), m2)
    ∂B .+= modemul_gradA(∂Y, Y1, m2)
    ∂A .+= modemul_gradA(∂Y1, X, m1)
    return modemul(∂Y1, Matrix(A'), m1)
end

# Adjoint of X = stein(R) (hx on every mode): returns ∂R, adds to ∂hx.
function hx_stein_adjoint!(∂hx::Matrix{Float64}, hs::HxStein, ∂X::Array{Float64, N}, X::Array{Float64, N}) where N
    Λ, _ = hx_stein_solve(hs, ∂X, adjoint = true)
    ∂hx .+= hx_stein_gradient(Λ, X, hs.hx)
    return Λ
end

# Adjoint of K = kron(A, B) (all nx × nx): ∂A = Mᵀ vec(B), ∂B = M vec(A).
function kron_adjoint_matrix(∂K::Matrix{Float64}, nx::Int)
    return reshape(permutedims(reshape(∂K, nx, nx, nx, nx), (1, 3, 2, 4)), nx * nx, nx * nx)   # [(iB, jB), (iA, jA)]
end

struct PrunedThirdMoments
    Σʸ₃::Matrix{Float64}
    solved::Bool
    tape::Any
end

"""
    pruned_third_core(gx, ge, Σx, G, m, V3, ΣS, G3, Γy, iˢ, nᵉ, lyap_ws; ...)

Odd-part variance Var(O) = out1 + out3 of the pruned third-order solution.
Returns `(out, tape, ok)`; `tape` feeds `pruned_third_core_pullback`.
"""
function pruned_third_core_impl(gx::Matrix{Float64}, ge::Matrix{Float64}, Σx::Matrix{Float64},
                           G::Array{Float64, 3}, m::Vector{Float64}, V3::Array{Float64, 3}, ΣS::Matrix{Float64},
                           G3::Array{Float64, 4}, Γy::Matrix{Float64}, iˢ::Vector{Int}, nᵉ::Int,
                           lyap_ws::lyapunov_workspace;
                           lyapunov_algorithm::Symbol = :doubling,
                           tol::SolverTolerances = SolverTolerances(),
                           verbose::Bool = false)
    n = size(gx, 1)
    nx = length(iˢ)
    ns = nx + nᵉ
    nx2 = nx * nx

    hx = gx[iˢ, :]
    he = ge[iˢ, :]
    Γ = zeros(ns, ns)
    Γ[1:nx, 1:nx] .= Σx
    @inbounds for i in nx+1:ns
        Γ[i, i] = 1.0
    end

    P = hcat(hx, he)
    PΓ = P * Γ
    H3 = G[:, :, iˢ]
    E = G[:, 1:nx, :]                                        # (ns, nx, n)
    Es = E[:, :, iˢ]

    hs = HxStein(hx, use_schur = nx^4 <= PRUNED_THIRD_ORDER_SCHUR_MAX_NX4[])

    # ── chaos 1 ──
    Em = zeros(n, ns)
    @inbounds for i in 1:n
        mul_dense!(view(Em, i, :), view(E, :, :, i), m)
    end
    G3Γ = Matrix(reshape(reshape(G3, ns * ns, ns * n)' * vec(Γ), ns, n)')
    α = hcat(gx, ge) + 0.5 .* Γy' + Em + 0.5 .* G3Γ
    αx = α[iˢ, :] - P
    Ex = Matrix(reshape(G[1:nx, 1:nx, :], nx2, n)')
    Exs = Ex[iˢ, :]

    KC = reshape(PΓ * reshape(H3, ns, ns * nx), nx, ns, nx)  # [u, b, c] = (PΓH_c)[u, b]
    D = reshape(permutedims(KC, (1, 3, 2)), nx2, ns)         # [(u, c), b]
    Dx = D[:, 1:nx]
    VMx = reshape(permutedims(V3, (1, 3, 2)), nx2, nx)       # [(u, c), b] = V_c[u, b]
    hVMx = reshape(modemul(modemul(reshape(VMx, nx, nx, nx), hx, 1), hx, 2), nx2, nx)
    Q1 = D * Γ * D'
    Q1a = hVMx * Dx'
    Q1 .+= Q1a .+ Q1a'
    VMM, res1 = hx_stein_solve(hs, reshape(Q1, nx, nx, nx, nx))
    VMMm = reshape(VMM, nx2, nx2)

    Aξ = Γ * α'
    Aξ[1:nx, :] .+= VMx' * Ex'
    AM = VMx * α[:, 1:nx]' + VMMm * Ex'
    pvp1 = α * Aξ + Ex * AM
    Bξ = Γ * αx'
    Bξ[1:nx, :] .+= VMx' * Exs'
    BM = VMx * αx[:, 1:nx]' + VMMm * Exs'
    xvx1 = αx * Bξ + Exs * BM

    K̃, res2 = hx_stein_solve(hs, P * Bξ)
    sξ = copy(Bξ)
    sξ[1:nx, :] .+= K̃ * hx'
    RKM = reshape(modemul(modemul(reshape(BM, nx, nx, nx), hx, 1), hx, 2), nx2, nx) + D * sξ
    KM, res3 = hx_stein_solve(hs, reshape(RKM, nx, nx, nx))
    KMm = reshape(KM, nx2, nx)
    pk1 = α[:, 1:nx] * K̃ + Ex * KMm
    xk1 = αx[:, 1:nx] * K̃ + Exs * KMm

    out1, ΣR1, info1 = chaos_combine(pvp1, pk1, xvx1, xk1, hx, gx, lyap_ws;
                                     lyapunov_algorithm = lyapunov_algorithm, tol = tol, verbose = verbose)

    # ── chaos 3 ──
    G3m = reshape(G3, ns^3, n)
    X1g = modemul(G3, Γ, 1)
    X2g = modemul(X1g, Γ, 2)
    G3Γ3 = modemul(X2g, Γ, 3)
    gram = (G3m' * reshape(G3Γ3, ns^3, n)) ./ 6

    Vmat = reshape(V3, nx2, nx)                               # [(b, d), c]
    G3xx = reshape(G3[1:nx, 1:nx, :, :], nx2, ns * n)         # [(b, d), (a, i)]
    tv = reshape(G3xx' * Vmat, ns, n, nx)                     # [a, i, c]
    Γtv = reshape(Γ * reshape(tv, ns, n * nx), ns, n, nx)
    Γtvp = permutedims(Γtv, (1, 3, 2))                        # [a, c, i]
    Tm = reshape(E, ns * nx, n)' * reshape(Γtvp, ns * nx, n)
    Eε = E[nx+1:ns, :, :]                                     # (nε, nx, n)
    ES = modemul(Eε, ΣS, 2)                                   # [e, c', i] (ΣS symmetric)
    Teps = reshape(Eε, nᵉ * nx, n)' * reshape(ES, nᵉ * nx, n)

    ΓH = reshape(Γ * reshape(H3, ns, ns * nx), ns, ns, nx)    # Γ H_c
    t = reshape(permutedims(ΓH, (2, 1, 3)), ns * ns, nx)' * reshape(ΓH, ns * ns, nx)
    Hxxm = reshape(H3[1:nx, 1:nx, :], nx2, nx)
    inner = Vmat' * Hxxm                                      # [c2, c'] = ⟨V_c2, H_c',xx⟩
    hin = hx * inner
    pgp = PΓ * P'
    HH = he * he'
    HS = hx * ΣS * hx'
    W3 = modemul(V3, hx, 3)                                   # W_c = Σ hx[c, c2] V_c2
    Wh = modemul(W3, hx, 2)                                   # [b, u', c] = (W_c hxᵀ)[b, u']
    KCx = KC[:, 1:nx, :]
    Ysw = swapped_product(KCx, Wh)
    ΓKt = reshape(Γ * reshape(permutedims(KC, (2, 1, 3)), ns, nx * nx), ns, nx, nx)  # [b', u', c] = (Γ K_cᵀ)[b', u']
    Gt = swapped_product(KC, ΓKt)
    Q3 = ℒ.kron(HS, HH) + 0.5 .* (ℒ.kron(t, pgp) + ℒ.kron(hin, pgp) + ℒ.kron(Matrix(hin'), pgp)) + Gt + Ysw + Ysw'
    VZZ, res4 = hx_stein_solve(hs, reshape(Q3, nx, nx, nx, nx))
    VZZm = reshape(VZZ, nx2, nx2)

    Σxtv = reshape(Σx * reshape(tv[1:nx, :, :], nx, n * nx), nx, n, nx)   # [u, i, c]
    VZE = VZZm * Ex'
    pvp3 = gram + 0.5 .* (Tm + Tm') + Ex * VZE + Teps

    BZx = 0.5 .* reshape(permutedims(Σxtv[:, iˢ, :], (1, 3, 2)), nx2, nx) + VZE[:, iˢ]
    BZε = permutedims(0.5 .* tv[nx+1:ns, iˢ, :], (1, 3, 2)) + ES[:, :, iˢ]   # [e, c, j]

    # κ₀[a, b, d, j] = G3_j ×(PΓ)³ + Sym₃(Σ_c (PΓE_j)[:, c] ⊗ hx V_c hxᵀ)
    G3s = G3[:, :, :, iˢ]
    Y1g = modemul(G3s, PΓ, 1)
    Y2g = modemul(Y1g, PΓ, 2)
    κG = modemul(Y2g, PΓ, 3)
    PΓE = reshape(PΓ * reshape(Es, ns, nx * nx), nx, nx, nx) # [a, c, j]
    hV = modemul(V3, hx, 1)                                   # [u, β, c]
    hVh = modemul(hV, hx, 2)                                  # [b, d, c]
    Zt = zeros(nx, nx, nx, nx)                                # [a, b, d, j]
    hVhm = reshape(hVh, nx2, nx)
    @inbounds for j in 1:nx
        mul_dense!(reshape(view(Zt, :, :, :, j), nx, nx2), view(PΓE, :, :, j), hVhm')
    end
    κ0 = κG + Zt + permutedims(Zt, (2, 1, 3, 4)) + permutedims(Zt, (2, 3, 1, 4))
    κ, res5 = hx_stein_solve(hs, κ0)

    # J (B_W + K_W hxᵀ), J = ½ (P ⊗ H)
    ΓHΓ = modemul(ΓH, Γ, 2)                                   # [b, d, c''] = (Γ H_c'' Γ)
    T1 = reshape(reshape(G3s, ns * ns, ns * nx)' * reshape(ΓHΓ, ns * ns, nx), ns, nx, nx)  # [a', j, c'']
    JB = permutedims(reshape(PΓ * reshape(T1, ns, nx * nx), nx, nx, nx), (1, 3, 2)) .* 0.5 # [u, c'', j]
    JB .+= 0.5 .* modemul(PΓE, Matrix(inner'), 2)
    ΓE = reshape(Γ * reshape(Es, ns, nx * nx), ns, nx, nx)   # [a, c, j]
    HΓE = zeros(nx, nx, nx, nx)                               # [β, c'', c, j]
    ΓEm = reshape(ΓE, ns, nx * nx)
    @inbounds for c2 in 1:nx
        mul_dense!(reshape(view(HΓE, :, c2, :, :), nx, nx * nx), view(H3, 1:nx, :, c2), ΓEm)
    end
    HP = reshape(permutedims(HΓE, (1, 3, 2, 4)), nx2, nx * nx)
    JB .+= reshape(reshape(hV, nx, nx2) * HP, nx, nx, nx)
    κh = modemul(κ, hx, 4)
    JK = reshape(reshape(κh, nx2, nx * nx)' * Hxxm, nx, nx, nx)  # [a, j, c'']
    JB .+= 0.5 .* permutedims(modemul(JK, hx, 1), (1, 3, 2))

    BZx3 = reshape(BZx, nx, nx, nx)
    RKZ = modemul(modemul(BZx3, hx, 1), hx, 2) + modemul(modemul(BZε, he, 1), hx, 2) + JB
    KZ, res6 = hx_stein_solve(hs, RKZ)

    G3xxx = reshape(G3[1:nx, 1:nx, 1:nx, :], nx^3, n)
    pk3 = (G3xxx' * reshape(κ, nx^3, nx)) ./ 6 + Ex * reshape(KZ, nx2, nx)
    xvx3 = pvp3[iˢ, iˢ]
    xk3 = pk3[iˢ, :]
    out3, ΣR3, info3 = chaos_combine(pvp3, pk3, xvx3, xk3, hx, gx, lyap_ws;
                                     lyapunov_algorithm = lyapunov_algorithm, tol = tol, verbose = verbose)

    worst = max(res1, res2, res3, res4, res5, res6)
    out = out1 + out3
    if !(info1 && info3) || !(worst <= 1e-8) || !all(isfinite, out)
        if verbose println("Pruned third-order closed form failed (Stein residual $worst).") end
        return out, nothing, false
    end

    tape = (; hx, he, Γ, P, PΓ, H3, E, Es, hs, α, αx, Ex, Exs, KC, D, Dx, VMx, hVMx, VMM, VMMm,
              Aξ, AM, Bξ, BM, K̃, sξ, KM, KMm, pk1, xk1, ΣR1,
              X1g, X2g, G3Γ3, Vmat, G3xx, tv, Γtvp, Eε, ES, ΓH, Hxxm, inner, hin, t, pgp, HH, HS, W3, Wh, KCx,
              ΓKt, VZZ, VZZm, VZE, G3s, Y1g, Y2g, PΓE, hV, hVh, hVhm, κ, ΓHΓ, T1, ΓE, ΓEm, HP, κh, JK,
              BZx3, BZε, KZ, G3xxx, pk3, xk3, ΣR3)
    return out, tape, true
end

"""
    pruned_third_core_pullback(∂out, tape, gx, ge, Σx, G, m, V3, ΣS, G3, Γy, iˢ, nᵉ, lyap_ws; ...)

Reverse pass of `pruned_third_core`. Returns the cotangents
`(∂gx, ∂ge, ∂Σx, ∂G, ∂m, ∂V3, ∂ΣS, ∂G3, ∂Γy)`.
"""
function pruned_third_core_pullback_impl(∂out::Matrix{Float64}, tp,
                                    gx::Matrix{Float64}, ge::Matrix{Float64}, Σx::Matrix{Float64},
                                    G::Array{Float64, 3}, m::Vector{Float64}, V3::Array{Float64, 3}, ΣS::Matrix{Float64},
                                    G3::Array{Float64, 4}, Γy::Matrix{Float64}, iˢ::Vector{Int}, nᵉ::Int,
                                    lyap_ws::lyapunov_workspace;
                                    lyapunov_algorithm::Symbol = :doubling,
                                    tol::SolverTolerances = SolverTolerances(),
                                    verbose::Bool = false)
    n = size(gx, 1)
    nx = length(iˢ)
    ns = nx + nᵉ
    nx2 = nx * nx
    hx, he, Γ, P, PΓ, H3, E, Es, hs = tp.hx, tp.he, tp.Γ, tp.P, tp.PΓ, tp.H3, tp.E, tp.Es, tp.hs
    α, αx, Ex, Exs = tp.α, tp.αx, tp.Ex, tp.Exs
    hxᵗ = Matrix(hx')

    ∂gx = zeros(n, nx)
    ∂ge = zeros(n, nᵉ)
    ∂hx = zeros(nx, nx)
    ∂he = zeros(nx, nᵉ)
    ∂Γ = zeros(ns, ns)
    ∂P = zeros(nx, ns)
    ∂PΓ = zeros(nx, ns)
    ∂G = zeros(ns, ns, n)
    ∂E = zeros(ns, nx, n)
    ∂Es = zeros(ns, nx, nx)
    ∂H3 = zeros(ns, ns, nx)
    ∂Ex = zeros(n, nx2)
    ∂Exs = zeros(nx, nx2)
    ∂α = zeros(n, ns)
    ∂αx = zeros(nx, ns)
    ∂m = zeros(nx)
    ∂V3 = zeros(nx, nx, nx)
    ∂ΣS = zeros(nx, nx)
    ∂G3 = zeros(ns, ns, ns, n)
    ∂Γy = zeros(ns, n)
    ∂KC = zeros(nx, ns, nx)
    ∂Vmat = zeros(nx2, nx)
    ∂inner = zeros(nx, nx)
    ∂Hxxm = zeros(nx2, nx)
    ∂ΓH = zeros(ns, ns, nx)
    ∂hV = zeros(nx, nx, nx)
    ∂tv = zeros(ns, n, nx)
    ∂ES = zeros(nᵉ, nx, n)
    ∂PΓE = zeros(nx, nx, nx)

    kw = (lyapunov_algorithm = lyapunov_algorithm, tol = tol, verbose = verbose)

    # ══ chaos 3 ══
    ∂pvp3, ∂pk3, ∂xvx3, ∂xk3, g_gx, g_hx = chaos_combine_adjoint(∂out, tp.pk3, tp.ΣR3, tp.xk3, hx, gx, lyap_ws; kw...)
    ∂gx .+= g_gx; ∂hx .+= g_hx
    @views ∂pvp3[iˢ, iˢ] .+= ∂xvx3
    @views ∂pk3[iˢ, :] .+= ∂xk3

    # pk3 = G3xxxᵀ κ / 6 + Ex KZ
    κm = reshape(tp.κ, nx^3, nx)
    ∂G3[1:nx, 1:nx, 1:nx, :] .+= reshape(κm * ∂pk3' ./ 6, nx, nx, nx, n)
    ∂κ = reshape(tp.G3xxx * ∂pk3 ./ 6, nx, nx, nx, nx)
    KZm = reshape(tp.KZ, nx2, nx)
    ∂Ex .+= ∂pk3 * KZm'
    ∂KZ = reshape(Ex' * ∂pk3, nx, nx, nx)

    ∂RKZ = hx_stein_adjoint!(∂hx, hs, ∂KZ, tp.KZ)
    ∂BZx3 = modemul2_adjoint!(∂hx, ∂hx, ∂RKZ, tp.BZx3, hx, hx, 1, 2)
    ∂BZε = modemul2_adjoint!(∂he, ∂hx, ∂RKZ, tp.BZε, he, hx, 1, 2)
    ∂JB = ∂RKZ

    # JB += ½ (JK ×₁ hx) permuted (1, 3, 2)
    ∂JKh = 0.5 .* permutedims(∂JB, (1, 3, 2))
    ∂JK = modemul(∂JKh, hxᵗ, 1)
    ∂hx .+= modemul_gradA(∂JKh, tp.JK, 1)
    ∂JKm = reshape(∂JK, nx * nx, nx)
    κhm = reshape(tp.κh, nx2, nx * nx)
    ∂κh = reshape(tp.Hxxm * ∂JKm', nx, nx, nx, nx)
    ∂Hxxm .+= κhm * ∂JKm
    ∂κ .+= modemul(∂κh, hxᵗ, 4)
    ∂hx .+= modemul_gradA(∂κh, tp.κ, 4)

    # JB += hV HP
    ∂JBm = reshape(∂JB, nx, nx2)
    hVm = reshape(tp.hV, nx, nx2)
    ∂hV .+= reshape(∂JBm * tp.HP', nx, nx, nx)
    ∂HΓE = permutedims(reshape(hVm' * ∂JBm, nx, nx, nx, nx), (1, 3, 2, 4))
    ∂ΓEm = zeros(ns, nx * nx)
    @inbounds for c2 in 1:nx
        ∂Hc = reshape(∂HΓE[:, c2, :, :], nx, nx * nx)
        ∂H3[1:nx, :, c2] .+= ∂Hc * tp.ΓEm'
        mul_dense!(∂ΓEm, view(H3, 1:nx, :, c2)', ∂Hc, 1.0, 1.0)
    end
    Esm = reshape(Es, ns, nx * nx)
    ∂Γ .+= ∂ΓEm * Esm'
    ∂Esm = Γ' * ∂ΓEm

    # JB += ½ PΓE ×₂ innerᵀ
    ∂PΓE .+= 0.5 .* modemul(∂JB, tp.inner, 2)
    ∂inner .+= 0.5 .* Matrix(modemul_gradA(∂JB, tp.PΓE, 2)')

    # JB = ½ (PΓ T1) permuted (1, 3, 2)
    ∂Xm = reshape(0.5 .* permutedims(∂JB, (1, 3, 2)), nx, nx * nx)
    T1m = reshape(tp.T1, ns, nx * nx)
    ∂PΓ .+= ∂Xm * T1m'
    ∂T1mat = reshape(PΓ' * ∂Xm, ns * nx, nx)
    G3sm = reshape(tp.G3s, ns * ns, ns * nx)
    ΓHΓm = reshape(tp.ΓHΓ, ns * ns, nx)
    ∂G3s = reshape(ΓHΓm * ∂T1mat', ns, ns, ns, nx)
    ∂ΓHΓ = reshape(G3sm * ∂T1mat, ns, ns, nx)
    ∂ΓH .+= modemul(∂ΓHΓ, Matrix(Γ'), 2)
    ∂Γ .+= modemul_gradA(∂ΓHΓ, tp.ΓH, 2)

    # κ = stein(κ0)
    ∂κ0 = hx_stein_adjoint!(∂hx, hs, ∂κ, tp.κ)
    ∂Zt = ∂κ0 + permutedims(∂κ0, (2, 1, 3, 4)) + permutedims(∂κ0, (3, 1, 2, 4))
    ∂hVhm = zeros(nx2, nx)
    @inbounds for j in 1:nx
        ∂Ztj = reshape(view(∂Zt, :, :, :, j), nx, nx2)
        mul_dense!(view(∂PΓE, :, :, j), ∂Ztj, tp.hVhm, 1.0, 1.0)
        mul_dense!(∂hVhm, ∂Ztj', view(tp.PΓE, :, :, j), 1.0, 1.0)
    end
    ∂hVh = reshape(∂hVhm, nx, nx, nx)
    ∂hV .+= modemul(∂hVh, hxᵗ, 2)
    ∂hx .+= modemul_gradA(∂hVh, tp.hV, 2)
    # κG = G3s ×₁ PΓ ×₂ PΓ ×₃ PΓ
    ∂κG = ∂κ0
    ∂Y2 = modemul(∂κG, PΓ', 3)
    ∂PΓ .+= modemul_gradA(∂κG, tp.Y2g, 3)
    ∂Y1 = modemul(∂Y2, PΓ', 2)
    ∂PΓ .+= modemul_gradA(∂Y2, tp.Y1g, 2)
    ∂G3s .+= modemul(∂Y1, PΓ', 1)
    ∂PΓ .+= modemul_gradA(∂Y1, tp.G3s, 1)
    ∂G3[:, :, :, iˢ] .+= ∂G3s
    # PΓE = PΓ Es
    ∂PΓEm = reshape(∂PΓE, nx, nx * nx)
    ∂PΓ .+= ∂PΓEm * Esm'
    ∂Esm .+= PΓ' * ∂PΓEm
    ∂Es .+= reshape(∂Esm, ns, nx, nx)

    # BZε = ½ tv[ε, iˢ, :] permuted + ES[:, :, iˢ]
    ∂ES[:, :, iˢ] .+= ∂BZε
    ∂tv[nx+1:ns, iˢ, :] .+= 0.5 .* permutedims(∂BZε, (1, 3, 2))
    # BZx = ½ Σxtv[:, iˢ, :] permuted + VZE[:, iˢ]
    ∂BZx = reshape(∂BZx3, nx2, nx)
    ∂VZE = zeros(nx2, n)
    ∂VZE[:, iˢ] .+= ∂BZx
    ∂Σxtv = zeros(nx, n, nx)
    ∂Σxtv[:, iˢ, :] .+= 0.5 .* permutedims(reshape(∂BZx, nx, nx, nx), (1, 3, 2))

    # pvp3 = gram + ½(Tm + Tmᵀ) + Ex VZE + Teps
    ∂gram = ∂pvp3
    ∂Tm = 0.5 .* (∂pvp3 + ∂pvp3')
    ∂Ex .+= ∂pvp3 * tp.VZE'
    ∂VZE .+= Ex' * ∂pvp3
    ∂Teps = ∂pvp3
    # VZE = VZZ Exᵀ
    ∂VZZm = ∂VZE * Ex
    ∂Ex .+= ∂VZE' * tp.VZZm
    # Σxtv = Σx tv[x]
    ∂Σxtvm = reshape(∂Σxtv, nx, n * nx)
    tvx = reshape(tp.tv[1:nx, :, :], nx, n * nx)
    ∂Γ[1:nx, 1:nx] .+= ∂Σxtvm * tvx'
    ∂tv[1:nx, :, :] .+= reshape(Σx' * ∂Σxtvm, nx, n, nx)

    # VZZ = stein(Q3)
    ∂Q3 = reshape(hx_stein_adjoint!(∂hx, hs, reshape(∂VZZm, nx, nx, nx, nx), tp.VZZ), nx2, nx2)
    ∂Ysw = ∂Q3 + ∂Q3'
    ∂Gt = ∂Q3
    Mk = kron_adjoint_matrix(∂Q3, nx)
    ∂HS = reshape(Mk' * vec(tp.HH), nx, nx)
    ∂HH = reshape(Mk * vec(tp.HS), nx, nx)
    ∂tA = 0.5 .* reshape(Mk' * vec(tp.pgp), nx, nx)
    ∂t = ∂tA
    ∂hin = ∂tA + ∂tA'
    hin = tp.hin
    ∂pgp = 0.5 .* reshape(Mk * vec(tp.t + hin + hin'), nx, nx)
    # Gt = swapped(KC, ΓKt)
    ∂KCa, ∂ΓKt = swapped_product_adjoint(Matrix(∂Gt), tp.KC, tp.ΓKt)
    ∂KC .+= ∂KCa
    ∂ΓKtm = reshape(∂ΓKt, ns, nx * nx)
    KCpm = reshape(permutedims(tp.KC, (2, 1, 3)), ns, nx * nx)
    ∂Γ .+= ∂ΓKtm * KCpm'
    ∂KC .+= permutedims(reshape(Γ' * ∂ΓKtm, ns, nx, nx), (2, 1, 3))
    # Ysw = swapped(KCx, Wh)
    ∂KCx, ∂Wh = swapped_product_adjoint(∂Ysw, tp.KCx, tp.Wh)
    ∂KC[:, 1:nx, :] .+= ∂KCx
    ∂W3 = modemul(∂Wh, hxᵗ, 2)
    ∂hx .+= modemul_gradA(∂Wh, tp.W3, 2)
    ∂V3 .+= modemul(∂W3, hxᵗ, 3)
    ∂hx .+= modemul_gradA(∂W3, V3, 3)
    # HS = hx ΣS hxᵀ, HH = he heᵀ, pgp = PΓ Pᵀ, hin = hx inner
    ∂hx .+= ∂HS * hx * ΣS' + ∂HS' * hx * ΣS
    ∂ΣS .+= hx' * ∂HS * hx
    ∂he .+= (∂HH + ∂HH') * he
    ∂PΓ .+= ∂pgp * P
    ∂P .+= ∂pgp' * PΓ
    ∂hx .+= ∂hin * tp.inner'
    ∂inner .+= hx' * ∂hin
    # t = Aᵀ B, A = ΓH permuted (2, 1, 3), B = ΓH
    Bt = reshape(tp.ΓH, ns * ns, nx)
    At = reshape(permutedims(tp.ΓH, (2, 1, 3)), ns * ns, nx)
    ∂ΓH .+= reshape(At * ∂t, ns, ns, nx) + permutedims(reshape(Bt * ∂t', ns, ns, nx), (2, 1, 3))
    # inner = Vmatᵀ Hxxm
    ∂Vmat .+= tp.Hxxm * ∂inner'
    ∂Hxxm .+= tp.Vmat * ∂inner
    # ΓH = Γ H3
    ∂ΓHm = reshape(∂ΓH, ns, ns * nx)
    H3m = reshape(H3, ns, ns * nx)
    ∂Γ .+= ∂ΓHm * H3m'
    ∂H3 .+= reshape(Γ' * ∂ΓHm, ns, ns, nx)

    # Teps = Eεᵀ ES, ES = Eε ×₂ ΣS
    Eεm = reshape(tp.Eε, nᵉ * nx, n)
    ∂Eε = reshape(reshape(tp.ES, nᵉ * nx, n) * ∂Teps', nᵉ, nx, n)
    ∂ES .+= reshape(Eεm * ∂Teps, nᵉ, nx, n)
    ∂Eε .+= modemul(∂ES, Matrix(ΣS'), 2)
    ∂ΣS .+= modemul_gradA(∂ES, tp.Eε, 2)
    ∂E[nx+1:ns, :, :] .+= ∂Eε

    # Tm = Eᵀ Γtvp
    Emat = reshape(E, ns * nx, n)
    ∂E .+= reshape(reshape(tp.Γtvp, ns * nx, n) * ∂Tm', ns, nx, n)
    ∂Γtv = permutedims(reshape(Emat * ∂Tm, ns, nx, n), (1, 3, 2))
    ∂Γtvm = reshape(∂Γtv, ns, n * nx)
    ∂Γ .+= ∂Γtvm * reshape(tp.tv, ns, n * nx)'
    ∂tv .+= reshape(Γ' * ∂Γtvm, ns, n, nx)
    # tv = G3xxᵀ Vmat
    ∂tvmat = reshape(∂tv, ns * n, nx)
    ∂G3[1:nx, 1:nx, :, :] .+= reshape(tp.Vmat * ∂tvmat', nx, nx, ns, n)
    ∂Vmat .+= tp.G3xx * ∂tvmat
    # gram = G3ᵀ (G3 ×Γ³) / 6
    G3Γ3m = reshape(tp.G3Γ3, ns^3, n)
    ∂G3 .+= reshape(G3Γ3m * ∂gram' ./ 6, ns, ns, ns, n)
    ∂G3Γ3 = reshape(reshape(G3, ns^3, n) * ∂gram ./ 6, ns, ns, ns, n)
    ∂X2 = modemul(∂G3Γ3, Matrix(Γ'), 3)
    ∂Γ .+= modemul_gradA(∂G3Γ3, tp.X2g, 3)
    ∂X1 = modemul(∂X2, Matrix(Γ'), 2)
    ∂Γ .+= modemul_gradA(∂X2, tp.X1g, 2)
    ∂G3 .+= modemul(∂X1, Matrix(Γ'), 1)
    ∂Γ .+= modemul_gradA(∂X1, G3, 1)

    # ══ chaos 1 ══
    ∂pvp1, ∂pk1, ∂xvx1, ∂xk1, g_gx, g_hx = chaos_combine_adjoint(∂out, tp.pk1, tp.ΣR1, tp.xk1, hx, gx, lyap_ws; kw...)
    ∂gx .+= g_gx; ∂hx .+= g_hx
    K̃, KMm, VMx, VMMm, D = tp.K̃, tp.KMm, tp.VMx, tp.VMMm, tp.D
    # pk1, xk1
    ∂α[:, 1:nx] .+= ∂pk1 * K̃'
    ∂K̃ = α[:, 1:nx]' * ∂pk1
    ∂Ex .+= ∂pk1 * KMm'
    ∂KMm = Ex' * ∂pk1
    ∂αx[:, 1:nx] .+= ∂xk1 * K̃'
    ∂K̃ .+= αx[:, 1:nx]' * ∂xk1
    ∂Exs .+= ∂xk1 * KMm'
    ∂KMm .+= Exs' * ∂xk1
    # KM = stein(RKM)
    ∂RKM = reshape(hx_stein_adjoint!(∂hx, hs, reshape(∂KMm, nx, nx, nx), tp.KM), nx2, nx)
    ∂BM = reshape(modemul2_adjoint!(∂hx, ∂hx, reshape(∂RKM, nx, nx, nx), reshape(tp.BM, nx, nx, nx), hx, hx, 1, 2), nx2, nx)
    ∂D = ∂RKM * tp.sξ'
    ∂sξ = D' * ∂RKM
    # sξ = Bξ + [K̃ hxᵀ; 0]
    ∂Bξ = copy(∂sξ)
    ∂Sx = ∂sξ[1:nx, :]
    ∂K̃ .+= ∂Sx * hx
    ∂hx .+= ∂Sx' * K̃
    # K̃ = stein(P Bξ)
    Λ2 = hx_stein_adjoint!(∂hx, hs, ∂K̃, K̃)
    ∂P .+= Λ2 * tp.Bξ'
    ∂Bξ .+= P' * Λ2
    # xvx1 = αx Bξ + Exs BM
    ∂αx .+= ∂xvx1 * tp.Bξ'
    ∂Bξ .+= αx' * ∂xvx1
    ∂Exs .+= ∂xvx1 * tp.BM'
    ∂BM .+= Exs' * ∂xvx1
    # BM = VMx αx[:, x]ᵀ + VMM Exsᵀ
    ∂VMx = ∂BM * αx[:, 1:nx]
    ∂αx[:, 1:nx] .+= ∂BM' * VMx
    ∂VMMm = ∂BM * Exs
    ∂Exs .+= ∂BM' * VMMm
    # Bξ = Γ αxᵀ + [VMxᵀ Exsᵀ; 0]
    ∂Γ .+= ∂Bξ * αx
    ∂αx .+= ∂Bξ' * Γ
    ∂Bx = ∂Bξ[1:nx, :]
    ∂VMx .+= Exs' * ∂Bx'
    ∂Exs .+= ∂Bx' * VMx'
    # pvp1 = α Aξ + Ex AM
    ∂α .+= ∂pvp1 * tp.Aξ'
    ∂Aξ = α' * ∂pvp1
    ∂Ex .+= ∂pvp1 * tp.AM'
    ∂AM = Ex' * ∂pvp1
    # AM = VMx α[:, x]ᵀ + VMM Exᵀ
    ∂VMx .+= ∂AM * α[:, 1:nx]
    ∂α[:, 1:nx] .+= ∂AM' * VMx
    ∂VMMm .+= ∂AM * Ex
    ∂Ex .+= ∂AM' * VMMm
    # Aξ = Γ αᵀ + [VMxᵀ Exᵀ; 0]
    ∂Γ .+= ∂Aξ * α
    ∂α .+= ∂Aξ' * Γ
    ∂Ax = ∂Aξ[1:nx, :]
    ∂VMx .+= Ex' * ∂Ax'
    ∂Ex .+= ∂Ax' * VMx'
    # VMM = stein(Q1)
    ∂Q1 = reshape(hx_stein_adjoint!(∂hx, hs, reshape(∂VMMm, nx, nx, nx, nx), tp.VMM), nx2, nx2)
    ∂Q1a = ∂Q1 + ∂Q1'
    ∂D .+= ∂Q1 * D * Γ' + ∂Q1' * D * Γ
    ∂Γ .+= D' * ∂Q1 * D
    ∂hVMx = ∂Q1a * tp.Dx
    ∂D[:, 1:nx] .+= ∂Q1a' * tp.hVMx
    ∂VMx .+= reshape(modemul2_adjoint!(∂hx, ∂hx, reshape(∂hVMx, nx, nx, nx), reshape(VMx, nx, nx, nx), hx, hx, 1, 2), nx2, nx)
    # D = KC permuted, KC = PΓ H3
    ∂KC .+= permutedims(reshape(∂D, nx, nx, ns), (1, 3, 2))
    ∂KCm = reshape(∂KC, nx, ns * nx)
    H3m = reshape(H3, ns, ns * nx)
    ∂PΓ .+= ∂KCm * H3m'
    ∂H3 .+= reshape(PΓ' * ∂KCm, ns, ns, nx)
    # VMx = V3 permuted
    ∂V3 .+= permutedims(reshape(∂VMx, nx, nx, nx), (1, 3, 2))
    # αx = α[iˢ, :] - P
    ∂α[iˢ, :] .+= ∂αx
    ∂P .-= ∂αx
    # α = [gx ge] + ½ Γyᵀ + Em + ½ G3Γ
    ∂gx .+= ∂α[:, 1:nx]
    ∂ge .+= ∂α[:, nx+1:ns]
    ∂Γy .+= 0.5 .* ∂α'
    @inbounds for i in 1:n
        ∂ai = view(∂α, i, :)
        ∂E[:, :, i] .+= ∂ai * m'
        mul_dense!(∂m, view(E, :, :, i)', ∂ai, 1.0, 1.0)
    end
    ∂G3Γt = 0.5 .* Matrix(∂α')                                # [d, i]
    ∂G3 .+= reshape(vec(Γ) * vec(∂G3Γt)', ns, ns, ns, n)
    ∂Γ .+= reshape(reshape(G3, ns * ns, ns * n) * vec(∂G3Γt), ns, ns)

    # ══ inputs ══
    ∂Vmat3 = reshape(∂Vmat, nx, nx, nx)
    ∂V3 .+= ∂Vmat3
    ∂V3 .+= modemul(∂hV, hxᵗ, 1)
    ∂hx .+= modemul_gradA(∂hV, V3, 1)
    ∂H3[1:nx, 1:nx, :] .+= reshape(∂Hxxm, nx, nx, nx)
    ∂P .+= ∂PΓ * Γ'
    ∂Γ .+= P' * ∂PΓ
    ∂hx .+= ∂P[:, 1:nx]
    ∂he .+= ∂P[:, nx+1:ns]
    ∂Ex[iˢ, :] .+= ∂Exs
    ∂E[:, :, iˢ] .+= ∂Es
    ∂G[:, 1:nx, :] .+= ∂E
    ∂G[:, :, iˢ] .+= ∂H3
    ∂G[1:nx, 1:nx, :] .+= reshape(Matrix(∂Ex'), nx, nx, n)
    ∂gx[iˢ, :] .+= ∂hx
    ∂ge[iˢ, :] .+= ∂he
    ∂Σx = ∂Γ[1:nx, 1:nx]

    return ∂gx, ∂ge, ∂Σx, ∂G, ∂m, ∂V3, ∂ΣS, ∂G3, ∂Γy
end

# Dense Float64 array without a copy when it already is one.
dense_f64(x::Array{Float64, N}) where N = x
dense_f64(x::AbstractArray{<:Real, N}) where N = Array{Float64, N}(x)

# Entry points with loose argument types (dense arrays for the kernels).
function pruned_third_core(gx::AbstractMatrix{<:Real}, ge::AbstractMatrix{<:Real}, Σx::AbstractMatrix{<:Real},
                           G::AbstractArray{<:Real, 3}, m::AbstractVector{<:Real}, V3::AbstractArray{<:Real, 3},
                           ΣS::AbstractMatrix{<:Real}, G3::AbstractArray{<:Real, 4}, Γy::AbstractMatrix{<:Real},
                           iˢ::Vector{Int}, nᵉ::Int, lyap_ws::lyapunov_workspace;
                           lyapunov_algorithm::Symbol = :doubling,
                           tol::SolverTolerances = SolverTolerances(),
                           verbose::Bool = false)
    return pruned_third_core_impl(dense_f64(gx), dense_f64(ge), dense_f64(Σx), dense_f64(G),
                                  dense_f64(m), dense_f64(V3), dense_f64(ΣS), dense_f64(G3),
                                  dense_f64(Γy), iˢ, nᵉ, lyap_ws;
                                  lyapunov_algorithm = lyapunov_algorithm, tol = tol, verbose = verbose)
end

function pruned_third_core_pullback(∂out::AbstractMatrix{<:Real}, tp,
                                    gx::AbstractMatrix{<:Real}, ge::AbstractMatrix{<:Real}, Σx::AbstractMatrix{<:Real},
                                    G::AbstractArray{<:Real, 3}, m::AbstractVector{<:Real}, V3::AbstractArray{<:Real, 3},
                                    ΣS::AbstractMatrix{<:Real}, G3::AbstractArray{<:Real, 4}, Γy::AbstractMatrix{<:Real},
                                    iˢ::Vector{Int}, nᵉ::Int, lyap_ws::lyapunov_workspace;
                                    lyapunov_algorithm::Symbol = :doubling,
                                    tol::SolverTolerances = SolverTolerances(),
                                    verbose::Bool = false)
    return pruned_third_core_pullback_impl(dense_f64(∂out), tp, dense_f64(gx), dense_f64(ge), dense_f64(Σx),
                                           dense_f64(G), dense_f64(m), dense_f64(V3), dense_f64(ΣS),
                                           dense_f64(G3), dense_f64(Γy), iˢ, nᵉ, lyap_ws;
                                           lyapunov_algorithm = lyapunov_algorithm, tol = tol, verbose = verbose)
end

"""
    pruned_third_moments_closed_form(m2, Σʸ₁, 𝐒₁, G3, Γy, iˢ, nᵉ, lyap_ws; ...)

Covariance of all variables under the pruned third-order solution. `m2` are the
closed-form second-order moments (`pruned_second_moments_closed_form`).
"""
function pruned_third_moments_closed_form(m2::PrunedSecondMoments,
                                          Σʸ₁::AbstractMatrix{Float64},
                                          𝐒₁::AbstractMatrix{Float64},
                                          G3::AbstractArray{Float64, 4},
                                          Γy::AbstractMatrix{Float64},
                                          iˢ::Vector{Int},
                                          nᵉ::Int,
                                          lyap_ws::lyapunov_workspace;
                                          lyapunov_algorithm::Symbol = :doubling,
                                          tol::SolverTolerances = SolverTolerances(),
                                          verbose::Bool = false)::PrunedThirdMoments
    n = size(𝐒₁, 1)
    nx = length(iˢ)
    ns = nx + nᵉ
    gx = Matrix{Float64}(𝐒₁[:, 1:nx])
    ge = Matrix{Float64}(𝐒₁[:, nx+1:ns])
    Σx = m2.Γ[1:nx, 1:nx]
    V3 = reshape(Matrix(m2.Vᵗ'), nx, nx, nx)                 # [u, b, c] = V_c[u, b]

    out, tape, ok = pruned_third_core(gx, ge, Σx, m2.G, m2.Δμ, V3, m2.Σˢ, G3, Γy, iˢ, nᵉ, lyap_ws;
                                      lyapunov_algorithm = lyapunov_algorithm, tol = tol, verbose = verbose)
    ok || return PrunedThirdMoments(fill(NaN, n, n), false, nothing)

    Σʸ₃ = m2.Σʸ₂ - Σʸ₁ + out
    Σʸ₃ = (Σʸ₃ + Σʸ₃') ./ 2
    all(isfinite, Σʸ₃) || return PrunedThirdMoments(fill(NaN, n, n), false, nothing)

    return PrunedThirdMoments(Σʸ₃, true, tape)
end


# Inputs of the closed form from the model: first- and second-order closed-form
# moments and the third-order solution. Returns nothing when the closed form
# does not apply (the caller falls back to the augmented-state path).
function pruned_third_order_closed_form_applies(𝓂::ℳ)
    PRUNED_THIRD_ORDER_CLOSED_FORM[] && PRUNED_SECOND_ORDER_CLOSED_FORM[] || return false
    T_pm = 𝓂.constants.post_model_macro
    nx = T_pm.nPast_not_future_and_mixed
    return nx > 0 && nx^4 <= PRUNED_THIRD_ORDER_CLOSED_FORM_MAX_NX4[]
end

"""
    calculate_third_order_covariance(parameters, 𝓂; opts)

Pruned third-order covariance of all variables:
`(Σʸ₃, μʸ₂, SS_and_pars, solved)`, the same outputs as
`calculate_third_order_moments(parameters, :full_covar, 𝓂)`. Uses the closed form
(`pruned_third_moments_closed_form`) and falls back to the augmented-state path
for unit roots, non-Float64 parameters, large models or a failed solve.
"""
function calculate_third_order_covariance(parameters::Vector{R}, 𝓂::ℳ;
                                          opts::CalculationOptions = merge_calculation_options())::Tuple{Matrix{R}, Vector{R}, Vector{R}, Bool} where R <: Real
    if !(R === Float64) || !pruned_third_order_closed_form_applies(𝓂)
        return calculate_third_order_moments(parameters, :full_covar, 𝓂; opts = opts)
    end

    Σʸ₁, 𝐒₁, ∇₁, SS_and_pars, solved = calculate_covariance(parameters, 𝓂, opts = opts)
    nVars = 𝓂.constants.post_model_macro.nVars
    nan_out() = (fill(R(NaN), nVars, nVars), fill(R(NaN), nVars), SS_and_pars, false)

    solved || return nan_out()
    𝓂.caches.has_unit_roots && return calculate_third_order_moments(parameters, :full_covar, 𝓂; opts = opts)

    ∇₂ = calculate_hessian(parameters, SS_and_pars, 𝓂.caches, 𝓂.functions.hessian, 𝓂.workspaces)
    𝐒₂_raw, solved2 = calculate_second_order_solution(∇₁, ∇₂, 𝐒₁, 𝓂.constants, 𝓂.workspaces, 𝓂.caches;
                                                       opts = opts, parameter_values = parameters)
    update_perturbation_counter!(𝓂.counters, solved2, order = 2)
    solved2 || return nan_out()

    ∇₃ = calculate_third_order_derivatives(parameters, SS_and_pars, 𝓂.caches, 𝓂.functions.third_order_derivatives, 𝓂.workspaces)
    𝐒₃, solved3 = calculate_third_order_solution(∇₁, ∇₂, ∇₃, 𝐒₁, 𝐒₂_raw, 𝓂.constants, 𝓂.workspaces, 𝓂.caches;
                                                 initial_guess = 𝓂.caches.third_order_solution,
                                                 opts = opts, parameter_values = parameters)
    update_perturbation_counter!(𝓂.counters, solved3, order = 3)
    solved3 || return nan_out()

    T_pm = 𝓂.constants.post_model_macro
    iˢ = T_pm.past_not_future_and_mixed_idx
    nᵉ = T_pm.nExo
    nx = length(iˢ)
    𝐒₂f = sparse(𝐒₂_raw) * 𝓂.constants.second_order.𝐔₂
    𝐒₃f = sparse(sparse(𝐒₃) * 𝓂.constants.third_order.𝐔₃)
    lyap_ws = ensure_lyapunov_workspace!(𝓂.workspaces, T_pm.nPast_not_future_and_mixed, :second_order)
    tol = opts.tol.third_order.lyapunov

    m2 = pruned_second_moments_closed_form(Σʸ₁, 𝐒₁, 𝐒₂f, iˢ, nᵉ, lyap_ws;
                                           lyapunov_algorithm = opts.lyapunov_algorithm, tol = tol, verbose = opts.verbose)
    m2.solved || return calculate_third_order_moments(parameters, :full_covar, 𝓂; opts = opts)

    G3, Γy = pruned_cubic_curvatures(𝐒₃f, nx, nᵉ)
    m3 = pruned_third_moments_closed_form(m2, Σʸ₁, 𝐒₁, G3, Γy, iˢ, nᵉ, lyap_ws;
                                          lyapunov_algorithm = opts.lyapunov_algorithm, tol = tol, verbose = opts.verbose)
    m3.solved || return calculate_third_order_moments(parameters, :full_covar, 𝓂; opts = opts)

    return m3.Σʸ₃, SS_and_pars[1:nVars] + m2.μ₂, SS_and_pars, true
end

end # @stable

# ── calculate_third_order_covariance rrule ──────────────────────────────────────
function rrule(::typeof(calculate_third_order_covariance),
                parameters::Vector{Float64},
                𝓂::ℳ;
                opts::CalculationOptions = merge_calculation_options())
    np = length(parameters)
    T_pm = initialise_constants!(𝓂).post_model_macro
    nVars = T_pm.nVars
    iˢ = T_pm.past_not_future_and_mixed_idx
    nᵉ = T_pm.nExo
    nx = length(iˢ)
    ns = nx + nᵉ
    zero_pb(_) = (NoTangent(), zeros(np), NoTangent())
    nan_out(SS) = (fill(NaN, nVars, nVars), fill(NaN, nVars), SS, false)

    # Fallback: the augmented-state path and its rrule.
    function fallback()
        fb_out, fb_pb = rrule(calculate_third_order_moments, parameters, :full_covar, 𝓂; opts = opts)
        function fallback_pullback(∂fb)
            fb_grads = fb_pb(∂fb)
            return NoTangent(), fb_grads[2], NoTangent()
        end
        return fb_out, fallback_pullback
    end

    pruned_third_order_closed_form_applies(𝓂) || return fallback()

    cov_out, cov_pb = rrule(calculate_covariance, parameters, 𝓂; opts = opts)
    Σʸ₁, 𝐒₁, ∇₁, SS_and_pars, solved = cov_out
    solved || return nan_out(SS_and_pars), zero_pb
    𝓂.caches.has_unit_roots && return fallback()

    ∇₂, hess_pb = rrule(calculate_hessian, parameters, SS_and_pars, 𝓂.caches, 𝓂.functions.hessian, 𝓂.workspaces)
    so2_out, so2_pb = rrule(calculate_second_order_solution, ∇₁, ∇₂, 𝐒₁, 𝓂.constants, 𝓂.workspaces, 𝓂.caches;
                            opts = opts, parameter_values = parameters)
    𝐒₂_raw, solved2 = so2_out
    update_perturbation_counter!(𝓂.counters, solved2, order = 2)
    solved2 || return nan_out(SS_and_pars), zero_pb

    ∇₃, ∇₃_pb = rrule(calculate_third_order_derivatives, parameters, SS_and_pars, 𝓂.caches, 𝓂.functions.third_order_derivatives, 𝓂.workspaces)
    so3_out, so3_pb = rrule(calculate_third_order_solution, ∇₁, ∇₂, ∇₃, 𝐒₁, 𝐒₂_raw, 𝓂.constants, 𝓂.workspaces, 𝓂.caches;
                            initial_guess = 𝓂.caches.third_order_solution,
                            opts = opts, parameter_values = parameters)
    𝐒₃, solved3 = so3_out
    update_perturbation_counter!(𝓂.counters, solved3, order = 3)
    solved3 || return nan_out(SS_and_pars), zero_pb

    𝐔₂ = 𝓂.constants.second_order.𝐔₂
    𝐔₃ = 𝓂.constants.third_order.𝐔₃
    𝐒₂f = sparse(𝐒₂_raw) * 𝐔₂
    𝐒₃f = sparse(sparse(𝐒₃) * 𝐔₃)
    lyap_ws = ensure_lyapunov_workspace!(𝓂.workspaces, T_pm.nPast_not_future_and_mixed, :second_order)
    tol = opts.tol.third_order.lyapunov

    m2 = pruned_second_moments_closed_form(Σʸ₁, 𝐒₁, 𝐒₂f, iˢ, nᵉ, lyap_ws;
                                           lyapunov_algorithm = opts.lyapunov_algorithm, tol = tol, verbose = opts.verbose)
    m2.solved || return fallback()

    G3, Γy = pruned_cubic_curvatures(𝐒₃f, nx, nᵉ)
    gx = Matrix{Float64}(𝐒₁[:, 1:nx])
    ge = Matrix{Float64}(𝐒₁[:, nx+1:ns])
    Σx = m2.Γ[1:nx, 1:nx]
    V3 = reshape(Matrix(m2.Vᵗ'), nx, nx, nx)
    out, tape, ok = pruned_third_core(gx, ge, Σx, m2.G, m2.Δμ, V3, m2.Σˢ, G3, Γy, iˢ, nᵉ, lyap_ws;
                                      lyapunov_algorithm = opts.lyapunov_algorithm, tol = tol, verbose = opts.verbose)
    ok || return fallback()

    Σʸ₃ = m2.Σʸ₂ - Σʸ₁ + out
    Σʸ₃ = (Σʸ₃ + Σʸ₃') ./ 2
    all(isfinite, Σʸ₃) || return fallback()
    μʸ₂ = SS_and_pars[1:nVars] + m2.μ₂

    function calculate_third_order_covariance_pullback(∂out_all)
        ∂Σ_in, ∂μ_in, ∂SS_in, _ = ∂out_all
        ∂Σ_in = unthunk(∂Σ_in)
        ∂μ_in = unthunk(∂μ_in)
        ∂SS_in = unthunk(∂SS_in)

        ∂Σʸ₃ = ∂Σ_in isa AbstractZero ? zeros(nVars, nVars) : Matrix{Float64}(∂Σ_in)
        ∂μʸ₂ = ∂μ_in isa AbstractZero ? zeros(nVars) : Vector{Float64}(∂μ_in)
        ∂SS = ∂SS_in isa AbstractZero ? zeros(length(SS_and_pars)) : Vector{Float64}(∂SS_in)
        @views ∂SS[1:nVars] .+= ∂μʸ₂

        Ds = (∂Σʸ₃ + ∂Σʸ₃') ./ 2
        adtol = opts.tol.third_order.ad.lyapunov
        ∂gx, ∂ge, ∂Σx, ∂G, ∂m, ∂V3, ∂ΣS, ∂G3, ∂Γy = pruned_third_core_pullback(Ds, tape, gx, ge, Σx, m2.G, m2.Δμ, V3, m2.Σˢ, G3, Γy, iˢ, nᵉ, lyap_ws;
                                                                                lyapunov_algorithm = opts.lyapunov_algorithm, tol = adtol, verbose = opts.verbose)

        ∂Σʸ₁_2, ∂𝐒₁, ∂𝐒₂f = pruned_second_moments_closed_form_pullback(Ds, ∂μʸ₂, m2, 𝐒₁, iˢ, nᵉ, lyap_ws;
                                                                       lyapunov_algorithm = opts.lyapunov_algorithm,
                                                                       tol = adtol, verbose = opts.verbose,
                                                                       ∂Vᵗ_in = Matrix(reshape(∂V3, nx * nx, nx)'),
                                                                       ∂Σˢ_in = ∂ΣS, ∂Δμ_in = ∂m, ∂G_in = ∂G)
        ∂Σʸ₁ = ∂Σʸ₁_2 - Ds
        ∂Σxs = (∂Σx + ∂Σx') ./ 2
        @views ∂Σʸ₁[iˢ, iˢ] .+= ∂Σxs
        @views ∂𝐒₁[:, 1:nx] .+= ∂gx
        @views ∂𝐒₁[:, nx+1:ns] .+= ∂ge

        ∂𝐒₃f = pruned_cubic_curvatures_adjoint(∂G3, ∂Γy, nx, nᵉ)
        so3_grad = so3_pb((∂𝐒₃f * 𝐔₃', NoTangent()))
        ∂∇₁ = zeros(size(∇₁))
        if !(so3_grad[2] isa AbstractZero); ∂∇₁ .+= so3_grad[2]; end
        if !(so3_grad[5] isa AbstractZero); ∂𝐒₁ .+= so3_grad[5]; end
        ∂S2_raw = ∂𝐒₂f * 𝐔₂'
        if !(so3_grad[6] isa AbstractZero); ∂S2_raw .+= so3_grad[6]; end

        ∇₃_grad = ∇₃_pb(so3_grad[4])
        ∂params = ∇₃_grad[2] isa AbstractZero ? zeros(np) : Vector{Float64}(∇₃_grad[2])
        if !(∇₃_grad[3] isa AbstractZero); ∂SS .+= ∇₃_grad[3]; end

        so2_grad = so2_pb((∂S2_raw, NoTangent()))
        if !(so2_grad[2] isa AbstractZero); ∂∇₁ .+= so2_grad[2]; end
        if !(so2_grad[4] isa AbstractZero); ∂𝐒₁ .+= so2_grad[4]; end
        ∂∇₂ = if so3_grad[3] isa AbstractZero
            so2_grad[3]
        elseif so2_grad[3] isa AbstractZero
            so3_grad[3]
        else
            so3_grad[3] + so2_grad[3]
        end

        hess_grad = hess_pb(∂∇₂)
        if !(hess_grad[2] isa AbstractZero); ∂params .+= hess_grad[2]; end
        if !(hess_grad[3] isa AbstractZero); ∂SS .+= hess_grad[3]; end

        cov_grad = cov_pb((∂Σʸ₁, ∂𝐒₁, ∂∇₁, ∂SS, NoTangent()))
        if !(cov_grad[2] isa AbstractZero); ∂params .+= cov_grad[2]; end

        return NoTangent(), ∂params, NoTangent()
    end

    return (Σʸ₃, μʸ₂, SS_and_pars, true), calculate_third_order_covariance_pullback
end
