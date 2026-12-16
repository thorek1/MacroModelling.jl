@stable default_mode = "disable" begin

# Pruned second-order covariance in closed form (ported from the Rust
# dsge-core `higher_order/moments.rs`).
#
# With ŝₜ = [x_{f,t-1}; εₜ] (first-order part, Gaussian, E[ŝŝᵀ] = Γ = diag(Σx, I)),
# the second-order state part Sₜ = hx S_{t-1} + ½ H(ŝₜŝₜᵀ) (centered) and
# yₜ = g₁ŝₜ + gx S_{t-1} + ½ G(ŝₜŝₜᵀ):
#
# - odd moments of ŝ vanish, so the linear and quadratic parts are uncorrelated
#   and Cov(½ŝᵀAŝ, ½ŝᵀBŝ) = ½ tr(AΓBΓ) (Isserlis);
# - Cov(S_{t-1}, x_{t-1}x_{t-1}ᵀ) has blocks V_c with Ω_a = Σ_c hx_ac V_c,
#   V_c = hx Ω_c hxᵀ + Π H_c Πᵀ, Π = [hx Σx, hε]: one Stein equation
#   Ωᵗ = hx Ωᵗ (hxᵀ ⊗ hxᵀ) + hx V⁰ᵗ in the nx × nx² matrix Ωᵗ (row c = vec Ω_c);
# - Var(S) = hx Var(S) hxᵀ + hx N + Nᵀhxᵀ + ½T_SS, N_ab = ½⟨V_a, H_b,xx⟩: one
#   nx-square Lyapunov equation;
# - Var(y) = Σʸ₁ + gx Var(S) gxᵀ + gx W + Wᵀgxᵀ + ½T, W_cj = ½⟨V_c, G_j,xx⟩,
#   T_ij = tr(G_i Γ G_j Γ).
#
# This replaces the (2nx + nx(nx+1)/2)-square Lyapunov equation of the augmented
# pruned state when only covariances (no autocorrelations) are needed. The
# largest objects are nx × nx² and (nx + nε)² × n.

const PRUNED_SECOND_ORDER_CLOSED_FORM = Ref(true)

# Symmetric curvature blocks of 𝐒₂ (n × nz², full Kronecker columns of
# z = [states; volatility; shocks]) on ŝ = [states; shocks]:
# G[:, :, i] = ½ (𝐒₂[i, k(a, b)] + 𝐒₂[i, k(b, a)]), and the volatility column.
function pruned_curvatures(𝐒₂f::AbstractMatrix{Float64}, nx::Int, nᵉ::Int)
    n = size(𝐒₂f, 1)
    nz = nx + 1 + nᵉ
    ns = nx + nᵉ
    G = zeros(ns, ns, n)
    vv = zeros(n)
    kvv = nx * nz + nx + 1
    S = 𝐒₂f isa SparseMatrixCSC{Float64, Int} ? 𝐒₂f : sparse(𝐒₂f)
    rows = SparseArrays.rowvals(S)
    vals = SparseArrays.nonzeros(S)
    @inbounds for k in 1:size(S, 2)
        p, q = divrem(k - 1, nz)
        p += 1; q += 1
        if k == kvv
            for idx in SparseArrays.nzrange(S, k)
                vv[rows[idx]] += vals[idx]
            end
            continue
        end
        (p == nx + 1 || q == nx + 1) && continue
        a = p <= nx ? p : p - 1
        b = q <= nx ? q : q - 1
        for idx in SparseArrays.nzrange(S, k)
            v = 0.5 * vals[idx]
            i = rows[idx]
            G[a, b, i] += v
            G[b, a, i] += v
        end
    end
    return G, vv
end

# Adjoint of `pruned_curvatures`: dense ∂𝐒₂ (n × nz²).
function pruned_curvatures_adjoint(∂G::AbstractArray{Float64, 3}, ∂vv::AbstractVector{Float64}, nx::Int, nᵉ::Int)
    n = size(∂G, 3)
    nz = nx + 1 + nᵉ
    ∂S = zeros(n, nz * nz)
    @inbounds for q in 1:nz, p in 1:nz
        (p == nx + 1 || q == nx + 1) && continue
        a = p <= nx ? p : p - 1
        b = q <= nx ? q : q - 1
        k = (p - 1) * nz + q
        for i in 1:n
            ∂S[i, k] = 0.5 * (∂G[a, b, i] + ∂G[b, a, i])
        end
    end
    kvv = nx * nz + nx + 1
    @views ∂S[:, kvv] .+= ∂vv
    return ∂S
end

# Σ_c (Δ_c hx Z_cᵀ + Δ_cᵀ hx Z_c) for Δᵗ, Zᵗ (nx × nx², row c = vec(·_c)):
# the hx-gradient of V_c = hx Z_c hxᵀ.
function congruence_hx_gradient(Δᵗ::Matrix{Float64}, Zᵗ::Matrix{Float64}, hx::Matrix{Float64})
    nx = size(hx, 1)
    Δ3 = reshape(Matrix(Δᵗ'), nx, nx, nx)
    Z3 = reshape(Matrix(Zᵗ'), nx, nx, nx)
    out = zeros(nx, nx)
    tmp = zeros(nx, nx)
    @inbounds for c in 1:nx
        Δc = view(Δ3, :, :, c)
        Zc = view(Z3, :, :, c)
        mul_dense!(tmp, hx, Zc, 1.0, 0.0)          # hx Z_c
        mul_dense!(out, Δc', tmp, 1.0, 1.0)        # Δ_cᵀ hx Z_c
        mul_dense!(tmp, hx, Zc', 1.0, 0.0)         # hx Z_cᵀ
        mul_dense!(out, Δc, tmp, 1.0, 1.0)         # Δ_c hx Z_cᵀ
    end
    return out
end

# Ωᵗ = M Ωᵗ (H ⊗ H) + R on Schur forms (small and medium nx) or by doubling.
function pruned_cross_moment_stein(M::Matrix{Float64}, H::Matrix{Float64}, R::Matrix{Float64},
                                   SM::Union{Nothing, ComplexifiedSchur}, SH::Union{Nothing, ComplexifiedSchur})
    if SM !== nothing && SH !== nothing
        return stein_schur(M, H, R, 2, schur_M = SM, schur_H = SH)
    else
        return stein_doubling(M, H, R, 2)
    end
end

struct PrunedSecondMoments
    Σʸ₂::Matrix{Float64}
    μ₂::Vector{Float64}       # E[y] - NSSS
    Δμ::Vector{Float64}
    G::Array{Float64, 3}
    vv::Vector{Float64}
    Γ::Matrix{Float64}
    Π::Matrix{Float64}
    V⁰ᵗ::Matrix{Float64}
    Ωᵗ::Matrix{Float64}
    Vᵗ::Matrix{Float64}
    N::Matrix{Float64}
    W::Matrix{Float64}
    Σˢ::Matrix{Float64}
    Gxxᵗ::Matrix{Float64}
    Hxxᵗ::Matrix{Float64}
    SM::Union{Nothing, ComplexifiedSchur}
    SH::Union{Nothing, ComplexifiedSchur}
    solved::Bool
end

function pruned_second_moments_failed(n::Int)
    z = zeros(0, 0)
    return PrunedSecondMoments(fill(NaN, n, n), fill(NaN, n), zeros(0), zeros(0, 0, 0), zeros(0), z, z, z, z, z, z, z, z, z, z,
                               nothing, nothing, false)
end

"""
    pruned_second_moments_closed_form(Σʸ₁, 𝐒₁, 𝐒₂f, iˢ, nᵉ, lyap_ws; ...)

Covariance and mean shift of all variables under the pruned second-order
solution, without the augmented-state Lyapunov equation. `𝐒₁` is
`[states shocks]` (n × (nx + nε)), `𝐒₂f` the full second-order coefficient
matrix (n × nz², `y₂ = 𝐒₂f (z ⊗ z) / 2`), `Σʸ₁` the first-order covariance.
"""
function pruned_second_moments_closed_form(Σʸ₁::AbstractMatrix{Float64},
                                           𝐒₁::AbstractMatrix{Float64},
                                           𝐒₂f::AbstractMatrix{Float64},
                                           iˢ::Vector{Int},
                                           nᵉ::Int,
                                           lyap_ws::lyapunov_workspace;
                                           lyapunov_algorithm::Symbol = :doubling,
                                           tol::SolverTolerances = SolverTolerances(),
                                           verbose::Bool = false)::PrunedSecondMoments
    n = size(𝐒₁, 1)
    nx = length(iˢ)
    ns = nx + nᵉ
    (nx > 0 && size(𝐒₁, 2) == ns) || return pruned_second_moments_failed(n)

    gx = Matrix{Float64}(𝐒₁[:, 1:nx])
    hx = Matrix{Float64}(𝐒₁[iˢ, 1:nx])
    he = Matrix{Float64}(𝐒₁[iˢ, nx+1:ns])
    Σx = Matrix{Float64}(Σʸ₁[iˢ, iˢ])

    G, vv = pruned_curvatures(𝐒₂f, nx, nᵉ)

    Γ = zeros(ns, ns)
    Γ[1:nx, 1:nx] .= Σx
    @inbounds for i in nx+1:ns
        Γ[i, i] = 1.0
    end

    # T_ij = tr(G_i Γ G_j Γ) = ⟨G_i Γ, Γ G_j⟩
    ΓG = reshape(Γ * reshape(G, ns, ns * n), ns, ns, n)
    GΓ = permutedims(ΓG, (2, 1, 3))
    T = reshape(GΓ, ns * ns, n)' * reshape(ΓG, ns * ns, n)

    # mean shift: ½(⟨G_i, Γ⟩ + vv_i), states through (I - hx)⁻¹
    m₂ = 0.5 .* (reshape(G, ns * ns, n)' * vec(Γ) .+ vv)
    A_Δ = ℒ.I - hx
    Δμ = A_Δ \ m₂[iˢ]
    μ₂ = gx * Δμ .+ m₂

    # cross-moments V_c = hx Ω_c hxᵀ + Π H_c Πᵀ
    Π = hcat(hx * Σx, he)
    H = G[:, :, iˢ]
    ΠH = reshape(Π * reshape(H, ns, ns * nx), nx, ns, nx)
    V⁰ = Array{Float64}(undef, nx, nx, nx)
    @inbounds for c in 1:nx
        mul_dense!(view(V⁰, :, :, c), view(ΠH, :, :, c), Π')
    end
    V⁰ᵗ = Matrix(reshape(V⁰, nx * nx, nx)')
    Yᵗ = hx * V⁰ᵗ
    hxᵗ = Matrix(hx')

    use_schur = nx^3 <= 8_000_000
    SM = use_schur ? complexified_schur(hx) : nothing
    SH = use_schur ? complexified_schur(hxᵗ) : nothing
    Ωᵗ = pruned_cross_moment_stein(hx, hxᵗ, Yᵗ, SM, SH)
    if !all(isfinite, Ωᵗ) || stein_residual(Ωᵗ, hx, hxᵗ, Yᵗ, 2) > 1e-8
        if verbose println("Pruned second-order cross-moments: Stein equation failed.") end
        return pruned_second_moments_failed(n)
    end
    Vᵗ = kron_power_right(Ωᵗ, hxᵗ, 2)
    Vᵗ .+= V⁰ᵗ

    Hxxᵗ = Matrix(reshape(H[1:nx, 1:nx, :], nx * nx, nx)')
    Gxxᵗ = Matrix(reshape(G[1:nx, 1:nx, :], nx * nx, n)')

    N = 0.5 .* (Vᵗ * Hxxᵗ')
    hxN = hx * N
    C = hxN + hxN' + 0.5 .* T[iˢ, iˢ]
    C = (C + C') ./ 2

    Σˢ_raw, info = solve_lyapunov_equation(hx, C, lyap_ws,
                                           lyapunov_algorithm = lyapunov_algorithm,
                                           tol = tol,
                                           verbose = verbose)
    if !info
        if verbose println("Pruned second-order state covariance: Lyapunov equation failed.") end
        return pruned_second_moments_failed(n)
    end
    Σˢ = Matrix{Float64}(Σˢ_raw)

    W = 0.5 .* (Vᵗ * Gxxᵗ')
    gxW = gx * W
    Σʸ₂ = Σʸ₁ + gx * Σˢ * gx' + gxW + gxW' + 0.5 .* T

    return PrunedSecondMoments(Σʸ₂, μ₂, Δμ, G, vv, Γ, Π, V⁰ᵗ, Ωᵗ, Vᵗ, N, W, Σˢ, Gxxᵗ, Hxxᵗ, SM, SH, true)
end

"""
    pruned_second_moments_closed_form_pullback(∂Σʸ₂, ∂μ₂, m, Σʸ₁, 𝐒₁, iˢ, nᵉ, lyap_ws; ...)

Reverse pass of `pruned_second_moments_closed_form`. Returns
`(∂Σʸ₁, ∂𝐒₁, ∂𝐒₂f)` with `∂𝐒₂f` dense (n × nz²).
"""
function pruned_second_moments_closed_form_pullback(∂Σʸ₂::AbstractMatrix{Float64},
                                                    ∂μ₂::AbstractVector{Float64},
                                                    m::PrunedSecondMoments,
                                                    𝐒₁::AbstractMatrix{Float64},
                                                    iˢ::Vector{Int},
                                                    nᵉ::Int,
                                                    lyap_ws::lyapunov_workspace;
                                                    lyapunov_algorithm::Symbol = :doubling,
                                                    tol::SolverTolerances = SolverTolerances(),
                                                    verbose::Bool = false,
                                                    ∂Vᵗ_in::Union{Nothing, Matrix{Float64}} = nothing,
                                                    ∂Σˢ_in::Union{Nothing, Matrix{Float64}} = nothing,
                                                    ∂Δμ_in::Union{Nothing, Vector{Float64}} = nothing,
                                                    ∂G_in::Union{Nothing, Array{Float64, 3}} = nothing)
    n = size(𝐒₁, 1)
    nx = length(iˢ)
    ns = nx + nᵉ
    gx = Matrix{Float64}(𝐒₁[:, 1:nx])
    hx = Matrix{Float64}(𝐒₁[iˢ, 1:nx])
    hxᵗ = Matrix(hx')
    Σx = m.Γ[1:nx, 1:nx]
    G = m.G

    D = Matrix{Float64}(∂Σʸ₂)
    ∂Σʸ₁ = copy(D)
    ∂gx = zeros(n, nx)
    ∂hx = zeros(nx, nx)
    ∂G = ∂G_in === nothing ? zeros(ns, ns, n) : copy(∂G_in)
    ∂Γ = zeros(ns, ns)
    ∂vv = zeros(n)

    # Σʸ₂ = Σʸ₁ + gx Σˢ gxᵀ + gx W + (gx W)ᵀ + ½T
    Ds = D + D'
    ∂gx .+= Ds * (gx * m.Σˢ)
    ∂Σˢ = gx' * D * gx
    if ∂Σˢ_in !== nothing; ∂Σˢ .+= ∂Σˢ_in; end
    ∂gx .+= Ds * m.W'
    ∂W = gx' * Ds
    ∂T = 0.5 .* D

    # W = ½ Vᵗ Gxxᵗᵀ
    ∂Vᵗ = 0.5 .* (∂W * m.Gxxᵗ)
    if ∂Vᵗ_in !== nothing; ∂Vᵗ .+= ∂Vᵗ_in; end
    ∂Gxxᵗ = 0.5 .* (∂W' * m.Vᵗ)

    # Σˢ = hx Σˢ hxᵀ + C
    ∂Σˢs = (∂Σˢ + ∂Σˢ') ./ 2
    λ_raw, info = solve_lyapunov_equation(hxᵗ, ∂Σˢs, lyap_ws,
                                          lyapunov_algorithm = lyapunov_algorithm,
                                          tol = tol,
                                          verbose = verbose)
    λ = Matrix{Float64}(λ_raw)
    λ = (λ + λ') ./ 2
    ∂hx .+= 2 .* (λ * hx * m.Σˢ)

    # C = hx N + (hx N)ᵀ + ½ T[iˢ, iˢ]
    ∂hxN = 2 .* λ
    ∂hx .+= ∂hxN * m.N'
    ∂N = hx' * ∂hxN
    @views ∂T[iˢ, iˢ] .+= 0.5 .* λ

    # N = ½ Vᵗ Hxxᵗᵀ
    ∂Vᵗ .+= 0.5 .* (∂N * m.Hxxᵗ)
    ∂Hxxᵗ = 0.5 .* (∂N' * m.Vᵗ)

    # Vᵗ = Ωᵗ (hxᵀ ⊗ hxᵀ) + V⁰ᵗ
    ∂V⁰ᵗ = copy(∂Vᵗ)
    ∂Ωᵗ = kron_power_right(∂Vᵗ, hx, 2)
    ∂hx .+= congruence_hx_gradient(∂Vᵗ, m.Ωᵗ, hx)

    # Ωᵗ = hx Ωᵗ (hxᵀ ⊗ hxᵀ) + Yᵗ: adjoint Λ = hxᵀ Λ (hx ⊗ hx) + ∂Ωᵗ
    Λ = pruned_cross_moment_stein(hxᵗ, hx, ∂Ωᵗ, m.SH, m.SM)
    ∂hx .+= Λ * (m.Vᵗ - m.V⁰ᵗ)'
    ∂hx .+= congruence_hx_gradient(Λ, hx * m.Ωᵗ, hx)

    # Yᵗ = hx V⁰ᵗ
    ∂hx .+= Λ * m.V⁰ᵗ'
    ∂V⁰ᵗ .+= hx' * Λ

    # V⁰_c = Π H_c Πᵀ
    ∂V⁰ = reshape(Matrix(∂V⁰ᵗ'), nx, nx, nx)
    Π = m.Π
    ∂Π = zeros(nx, ns)
    tmp = zeros(nx, ns)
    ∂Hc = zeros(ns, ns)
    @inbounds for c in 1:nx
        ∂V⁰c = view(∂V⁰, :, :, c)
        Hc = view(G, :, :, iˢ[c])
        mul_dense!(tmp, Π, Hc)                              # Π H_c
        mul_dense!(∂Π, ∂V⁰c, tmp, 1.0, 1.0)
        mul_dense!(∂Π, ∂V⁰c', tmp, 1.0, 1.0)
        mul_dense!(tmp, ∂V⁰c, Π)                            # ∂V⁰_c Π
        mul_dense!(∂Hc, Π', tmp)                            # Πᵀ ∂V⁰_c Π
        view(∂G, :, :, iˢ[c]) .+= ∂Hc
    end

    # Π = [hx Σx, he]
    ∂hx .+= view(∂Π, :, 1:nx) * Σx
    ∂Σx = hx' * view(∂Π, :, 1:nx)
    ∂he = ∂Π[:, nx+1:ns]

    # x-x blocks
    @inbounds for i in 1:n
        view(∂G, 1:nx, 1:nx, i) .+= reshape(view(∂Gxxᵗ, i, :), nx, nx)
    end
    @inbounds for b in 1:nx
        view(∂G, 1:nx, 1:nx, iˢ[b]) .+= reshape(view(∂Hxxᵗ, b, :), nx, nx)
    end

    # mean: μ₂ = gx Δμ + m₂,  Δμ = (I - hx)⁻¹ m₂[iˢ],  m₂ = ½(⟨G_i, Γ⟩ + vv)
    if any(!iszero, ∂μ₂) || (∂Δμ_in !== nothing && any(!iszero, ∂Δμ_in))
        ∂gx .+= ∂μ₂ * m.Δμ'
        ∂Δμ = gx' * ∂μ₂
        if ∂Δμ_in !== nothing; ∂Δμ .+= ∂Δμ_in; end
        λμ = (ℒ.I - hx)' \ ∂Δμ
        ∂hx .+= λμ * m.Δμ'
        ∂m₂ = Vector{Float64}(∂μ₂)
        @views ∂m₂[iˢ] .+= λμ
        ∂vv .+= 0.5 .* ∂m₂
        @inbounds for i in 1:n
            iszero(∂m₂[i]) && continue
            view(∂G, :, :, i) .+= (0.5 * ∂m₂[i]) .* m.Γ
        end
        ∂Γ .+= reshape(reshape(G, ns * ns, n) * (0.5 .* ∂m₂), ns, ns)
    end

    # T_ij = tr(Γ G_i Γ G_j)
    Ts = ∂T + ∂T'
    Gw = reshape(reshape(G, ns * ns, n) * Ts, ns, ns, n)
    ΓGw = reshape(m.Γ * reshape(Gw, ns, ns * n), ns, ns, n)
    @inbounds for i in 1:n
        mul_dense!(view(∂G, :, :, i), view(ΓGw, :, :, i), m.Γ, 1.0, 1.0)
    end
    GΓ = reshape(permutedims(reshape(m.Γ * reshape(G, ns, ns * n), ns, ns, n), (2, 1, 3)), ns, ns * n)
    ∂Γ .+= GΓ * reshape(permutedims(Gw, (1, 3, 2)), ns * n, ns)

    ∂Σx .+= view(∂Γ, 1:nx, 1:nx)
    @views ∂Σʸ₁[iˢ, iˢ] .+= ∂Σx

    ∂𝐒₁ = zeros(n, ns)
    @views ∂𝐒₁[:, 1:nx] .+= ∂gx
    @views ∂𝐒₁[iˢ, 1:nx] .+= ∂hx
    @views ∂𝐒₁[iˢ, nx+1:ns] .+= ∂he

    ∂𝐒₂f = pruned_curvatures_adjoint(∂G, ∂vv, nx, nᵉ)

    return ∂Σʸ₁, ∂𝐒₁, ∂𝐒₂f
end


"""
    calculate_second_order_covariance(parameters, 𝓂; opts)

Pruned second-order covariance and mean of all variables:
`(Σʸ₂, μʸ₂, SS_and_pars, solved)`. Uses the closed form
(`pruned_second_moments_closed_form`) and falls back to
`calculate_second_order_moments_with_covariance` for unit roots, non-Float64
parameters or a failed solve.
"""
function calculate_second_order_covariance(parameters::Vector{R}, 𝓂::ℳ;
                                           opts::CalculationOptions = merge_calculation_options())::Tuple{Matrix{R}, Vector{R}, Vector{R}, Bool} where R <: Real
    if !(R === Float64) || !PRUNED_SECOND_ORDER_CLOSED_FORM[]
        out = calculate_second_order_moments_with_covariance(parameters, 𝓂; opts = opts)
        return out[1], out[3], out[10], out[15]
    end

    Σʸ₁, 𝐒₁, ∇₁, SS_and_pars, solved = calculate_covariance(parameters, 𝓂, opts = opts)
    nVars = 𝓂.constants.post_model_macro.nVars

    if !solved
        return fill(R(NaN), nVars, nVars), fill(R(NaN), nVars), SS_and_pars, false
    end

    if 𝓂.caches.has_unit_roots
        out = calculate_second_order_moments_with_covariance(parameters, 𝓂; opts = opts)
        return out[1], out[3], out[10], out[15]
    end

    ∇₂ = calculate_hessian(parameters, SS_and_pars, 𝓂.caches, 𝓂.functions.hessian, 𝓂.workspaces)

    𝐒₂_raw, solved2 = calculate_second_order_solution(∇₁, ∇₂, 𝐒₁, 𝓂.constants, 𝓂.workspaces, 𝓂.caches;
                                                       opts = opts, parameter_values = parameters)

    update_perturbation_counter!(𝓂.counters, solved2, order = 2)

    if !solved2
        return fill(R(NaN), nVars, nVars), fill(R(NaN), nVars), SS_and_pars, false
    end

    𝐒₂f = sparse(𝐒₂_raw) * 𝓂.constants.second_order.𝐔₂
    T_pm = 𝓂.constants.post_model_macro
    lyap_ws = ensure_lyapunov_workspace!(𝓂.workspaces, T_pm.nPast_not_future_and_mixed, :second_order)

    mom = pruned_second_moments_closed_form(Σʸ₁, 𝐒₁, 𝐒₂f, T_pm.past_not_future_and_mixed_idx, T_pm.nExo, lyap_ws;
                                            lyapunov_algorithm = opts.lyapunov_algorithm,
                                            tol = opts.tol.second_order.lyapunov,
                                            verbose = opts.verbose)
    if !mom.solved
        out = calculate_second_order_moments_with_covariance(parameters, 𝓂; opts = opts)
        return out[1], out[3], out[10], out[15]
    end

    μʸ₂ = SS_and_pars[1:nVars] + mom.μ₂

    return mom.Σʸ₂, μʸ₂, SS_and_pars, true
end

end # @stable

# ── calculate_second_order_covariance rrule ─────────────────────────────────────
function rrule(::typeof(calculate_second_order_covariance),
                parameters::Vector{Float64},
                𝓂::ℳ;
                opts::CalculationOptions = merge_calculation_options())
    np = length(parameters)
    T_pm = initialise_constants!(𝓂).post_model_macro
    nVars = T_pm.nVars
    iˢ = T_pm.past_not_future_and_mixed_idx
    nᵉ = T_pm.nExo
    zero_pb(_) = (NoTangent(), zeros(np), NoTangent())

    # Fallback: the augmented-state path and its rrule.
    function fallback()
        fb_out, fb_pb = rrule(calculate_second_order_moments_with_covariance, parameters, 𝓂; opts = opts)
        function fallback_pullback(∂fb)
            ∂Σ, ∂μ, ∂SS, _ = ∂fb
            fb_grads = fb_pb((∂Σ, NoTangent(), ∂μ, NoTangent(), NoTangent(), NoTangent(), NoTangent(),
                        NoTangent(), NoTangent(), ∂SS, NoTangent(), NoTangent(), NoTangent(), NoTangent(), NoTangent()))
            return NoTangent(), fb_grads[2], NoTangent()
        end
        return (fb_out[1], fb_out[3], fb_out[10], fb_out[15]), fallback_pullback
    end

    PRUNED_SECOND_ORDER_CLOSED_FORM[] || return fallback()

    cov_out, cov_pb = rrule(calculate_covariance, parameters, 𝓂; opts = opts)
    Σʸ₁, 𝐒₁, ∇₁, SS_and_pars, solved = cov_out
    if !solved
        return (fill(NaN, nVars, nVars), fill(NaN, nVars), SS_and_pars, false), zero_pb
    end
    𝓂.caches.has_unit_roots && return fallback()

    ∇₂, hess_pb = rrule(calculate_hessian, parameters, SS_and_pars, 𝓂.caches, 𝓂.functions.hessian, 𝓂.workspaces)

    so2_out, so2_pb = rrule(calculate_second_order_solution, ∇₁, ∇₂, 𝐒₁, 𝓂.constants, 𝓂.workspaces, 𝓂.caches; opts = opts, parameter_values = parameters)
    𝐒₂_raw, solved2 = so2_out
    update_perturbation_counter!(𝓂.counters, solved2, order = 2)
    if !solved2
        return (fill(NaN, nVars, nVars), fill(NaN, nVars), SS_and_pars, false), zero_pb
    end

    𝐔₂ = 𝓂.constants.second_order.𝐔₂
    𝐒₂f = sparse(𝐒₂_raw) * 𝐔₂
    lyap_ws = ensure_lyapunov_workspace!(𝓂.workspaces, T_pm.nPast_not_future_and_mixed, :second_order)
    mom = pruned_second_moments_closed_form(Σʸ₁, 𝐒₁, 𝐒₂f, iˢ, nᵉ, lyap_ws;
                                            lyapunov_algorithm = opts.lyapunov_algorithm,
                                            tol = opts.tol.second_order.lyapunov,
                                            verbose = opts.verbose)
    mom.solved || return fallback()

    μʸ₂ = SS_and_pars[1:nVars] + mom.μ₂

    function calculate_second_order_covariance_pullback(∂out)
        ∂Σ_in, ∂μ_in, ∂SS_in, _ = ∂out
        ∂Σ_in = unthunk(∂Σ_in)
        ∂μ_in = unthunk(∂μ_in)
        ∂SS_in = unthunk(∂SS_in)

        ∂Σʸ₂ = ∂Σ_in isa AbstractZero ? zeros(nVars, nVars) : Matrix{Float64}(∂Σ_in)
        ∂μʸ₂ = ∂μ_in isa AbstractZero ? zeros(nVars) : Vector{Float64}(∂μ_in)
        ∂SS = ∂SS_in isa AbstractZero ? zeros(length(SS_and_pars)) : Vector{Float64}(∂SS_in)
        @views ∂SS[1:nVars] .+= ∂μʸ₂

        ∂Σʸ₁, ∂𝐒₁, ∂𝐒₂f = pruned_second_moments_closed_form_pullback(∂Σʸ₂, ∂μʸ₂, mom, 𝐒₁, iˢ, nᵉ, lyap_ws;
                                                                     lyapunov_algorithm = opts.lyapunov_algorithm,
                                                                     tol = opts.tol.second_order.ad.lyapunov,
                                                                     verbose = opts.verbose)

        ∂S2_raw = ∂𝐒₂f * 𝐔₂'
        so2_grad = so2_pb((∂S2_raw, NoTangent()))
        ∂∇₁ = so2_grad[2] isa AbstractZero ? zeros(size(∇₁)) : Matrix{Float64}(so2_grad[2])
        ∂∇₂ = so2_grad[3] isa AbstractZero ? zeros(size(∇₂)) : so2_grad[3]
        if !(so2_grad[4] isa AbstractZero); ∂𝐒₁ .+= so2_grad[4]; end

        hess_grad = hess_pb(∂∇₂)
        ∂params = hess_grad[2] isa AbstractZero ? zeros(np) : Vector{Float64}(hess_grad[2])
        if !(hess_grad[3] isa AbstractZero); ∂SS .+= hess_grad[3]; end

        cov_grad = cov_pb((∂Σʸ₁, ∂𝐒₁, ∂∇₁, ∂SS, NoTangent()))
        if !(cov_grad[2] isa AbstractZero); ∂params .+= cov_grad[2]; end

        return NoTangent(), ∂params, NoTangent()
    end

    return (mom.Σʸ₂, μʸ₂, SS_and_pars, true), calculate_second_order_covariance_pullback
end
