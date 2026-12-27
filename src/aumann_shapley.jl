#=
Aumann–Shapley driver for higher-order variance decomposition.

For a coalition characteristic function `V(S)` defined as the diagonal of the
pruned higher-order variance under shock subset `S`, the Möbius coefficients
of the multilinear extension `Ṽ(x) = Σ_T c_T ∏_{i∈T} x_i` are zero for
`|T| > d` (d = 4 for pruned 2nd order, d = 6 for pruned 3rd order).

By the Aumann–Shapley theorem, the discrete Shapley value coincides with

    φ_i = ∫₀¹ ∂Ṽ(t·𝟙)/∂x_i  dt

At second order the integrand is a polynomial in `t` of degree ≤ 3 and is integrated
exactly by Gauss–Legendre with 2 nodes. At each node we need `n_e` forward Lyapunov
sensitivities (one per direction `eᵢ`); each sensitivity is one Lyapunov solve with
right-hand side `Ċ(x;eᵢ)`. The driver reruns with up to 7 nodes when the relative
Shapley-efficiency closure error exceeds `1e-3`.

At third order the covariance between `ê`-components that mention different sets of
shocks (e.g. `eⱼ` and `eⱼ·eₖ·eₖ`) is not zero. The product of the two component masks
then contains `xⱼ²` and is not the multilinear extension, so the path integral would
split the entry unequally. The third-order driver therefore weights each entry of the
cumulant block by its Shapley value directly, which needs `n_e` Lyapunov solves.

This file provides:
* `continuous_coalition_mask_second_order`
* `mask_directional_derivative_second_order`
* `shock_indices_third_order`, `count_distinct_shocks`, `shapley_weighted_cumulants`
* `gausslegendre_unit_interval`
* The `calculate_aumann_shapley_*_order` drivers live in `moments.jl`.
=#
const AUMANN_SHAPLEY_REFINEMENT_RTOL = 1e-3
const AUMANN_SHAPLEY_REFINEMENT_MAX_NODES = 7

"""
$(SIGNATURES)
Multilinear extension of the second-order coalition indicator mask evaluated
at `x ∈ [0,1]^nᵉ`. Block layout: `[nᵉ, nᵉ², nˢ·nᵉ]`. For each block
entry indexed by tuple `I` of shock indices, `m_I(x) = ∏_{j ∈ unique(I)} x_j`
so that on `x ∈ {0,1}^nᵉ` the result equals the original `BitVector` mask.

In plain math, the three blocks of the augmented shock vector ê at second
order are `(eⱼ)`, `(eⱼ·eₖ)`, `(sₐ·eⱼ)`. The continuous mask m(x) returns,
component by component:
  block 1 (size nᵉ):   m[j]        = xⱼ
  block 2 (size nᵉ²):  m[j,k]      = xⱼ · xₖ      (= xⱼ on the diagonal j=k)
  block 3 (size nˢnᵉ): m[a,j]      = xⱼ           (state index a does not enter)
At x ∈ {0,1}ⁿᵉ this collapses to the indicator of "every shock index in the
component lies in the coalition S", recovering the discrete coalition mask.
"""
function continuous_coalition_mask_second_order(x::AbstractVector{T}, nᵉ::Int, nˢ::Int) where T <: Real
    block_sizes = (nᵉ, nᵉ^2, nˢ * nᵉ)
    N = sum(block_sizes)
    m = zeros(T, N)
    off = 0
    # Block 1: single shock eⱼ → mask value xⱼ.
    @inbounds for j in 1:nᵉ
        m[off + j] = x[j]
    end
    off += block_sizes[1]
    # Block 2: shock-by-shock kron eⱼ·eₖ → product over unique indices.
    @inbounds for j in 1:nᵉ, k in 1:nᵉ
        m[off + (j - 1) * nᵉ + k] = (j == k) ? x[j] : x[j] * x[k]
    end
    off += block_sizes[2]
    # Block 3: state-by-shock kron sₐ·eⱼ → only shock index j matters.
    @inbounds for a in 1:nˢ, j in 1:nᵉ
        m[off + (a - 1) * nᵉ + j] = x[j]
    end
    return m
end

"""
$(SIGNATURES)
Directional derivative `∂m/∂x_i` of `continuous_coalition_mask_second_order`
at point `x`, returned as a dense vector. Sparse in structure (only entries
whose monomial contains shock `i` are nonzero) but materialised dense for
straightforward use in BLAS calls downstream.
"""
function mask_directional_derivative_second_order(x::AbstractVector{T}, i::Int, nᵉ::Int, nˢ::Int) where T <: Real
    block_sizes = (nᵉ, nᵉ^2, nˢ * nᵉ)
    N = sum(block_sizes)
    dm = zeros(T, N)
    mask_directional_derivative_second_order!(dm, x, i, nᵉ, nˢ)
    return dm
end

"""
$(SIGNATURES)
In-place version of `mask_directional_derivative_second_order`. Writes into
pre-allocated output vector `dm` (length `nᵉ + nᵉ² + nˢ·nᵉ`).

In plain math, this is ∂m(x)/∂xᵢ for the second-order mask. Per block:
  block 1:  ∂m[j]/∂xᵢ   = δⱼᵢ
  block 2:  ∂m[j,k]/∂xᵢ = δⱼᵢ·xₖ + δₖᵢ·xⱼ              (= δⱼᵢ on diag j=k)
  block 3:  ∂m[a,j]/∂xᵢ = δⱼᵢ
Note the support is sparse: only components whose index tuple contains shock i
have a nonzero derivative.
"""
function mask_directional_derivative_second_order!(dm::AbstractVector{T}, x::AbstractVector{T}, i::Int, nᵉ::Int, nˢ::Int) where T <: Real
    block_sizes = (nᵉ, nᵉ^2, nˢ * nᵉ)
    fill!(dm, zero(T))
    off = 0
    # Block 1: ∂(xⱼ)/∂xᵢ = δⱼᵢ.
    @inbounds dm[off + i] = one(T)
    off += block_sizes[1]
    # Block 2: ∂(xⱼxₖ)/∂xᵢ = δⱼᵢxₖ + δₖᵢxⱼ; on the diagonal j=k=i it is 1.
    @inbounds for j in 1:nᵉ, k in 1:nᵉ
        if j == k && j == i
            dm[off + (j - 1) * nᵉ + k] = one(T)
        elseif j != k
            if j == i
                dm[off + (j - 1) * nᵉ + k] = x[k]
            elseif k == i
                dm[off + (j - 1) * nᵉ + k] = x[j]
            end
        end
    end
    off += block_sizes[2]
    # Block 3: ∂(xⱼ)/∂xᵢ = δⱼᵢ, independent of the state index a.
    @inbounds for a in 1:nˢ
        dm[off + (a - 1) * nᵉ + i] = one(T)
    end
    return dm
end

"""
$(SIGNATURES)
Exogenous-shock indices mentioned by each component of the third-order augmented
shock vector `ê`, as triples padded with zeros. State indices are ignored. Block
layout:
`(eⱼ), (eⱼ·eₖ), (sₐ·eⱼ), (sₐ·eⱼ), (sₐ·sᵦ·eⱼ), (sₐ·eⱼ·eₖ), (eⱼ·eₖ·eₗ)`.
"""
function shock_indices_third_order(nᵉ::Int, nˢ::Int)::Vector{NTuple{3, Int}}
    e¹ = [(j, 0, 0) for j in 1:nᵉ]
    e² = [(j, k, 0) for j in 1:nᵉ for k in 1:nᵉ]
    e³ = [(j, k, l) for j in 1:nᵉ for k in 1:nᵉ for l in 1:nᵉ]

    return vcat(e¹, e², repeat(e¹, nˢ), repeat(e¹, nˢ), repeat(e¹, nˢ^2), repeat(e², nˢ), e³)
end

"""
$(SIGNATURES)
Number of distinct shocks in two index triples. Zeros are padding and do not count.
"""
function count_distinct_shocks(a::NTuple{3, Int}, b::NTuple{3, Int})::Int
    shocks = (a..., b...)
    n = 0
    for p in 1:6
        is_new = shocks[p] != 0
        for q in 1:p-1
            is_new &= shocks[q] != shocks[p]
        end
        n += is_new
    end
    return n
end

"""
$(SIGNATURES)
Keep the entries of the cumulant block `Γ` whose row or column component mentions
shock `i`, divided by the number of distinct shocks they mention. This is the Shapley
value of the coalition mask of an entry, `∏_{j ∈ U} xⱼ` over the union `U` of the
shocks in both components: `∫₀¹ ∂/∂xᵢ ∏_{j ∈ U} xⱼ dt = 1 / |U|` for `i ∈ U`.
"""
function shapley_weighted_cumulants(Γ::SparseMatrixCSC{R, Int},
                                    row_shocks::Vector{NTuple{3, Int}},
                                    column_shocks::Vector{NTuple{3, Int}},
                                    i::Int)::SparseMatrixCSC{R, Int} where R <: Real
    Γᵢ = copy(Γ)
    rows = SparseArrays.rowvals(Γᵢ)
    vals = SparseArrays.nonzeros(Γᵢ)
    for col in 1:size(Γᵢ, 2), k in SparseArrays.nzrange(Γᵢ, col)
        r = row_shocks[rows[k]]
        c = column_shocks[col]
        vals[k] = (i in r || i in c) ? vals[k] / count_distinct_shocks(r, c) : zero(R)
    end
    SparseArrays.dropzeros!(Γᵢ)
    return Γᵢ
end

"""
$(SIGNATURES)
Hand-coded Gauss–Legendre nodes/weights on the unit interval `[0, 1]` for
`n ∈ {1, 2, 3, 4}`. Avoids a runtime dependency on `FastGaussQuadrature`. The
nodes and weights integrate polynomials of degree ≤ `2n − 1` exactly.

In plain math, this returns `(t_k, w_k)` such that
    ∫₀¹ p(t) dt ≈ Σ_k w_k · p(t_k)
is exact for every polynomial p of degree ≤ 2n−1. We obtain the unit-interval
rule by affinely mapping the standard `[-1,1]` Gauss–Legendre rule:
`t = (ξ + 1)/2` with weights halved accordingly.
"""
function gausslegendre_unit_interval(n::Int)
    if n == 1
        return [0.5], [1.0]
    elseif n == 2
        a = 1 / sqrt(3.0)
        return [0.5 - a/2, 0.5 + a/2], [0.5, 0.5]
    elseif n == 3
        a = sqrt(3/5)
        return [0.5 - a/2, 0.5, 0.5 + a/2], [5/18, 4/9, 5/18]
    elseif n == 4
        c = sqrt(6/5)
        n1 = sqrt(3/7 - 2/7 * c); n2 = sqrt(3/7 + 2/7 * c)
        w1 = (18 + sqrt(30)) / 36; w2 = (18 - sqrt(30)) / 36
        nodes_pm1   = [-n2, -n1, n1, n2]
        weights_pm1 = [w2, w1, w1, w2]
        return (nodes_pm1 .+ 1) ./ 2, weights_pm1 ./ 2
    elseif n == 5
        nodes_pm1 = [-0.9061798459386640, -0.5384693101056831, 0.0,
                     0.5384693101056831, 0.9061798459386640]
        weights_pm1 = [0.2369268850561891, 0.4786286704993665,
                       0.5688888888888889, 0.4786286704993665,
                       0.2369268850561891]
        return (nodes_pm1 .+ 1) ./ 2, weights_pm1 ./ 2
    elseif n == 6
        nodes_pm1 = [-0.9324695142031521, -0.6612093864662645,
                     -0.2386191860831969, 0.2386191860831969,
                     0.6612093864662645, 0.9324695142031521]
        weights_pm1 = [0.1713244923791704, 0.3607615730481386,
                       0.4679139345726910, 0.4679139345726910,
                       0.3607615730481386, 0.1713244923791704]
        return (nodes_pm1 .+ 1) ./ 2, weights_pm1 ./ 2
    elseif n == 7
        nodes_pm1 = [-0.9491079123427585, -0.7415311855993945,
                     -0.4058451513773972, 0.0,
                     0.4058451513773972, 0.7415311855993945,
                     0.9491079123427585]
        weights_pm1 = [0.1294849661688697, 0.2797053914892766,
                       0.3818300505051189, 0.4179591836734694,
                       0.3818300505051189, 0.2797053914892766,
                       0.1294849661688697]
        return (nodes_pm1 .+ 1) ./ 2, weights_pm1 ./ 2
    else
        error("Gauss–Legendre on [0,1] hand-coded only for n ∈ {1,2,3,4,5,6,7}; got n=$n")
    end
end
