# State-block Schur solver for the third-order perturbation solution.
#
# Same idea as second_order_schur.jl. The third-order equation is X = A X B + C
# with B = 𝐔₃ (s⊗s⊗s + Σ_placements s⊗𝛔) 𝐂₃ (compressed triples of
# [past states; 1; shocks]). In the full symmetric triple space the number of
# "1" slots of a column is kept by s⊗s⊗s, and the 𝛔 terms feed a column with
# two "1" slots from columns with a shock pair (eᵢ, eᵢ). So:
#   (x,x,x):  Y = Ā₊ Y (hx⊗hx⊗hx) + C₊                 triple Stein equation,
#   (x,x,1):  Y = Ā₊ Y (hx⊗hx) + C₊                    pair Stein equation,
#   (x,1,1):  Y = Ā₊ (Y + Q) hx + C₊,  Q = Σᵢ X₊(x,eᵢ,eᵢ)   Stein equation,
#   (1,1,1):  (I - Ā₊) Y = 3 Ā₊ Σᵢ X₊(1,eᵢ,eᵢ) + C₊,
# and every column with a shock is explicit.

# Memory guard for the dense (x,x,x) block (n₊ × n₋³). Measured peak use on
# an n₊ = 47, n₋ = 106 block: about 74 bytes per element with the Schur kernel
# (complex work arrays), about 40 with doubling or Krylov (real arrays).
third_order_stein_bytes(stein_algorithm::Symbol, n₊::Int, n₋::Int) =
    (uses_schur_forms(stein_algorithm) ? 80.0 : 48.0) * n₊ * float(n₋)^3
third_order_structured_max_bytes() = Sys.total_memory() / 4

@inline function third_order_triple_index(i::Int, k::Int, l::Int)
    # sort descending
    if i < k; i, k = k, i; end
    if k < l; k, l = l, k; end
    if i < k; i, k = k, i; end
    return (i * (i - 1) * (i + 1)) ÷ 6 + (k * (k - 1)) ÷ 2 + l
end

"""
    third_order_schur_solve_inner(Ā, s, C, i₊, n₋, nₑ; tol, stein_algorithm, max_bytes)

Solve the compressed third-order equation `X = A X B + C` (see the file
header). Returns `(X, solved, Z)` with `Z = X[i₊, :] * B`. Gives up (solved =
false) when the dense (x,x,x) block would need more than `max_bytes`.
"""
function third_order_schur_solve_inner(Ā::Matrix{Float64}, s::AbstractMatrix{Float64}, C::Matrix{Float64},
                                    i₊::AbstractVector{Int}, n₋::Int, nₑ::Int;
                                    tol::Float64 = 1e-10, stein_algorithm::Symbol = :schur, max_bytes::Real = third_order_structured_max_bytes(),
                                    reduction::Union{Nothing, SteinReduction} = nothing)
    tidx = third_order_triple_index
    nₑ₋ = n₋ + 1 + nₑ
    n₊ = length(i₊)
    c0 = n₋ + 1
    nc = size(C, 2)
    @assert nc == nₑ₋ * (nₑ₋ + 1) * (nₑ₋ + 2) ÷ 6

    # complex Ŷ, R̂ and real Y, R of the (x,x,x) block
    if third_order_stein_bytes(stein_algorithm, n₊, n₋) > max_bytes
        return C, false, zeros(0, 0)
    end

    Ā₊ = Ā[i₊, :]
    C₊ = C[i₊, :]
    sd = Matrix{Float64}(s)
    hx = sd[1:n₋, 1:n₋]
    SE = [collect(1:n₋); collect(n₋ + 2:nₑ₋)]
    nSE = length(SE)
    G = sd[1:n₋, SE]
    E = collect(n₋ + 2:nₑ₋)

    red = reduction === nothing ? stein_reduction(Ā₊, hx, stein_algorithm) : reduction

    packed = stein_algorithm === :doubling
    # (x,x,x): with :doubling everything stays on packed symmetric cubes (the
    # first P3(n₋) compressed columns are the state triples in packed order)
    if packed
        Y0p, res0 = solve_kron3_stein_packed(Ā₊, hx, C₊[:, 1:packed3_length(n₋)], reduction = red, tol = tol)
    else
        # (x,x,x)
        Cxxx = Matrix{Float64}(undef, n₊, n₋^3)
        @inbounds for a in 1:n₋, b in 1:n₋, c in 1:n₋
            copyto!(view(Cxxx, :, ((a - 1) * n₋ + (b - 1)) * n₋ + c), view(C₊, :, tidx(a, b, c)))
        end
        Y0, res0 = solve_kron3_stein(Ā₊, hx, Cxxx, reduction = red, algorithm = stein_algorithm, tol = tol)
        Cxxx = nothing
    end

    # (x,x,1)
    Cxx1 = Matrix{Float64}(undef, n₊, n₋^2)
    @inbounds for a in 1:n₋, b in 1:n₋
        copyto!(view(Cxx1, :, (a - 1) * n₋ + b), view(C₊, :, tidx(a, b, c0)))
    end
    Y1, res1 = solve_kron_stein(Ā₊, hx, Cxx1, reduction = red, algorithm = stein_algorithm, tol = tol)

    if !(res0 < tol) || !(res1 < tol)
        @debug "third_order_schur_solve residuals" res0 res1 tol
        return C, false, zeros(0, 0)
    end

    Z = zeros(n₊, nc)

    if packed
        # Z(α,β,γ) = Y0 (G⊗G⊗G) on packed cubes over the SE positions
        W0 = packed_kron3_right(Y0p, G)
        @inbounds for α in 1:nSE, β in 1:α, γ in 1:β
            copyto!(view(Z, :, tidx(SE[α], SE[β], SE[γ])), view(W0, :, packed3(α, β, γ)))
        end
        W0 = nothing; Y0p = nothing
    else

        # columns without a "1": Z(α,β,γ) = Y0 (G⊗G⊗G), α ≥ β ≥ γ over SE positions
        Y0r = reshape(Y0, n₊ * n₋^2, n₋)
        Vα = zeros(n₊ * n₋^2)
        Uαβ = zeros(n₊ * n₋, nSE)
        tmp = zeros(n₊, nSE)
        @inbounds for α in 1:nSE
            ℒ.mul!(Vα, Y0r, view(G, :, α))
            ℒ.mul!(view(Uαβ, :, 1:α), reshape(Vα, n₊ * n₋, n₋), view(G, :, 1:α))
            for β in 1:α
                Uβ = reshape(view(Uαβ, :, β), n₊, n₋)
                ℒ.mul!(view(tmp, :, 1:β), Uβ, view(G, :, 1:β))
                for γ in 1:β
                    copyto!(view(Z, :, tidx(SE[α], SE[β], SE[γ])), view(tmp, :, γ))
                end
            end
        end
        Y0 = nothing; Y0r = nothing
    end

    # columns with one "1": Z(α,β,1) = Y1 (G⊗G)
    W1 = kron_right(Y1, G, G)
    @inbounds for α in 1:nSE, β in 1:α
        copyto!(view(Z, :, tidx(SE[α], SE[β], c0)), view(W1, :, (α - 1) * nSE + β))
    end

    # Q[:, d] = Σᵢ X₊(d, eᵢ, eᵢ), d ∈ states
    zq = zeros(n₊, n₋)
    cq = zeros(n₊, n₋)
    @inbounds for d in 1:n₋, e in E
        j = tidx(d, e, e)
        view(zq, :, d) .+= view(Z, :, j)
        view(cq, :, d) .+= view(C₊, :, j)
    end
    Q = Ā₊ * zq + cq

    # (x,1,1)
    Cx11 = C₊[:, [tidx(a, c0, c0) for a in 1:n₋]]
    Y2, res2 = solve_stein(Ā₊, hx, Cx11 + Ā₊ * (Q * hx), reduction = red, algorithm = stein_algorithm, tol = tol)
    if !(res2 < tol)
        return C, false, zeros(0, 0)
    end
    W2 = (Y2 + Q) * G
    @inbounds for α in 1:nSE
        copyto!(view(Z, :, tidx(SE[α], c0, c0)), view(W2, :, α))
    end

    # (1,1,1)
    z1 = zeros(n₊)
    c1 = zeros(n₊)
    @inbounds for e in E
        j = tidx(c0, e, e)
        z1 .+= view(Z, :, j)
        c1 .+= view(C₊, :, j)
    end
    q1 = Ā₊ * z1 + c1
    j111 = tidx(c0, c0, c0)
    lhs = -Ā₊
    @inbounds for i in 1:n₊
        lhs[i, i] += 1
    end
    lu111 = ℒ.lu!(lhs, check = false)
    if !ℒ.issuccess(lu111)
        return C, false, zeros(0, 0)
    end
    Y3 = lu111 \ (3 .* (Ā₊ * q1) .+ view(C₊, :, j111))
    Z[:, j111] .= Y3 .+ 3 .* q1

    X = copy(C)
    ℒ.mul!(X, Ā, Z, true, true)
    return X, all(isfinite, X), Z
end

@inline function third_order_triple_multiplicity(i::Int, k::Int, l::Int)
    (i == k && k == l) && return 1
    (i == k || k == l || i == l) && return 3
    return 6
end

"""
    third_order_schur_adjoint_inner(Ā, s, Gc, i₊, n₋, nₑ; tol, stein_algorithm, max_bytes)

Solve the adjoint compressed third-order equation `∂C = Aᵀ ∂C Bᵀ + Gc` with
the block structure of `third_order_schur_solve` (blocks solved in reverse
order). Returns `(∂C, solved)`.
"""
function third_order_schur_adjoint_inner(Ā::Matrix{Float64}, s::AbstractMatrix{Float64}, Gc::AbstractMatrix{Float64},
                                    i₊::AbstractVector{Int}, n₋::Int, nₑ::Int;
                                    tol::Float64 = 1e-10, stein_algorithm::Symbol = :schur, max_bytes::Real = third_order_structured_max_bytes())
    tidx = third_order_triple_index
    nₑ₋ = n₋ + 1 + nₑ
    n₊ = length(i₊)
    c0 = n₋ + 1
    nc = size(Gc, 2)
    @assert nc == nₑ₋ * (nₑ₋ + 1) * (nₑ₋ + 2) ÷ 6
    SE = [collect(1:n₋); collect(n₋ + 2:nₑ₋)]
    nSE = length(SE)
    if third_order_stein_bytes(stein_algorithm, n₊, n₋) + 16.0 * n₊ * nSE^3 > max_bytes
        return Gc, false
    end

    Ā₊t = Matrix(transpose(Ā[i₊, :]))
    sd = Matrix{Float64}(s)
    hxt = Matrix(transpose(sd[1:n₋, 1:n₋]))
    hut = Matrix(transpose(sd[1:n₋, n₋ + 2:nₑ₋]))
    Gt = Matrix(transpose(sd[1:n₋, SE]))
    E = collect(n₋ + 2:nₑ₋)

    # Symmetric full-space forcing: each compressed column spread over its
    # distinct permutations.
    Gs = Matrix{Float64}(Gc)
    @inbounds for i in 1:nₑ₋, k in 1:i, l in 1:k
        μ = third_order_triple_multiplicity(i, k, l)
        μ == 1 || (view(Gs, :, tidx(i, k, l)) .*= 1 / μ)
    end
    F = transpose(Ā) * Gs

    red = stein_reduction(Ā₊t, hxt, stein_algorithm)

    # (1,1,1)
    j111 = tidx(c0, c0, c0)
    lhs = -Ā₊t
    @inbounds for i in 1:n₊
        lhs[i, i] += 1
    end
    lu111 = ℒ.lu!(lhs, check = false)
    ℒ.issuccess(lu111) || return Gc, false
    Q111 = lu111 \ F[:, j111]
    AQ111 = Ā₊t * Q111

    # (x,1,1), with the shock columns (e,1,1) known
    QE11 = F[:, [tidx(e, c0, c0) for e in E]]
    Fx11 = F[:, [tidx(d, c0, c0) for d in 1:n₋]]
    QE11hu = QE11 * hut
    Qx11, res2 = solve_stein(Ā₊t, hxt, Ā₊t * QE11hu + Fx11, reduction = red, algorithm = stein_algorithm, tol = tol)
    Vx11 = Qx11 * hxt
    Vx11 .+= QE11hu
    AVx11 = Ā₊t * Vx11

    # (x,x,1), with the pairs that contain a shock known
    Qk1 = zeros(n₊, nSE * nSE)
    @inbounds for α in 1:nSE, β in 1:nSE
        i = SE[α]; k = SE[β]
        (i ≤ n₋ && k ≤ n₋) && continue
        col = view(Qk1, :, (α - 1) * nSE + β)
        copyto!(col, view(F, :, tidx(i, k, c0)))
        i == k && (col .+= AQ111)
    end
    rest1 = kron_right(Qk1, Gt, Gt)
    Fxx1 = Matrix{Float64}(undef, n₊, n₋^2)
    @inbounds for a in 1:n₋, b in 1:n₋
        copyto!(view(Fxx1, :, (a - 1) * n₋ + b), view(F, :, tidx(a, b, c0)))
    end
    Qxx1, res1 = solve_kron_stein(Ā₊t, hxt, Ā₊t * rest1 + Fxx1, reduction = red, algorithm = stein_algorithm, tol = tol)
    Vxx1 = kron_right(Qxx1, hxt, hxt)
    Vxx1 .+= rest1

    # (x,x,x), with the triples that contain a shock known
    Qk0 = zeros(n₊, nSE^3)
    @inbounds for α in 1:nSE, β in 1:nSE, γ in 1:nSE
        i = SE[α]; k = SE[β]; l = SE[γ]
        (i ≤ n₋ && k ≤ n₋ && l ≤ n₋) && continue
        col = view(Qk0, :, ((α - 1) * nSE + (β - 1)) * nSE + γ)
        copyto!(col, view(F, :, tidx(i, k, l)))
        # (d, e, e) with d a state: V(d, e, e) = Vx11[:, d]
        a, b, c = i, k, l
        if a ≤ n₋ && b > c0 && b == c
            col .+= view(AVx11, :, a)
        elseif b ≤ n₋ && a > c0 && a == c
            col .+= view(AVx11, :, b)
        elseif c ≤ n₋ && a > c0 && a == b
            col .+= view(AVx11, :, c)
        end
    end
    rest0 = kron_right3(Qk0, Gt, Gt, Gt)
    Qk0 = nothing
    Fxxx = Matrix{Float64}(undef, n₊, n₋^3)
    @inbounds for a in 1:n₋, b in 1:n₋, c in 1:n₋
        copyto!(view(Fxxx, :, ((a - 1) * n₋ + (b - 1)) * n₋ + c), view(F, :, tidx(a, b, c)))
    end
    Qxxx, res0 = solve_kron3_stein(Ā₊t, hxt, Ā₊t * rest0 + Fxxx, reduction = red, algorithm = stein_algorithm, tol = tol)
    Fxxx = nothing
    if !(res0 < tol) || !(res1 < tol) || !(res2 < tol)
        return Gc, false
    end
    Vxxx = kron_right3(Qxxx, hxt, hxt, hxt)
    Vxxx .+= rest0

    # ∂C = Gc + multiplicity · (E₊ V) on the nonzero V blocks
    ∂C = Matrix{Float64}(Gc)
    addV!(j, μ, v) = (@inbounds for (r, ir) in enumerate(i₊); ∂C[ir, j] += μ * v[r]; end)
    @inbounds for a in 1:n₋, b in 1:a, c in 1:b
        addV!(tidx(a, b, c), third_order_triple_multiplicity(a, b, c), view(Vxxx, :, ((a - 1) * n₋ + (b - 1)) * n₋ + c))
    end
    @inbounds for a in 1:n₋, b in 1:a
        addV!(tidx(a, b, c0), a == b ? 3.0 : 6.0, view(Vxx1, :, (a - 1) * n₋ + b))
    end
    @inbounds for d in 1:n₋
        addV!(tidx(d, c0, c0), 3.0, view(Vx11, :, d))
        for e in E
            addV!(tidx(d, e, e), 3.0, view(Vx11, :, d))
        end
    end
    addV!(j111, 1.0, Q111)
    @inbounds for e in E
        addV!(tidx(c0, e, e), 3.0, Q111)
    end
    return ∂C, all(isfinite, ∂C)
end

"""
    third_order_schur_s_pullback!(∂s, L, X₊, s, n₋, nₑ)

Add to `∂s` the gradient of `⟨L, X₊ B(s)⟩` with respect to `s`, with `X₊`
fixed and `B(s)` the compressed third-order matrix of `third_order_schur_solve`
(`s = [hx G_e; e₁ᵀ; 0]`). This is the `s`-part of `⟨∂B, B(s)⟩` with
`∂B = X₊ᵀ L`; `B` and `∂B` are never formed. Only the state rows of `s` get a
gradient.
"""
function third_order_schur_s_pullback!(∂s::AbstractMatrix{Float64}, L::AbstractMatrix{Float64},
                                        X₊::AbstractMatrix{Float64}, s::AbstractMatrix{Float64},
                                        n₋::Int, nₑ::Int)
    tidx = third_order_triple_index
    nₑ₋ = n₋ + 1 + nₑ
    c0 = n₋ + 1
    p = size(X₊, 1)
    SE = [collect(1:n₋); collect(n₋ + 2:nₑ₋)]
    nSE = length(SE)
    E = collect(n₋ + 2:nₑ₋)
    G = Matrix{Float64}(s[1:n₋, SE])
    Gt = Matrix(transpose(G))
    Ld = L isa Matrix{Float64} ? L : Matrix{Float64}(L)
    Xd = X₊ isa Matrix{Float64} ? X₊ : Matrix{Float64}(X₊)
    ∂G = zeros(n₋, nSE)

    # (x,x,x) columns: Z(α,β,γ) = X0 (G_α ⊗ G_β ⊗ G_γ), X0 and the spread
    # cotangent Ls symmetric in their triple index, so ∂G = 3 · one slot.
    if n₋ > 0
        X0 = Matrix{Float64}(undef, p, n₋^3)
        @inbounds for a in 1:n₋, b in 1:n₋, c in 1:n₋
            copyto!(view(X0, :, ((a - 1) * n₋ + (b - 1)) * n₋ + c), view(Xd, :, tidx(a, b, c)))
        end
        Ls = Matrix{Float64}(undef, p, nSE^3)
        @inbounds for α in 1:nSE, β in 1:nSE, γ in 1:nSE
            μ = third_order_triple_multiplicity(α, β, γ)
            col = view(Ls, :, ((α - 1) * nSE + (β - 1)) * nSE + γ)
            col .= view(Ld, :, tidx(SE[α], SE[β], SE[γ])) ./ μ
        end
        # T1[p, d, β, α] = Σ_γ Ls[p, γ, β, α] G[d, γ]
        T1 = Vector{Float64}(undef, p * n₋ * nSE^2)
        lsv = vec(Ls)
        @inbounds for k in 1:nSE^2
            ℒ.mul!(reshape(view(T1, (k - 1) * p * n₋ + 1:k * p * n₋), p, n₋),
                   reshape(view(lsv, (k - 1) * p * nSE + 1:k * p * nSE), p, nSE), Gt)
        end
        Ls = nothing
        # T2[p, d, e, α] = Σ_β T1[p, d, β, α] G[e, β]
        T2 = Vector{Float64}(undef, p * n₋^2 * nSE)
        @inbounds for α in 1:nSE
            ℒ.mul!(reshape(view(T2, (α - 1) * p * n₋^2 + 1:α * p * n₋^2), p * n₋, n₋),
                   reshape(view(T1, (α - 1) * p * n₋ * nSE + 1:α * p * n₋ * nSE), p * n₋, nSE), Gt)
        end
        T1 = nothing
        ℒ.mul!(∂G, transpose(reshape(X0, p * n₋^2, n₋)), reshape(T2, p * n₋^2, nSE), 3.0, 1.0)
        X0 = nothing; T2 = nothing

        # (x,x,1) columns: Z(α,β,1) = X1 (G_α ⊗ G_β)
        X1 = Matrix{Float64}(undef, p, n₋^2)
        @inbounds for a in 1:n₋, b in 1:n₋
            copyto!(view(X1, :, (a - 1) * n₋ + b), view(Xd, :, tidx(a, b, c0)))
        end
        L2 = Matrix{Float64}(undef, p, nSE^2)
        @inbounds for α in 1:nSE, β in 1:nSE
            view(L2, :, (α - 1) * nSE + β) .= view(Ld, :, tidx(SE[α], SE[β], c0)) ./ (α == β ? 1.0 : 2.0)
        end
        kron_right_pullback!(∂G, ∂G, L2, X1, G, G)

        # (x,1,1) columns: Z(α,1,1) = (X₊(x,1,1) + Σᵢ X₊(x,eᵢ,eᵢ)) G_α
        XQ = zeros(p, n₋)
        @inbounds for d in 1:n₋
            view(XQ, :, d) .+= view(Xd, :, tidx(d, c0, c0))
            for e in E
                view(XQ, :, d) .+= view(Xd, :, tidx(d, e, e))
            end
        end
        L3 = Ld[:, [tidx(SE[α], c0, c0) for α in 1:nSE]]
        ℒ.mul!(∂G, transpose(XQ), L3, 1.0, 1.0)
    end

    @views ∂s[1:n₋, SE] .+= ∂G
    return ∂s
end

"""
    third_order_schur_dZ(X₊, G, dG, n₋, nₑ)

Directional derivative of `Z = X₊ B(s)` in the state rows `G = s[1:n₋, SE]`
of `s`, along `dG`, with `X₊` fixed (compressed triple columns).
"""
function third_order_schur_dZ(X₊::Matrix{Float64}, G::Matrix{Float64}, dG::Matrix{Float64}, n₋::Int, nₑ::Int)
    tidx = third_order_triple_index
    nₑ₋ = n₋ + 1 + nₑ
    c0 = n₋ + 1
    p = size(X₊, 1)
    SE = [collect(1:n₋); collect(n₋ + 2:nₑ₋)]
    nSE = length(SE)
    E = collect(n₋ + 2:nₑ₋)
    nc = nₑ₋ * (nₑ₋ + 1) * (nₑ₋ + 2) ÷ 6
    dZ = zeros(p, nc)
    n₋ == 0 && return dZ

    Y0 = Matrix{Float64}(undef, p, n₋^3)
    @inbounds for a in 1:n₋, b in 1:n₋, c in 1:n₋
        copyto!(view(Y0, :, ((a - 1) * n₋ + (b - 1)) * n₋ + c), view(X₊, :, tidx(a, b, c)))
    end
    T0 = kron_right3(Y0, dG, G, G)
    Y0 = nothing
    ix(α, β, γ) = ((α - 1) * nSE + (β - 1)) * nSE + γ
    @inbounds for α in 1:nSE, β in 1:α, γ in 1:β
        view(dZ, :, tidx(SE[α], SE[β], SE[γ])) .= view(T0, :, ix(α, β, γ)) .+ view(T0, :, ix(β, α, γ)) .+ view(T0, :, ix(γ, β, α))
    end
    T0 = nothing

    Y1 = Matrix{Float64}(undef, p, n₋^2)
    @inbounds for a in 1:n₋, b in 1:n₋
        copyto!(view(Y1, :, (a - 1) * n₋ + b), view(X₊, :, tidx(a, b, c0)))
    end
    T1 = kron_right(Y1, dG, G)
    @inbounds for α in 1:nSE, β in 1:α
        view(dZ, :, tidx(SE[α], SE[β], c0)) .= view(T1, :, (α - 1) * nSE + β) .+ view(T1, :, (β - 1) * nSE + α)
    end

    YQ = zeros(p, n₋)
    @inbounds for d in 1:n₋
        view(YQ, :, d) .+= view(X₊, :, tidx(d, c0, c0))
        for e in E
            view(YQ, :, d) .+= view(X₊, :, tidx(d, e, e))
        end
    end
    W2 = YQ * dG
    @inbounds for α in 1:nSE
        copyto!(view(dZ, :, tidx(SE[α], c0, c0)), view(W2, :, α))
    end
    return dZ
end

# ── Entry points with retry (see second_order_schur.jl) ──────────────────────

"""
    third_order_schur_solve(Ā, s, C, i₊, n₋, nₑ; tol, stein_algorithm, max_bytes)

Structured solve of the compressed third-order equation `X = A X B + C`
(see `third_order_schur_solve_inner`). Returns `(X, solved, Z)`.
"""
function third_order_schur_solve(Ā::Matrix{Float64}, s::AbstractMatrix{Float64}, C::Matrix{Float64},
                                    i₊::AbstractVector{Int}, n₋::Int, nₑ::Int;
                                    tol::Float64 = 1e-10, stein_algorithm::Symbol = :schur, max_bytes::Real = third_order_structured_max_bytes(),
                                    reduction::Union{Nothing, SteinReduction} = nothing)
    X, solved, Z = third_order_schur_solve_inner(Ā, s, C, i₊, n₋, nₑ, tol = tol, stein_algorithm = stein_algorithm,
                                                max_bytes = max_bytes, reduction = reduction)
    # retry with the Schur kernel, then with doubling (less memory)
    for alg in (:schur, :doubling)
        (solved || alg == stein_algorithm || (alg == :schur && uses_schur_forms(stein_algorithm))) && continue
        @debug "Structured Stein solve with $stein_algorithm failed, retrying with $alg"
        X, solved, Z = third_order_schur_solve_inner(Ā, s, C, i₊, n₋, nₑ, tol = tol, stein_algorithm = alg,
                                                    max_bytes = max_bytes)
    end
    return X, solved, Z
end

"""
    third_order_schur_adjoint(Ā, s, Gc, i₊, n₋, nₑ; tol, stein_algorithm, max_bytes)

Structured adjoint solve (see `third_order_schur_adjoint_inner`). Returns `(∂C, solved)`.
"""
function third_order_schur_adjoint(Ā::Matrix{Float64}, s::AbstractMatrix{Float64}, Gc::AbstractMatrix{Float64},
                                    i₊::AbstractVector{Int}, n₋::Int, nₑ::Int;
                                    tol::Float64 = 1e-10, stein_algorithm::Symbol = :schur, max_bytes::Real = third_order_structured_max_bytes())
    ∂C, solved = third_order_schur_adjoint_inner(Ā, s, Gc, i₊, n₋, nₑ, tol = tol, stein_algorithm = stein_algorithm,
                                                max_bytes = max_bytes)
    for alg in (:schur, :doubling)
        (solved || alg == stein_algorithm || (alg == :schur && uses_schur_forms(stein_algorithm))) && continue
        @debug "Structured Stein adjoint solve with $stein_algorithm failed, retrying with $alg"
        ∂C, solved = third_order_schur_adjoint_inner(Ā, s, Gc, i₊, n₋, nₑ, tol = tol, stein_algorithm = alg,
                                                    max_bytes = max_bytes)
    end
    return ∂C, solved
end

# ── Packed symmetric cubes (as in the Rust port, `stein3.rs` / `packed3.rs`) ──
#
# A row of the (x,x,x) block is a symmetric cube; it is stored packed: column
# `packed3(i, j, k)` for i ≥ j ≥ k in the order `for i, j ≤ i, k ≤ j` (the
# first P3(m) = m(m+1)(m+2)/6 compressed columns of the states). Everything
# below keeps the cubes packed: 1/6 of the memory, about half the flops of
# the unpacked mode products.

@inline packed3(i::Int, j::Int, k::Int) = third_order_triple_index(i, j, k)
@inline packed2(i::Int, j::Int) = i ≥ j ? (i * (i - 1)) ÷ 2 + j : (j * (j - 1)) ÷ 2 + i
packed3_length(m::Int) = m * (m + 1) * (m + 2) ÷ 6

"""
    packed_kron3_right(Y, A)

`Y * kron(A, A, A)` for rows of `Y` that are packed symmetric cubes over
`size(A, 1)` indices; the result is packed over `size(A, 2)` indices.
Three GEMM stages (contract c, then b for b' ≥ c' only, then a), each on
half-packed intermediates.
"""
function packed_kron3_right(Y::AbstractMatrix{T}, A::AbstractMatrix{T}) where T <: Real
    p = size(Y, 1)
    m, s = size(A)
    @assert size(Y, 2) == packed3_length(m)
    P2m = m * (m + 1) ÷ 2
    P2s = s * (s + 1) ÷ 2
    At = Matrix(transpose(A))                             # s × m
    # stage 1: U1[c', row, (a ≥ b)] = Σ_c Y[row, (a,b,c)] A[c, c']
    G1 = Array{T}(undef, m, p, P2m)
    @inbounds for a in 1:m, b in 1:a
        ab = packed2(a, b)
        for c in 1:m
            t = packed3(a, b, c)
            for row in 1:p
                G1[c, row, ab] = Y[row, t]
            end
        end
    end
    U1 = reshape(At * reshape(G1, m, p * P2m), s, p, P2m)
    G1 = nothing
    # stage 2: V[b', row, a, c'] = Σ_b U1[c', row, (a,b)] A[b, b'] for b' ≥ c'
    V = zeros(T, s, p, m, s)
    G2 = Array{T}(undef, m, p, m)
    @inbounds for c′ in 1:s
        for a in 1:m, b in 1:m
            ab = packed2(a, b)
            for row in 1:p
                G2[b, row, a] = U1[c′, row, ab]
            end
        end
        tmp = view(At, c′:s, :) * reshape(G2, m, p * m)
        V[c′:s, :, :, c′] = reshape(tmp, s - c′ + 1, p, m)
    end
    U1 = nothing; G2 = nothing
    # stage 3: out[row, (a' ≥ b' ≥ c')] = Σ_a V[b', row, a, c'] A[a, a']
    G3 = Array{T}(undef, m, p, P2s)
    @inbounds for b′ in 1:s, c′ in 1:b′
        bc = packed2(b′, c′)
        for a in 1:m, row in 1:p
            G3[a, row, bc] = V[b′, row, a, c′]
        end
    end
    V = nothing
    W = reshape(At * reshape(G3, m, p * P2s), s, p, P2s)   # [a', row, (b',c')]
    out = Matrix{T}(undef, p, packed3_length(s))
    @inbounds for a′ in 1:s, b′ in 1:a′, c′ in 1:b′
        t = packed3(a′, b′, c′)
        bc = packed2(b′, c′)
        for row in 1:p
            out[row, t] = W[a′, row, bc]
        end
    end
    return out
end

# Σ_{full (a,b,c)} Y[row, (a,b,c)] x_a y_b z_c for packed symmetric rows.
function packed_cube_apply(Y::AbstractMatrix{T}, x::AbstractVector, y::AbstractVector, z::AbstractVector) where T
    m = length(x)
    out = zeros(T, size(Y, 1))
    @inbounds for i in 1:m, j in 1:i, k in 1:j
        t = packed3(i, j, k)
        w = if i == j == k
            x[i] * y[i] * z[i]
        elseif i == j
            x[i] * y[i] * z[k] + x[i] * y[k] * z[i] + x[k] * y[i] * z[i]
        elseif j == k
            x[i] * y[j] * z[j] + x[j] * y[i] * z[j] + x[j] * y[j] * z[i]
        else
            x[i] * y[j] * z[k] + x[i] * y[k] * z[j] + x[j] * y[i] * z[k] +
            x[j] * y[k] * z[i] + x[k] * y[i] * z[j] + x[k] * y[j] * z[i]
        end
        for row in axes(Y, 1)
            out[row] += Y[row, t] * w
        end
    end
    return out
end

# Probe residual of Y = M Y H^{⊗3} + R on packed rows (two rank-one probes).
function packed_kron3_stein_probe_residual(Y::AbstractMatrix{Float64}, M::AbstractMatrix{Float64},
                                            H::AbstractMatrix{Float64}, R::AbstractMatrix{Float64})
    m = size(H, 1)
    worst = 0.0
    for probe in 1:2
        x = [sin(1.3 * i + probe) for i in 1:m]
        y = [cos(0.7 * i + 2 * probe) for i in 1:m]
        z = [sin(0.4 * i + 3 * probe) for i in 1:m]
        Yv = packed_cube_apply(Y, x, y, z)
        Rv = packed_cube_apply(R, x, y, z)
        r = Yv - M * packed_cube_apply(Y, H * x, H * y, H * z) - Rv
        worst = max(worst, ℒ.norm(r) / max(ℒ.norm(Yv), ℒ.norm(Rv), eps()))
    end
    return worst
end

# Doubling on packed cubes: Y ← Y + Mⱼ Y Hⱼ^{⊗3}, Mⱼ ← Mⱼ², Hⱼ ← Hⱼ².
function packed_stein3_doubling(M::Matrix{Float64}, H::Matrix{Float64}, R::Matrix{Float64}; maxiter::Int = 64)
    Y = copy(R)
    Mj = copy(M)
    Hj = copy(H)
    for _ in 1:maxiter
        Δ = Mj * packed_kron3_right(Y, Hj)
        Y .+= Δ
        nΔ = ℒ.norm(Δ)
        (nΔ ≤ eps() * max(ℒ.norm(Y), eps()) || !isfinite(nΔ)) && break
        Mj = Mj * Mj
        Hj = Hj * Hj
    end
    return Y
end

"""
    solve_kron3_stein_packed(M, H, R; reduction, tol)

`Y = M Y H^{⊗3} + R` with symmetric-cube rows, everything packed: the rank
reduction (σ = F σ K^{⊗3} + Dm R L^{⊗3}, Y = R + Cm σ (Nᵀ)^{⊗3}) and the
doubling. Returns `(Y, relative_residual)`.
"""
function solve_kron3_stein_packed(M::Matrix{Float64}, H::Matrix{Float64}, R::Matrix{Float64};
                                    reduction::Union{Nothing, SteinReduction} = nothing, tol::Float64 = 1e-10)
    p = size(M, 1)
    m = size(H, 1)
    (m == 0 || p == 0) && return zeros(p, packed3_length(m)), 0.0
    red = reduction === nothing ? stein_reduction(M, H, :doubling) : reduction
    Y = if !red.reduce_M && !red.reduce_H
        packed_stein3_doubling(M, H, R)
    else
        RL = red.reduce_H ? packed_kron3_right(R, red.L) : R
        R̃ = red.reduce_M ? red.Dm * RL : Matrix{Float64}(RL)
        RL = nothing
        σ = size(red.F, 1) == 0 || size(red.K, 1) == 0 ? zeros(size(red.F, 1), packed3_length(size(red.K, 1))) :
            packed_stein3_doubling(red.F, red.K, R̃)
        R̃ = nothing
        σN = packed_kron3_right(σ, red.reduce_H ? red.Nt : H)
        Yr = red.reduce_M ? red.Cm * σN : M * σN
        Yr .+= R
        Yr
    end
    all(isfinite, Y) || return Y, Inf
    return Y, packed_kron3_stein_probe_residual(Y, M, H, R)
end
