@stable default_mode = "disable" begin


# ─── QR factorization ─────────────────────────────────────────────────────────

function factorize_qr!(::Val{:FastLapack},
                       qr_mat::AbstractMatrix,
                       qr_factors::AbstractMatrix{R},
                       qr_ws::FastLapackInterface.QRWs{R}) where {R <: Union{Float32, Float64}}
    copyto!(qr_factors, qr_mat)
    ℒ.LAPACK.geqrf!(qr_ws, qr_factors; resize = true)
    return qr_factors
end

function factorize_qr!(::Val{:Julia},
                       qr_mat::AbstractMatrix,
                       qr_factors::AbstractMatrix{R},
                       qr_ws) where {R <: AbstractFloat}
    copyto!(qr_factors, qr_mat)
    return ℒ.qr!(qr_factors)
end

# Old way (≤v0.1.42): dest = Q' * src  — allocates intermediate Q.Q' and result
function apply_qr_transpose_left!(dest::AbstractMatrix{R},
                                  src::AbstractMatrix,
                                  Q::AbstractMatrix{R},
                                  qr_orm_ws,
                                  qr_orm_dims::NTuple{3, Int},
                                  qr_ws;
                                  use_fastlapack_qr::Bool = true) where {R <: AbstractFloat}
    orm_dims = (size(Q, 1), size(Q, 2), size(src, 2))
    if qr_orm_dims != orm_dims
        qr_orm_ws = FastLapackInterface.QROrmWs(qr_ws, 'L', 'T', Q, src)
        qr_orm_dims = orm_dims
    end

    copyto!(dest, src)
    ℒ.LAPACK.ormqr!(qr_orm_ws, 'L', 'T', Q, dest)
    return qr_orm_ws, qr_orm_dims
end

# Fallback: dest = Q' * src  (uses standard mul! when FastLapackInterface is not active)
function apply_qr_transpose_left!(dest::AbstractMatrix{R},
                                  src::AbstractMatrix,
                                  Q::ℒ.QRCompactWY,
                                  qr_orm_ws,
                                  qr_orm_dims::NTuple{3, Int},
                                  qr_ws;
                                  use_fastlapack_qr::Bool = true) where {R <: AbstractFloat}
    ℒ.mul!(dest, Q.Q', src) # dest = Q' * src
    return qr_orm_ws, qr_orm_dims
end

# ─── LU factorization ──────────────────────────────────────────────────────────

function factorize_lu!(::Val{:FastLapack},
                       A::AbstractMatrix{R},
                       lu_ws,
                       lu_dims::NTuple{2, Int}) where {R <: Union{Float32, Float64}}
    dims = (size(A, 1), size(A, 2))
    if lu_dims != dims
        lu_ws = FastLapackInterface.LUWs(A)
        lu_dims = dims
    end
    _, _, info = ℒ.LAPACK.getrf!(lu_ws, A; resize = true)
    return lu_ws, lu_dims, info == 0, nothing
end

function factorize_lu!(::Val{:Julia},
                       A::AbstractMatrix{R},
                       lu_ws,
                       lu_dims::NTuple{2, Int}) where {R <: AbstractFloat}
    lu = ℒ.lu!(A, check = false)
    return lu_ws, lu_dims, ℒ.issuccess(lu), lu
end

# Old way (≤v0.1.42): X = A \ B  — solves A * X = B, allocates result
function solve_lu_left!(A::AbstractMatrix{R},
                        B::AbstractVecOrMat{R},
                        lu_ws,
                        lu;
                        use_fastlapack_lu::Bool = true) where {R <: AbstractFloat}
    # B ← A \ B  (overwrites B in-place)
    if use_fastlapack_lu && R <: Union{Float32, Float64}
        ℒ.LAPACK.getrs!(lu_ws, 'N', A, B)
    else
        ℒ.ldiv!(lu, B) # B = A \ B
    end
    return B
end

# B ← A \ B  (Nothing-dispatch variant, always uses LAPACK)
function solve_lu_left!(A::AbstractMatrix{R},
                        B::AbstractVecOrMat{R},
                        lu_ws,
                        lu::Nothing;
                        use_fastlapack_lu::Bool = true) where {R <: AbstractFloat}
    ℒ.LAPACK.getrs!(lu_ws, 'N', A, B) # B = A \ B
    return B
end

# B ← A' \ B  (overwrites B in-place)
function solve_lu_left_transpose!(A::AbstractMatrix{R},
                                  B::AbstractVecOrMat{R},
                                  lu_ws,
                                  lu;
                                  use_fastlapack_lu::Bool = true) where {R <: AbstractFloat}
    if use_fastlapack_lu && R <: Union{Float32, Float64}
        ℒ.LAPACK.getrs!(lu_ws, 'T', A, B)
    else
        ℒ.ldiv!(lu', B)
    end
    return B
end

# B ← A' \ B  (Nothing-dispatch variant, always uses LAPACK)
function solve_lu_left_transpose!(A::AbstractMatrix{R},
                                  B::AbstractVecOrMat{R},
                                  lu_ws,
                                  lu::Nothing;
                                  use_fastlapack_lu::Bool = true) where {R <: AbstractFloat}
    ℒ.LAPACK.getrs!(lu_ws, 'T', A, B)
    return B
end

# Old way (≤v0.1.42): X = B / A  — solves X * A = B, allocates result
function solve_lu_right!(A::AbstractMatrix{R},
                         B::AbstractMatrix{R},
                         lu_ws,
                         lu,
                         rhs_t::AbstractMatrix{R};
                         use_fastlapack_lu::Bool = true) where {R <: AbstractFloat}
    # B ← B / A  (overwrites B in-place)
    if use_fastlapack_lu && R <: Union{Float32, Float64}
        rhs_t_dims = (size(B, 2), size(B, 1))
        @assert size(rhs_t) == rhs_t_dims

        copyto!(rhs_t, transpose(B))
        ℒ.LAPACK.getrs!(lu_ws, 'T', A, rhs_t)
        copyto!(B, transpose(rhs_t))
    else
        ℒ.rdiv!(B, lu) # B = B / A
    end
    return B
end

# B ← B / A  (Nothing-dispatch variant, always uses LAPACK)
function solve_lu_right!(A::AbstractMatrix{R},
                         B::AbstractMatrix{R},
                         lu_ws,
                         lu::Nothing,
                         rhs_t::AbstractMatrix{R};
                         use_fastlapack_lu::Bool = true) where {R <: AbstractFloat}
    rhs_t_dims = (size(B, 2), size(B, 1))
    @assert size(rhs_t) == rhs_t_dims

    copyto!(rhs_t, transpose(B))
    ℒ.LAPACK.getrs!(lu_ws, 'T', A, rhs_t)
    copyto!(B, transpose(rhs_t))
    return B
end

# `solve_lu_left!` and `solve_lu_right!` above are the backend kernels used by
# filters that own a FastLapack workspace directly.  The higher-order filters
# instead own a `LinearSolve.LinearCache`; these two adapters reach the same
# workspace and LU factors through `cacheval`.  They are intentionally not a
# second solve implementation, and they are not a reason to replace the
# generic Kalman path, whose direct workspace is faster on its tested shapes.
function solve_linear_cache_lu_left!(cache::𝒮.LinearCache,
                                     B::AbstractVecOrMat{R}) where {R <: AbstractFloat}
    cacheval = cache.cacheval
    return solve_lu_left!(cache.A, B, cacheval.workspace, cacheval.factors)
end

function solve_linear_cache_lu_right!(cache::𝒮.LinearCache,
                                      B::AbstractMatrix{R},
                                      rhs_t::AbstractMatrix{R}) where {R <: AbstractFloat}
    cacheval = cache.cacheval
    return solve_lu_right!(cache.A, B, cacheval.workspace, cacheval.factors, rhs_t)
end

# Return-code checks for `LinearSolve.solve!` results.  The solution type is not
# inferred concretely for the cached solvers, so these keep the `retcode`
# comparisons type-stable (and free of `missing` in boolean position).
function linear_solve_succeeded(sol)::Bool
    retcode = sol.retcode
    return (𝒮.SciMLBase.successful_retcode(retcode) || (retcode == 𝒮.SciMLBase.ReturnCode.Default))::Bool
end

linear_solve_failed(sol)::Bool = !linear_solve_succeeded(sol)

# ─── Generalized Schur factorization ──────────────────────────────────────────

# Returns NamedTuple{(:S,:T,:Z)} for the decomposition (or dummy values on failure).
function factorize_generalized_schur!(::Val{:FastLapack},
                                      D::AbstractMatrix{R},
                                      E::AbstractMatrix{R},
                                      qz_ws,
                                      qz_dims::NTuple{2, Int},
                                      eigenselect::AbstractVector{Bool};
                                      unit_root_tol::Float64 = 1e-6) where {R <: Union{Float32, Float64}}
    dims = (size(D, 1), size(D, 2))
    if qz_dims != dims
        qz_ws = FastLapackInterface.GeneralizedSchurWs(D)
        qz_dims = dims
    end

    try
        # FastLapackInterface.ed selects |λ|² ≥ criterium, putting those eigenvalues
        # into the leading (unstable) block of the generalized Schur factorization.
        # Pushing the cutoff well inside the unit circle (Dynare uses 1e-6) keeps
        # eigenvalues clustered near unity entirely on one side of the boundary,
        # which prevents LAPACK reordering failures and the resulting Z₁₁ ill-
        # conditioning that otherwise blows up the QME residual (e.g. on FRB/US,
        # where eigenvalues sit ~3e-8 from unity). A smaller offset such as
        # sqrt(eps) is too tight and forces a costly fallback to the doubling
        # algorithm for these models.
        S, T, α, β, _, Z = ℒ.LAPACK.gges!(qz_ws, 'N', 'V', D, E;
                                          select = FastLapackInterface.ed,
                                          criterium = (1.0 - unit_root_tol)^2,
                                          resize = true)
        has_ur = detect_unit_roots(α, β, unit_root_tol)
        return qz_ws, qz_dims, (S = S, T = T, Z = Z), true, has_ur
    catch
        return qz_ws, qz_dims, (S = D, T = E, Z = D), false, false
    end
end

# Returns NamedTuple{(:S,:T,:Z)} for the decomposition (or dummy values on failure).
function factorize_generalized_schur!(::Val{:Julia},
                                      D::AbstractMatrix{R},
                                      E::AbstractMatrix{R},
                                      qz_ws,
                                      qz_dims::NTuple{2, Int},
                                      eigenselect::AbstractVector{Bool};
                                      unit_root_tol::Float64 = 1e-6) where {R <: AbstractFloat}
    schdcmp = try
        ℒ.schur!(D, E)
    catch
        return qz_ws, qz_dims, (S = D, T = E, Z = D), false, false
    end

    # Match the fast-path criterium: classify any eigenvalue with |λ| > 1 - unit_root_tol
    # (including near-unit eigenvalues) into the leading "unstable" block, which keeps
    # the stationary Z₁₁ block well-conditioned and avoids ordschur failures on
    # exactly-unit blocks.
    @. eigenselect = abs(schdcmp.β / schdcmp.α) < 1 / (1 - unit_root_tol)

    try
        ℒ.ordschur!(schdcmp, eigenselect)
    catch
        return qz_ws, qz_dims, (S = D, T = E, Z = D), false, false
    end

    has_ur = detect_unit_roots(schdcmp.α, schdcmp.β, unit_root_tol)
    return qz_ws, qz_dims, (S = schdcmp.S, T = schdcmp.T, Z = schdcmp.Z), true, has_ur
end

# Detect unit root eigenvalues from generalized Schur eigenvalue vectors.
# Returns true if any |α[i]/β[i]| is within tol of 1.0.
function detect_unit_roots(α::AbstractVector, β::AbstractVector, tol::Float64)::Bool
    for i in eachindex(α, β)
        βi = abs(β[i])
        βi == 0 && continue
        eig_mag = abs(α[i]) / βi
        if abs(eig_mag - 1) ≤ tol
            return true
        end
    end
    return false
end


end # @stable
