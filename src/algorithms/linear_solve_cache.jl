# Reusable linear-system caches for repeated solves `A * u = b`.
#
# Each cache holds the system matrix `A`, the right-hand side `b`, the solution
# `u` and the factorization.  Assigning `cache.A = X` marks the factorization as
# stale; `solve_linear_cache!` refactorizes (in place on `cache.A` for the dense
# caches) and writes the solution to `cache.u`.  It returns `true` when the
# factorization succeeded.
#
# The dense LU uses the FastLapackInterface workspace (`getrf!`); the other
# caches use the LinearAlgebra / SparseArrays factorizations (CHOLMOD, UMFPACK).

const lapack_lu_factors = ℒ.LU{Float64, Matrix{Float64}, Vector{ℒ.BlasInt}}

mutable struct dense_lu_cache
    A::Matrix{Float64}
    b::Vector{Float64}
    u::Vector{Float64}
    workspace::FastLapackInterface.LUWs
    factors::lapack_lu_factors
    isfresh::Bool
end

mutable struct sparse_lu_cache
    A::SparseMatrixCSC{Float64, Int}
    b::Vector{Float64}
    u::Vector{Float64}
    factors::Union{Nothing, SparseArrays.UMFPACK.UmfpackLU{Float64, Int}}
    isfresh::Bool
end

mutable struct dense_cholesky_cache
    A::Matrix{Float64}
    b::Vector{Float64}
    u::Vector{Float64}
    factors::ℒ.Cholesky{Float64, Matrix{Float64}}
    isfresh::Bool
end

mutable struct sparse_cholesky_cache
    A::SparseMatrixCSC{Float64, Int}
    b::Vector{Float64}
    u::Vector{Float64}
    factors::Union{Nothing, SparseArrays.CHOLMOD.Factor{Float64, Int}}
    isfresh::Bool
end

const linear_solve_cache = Union{dense_lu_cache, sparse_lu_cache, dense_cholesky_cache, sparse_cholesky_cache}

# Inlined with constant propagation so `cache.A = X` resolves the field type at
# compile time (otherwise `fieldtype` / `convert` / `setfield!` dispatch at runtime).
Base.@constprop :aggressive @inline function Base.setproperty!(cache::linear_solve_cache, name::Symbol, x)
    name === :A && setfield!(cache, :isfresh, true)
    return setfield!(cache, name, convert(fieldtype(typeof(cache), name), x))
end

"""
    lu_cache(A, b)

Create an LU cache for `A * u = b`: FastLapackInterface `getrf!` for a dense `A`,
UMFPACK for a sparse `A`. `A` and `b` are copied.
"""
function lu_cache(A::AbstractMatrix{Float64}, b::AbstractVector{Float64})
    A_copy = Matrix{Float64}(A)
    factors = ℒ.LU{Float64, Matrix{Float64}, Vector{ℒ.BlasInt}}(similar(A_copy), zeros(ℒ.BlasInt, min(size(A_copy)...)), zero(ℒ.BlasInt))
    return dense_lu_cache(A_copy, Vector{Float64}(b), zeros(Float64, size(A_copy, 2)), FastLapackInterface.LUWs(A_copy), factors, true)
end

lu_cache(A::SparseMatrixCSC{Float64, Int}, b::AbstractVector{Float64}) =
    sparse_lu_cache(copy(A), Vector{Float64}(b), zeros(Float64, size(A, 2)), nothing, true)

"""
    cholesky_cache(A, b)

Create a Cholesky cache for the symmetric positive definite system `A * u = b`
(LAPACK for a dense `A`, CHOLMOD for a sparse `A`). `A` and `b` are copied.
"""
function cholesky_cache(A::AbstractMatrix{Float64}, b::AbstractVector{Float64})
    A_copy = Matrix{Float64}(A)
    factors = ℒ.Cholesky(similar(A_copy), 'U', zero(ℒ.BlasInt))
    return dense_cholesky_cache(A_copy, Vector{Float64}(b), zeros(Float64, size(A_copy, 2)), factors, true)
end

cholesky_cache(A::SparseMatrixCSC{Float64, Int}, b::AbstractVector{Float64}) =
    sparse_cholesky_cache(copy(A), Vector{Float64}(b), zeros(Float64, size(A, 2)), nothing, true)

function solve_linear_cache!(cache::dense_lu_cache)::Bool
    if cache.isfresh
        # A = L U (in place, pivots in the workspace)
        factors, ipiv, info = ℒ.LAPACK.getrf!(cache.workspace, cache.A)
        cache.factors = ℒ.LU{Float64, Matrix{Float64}, Vector{ℒ.BlasInt}}(factors, ipiv, info)
        cache.isfresh = false
    end
    # u = A⁻¹ b
    ℒ.ldiv!(cache.u, cache.factors, cache.b)
    return true
end

function solve_linear_cache!(cache::dense_cholesky_cache)::Bool
    if cache.isfresh
        # A = U' U (in place)
        factors = ℒ.cholesky!(cache.A, ℒ.NoPivot(); check = false)
        ℒ.issuccess(factors) || return false
        cache.factors = factors
        cache.isfresh = false
    end
    # u = A⁻¹ b
    ℒ.ldiv!(cache.u, cache.factors, cache.b)
    return true
end

# true if the UMFPACK factorization `F` (0-based pattern) was built on the
# sparsity pattern of `A` (1-based)
function same_sparsity_pattern(F::SparseArrays.UMFPACK.UmfpackLU, A::SparseMatrixCSC)
    size(F) == size(A) || return false
    colptr = SparseArrays.getcolptr(A)
    rowval = SparseArrays.rowvals(A)
    (length(F.colptr) == length(colptr) && length(F.rowval) == length(rowval)) || return false
    @inbounds for i in eachindex(colptr)
        F.colptr[i] == colptr[i] - 1 || return false
    end
    @inbounds for i in eachindex(rowval)
        F.rowval[i] == rowval[i] - 1 || return false
    end
    return true
end

function solve_linear_cache!(cache::sparse_lu_cache)::Bool
    local factors::SparseArrays.UMFPACK.UmfpackLU{Float64, Int}
    F = cache.factors
    if cache.isfresh
        # same pattern: numeric refactorization on the stored symbolic analysis
        factors = F !== nothing && same_sparsity_pattern(F, cache.A) ?
            ℒ.lu!(F, cache.A, check = false) :
            ℒ.lu(cache.A, check = false)
        ℒ.issuccess(factors) || return false
        cache.factors = factors
        cache.isfresh = false
    else
        F === nothing && return false
        factors = F
    end
    # u = A⁻¹ b
    ℒ.ldiv!(cache.u, factors, cache.b)
    return true
end

function solve_linear_cache!(cache::sparse_cholesky_cache)::Bool
    if cache.isfresh
        factors = ℒ.cholesky(cache.A, check = false)
        ℒ.issuccess(factors) || return false
        cache.factors = factors
        cache.isfresh = false
    end
    # u = A⁻¹ b
    copyto!(cache.u, cache.factors \ cache.b)
    return true
end

# Matrix-free square operator for the Krylov solvers: `mul!(y, op, x)` calls
# `op.prod!(y, x)`. Krylov needs only `size`, `eltype` and `mul!`.
struct matrix_free_operator{T, F}
    n::Int
    prod!::F
end

matrix_free_operator(::Type{T}, n::Int, prod!::F) where {T, F} = matrix_free_operator{T, F}(n, prod!)

Base.size(op::matrix_free_operator) = (op.n, op.n)
Base.size(op::matrix_free_operator, d::Integer) = d <= 2 ? op.n : 1
Base.eltype(::Type{<:matrix_free_operator{T}}) where T = T

function ℒ.mul!(y::AbstractVector, op::matrix_free_operator, x::AbstractVector)
    op.prod!(y, x) # y = op * x
    return y
end
