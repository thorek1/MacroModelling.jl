# In-place matrix products with few compiled variants.
#
# `ℒ.mul!` is compiled once for every combination of array wrappers and
# α/β types it is called with, and each dense variant carries the 2×2 and 3×3
# kernels (`matmul2x2!`, `matmul3x3!`). With the many call sites in this
# package that made up a large share of the package image. `mul_dense!` gives
# the same results as `ℒ.mul!`, but:
#   - α and β are always Float64,
#   - Float64 strided operands go straight to `BLAS.gemm!` (the call `ℒ.mul!`
#     makes for them),
#   - the remaining cases (2×2/3×3 products, A === B, empty or α = 0) are
#     handled by `ℒ.mul!` on plain `Matrix` arguments (copies of views), so
#     they compile only a few variants.
# Calling BLAS directly also avoids `ℒ.mul!` with Float64 α/β, whose
# `MulAddMul` is not inferred from the values and allocates on every call.
# Other element types, sparse matrices and vectors use `ℒ.mul!` unchanged.

const DenseMulOperand = Union{StridedMatrix{Float64},
                              ℒ.Transpose{Float64, <:StridedMatrix{Float64}},
                              ℒ.Adjoint{Float64, <:StridedMatrix{Float64}}}

@inline mul_dense!(C, A, B) = ℒ.mul!(C, A, B)
@inline mul_dense!(C, A, B, α, β) = ℒ.mul!(C, A, B, α, β)

@inline mul_dense!(C::StridedMatrix{Float64}, A::DenseMulOperand, B::DenseMulOperand) =
    dense_gemm!(C, A, B, 1.0, 0.0)

@inline mul_dense!(C::StridedMatrix{Float64}, A::DenseMulOperand, B::DenseMulOperand, α::Real, β::Real) =
    dense_gemm!(C, A, B, Float64(α), Float64(β))

dense_mul_parent(A::StridedMatrix{Float64}) = A
dense_mul_parent(A::Union{ℒ.Transpose, ℒ.Adjoint}) = parent(A)
dense_mul_char(::StridedMatrix{Float64}) = 'N'
dense_mul_char(::ℒ.Transpose) = 'T'
dense_mul_char(::ℒ.Adjoint) = 'C'

dense_mul_is_matrix(A::Matrix{Float64}) = true
dense_mul_is_matrix(A::Union{ℒ.Transpose{Float64, Matrix{Float64}}, ℒ.Adjoint{Float64, Matrix{Float64}}}) = true
dense_mul_is_matrix(A) = false

function dense_gemm!(C::StridedMatrix{Float64}, A::DenseMulOperand, B::DenseMulOperand, α::Float64, β::Float64)
    pA = dense_mul_parent(A)
    pB = dense_mul_parent(B)
    tA = dense_mul_char(A)
    tB = dense_mul_char(B)
    mA, nA = tA == 'N' ? (size(pA, 1), size(pA, 2)) : (size(pA, 2), size(pA, 1))
    mB, nB = tB == 'N' ? (size(pB, 1), size(pB, 2)) : (size(pB, 2), size(pB, 1))

    # The checks of LinearAlgebra.gemm_wrapper! before it calls BLAS.gemm!.
    if nA == mB && size(C) == (mA, nB) &&
        pA !== pB && C !== pA && C !== pB &&
        mA != 0 && nA != 0 && nB != 0 && !iszero(α) &&
        !(mA == 2 && nA == 2 && nB == 2) && !(mA == 3 && nA == 3 && nB == 3) &&
        stride(pA, 1) == stride(pB, 1) == stride(C, 1) == 1 &&
        stride(pA, 2) >= size(pA, 1) &&
        stride(pB, 2) >= size(pB, 1) &&
        stride(C, 2) >= size(C, 1)
        return ℒ.BLAS.gemm!(tA, tB, α, pA, pB, β, C)
    end

    return dense_gemm_other!(C, A, B, α, β)
end

# Rare cases: small products, A === B, empty matrices, α = 0, size errors and
# non-unit strides. Copy to plain matrices (keeping A === B and the wrapper
# kind), so that ℒ.mul! takes the same path as for the original arrays.
@noinline function dense_gemm_other!(C::StridedMatrix{Float64}, A::DenseMulOperand, B::DenseMulOperand, α::Float64, β::Float64)
    pA = dense_mul_parent(A)
    pB = dense_mul_parent(B)
    if !(stride(pA, 1) == stride(pB, 1) == stride(C, 1) == 1 &&
         stride(pA, 2) >= size(pA, 1) && stride(pB, 2) >= size(pB, 1) && stride(C, 2) >= size(C, 1))
        # ℒ.mul! uses its generic kernel here; compile it only when needed.
        return Base.inferencebarrier(ℒ.mul!)(C, A, B, α, β)::typeof(C)
    end
    if C === pA || C === pB
        throw(ArgumentError("output matrix must not be aliased with input matrix"))
    end
    if C isa Matrix{Float64} && dense_mul_is_matrix(A) && dense_mul_is_matrix(B)
        # plain matrices: no copies needed
        return dense_mul_scaled!(C, A, B, α, β)
    end
    mA = Matrix{Float64}(pA)
    mB = pB === pA ? mA : Matrix{Float64}(pB)
    mC = C isa Matrix{Float64} ? C : Matrix{Float64}(C)
    dense_mul_scaled!(mC, dense_mul_rewrap(A, mA), dense_mul_rewrap(B, mB), α, β)
    mC === C || copyto!(C, mC)
    return C
end

# ℒ.mul! builds a `MulAddMul` whose type depends on whether α is one and β
# is zero; with Float64 α/β that type is not inferred and is allocated on
# every call. Branching on the values gives the same `MulAddMul` behaviour
# with inferred types.
function dense_mul_scaled!(C::Matrix{Float64}, A, B, α::Float64, β::Float64)
    if isone(α)
        return iszero(β) ? ℒ.mul!(C, A, B, true, false) : ℒ.mul!(C, A, B, true, β)
    else
        return iszero(β) ? ℒ.mul!(C, A, B, α, false) : ℒ.mul!(C, A, B, α, β)
    end
end

dense_mul_rewrap(::StridedMatrix{Float64}, M::Matrix{Float64}) = M
dense_mul_rewrap(::ℒ.Transpose, M::Matrix{Float64}) = transpose(M)
dense_mul_rewrap(::ℒ.Adjoint, M::Matrix{Float64}) = adjoint(M)
