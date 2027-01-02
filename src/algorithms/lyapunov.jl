@stable default_mode = "disable" begin

# Available algorithms: 
# :doubling     - fast and precise
# :bartels_stewart     - fast for small matrices and precise, dense matrices only
# :bicgstab     - less precise
# :gmres        - less precise
# :dqgmres      - less precise
# Tested column-ILU and triangular-sweep Krylov preconditioners did not improve


# solves: A * X * A' + C = X

# Pack upper triangle of a symmetric matrix into a vech vector (in-place).
function vech!(vech_vector::AbstractVector, symmetric_matrix::AbstractMatrix)
    matrix_size = size(symmetric_matrix, 1)
    @inbounds for column in 1:matrix_size
        offset = div(column * (column - 1), 2)
        @simd for row in 1:column
            vech_vector[offset + row] = symmetric_matrix[row, column]
        end
    end
    return vech_vector
end

# Unpack a vech vector into a full symmetric matrix (in-place).
function fill_symmetric_from_vech!(symmetric_matrix::AbstractMatrix, vech_vector::AbstractVector)
    matrix_size = size(symmetric_matrix, 1)
    # Fill the upper triangle
    @inbounds for column in 1:matrix_size
        offset = div(column * (column - 1), 2)
        @simd for row in 1:column
            symmetric_matrix[row, column] = vech_vector[offset + row]
        end
    end
    # Copy the upper triangle to the lower triangle
    @inbounds for column in 1:matrix_size
        @simd for row in (column + 1):matrix_size
            symmetric_matrix[row, column] = symmetric_matrix[column, row]
        end
    end
    return symmetric_matrix
end

# Approximate symmetry check (allocation-free).  Returns true when
# max|C[i,j] - C[j,i]| ≤ rtol · max|C[i,j]| over all off-diagonal pairs.
function is_approx_symmetric(C::AbstractMatrix;
                              rtol::Real = sqrt(eps(real(eltype(C)))))
    m, n = size(C)
    m == n || return false
    max_asym = zero(real(eltype(C)))
    max_abs  = zero(real(eltype(C)))
    @inbounds for j in 1:n, i in 1:(j - 1)
        max_asym = max(max_asym, abs(C[i, j] - C[j, i]))
        max_abs  = max(max_abs,  abs(C[i, j]), abs(C[j, i]))
    end
    return max_abs == 0 ? true : max_asym ≤ rtol * max_abs
end

# Matrix types returned by the Lyapunov solvers.
const LyapunovSolution{T} = Union{Matrix{T}, ThreadedSparseArrays.ThreadedSparseMatrixCSC{T, Int, SparseMatrixCSC{T, Int}}}

@unstable function solve_lyapunov_equation(A::AbstractMatrix{T},
                                C::AbstractMatrix{T},
                                workspace::lyapunov_workspace;
                                initial_guess::AbstractMatrix{<:AbstractFloat} = zeros(0,0),
                                lyapunov_algorithm::Symbol = :doubling,
                                tol::SolverTolerances = SolverTolerances(atol = 1e-14,
                                                                          rtol = 1e-14,
                                                                          initial_guess_acceptance_tol = 1e-12,
                                                                          acceptance_tol = 1e-12),
                                verbose::Bool = false,
                                has_unit_roots::Bool = false)::Union{Tuple{Matrix{T}, Bool}, Tuple{ThreadedSparseArrays.ThreadedSparseMatrixCSC{T, Int, SparseMatrixCSC{T, Int}}, Bool}} where T <: Float64
                                # timer::TimerOutput = TimerOutput(),
    # Ownership: the doubling and Krylov methods below return workspace buffers
    # (workspace.𝐂, workspace.𝐗). This dispatcher copies them, so that callers can use the
    # workspace again and keep the solution.
    # Update workspace dimension if needed (for cases like Kalman filter where dimension differs from initial setup)
    n = size(A, 1)
    if workspace.n != n
        workspace.n = n
    end
    
    # @timeit_debug timer "Solve lyapunov equation" begin
    # @timeit_debug timer "Choose matrix formats" begin

    if lyapunov_algorithm ≠ :bartels_stewart
        A = choose_matrix_format(A)
    else
        # A = choose_matrix_format(A, density_threshold = 0.0)
        A = collect(A)
    end

    # C = choose_matrix_format(C, density_threshold = 0.0)
    C = collect(C) # C is always dense because the output will be dense in all of these cases as we use this function to compute dense covariance matrices

    initial_guess_acceptance_tol = tol.initial_guess_acceptance_tol
    acceptance_tol = tol.acceptance_tol

    if length(initial_guess) > 0
        guess = initial_guess
        if size(guess) == size(C)
            ensure_lyapunov_doubling_buffers!(workspace)
            tmp_buf = workspace.𝐂A
            res_buf = workspace.𝐂¹
            mul_dense!(tmp_buf, guess, A')
            mul_dense!(res_buf, A, tmp_buf)
            ℒ.axpy!(1, C, res_buf)
            ℒ.axpy!(-1, guess, res_buf)

            denom = max(ℒ.norm(guess), ℒ.norm(C))
            reached_tol = denom == 0 ? 0.0 : ℒ.norm(res_buf) / denom
            if reached_tol < initial_guess_acceptance_tol
                if verbose println("Lyapunov equation - initial guess achieves relative tol of $reached_tol (initial guess tol: $initial_guess_acceptance_tol)") end
                return choose_matrix_format(guess)::LyapunovSolution{T}, true
            end
        end
    end
 
    # end # timeit_debug           
    # @timeit_debug timer "Solve" begin

    # Fast path: when unit roots are known from QME solve, skip directly to Schur deflation
    # instead of wasting O(n³) on solvers guaranteed to fail.
    if has_unit_roots
        A_dense = collect(A)
        C_dense = collect(C)

        X_deflated, deflation_solved = solve_lyapunov_schur_deflation(A_dense, C_dense, workspace;
                                                                        tol = tol,
                                                                        verbose = verbose)
        if deflation_solved
            if verbose
                println("Lyapunov equation - solved via Schur deflation (unit roots pre-detected)")
            end
            return X_deflated::LyapunovSolution{T}, true
        end
        # If deflation failed despite the flag, fall through to standard solvers
    end

    X, i, reached_tol = solve_lyapunov_equation(A, C, Val(lyapunov_algorithm), workspace; tol = tol) # timer = timer)

    if verbose print_solver_status("Lyapunov", lyapunov_algorithm, i, reached_tol, acceptance_tol) end

    # The negated comparison also starts a fallback if reached_tol is NaN
    for fallback in (:doubling, :bicgstab, :bartels_stewart)
        if reached_tol < acceptance_tol break end
        if fallback == lyapunov_algorithm continue end

        if fallback == :bartels_stewart
            if length(C) >= 5e7 continue end
            A = collect(A)
        end

        X, i, reached_tol = solve_lyapunov_equation(A, C, fallback_algorithm(Val(fallback)), workspace; tol = tol)

        if verbose print_solver_status("Lyapunov", fallback, i, reached_tol, acceptance_tol) end
    end

    # Schur deflation fallback: when all standard solvers fail, check for unit-root
    # eigenvalues and solve only the stationary subspace.
    if !(reached_tol < acceptance_tol)
        A_dense = collect(A)
        C_dense = collect(C)

        X_deflated, deflation_solved = solve_lyapunov_schur_deflation(A_dense, C_dense, workspace;
                                                                       tol = tol,
                                                                       verbose = verbose)
        if deflation_solved
            X = X_deflated
            reached_tol = zero(T) # signal success
            if verbose
                println("Lyapunov equation - solved via Schur deflation (unit-root subspace set to NaN)")
            end
        end
    end

    if X === workspace.𝐂 || X === workspace.𝐗
        X = copy(X)
    end

    # The assert keeps the inferred return type concrete: the solvers above are
    # reached through `Val(...)` dispatch (and `fallback_algorithm`), which infers as `Any`.
    return X::LyapunovSolution{T}, reached_tol < acceptance_tol
end


# Bartels-Stewart via MatrixEquations.lyapd. Solves A * X * A' + C = X.
function solve_lyapunov_equation(A::Union{ℒ.Adjoint{T, Matrix{T}}, DenseMatrix{T}},
                                    C::Union{ℒ.Adjoint{T, Matrix{T}}, DenseMatrix{T}},
                                    ::Val{:bartels_stewart},
                                    workspace::lyapunov_workspace;
                                    tol::SolverTolerances = SolverTolerances(),
                                    has_unit_roots::Bool = false)::Tuple{Matrix{T}, Int, T} where T <: AbstractFloat

    𝐂 = try
        MatrixEquations.lyapd(A, C)::Matrix{T}
    catch
        return C, 0, 1.0
    end

    ensure_lyapunov_doubling_buffers!(workspace)

    return 𝐂, 0, lyapunov_residual!(workspace.𝐂¹, workspace.𝐂A, A, C, 𝐂)
end


# Doubling: X = Σₖ Aᵏ C (Aᵏ)', squaring A in every step. The helpers for A (dense or
# sparse) are in sylvester.jl.
function solve_lyapunov_equation(   A::AbstractMatrix{T},
                                    C::Union{ℒ.Adjoint{T, Matrix{T}}, DenseMatrix{T}},
                                    ::Val{:doubling},
                                    workspace::lyapunov_workspace;
                                    max_iter::Int = 50,
                                    tol::SolverTolerances = SolverTolerances())::Tuple{Matrix{T}, Int, T} where T <: AbstractFloat
    # Ownership: returns workspace-backed dense buffer workspace.𝐂.
    ensure_lyapunov_doubling_buffers!(workspace)

    𝐂  = workspace.𝐂
    𝐂¹ = workspace.𝐂¹
    𝐂A = workspace.𝐂A
    𝐀  = doubling_factor(A, workspace.𝐀)

    copyto!(𝐂, C)
    copyto!(𝐂¹, C)

    if workspace.pow_capture && workspace.pow_iters < 1
        cache_set!(workspace.𝐀_pow, 1, A, workspace.pow_transposed)
        workspace.pow_iters = 1
    end

    iters = max_iter

    for i in 1:max_iter
        # 𝐂¹ = 𝐀 * 𝐂 * 𝐀' + 𝐂
        mul_dense!(𝐂A, 𝐂, 𝐀')
        mul_dense!(𝐂¹, 𝐀, 𝐂A, 1, 1)

        if workspace.pow_iters >= i + 1
            𝐀 = load_doubling_factor!(𝐀, workspace.𝐀_pow[i + 1])::typeof(𝐀)
        else
            𝐀 = square_doubling_factor!(𝐀, workspace.𝐀²)

            # Capture power for AD reuse: 𝐀_pow[i+1] = A^(2^i)
            if workspace.pow_capture
                cache_set!(workspace.𝐀_pow, i + 1, 𝐀, workspace.pow_transposed)
                workspace.pow_iters = i + 1
            end
        end

        if i % 2 == 0
            # 𝐂A = 𝐂¹ - 𝐂
            copyto!(𝐂A, 𝐂¹)
            ℒ.axpy!(-1, 𝐂, 𝐂A)

            if doubling_converged(ℒ.norm(𝐂A), ℒ.norm(𝐂), ℒ.norm(𝐂¹), tol.rtol)
                iters = i
                break
            end
        end

        copyto!(𝐂, 𝐂¹)
    end

    return 𝐂, iters, lyapunov_residual!(𝐂¹, 𝐂A, A, C, 𝐂)
end


# Relative residual of A * X * A' + C = X, computed in the buffers residual and XA
function lyapunov_residual!(residual::Matrix{T}, XA::Matrix{T}, A, C, X)::T where T
    # residual = A * X * A' + C - X
    mul_dense!(XA, X, A')
    mul_dense!(residual, A, XA)
    ℒ.axpy!(1, C, residual)
    ℒ.axpy!(-1, X, residual)

    return relative_residual(ℒ.norm(residual), T(ℒ.norm(X)))
end


krylov_algorithm_name(::Val{A}) where A = A::Symbol

lyapunov_krylov_solver(workspace::lyapunov_workspace, ::Val{:bicgstab}, vech::Bool) = vech ? workspace.bicgstab_vech : workspace.bicgstab
lyapunov_krylov_solver(workspace::lyapunov_workspace, ::Val{:gmres}, vech::Bool) = vech ? workspace.gmres_vech : workspace.gmres
lyapunov_krylov_solver(workspace::lyapunov_workspace, ::Val{:dqgmres}, vech::Bool) = vech ? workspace.dqgmres_vech : workspace.dqgmres


function solve_lyapunov_equation(A::AbstractMatrix{T},
                                C::Union{ℒ.Adjoint{T, Matrix{T}}, DenseMatrix{T}},
                                algorithm::Union{Val{:bicgstab}, Val{:gmres}, Val{:dqgmres}},
                                workspace::lyapunov_workspace;
                                tol::SolverTolerances = SolverTolerances())::Tuple{Matrix{T}, Int, T} where T <: AbstractFloat
    # Ownership: returns workspace-backed dense Krylov buffer workspace.𝐗.
    algorithm_name = krylov_algorithm_name(algorithm)

    # A symmetric C has a symmetric solution: solve for the n(n+1)/2 unique elements only
    symmetric = is_approx_symmetric(C)

    if symmetric
        ensure_lyapunov_krylov_vech_solver!(workspace, algorithm_name)
        b = vech!(workspace.b_vech, C)
    else
        ensure_lyapunov_krylov_solver!(workspace, algorithm_name)
        b = copyto!(workspace.b, C)
    end

    solver = lyapunov_krylov_solver(workspace, algorithm, symmetric)

    tmp̄ = workspace.tmp̄
    𝐗 = workspace.𝐗

    function lyapunov!(sol, 𝐱)
        # sol = 𝐗 - A * 𝐗 * A'
        symmetric ? fill_symmetric_from_vech!(𝐗, 𝐱) : copyto!(𝐗, 𝐱)
        mul_dense!(tmp̄, 𝐗, A')
        mul_dense!(𝐗, A, tmp̄, -1, 1)
        symmetric ? vech!(sol, 𝐗) : copyto!(sol, 𝐗)
    end

    run_krylov!(solver, matrix_free_operator(T, length(b), lyapunov!), b, rtol = tol.rtol, atol = tol.atol)

    symmetric ? fill_symmetric_from_vech!(𝐗, solver.x) : copyto!(𝐗, solver.x)

    ensure_lyapunov_doubling_buffers!(workspace)

    return 𝐗, solver.stats.niter, lyapunov_residual!(workspace.𝐂¹, tmp̄, A, C, 𝐗)
end


# Schur deflation for Lyapunov equations with unit-root eigenvalues.
#
# When A has eigenvalues on or outside the unit circle, the standard Lyapunov
# equation A*X*A' + C = X has no finite solution. This function decomposes A via
# real Schur factorization, reorders so that unstable eigenvalues (|λ| ≥ 1 - unit_root_tol)
# come first, then solves the Lyapunov equation only for the stationary (lower-right)
# block. Original-basis entries whose variance is contaminated by unit-root directions
# are set to NaN.
#
# Returns (X, solved::Bool) where X is n×n with NaN for unit-root-affected entries.

# Type-stable wrapper for ordered Schur decomposition via LAPACK gees!.
# gees! returns a union type (eigenvalue vector is Float64 or ComplexF64),
# so this barrier function isolates the type instability and returns only
# the concrete types needed by callers: (T_matrix, Z_vectors, n_selected).
function ordered_schur!(A_work::Matrix{T}, unit_root_tol::Float64,
                         schur_ws::FastLapackInterface.SchurWs{T}) where T <: AbstractFloat
    ℒ.LAPACK.gees!(schur_ws, 'V', A_work;
                    select = FastLapackInterface.ed,
                    criterium = (1 - unit_root_tol)^2,
                    resize = true)
    vs = schur_ws.vs::Matrix{T}
    n_sel = schur_ws.sdim[]::Int
    return (A_work, vs, n_sel)
end

function solve_lyapunov_schur_deflation(A::DenseMatrix{T},
                                         C::DenseMatrix{T},
                                         workspace::lyapunov_workspace;
                                         tol::SolverTolerances = SolverTolerances(),
                                         verbose::Bool = false,
                                         unit_root_tol::Float64 = 1e-8)::Tuple{Matrix{T}, Bool} where T <: AbstractFloat
    n = size(A, 1)

    # Real Schur decomposition with eigenvalue reordering in one step via LAPACK gees!.
    # FastLapackInterface.ed selects eigenvalues on the exterior of the disk (|λ|² ≥ criterium),
    # placing unstable eigenvalues in the top-left block.
    # After: Tmat = [T_uu T_us; 0 T_ss] where T_ss is the stable block.
    A_work = copy(A)
    Tmat, U, n_unstable = ordered_schur!(A_work, unit_root_tol, workspace.schur_ws)

    if n_unstable == 0
        # No unit roots found — deflation not applicable, signal failure so caller
        # does not silently accept a potentially incorrect result
        return Matrix{T}(undef, 0, 0), false
    end

    if n_unstable == n
        # All eigenvalues are unit roots — no stationary subspace
        return fill(T(NaN), n, n), true
    end

    n_stable = n - n_unstable
    stable_range = (n_unstable + 1):n

    T_ss = Tmat[stable_range, stable_range]

    # Transform noise covariance to Schur basis
    C_schur = U' * C * U
    C_ss = C_schur[stable_range, stable_range]

    # Symmetrize (numerical noise from rotation can break symmetry)
    C_ss = (C_ss + C_ss') / 2

    # Solve the reduced Lyapunov equation: X_ss = T_ss * X_ss * T_ss' + C_ss
    # This converges because all eigenvalues of T_ss are strictly inside the unit circle.
    # Try multiple algorithms directly (not via dispatch, to avoid recursion into Schur deflation).
    ws_stable = Lyapunov_workspace(n_stable)
    X_ss_result, sub_tol = C_ss, Inf

    for algorithm in (:doubling, :bicgstab, :bartels_stewart)
        if sub_tol < tol.acceptance_tol break end
        if algorithm == :bartels_stewart && length(C_ss) >= 5e7 continue end

        X_ss_result, _, sub_tol = solve_lyapunov_equation(T_ss, C_ss, fallback_algorithm(Val(algorithm)), ws_stable; tol = tol)
    end

    if !(sub_tol < tol.acceptance_tol)
        if verbose
            println("Schur deflation: stable sub-block Lyapunov failed (tol=$sub_tol)")
        end
        return Matrix{T}(undef, 0, 0), false
    end

    # `X_ss_result` is `Any` (the solvers above are reached through `fallback_algorithm`)
    X_ss = Matrix{T}(X_ss_result)::Matrix{T}

    # Map back to original coordinates.
    # Only the stationary component contributes finite variance:
    #   Σ_stationary = U_s * X_ss * U_s'
    U_s = U[:, stable_range]
    Σ = U_s * X_ss * U_s'

    # Identify which original variables have any loading on unstable Schur vectors.
    # These variables have infinite unconditional variance → set to NaN.
    U_u = @view U[:, 1:n_unstable]
    unstable_loading = vec(sum(abs2, U_u; dims = 2))  # ‖U_u[i,:]‖²
    unit_root_vars = unstable_loading .> unit_root_tol

    # Set rows and columns of unit-root-affected variables to NaN
    for i in 1:n
        if unit_root_vars[i]
            Σ[i, :] .= T(NaN)
            Σ[:, i] .= T(NaN)
        end
    end

    if verbose
        println("Schur deflation: $n_unstable unstable eigenvalue(s), ",
                "$n_stable stable, $(count(unit_root_vars)) variable(s) set to NaN")
    end

    return Σ, true
end



end # @stable
