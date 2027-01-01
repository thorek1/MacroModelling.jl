@stable default_mode = "disable" begin

schur_fallback_sylvester_algorithm(ncols::Int) = ncols > DEFAULT_FULL_SYLVESTER_THRESHOLD ? DEFAULT_LARGE_FULL_SYLVESTER_ALGORITHM : DEFAULT_FULL_SYLVESTER_ALGORITHM

# Available algorithms: 
# :doubling     - fast, expensive part: B^2
# :bartels_stewart    - fast, dense matrices only
# :bicgstab     - fastest for large problems, might not reach desired precision, warm start not always helpful
# :dqgmres      - fastest for large problems, might not reach desired precision, stable path with warm start
# :gmres      - fastest for large problems, might not reach desired precision, can be effective, not efficient

# Matrix types returned by the Sylvester dispatcher. The asserts on its returns keep
# the inferred return type concrete: the solvers are reached through `Val(...)`
# dispatch (and `fallback_algorithm`), which infers as `Any`.
const SylvesterSolution = Union{Matrix{Float64}, SparseMatrixCSC{Float64, Int}, ThreadedSparseArrays.ThreadedSparseMatrixCSC{Float64, Int, SparseMatrixCSC{Float64, Int}}}

# solves: A * X * B + C = X for X
@unstable function solve_sylvester_equation(A::M,
                                    B::N,
                                    C::O,
                                    𝕊ℂ::sylvester_workspace;
                                    initial_guess::AbstractMatrix{<:AbstractFloat} = zeros(0,0),
                                    sylvester_algorithm::Symbol = :doubling,
                                    preconditioner::Symbol = :ilu,
                                    tol::SolverTolerances = SolverTolerances(),
                                    verbose::Bool = false)::Union{Tuple{Matrix{Float64}, Bool}, Tuple{SparseMatrixCSC{Float64, Int}, Bool}, Tuple{ThreadedSparseArrays.ThreadedSparseMatrixCSC{Float64, Int, SparseMatrixCSC{Float64, Int}}, Bool}} where {M <: AbstractMatrix{Float64}, N <: AbstractMatrix{Float64}, O <: AbstractMatrix{Float64}}
                                    # timer::TimerOutput = TimerOutput(),
    # Ownership: dense doubling returns the workspace buffer 𝕊ℂ.𝐂_dbl, the other methods
    # return owned matrices. This dispatcher copies the buffer, so that callers can use the
    # workspace again and keep the solution.
    # :schur is the structured perturbation path (second_order_schur.jl,
    # third_order_schur.jl); for a generic Sylvester equation it means the
    # size-based default.
    if sylvester_algorithm == :schur
        sylvester_algorithm = schur_fallback_sylvester_algorithm(size(B, 2))
    end
    n = size(A, 1)
    m = size(B, 2)
    ensure_sylvester_doubling_buffers!(𝕊ℂ, n, m)

    if sylvester_algorithm ∈ [:bicgstab, :gmres, :dqgmres, :bartels_stewart]
        a = 𝕊ℂ.𝐀
        copyto!(a, A)

        c = 𝕊ℂ.𝐂_dbl
        copyto!(c, C)
        
        if sylvester_algorithm == :bartels_stewart
            b = 𝕊ℂ.𝐁
            copyto!(b, B)
        else
            b = choose_matrix_format(B)
        end
    else
        a = choose_matrix_format(A)

        b = choose_matrix_format(B)
        # b = B

        c = choose_matrix_format(C)
    end
    
    # end # timeit_debug
    # @timeit_debug timer "Check if guess solves it already" begin

    initial_guess_acceptance_tol = tol.initial_guess_acceptance_tol
    acceptance_tol = tol.acceptance_tol

    if length(initial_guess) > 0 || length(C) > 0
        n = size(A, 1)
        m = size(B, 2)
        ensure_sylvester_krylov_buffers!(𝕊ℂ, n, m)

        guess = length(initial_guess) > 0 ? initial_guess : c
        guess_name = length(initial_guess) > 0 ? "previous solution" : "C"
        
        tmp_buf = 𝕊ℂ.tmp
        res_buf = 𝕊ℂ.𝐂
        mul_dense!(tmp_buf, guess, b)
        mul_dense!(res_buf, a, tmp_buf)
        ℒ.axpy!(1, c, res_buf)
        ℒ.axpy!(-1, guess, res_buf)
        
        denom = max(ℒ.norm(guess), ℒ.norm(c))
        reached_tol = denom == 0 ? 0.0 : ℒ.norm(res_buf) / denom

        if reached_tol < initial_guess_acceptance_tol
            if verbose println("Sylvester equation - $guess_name achieves relative tol of $reached_tol (initial guess tol: $initial_guess_acceptance_tol)") end

            X = choose_matrix_format(guess)

            return (X === 𝕊ℂ.𝐂_dbl ? copy(X) : X)::SylvesterSolution, true
        end
    end
    
    # end # timeit_debug
    # @timeit_debug timer "Solve sylvester equation" begin

    x, i, reached_tol = solve_sylvester_equation(a, b, c, Val(sylvester_algorithm), 𝕊ℂ,
                                                        initial_guess = initial_guess, 
                                                        preconditioner = preconditioner,
                                                        tol = tol,
                                                        # timer = timer, 
                                                        verbose = verbose)

    if verbose print_solver_status("Sylvester", sylvester_algorithm, i, reached_tol, acceptance_tol) end

    # Retry with the other algorithms. A refinement starts from the solution x found so far,
    # which must be close, and only replaces it if it is better.
    for (fallback, refine) in ((:doubling, false), (:bartels_stewart, false), (:dqgmres, true), (:gmres, false), (:dqgmres, true))
        if reached_tol < acceptance_tol break end

        if refine
            if !(reached_tol < sqrt(acceptance_tol)) continue end
        else
            if fallback == sylvester_algorithm continue end
            if fallback == :bartels_stewart && length(B) >= 5e7 continue end
        end

        if fallback == :doubling
            # Doubling squares A and iterates C in 𝕊ℂ.𝐀 and 𝕊ℂ.𝐂_dbl and needs the inputs
            # for the residual: do not pass these buffers
            aa = collect(A)
            cc = collect(C)
        else
            # A refinement must not overwrite x, which can be 𝕊ℂ.𝐂_dbl
            aa = copyto!(𝕊ℂ.𝐀, A)
            cc = copyto!(refine ? 𝕊ℂ.𝐂¹ : 𝕊ℂ.𝐂_dbl, C)
        end

        bb = fallback == :bartels_stewart ? copyto!(𝕊ℂ.𝐁, B) : b

        x_new, i, new_tol = solve_sylvester_equation(aa, bb, cc, fallback_algorithm(Val(fallback)), 𝕊ℂ,
                                                    initial_guess = refine ? x : zeros(0,0),
                                                    preconditioner = preconditioner,
                                                    tol = tol,
                                                    verbose = verbose)

        if verbose print_solver_status("Sylvester", fallback, i, new_tol, acceptance_tol) end

        if !refine || new_tol < reached_tol
            x, reached_tol = x_new, new_tol
        end
    end

    X = choose_matrix_format(x)

    if X === 𝕊ℂ.𝐂_dbl
        X = copy(X)
    end

    return X::SylvesterSolution, reached_tol < acceptance_tol
end


function print_solver_status(equation::String, algorithm::Symbol, iterations::Int, reached_tol::Real, acceptance_tol::Real)::Nothing
    println("$equation equation - converged to tol $acceptance_tol: $(reached_tol < acceptance_tol); iterations: $iterations; reached tol: $reached_tol; algorithm: $algorithm")
end

# Zero if the equation holds exactly, also for a zero solution
relative_residual(residual_norm::T, scale::T) where T = residual_norm == 0 ? zero(T) : residual_norm / scale


# Bartels-Stewart via MatrixEquations.sylvd. Solves A * X * B + C = X.
function solve_sylvester_equation(A::DenseMatrix{T},
                                    B::Union{ℒ.Adjoint{T, Matrix{T}}, DenseMatrix{T}},
                                    C::DenseMatrix{T},
                                    ::Val{:bartels_stewart},
                                    𝕊ℂ::sylvester_workspace;
                                    initial_guess::AbstractMatrix{<:AbstractFloat} = zeros(0,0),
                                    preconditioner::Symbol = :none,
                                    verbose::Bool = false,
                                    tol::SolverTolerances = SolverTolerances())::Tuple{Matrix{T}, Int, T} where T <: AbstractFloat

    if length(initial_guess) == 0
        initial_guess = zero(C)
    end

    n = size(A, 1)
    m = size(B, 2)
    ensure_sylvester_krylov_buffers!(𝕊ℂ, n, m)

    𝐂¹ = 𝕊ℂ.𝐂
    tmp̄ = 𝕊ℂ.tmp

    # 𝐂¹  = A * initial_guess * B + C - initial_guess
    mul_dense!(tmp̄, initial_guess, B)
    mul_dense!(𝐂¹, A, tmp̄)
    ℒ.axpy!(1, C, 𝐂¹)
    ℒ.axpy!(-1, initial_guess, 𝐂¹)

    𝐂 = try
        MatrixEquations.sylvd(-A, B, 𝐂¹)::Matrix{T}
    catch
        return C, 0, 1.0
    end

    𝐂 += initial_guess

    return 𝐂, -1, sylvester_residual!(𝐂¹, tmp̄, A, B, C, 𝐂)
end


# ── Doubling: X = Σₖ Aᵏ C Bᵏ, squaring A and B in every step (doi:10.1016/j.aml.2009.01.012) ──
#
# Dense factors iterate in workspace buffers, sparse factors in owned sparse matrices.
# The helpers below hide that difference, so that one iteration serves all combinations
# of formats. They are shared with the Lyapunov solver (lyapunov.jl).

# Iterate 𝐌, initialised with M
doubling_factor(M::AbstractSparseMatrix, 𝐌::Matrix) = copy(M)
doubling_factor(M::AbstractMatrix, 𝐌::Matrix) = copyto!(𝐌, M)

function square_doubling_factor!(𝐌::S, buffer::Matrix)::S where S <: AbstractSparseMatrix
    𝐌² = 𝐌^2
    droptol!(𝐌², eps())
    return 𝐌²
end

function square_doubling_factor!(𝐌::Matrix{T}, buffer::Matrix{T}) where T
    mul_dense!(buffer, 𝐌, 𝐌) # buffer = 𝐌 * 𝐌
    return copyto!(𝐌, buffer)
end

# Take over a stored power, which can have another format than the iterate
load_doubling_factor!(::SparseMatrixCSC{T, Int}, stored::AbstractMatrix{T}) where T = 
    stored isa SparseMatrixCSC{T, Int} ? stored : convert(SparseMatrixCSC{T, Int}, to_sparse(stored))::SparseMatrixCSC{T, Int}
load_doubling_factor!(::ThreadedSparseArrays.ThreadedSparseMatrixCSC{T, Int, SparseMatrixCSC{T, Int}}, stored::AbstractMatrix{T}) where T = 
    ThreadedSparseArrays.ThreadedSparseMatrixCSC(convert(SparseMatrixCSC{T, Int}, to_sparse(stored))::SparseMatrixCSC{T, Int})
load_doubling_factor!(𝐌::Matrix{T}, stored::AbstractMatrix{T}) where T = copyto!(𝐌, stored)

# Store the first powers (A and B themselves) for reuse by the derivative rules
function start_power_capture!(𝕊ℂ::sylvester_workspace, A, B)
    if 𝕊ℂ.pow_capture && 𝕊ℂ.pow_iters < 1
        cache_set!(𝕊ℂ.𝐀_pow, 1, A, 𝕊ℂ.pow_transposed)
        cache_set!(𝕊ℂ.𝐁_pow, 1, B, 𝕊ℂ.pow_transposed)
        𝕊ℂ.pow_iters = 1
    end
    return nothing
end

# Next powers of A and B: replay stored ones, otherwise square (and store if requested)
function advance_doubling_factors!(𝕊ℂ::sylvester_workspace, 𝐀::F, 𝐁::G, k::Int)::Tuple{F, G} where {F, G}
    if 𝕊ℂ.pow_iters >= k
        return load_doubling_factor!(𝐀, 𝕊ℂ.𝐀_pow[k]), load_doubling_factor!(𝐁, 𝕊ℂ.𝐁_pow[k])
    end

    𝐀² = square_doubling_factor!(𝐀, 𝕊ℂ.𝐀¹)
    𝐁² = square_doubling_factor!(𝐁, 𝕊ℂ.𝐁¹)

    if 𝕊ℂ.pow_capture
        cache_set!(𝕊ℂ.𝐀_pow, k, 𝐀², 𝕊ℂ.pow_transposed)
        cache_set!(𝕊ℂ.𝐁_pow, k, 𝐁², 𝕊ℂ.pow_transposed)
        𝕊ℂ.pow_iters = k
    end

    return 𝐀², 𝐁²
end

# Also stops on NaN or Inf
doubling_converged(normdiff, norm_old, norm_new, rtol) = !isfinite(normdiff) || relative_residual(normdiff, max(norm_old, norm_new)) < rtol


function solve_sylvester_equation(  A::AbstractSparseMatrix{T},
                                    B::AbstractSparseMatrix{T},
                                    C::AbstractSparseMatrix{T},
                                    ::Val{:doubling},
                                    𝕊ℂ::sylvester_workspace;
                                    initial_guess::AbstractMatrix{<:AbstractFloat} = zeros(0,0),
                                    preconditioner::Symbol = :none,
                                    verbose::Bool = false,
                                    max_iter::Int = 50,
                                    tol::SolverTolerances = SolverTolerances())::Tuple{SparseMatrixCSC{T, Int}, Int, T} where T <: AbstractFloat
    # Ownership: returns owned sparse storage created locally in this method.
    𝐀 = copy(A)
    𝐁 = copy(B)
    𝐂 = copy(C)

    start_power_capture!(𝕊ℂ, A, B)

    iters = max_iter

    for i in 1:max_iter
        𝐂¹ = 𝐀 * 𝐂 * 𝐁 + 𝐂

        𝐀, 𝐁 = advance_doubling_factors!(𝕊ℂ, 𝐀, 𝐁, i + 1)

        if i % 2 == 0 && doubling_converged(ℒ.norm(𝐂¹ - 𝐂), ℒ.norm(𝐂), ℒ.norm(𝐂¹), tol.rtol)
            iters = i
            break
        end

        𝐂 = 𝐂¹
    end

    reached_tol = relative_residual(ℒ.norm(A * 𝐂 * B + C - 𝐂), max(ℒ.norm(𝐂), ℒ.norm(C)))

    return 𝐂, iters, reached_tol
end


# All combinations with at least one dense matrix: the solution is dense.
function solve_sylvester_equation(  A::AbstractMatrix{T},
                                    B::AbstractMatrix{T},
                                    C::AbstractMatrix{T},
                                    ::Val{:doubling},
                                    𝕊ℂ::sylvester_workspace;
                                    initial_guess::AbstractMatrix{<:AbstractFloat} = zeros(0,0),
                                    preconditioner::Symbol = :none,
                                    verbose::Bool = false,
                                    max_iter::Int = 50,
                                    tol::SolverTolerances = SolverTolerances())::Tuple{Matrix{T}, Int, T} where T <: AbstractFloat
    # Ownership: returns workspace-backed dense buffer 𝕊ℂ.𝐂_dbl.
    ensure_sylvester_doubling_buffers!(𝕊ℂ, size(A, 1), size(B, 2))

    𝐀  = doubling_factor(A, 𝕊ℂ.𝐀)
    𝐁  = doubling_factor(B, 𝕊ℂ.𝐁)
    𝐂  = 𝕊ℂ.𝐂_dbl
    𝐂¹ = 𝕊ℂ.𝐂¹
    𝐂B = 𝕊ℂ.𝐂B

    copyto!(𝐂, C)

    start_power_capture!(𝕊ℂ, A, B)

    iters = max_iter

    for i in 1:max_iter
        # 𝐂¹ = 𝐀 * 𝐂 * 𝐁 + 𝐂
        mul_dense!(𝐂B, 𝐂, 𝐁)
        mul_dense!(𝐂¹, 𝐀, 𝐂B)
        ℒ.axpy!(1, 𝐂, 𝐂¹)

        𝐀, 𝐁 = advance_doubling_factors!(𝕊ℂ, 𝐀, 𝐁, i + 1)

        if i % 2 == 0
            # 𝐂B = 𝐂¹ - 𝐂
            copyto!(𝐂B, 𝐂¹)
            ℒ.axpy!(-1, 𝐂, 𝐂B)

            if doubling_converged(ℒ.norm(𝐂B), ℒ.norm(𝐂), ℒ.norm(𝐂¹), tol.rtol)
                iters = i
                break
            end
        end

        copyto!(𝐂, 𝐂¹)
    end

    return 𝐂, iters, sylvester_residual!(𝐂¹, 𝐂B, A, B, C, 𝐂)
end


# Relative residual of A * X * B + C = X, computed in the buffers residual and XB
function sylvester_residual!(residual::Matrix{T}, XB::Matrix{T}, A, B, C, X)::T where T
    # residual = A * X * B + C - X
    mul_dense!(XB, X, B)
    mul_dense!(residual, A, XB)
    residual .+= C
    ℒ.axpy!(-1, X, residual)

    return relative_residual(ℒ.norm(residual), max(ℒ.norm(X), ℒ.norm(C)))
end


# Krylov solver workspaces, reallocated when the number of unknowns changes
function ensure_krylov_solver!(krylov::krylov_workspace{T}, ::Val{:bicgstab}, n::Int) where T
    if krylov.bicgstab.n != n
        krylov.bicgstab = BicgstabWorkspace(n, n, Vector{T})
    end
    return krylov.bicgstab
end

function ensure_krylov_solver!(krylov::krylov_workspace{T}, ::Val{:dqgmres}, n::Int) where T
    if krylov.dqgmres.n != n
        krylov.dqgmres = DqgmresWorkspace(n, n, Vector{T})
    end
    return krylov.dqgmres
end

function ensure_krylov_solver!(krylov::krylov_workspace{T}, ::Val{:gmres}, n::Int) where T
    if krylov.gmres.n != n
        krylov.gmres = GmresWorkspace(n, n, Vector{T})
    end
    return krylov.gmres
end

run_krylov!(solver::BicgstabWorkspace, op, b; kwargs...) = Krylov.bicgstab!(solver, op, b; kwargs...)
run_krylov!(solver::DqgmresWorkspace, op, b; kwargs...) = Krylov.dqgmres!(solver, op, b; kwargs...)
run_krylov!(solver::GmresWorkspace, op, b; kwargs...) = Krylov.gmres!(solver, op, b; kwargs...)


function solve_sylvester_equation(A::DenseMatrix{T},
                                    B::AbstractMatrix{T},
                                    C::DenseMatrix{T},
                                    algorithm::Union{Val{:bicgstab}, Val{:dqgmres}, Val{:gmres}},
                                    𝕊ℂ::sylvester_workspace;
                                    initial_guess::AbstractMatrix{<:AbstractFloat} = zeros(0,0),
                                    preconditioner::Symbol = :ilu,
                                    verbose::Bool = false,
                                    tol::SolverTolerances = SolverTolerances())::Tuple{Matrix{T}, Int, T} where T <: AbstractFloat
    # Ownership: returns an owned matrix.
    guess = length(initial_guess) == 0 ? zeros(T, size(C)) : Matrix{T}(initial_guess)

    ensure_sylvester_krylov_buffers!(𝕊ℂ, size(C, 1), size(C, 2))

    𝐂¹ = 𝕊ℂ.𝐂
    tmp̄ = 𝕊ℂ.tmp
    𝐗 = 𝕊ℂ.𝐗

    # Solve for the correction to the guess: 𝐂¹ = A * guess * B + C - guess
    mul_dense!(𝐗, guess, B)
    mul_dense!(𝐂¹, A, 𝐗)
    ℒ.axpy!(1, C, 𝐂¹)
    ℒ.axpy!(-1, guess, 𝐂¹)

    function sylvester!(sol, 𝐱)
        # sol = 𝐗 - A * 𝐗 * B
        copyto!(𝐗, 𝐱)
        mul_dense!(tmp̄, A, 𝐗)
        mul_dense!(𝐗, tmp̄, B, -1, 1)
        copyto!(sol, 𝐗)
    end

    solver = ensure_krylov_solver!(𝕊ℂ.krylov, algorithm, length(C))

    run_krylov!(solver, matrix_free_operator(T, length(C), sylvester!), [vec(𝐂¹);],
                N = preconditioner == :ilu ? build_ilu_preconditioner(A, B) : ℒ.I,
                ldiv = false,
                itmax = min(5000, max(500, Int(round(sqrt(length(𝐂¹) * 10))))),
                timemax = 10.0,
                rtol = tol.rtol,
                atol = tol.atol)

    # guess += correction
    guess .+= reshape(solver.x, size(C))

    return guess, solver.stats.niter, sylvester_residual!(𝐂¹, tmp̄, A, B, C, guess)
end


end # @stable
