@stable default_mode = "disable" begin

schur_fallback_sylvester_algorithm(ncols::Int) = ncols > DEFAULT_FULL_SYLVESTER_THRESHOLD ? DEFAULT_LARGE_FULL_SYLVESTER_ALGORITHM : DEFAULT_FULL_SYLVESTER_ALGORITHM

# Available algorithms: 
# :doubling     - fast, expensive part: B^2
# :bartels_stewart    - fast, dense matrices only
# :bicgstab     - fastest for large problems, might not reach desired precision, warm start not always helpful
# :dqgmres      - fastest for large problems, might not reach desired precision, stable path with warm start
# :gmres      - fastest for large problems, might not reach desired precision, can be effective, not efficient

# :iterative    - slow
# :speedmapping - slow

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
    # Ownership: low-level methods below are mixed. Some return freshly allocated
    # matrices, while dense doubling and Krylov paths can return workspace-backed
    # buffers (for example 𝕊ℂ.𝐂_dbl or 𝕊ℂ.𝐗). This dispatcher therefore returns
    # an owned copy so callers do not accidentally retain aliased workspace state.
    # @timeit_debug timer "Choose matrix formats" begin
    # Ensure doubling buffers are allocated unconditionally so they are available
    # for both the primary path and fallback retry paths below.
    # Doubling buffers (𝐀, 𝐁, 𝐂_dbl, 𝐂¹, 𝐂B) are reused in fallback Krylov/bartels_stewart
    # retry paths to avoid allocating via collect(). They are NOT used by those solvers
    # (they only use krylov_workspace buffers: tmp, 𝐗, 𝐂), so there is no aliasing.
    #
    # For dqgmres refinement fallbacks (initial_guess = x), we use 𝐂¹ instead of 𝐂_dbl
    # for cc, because x may alias 𝕊ℂ.𝐂_dbl from a prior doubling solve.
    #
    # The doubling retry path still uses collect() because the doubling method modifies
    # its workspace copies of A/B internally (squaring) and reads the original A/B/C
    # arguments for the final residual—passing workspace aliases would corrupt those reads.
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

            return choose_matrix_format(guess)::SylvesterSolution, true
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

    if verbose && i != 0
        println("Sylvester equation - converged to tol $acceptance_tol: $(reached_tol < acceptance_tol); iterations: $i; reached tol: $reached_tol; algorithm: $sylvester_algorithm")
    end

    if (!isfinite(reached_tol) || !(reached_tol < acceptance_tol)) && sylvester_algorithm ≠ :doubling
        # Must use collect() here: the doubling method aliases 𝕊ℂ.𝐀/𝕊ℂ.𝐂_dbl internally
        # (squaring A, iterating C) then reads the original A/C for the final residual.
        aa = collect(A)

        cc = collect(C)

        x, i, reached_tol = solve_sylvester_equation(aa, b, cc, 
                                                            fallback_algorithm(Val(:doubling)), 𝕊ℂ,
                                                            initial_guess = zeros(0,0), 
                                                            preconditioner = preconditioner,
                                                            tol = tol, 
                                                            # timer = timer, 
                                                            verbose = verbose)

        if verbose# && i != 0
            println("Sylvester equation - converged to tol $acceptance_tol: $(reached_tol < acceptance_tol); iterations: $i; reached tol: $reached_tol; algorithm: doubling")
        end
    end

    if (!isfinite(reached_tol) || !(reached_tol < acceptance_tol)) && (sylvester_algorithm ≠ :bartels_stewart) && (length(B) < 5e7) # try bartels_stewart if previous one didn't solve it
        aa = 𝕊ℂ.𝐀
        copyto!(aa, A)

        bb = 𝕊ℂ.𝐁
        copyto!(bb, B)

        cc = 𝕊ℂ.𝐂_dbl
        copyto!(cc, C)

        x, i, reached_tol = solve_sylvester_equation(aa, bb, cc, 
                                                            fallback_algorithm(Val(:bartels_stewart)), 𝕊ℂ,
                                                            initial_guess = zeros(0,0), 
                                                            preconditioner = preconditioner,
                                                            tol = tol, 
                                                            # timer = timer, 
                                                            verbose = verbose)

        if verbose && i != 0
            println("Sylvester equation - converged to tol $acceptance_tol: $(reached_tol < acceptance_tol); iterations: $i; reached tol: $reached_tol; algorithm: bartels_stewart")
        end
    end

    if (!isfinite(reached_tol) || !(reached_tol < acceptance_tol)) && reached_tol < sqrt(acceptance_tol)
        aa = 𝕊ℂ.𝐀
        copyto!(aa, A)

        # Use 𝐂¹ (not 𝐂_dbl) because x may alias 𝕊ℂ.𝐂_dbl from a prior doubling solve
        cc = 𝕊ℂ.𝐂¹
        copyto!(cc, C)

        X, i, Reached_tol = solve_sylvester_equation(aa, b, cc, 
                                                            fallback_algorithm(Val(:dqgmres)), 𝕊ℂ,
                                                            initial_guess = x, 
                                                            preconditioner = preconditioner,
                                                            tol = tol, 
                                                            # timer = timer, 
                                                            verbose = verbose)
        if Reached_tol < reached_tol
            x = X
            reached_tol = Reached_tol
        end

        if verbose# && i != 0
            println("Sylvester equation - converged to tol $acceptance_tol: $(reached_tol < acceptance_tol); iterations: $i; reached tol: $Reached_tol; algorithm: dqgmres (refinement of previous solution)")
        end
    end

    if (!isfinite(reached_tol) || !(reached_tol < acceptance_tol)) && sylvester_algorithm ≠ :gmres
        aa = 𝕊ℂ.𝐀
        copyto!(aa, A)

        cc = 𝕊ℂ.𝐂_dbl
        copyto!(cc, C)

        x, i, reached_tol = solve_sylvester_equation(aa, b, cc, 
                                                            fallback_algorithm(Val(:gmres)), 𝕊ℂ,
                                                            initial_guess = zeros(0,0), 
                                                            preconditioner = preconditioner,
                                                            tol = tol, 
                                                            # timer = timer, 
                                                            verbose = verbose)

        if verbose# && i != 0
            println("Sylvester equation - converged to tol $acceptance_tol: $(reached_tol < acceptance_tol); iterations: $i; reached tol: $reached_tol; algorithm: gmres")
        end
    end

    if (!isfinite(reached_tol) || !(reached_tol < acceptance_tol)) && reached_tol < sqrt(acceptance_tol)
        aa = 𝕊ℂ.𝐀
        copyto!(aa, A)

        # Use 𝐂¹ (not 𝐂_dbl) because x may alias 𝕊ℂ.𝐂_dbl from a prior doubling solve
        cc = 𝕊ℂ.𝐂¹
        copyto!(cc, C)

        X, i, Reached_tol = solve_sylvester_equation(aa, b, cc, 
                                                            fallback_algorithm(Val(:dqgmres)), 𝕊ℂ,
                                                            initial_guess = x, 
                                                            preconditioner = preconditioner,
                                                            tol = tol, 
                                                            # timer = timer, 
                                                            verbose = verbose)
        if Reached_tol < reached_tol
            x = X
            reached_tol = Reached_tol
        end

        if verbose# && i != 0
            println("Sylvester equation - converged to tol $acceptance_tol: $(reached_tol < acceptance_tol); iterations: $i; reached tol: $Reached_tol; algorithm: dqgmres (refinement of previous solution)")
        end
    end

    # if !solved && sylvester_algorithm ≠ :bicgstab
    #     aa = collect(A)

    #     cc = collect(C)

    #     x, solved, i, reached_tol = solve_sylvester_equation(aa, b, cc, 
    #                                                         Val(:bicgstab), 
    #                                                         initial_guess = zeros(0,0), 
    #                                                         tol = tol, 
    #                                                         verbose = verbose,
    #                                                         timer = timer)

    #     if verbose# && i != 0
    #         println("Sylvester equation - converged to tol $tol: $solved; iterations: $i; reached tol: $reached_tol; algorithm: bicgstab")
    #     end
    # end

    # if !solved && reached_tol < sqrt(tol)
    #     aa = collect(A)

    #     cc = collect(C)

    #     X, solved, i, Reached_tol = solve_sylvester_equation(aa, b, cc, 
    #                                                         Val(:dqgmres), 𝕊ℂ,
    #                                                         initial_guess = x, 
    #                                                         tol = tol, 
    #                                                         verbose = verbose,
    #                                                         timer = timer)
    #     if Reached_tol < reached_tol
    #         x = X
    #         reached_tol = Reached_tol
    #     end

    #     if verbose# && i != 0
    #         println("Sylvester equation - converged to tol $tol: $solved; iterations: $i; reached tol: $Reached_tol; algorithm: dqgmres (refinement of previous solution)")
    #     end
    # end

    # if !solved && sylvester_algorithm ≠ :doubling
    #     aa = collect(A)

    #     cc = collect(C)

    #     x, solved, i, reached_tol = solve_sylvester_equation(aa, b, cc, 
    #                                                         Val(:doubling), 𝕊ℂ,
    #                                                         initial_guess = zeros(0,0), 
    #                                                         tol = tol, 
    #                                                         verbose = verbose,
    #                                                         timer = timer)

    #     if verbose# && i != 0
    #         println("Sylvester equation - converged to tol $tol: $solved; iterations: $i; reached tol: $reached_tol; algorithm: doubling")
    #     end
    # end

    # end # timeit_debug

    X = choose_matrix_format(x)::SylvesterSolution# |> sparse

    # if (reached_tol > tol) println("Sylvester failed: $reached_tol") end

    return X, reached_tol < acceptance_tol
end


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

    # 𝐂¹ = A * 𝐂 * B + C - 𝐂
    mul_dense!(tmp̄, 𝐂, B)
    mul_dense!(𝐂¹, A, tmp̄)
    ℒ.axpy!(1, C, 𝐂¹)
    ℒ.axpy!(-1, 𝐂, 𝐂¹)

    reached_tol = ℒ.norm(𝐂¹) / max(ℒ.norm(𝐂), ℒ.norm(C))

    return 𝐂, -1, reached_tol
end


function solve_sylvester_equation(  A::AbstractSparseMatrix{T},
                                    B::AbstractSparseMatrix{T},
                                    C::AbstractSparseMatrix{T},
                                    ::Val{:doubling},
                                    𝕊ℂ::sylvester_workspace;
                                    initial_guess::AbstractMatrix{<:AbstractFloat} = zeros(0,0),
                                    # timer::TimerOutput = TimerOutput(),
                                    preconditioner::Symbol = :none,
                                    verbose::Bool = false,
                                    max_iter::Int = 50,
                                    tol::SolverTolerances = SolverTolerances())::Tuple{SparseMatrixCSC{T, Int}, Int, T} where T <: AbstractFloat
                                    # see doi:10.1016/j.aml.2009.01.012
    # Ownership: returns owned sparse storage created locally in this method.
    # guess_provided = true
    
    # if length(initial_guess) == 0
    #     # guess_provided = false
    #     initial_guess = zero(C)
    # end
    
    𝐀  = copy(A)
    𝐁  = copy(B)
    # 𝐂  = length(init) == 0 ? copy(C) : copy(init)
    𝐂  = copy(C) # - initial_guess #copy(C)

    if 𝕊ℂ.pow_capture
        cache_set!(𝕊ℂ.𝐀_pow, 1, A, 𝕊ℂ.pow_transposed)
        cache_set!(𝕊ℂ.𝐁_pow, 1, B, 𝕊ℂ.pow_transposed)
        𝕊ℂ.pow_iters = 1
    end

    # ℒ.rmul!(𝐂, -1)
    iters = max_iter

    for i in 1:max_iter
        𝐂¹ = 𝐀 * 𝐂 * 𝐁 + 𝐂

        if 𝕊ℂ.pow_iters >= i + 1
            cachedA = 𝕊ℂ.𝐀_pow[i + 1]
            cachedB = 𝕊ℂ.𝐁_pow[i + 1]
            # `isa` rather than `issparse`: packages loaded later (e.g. StructArrays via Zygote) add `issparse` methods, which would invalidate this precompiled code.
            if (cachedA isa AbstractSparseMatrix) && size(𝐀) == size(cachedA) && eltype(𝐀) == eltype(cachedA)
                𝐀 = cachedA
            else
                𝐀 = convert(typeof(𝐀), cachedA)
            end
            if (cachedB isa AbstractSparseMatrix) && size(𝐁) == size(cachedB) && eltype(𝐁) == eltype(cachedB)
                𝐁 = cachedB
            else
                𝐁 = convert(typeof(𝐁), cachedB)
            end
        else
            𝐀 = 𝐀^2
            𝐁 = 𝐁^2

            droptol!(𝐀, eps())
            droptol!(𝐁, eps())

            if 𝕊ℂ.pow_capture
                target_k = i + 1
                cache_set!(𝕊ℂ.𝐀_pow, target_k, 𝐀, 𝕊ℂ.pow_transposed)
                cache_set!(𝕊ℂ.𝐁_pow, target_k, 𝐁, 𝕊ℂ.pow_transposed)
                𝕊ℂ.pow_iters = target_k
            end
        end

        if i % 2 == 0
            normdiff = ℒ.norm(𝐂¹ - 𝐂)
            if !isfinite(normdiff) || normdiff / max(ℒ.norm(𝐂), ℒ.norm(𝐂¹)) < tol.rtol
            # if isapprox(𝐂¹, 𝐂, rtol = tol)
                iters = i
                break 
            end
        end

        𝐂 = 𝐂¹
    end

    # 𝐂¹ = 𝐀 * 𝐂 * 𝐁 + 𝐂

    # denom = max(ℒ.norm(𝐂), ℒ.norm(𝐂¹))

    # reached_tol = denom == 0 ? 0.0 : ℒ.norm(𝐂¹ - 𝐂) / denom

    # 𝐂 += initial_guess

    𝐂_res = A * 𝐂 * B
    𝐂_res += C
    𝐂_res -= 𝐂
    reached_tol = ℒ.norm(𝐂_res) / max(ℒ.norm(𝐂), ℒ.norm(C))

    return 𝐂, iters, reached_tol # return info on convergence
end



function solve_sylvester_equation(  A::AbstractSparseMatrix{T},
                                    B::AbstractSparseMatrix{T},
                                    C::Matrix{T},
                                    ::Val{:doubling},
                                    𝕊ℂ::sylvester_workspace;
                                    initial_guess::AbstractMatrix{<:AbstractFloat} = zeros(0,0),
                                    # timer::TimerOutput = TimerOutput(),
                                    preconditioner::Symbol = :none,
                                    verbose::Bool = false,
                                    max_iter::Int = 50,
                                    tol::SolverTolerances = SolverTolerances())::Tuple{Matrix{T}, Int, T} where T <: AbstractFloat
                                    # see doi:10.1016/j.aml.2009.01.012    
    # Ownership: returns workspace-backed dense buffer 𝕊ℂ.𝐂_dbl.
    # guess_provided = true

    # if length(initial_guess) == 0
    #     # guess_provided = false
    #     initial_guess = zero(C)
    # end
    𝐀  = copy(A)    
    𝐀¹ = copy(A)
    𝐁  = copy(B)
    𝐁¹ = copy(B)

    # Use workspace for dense C-related buffers
    n = size(A, 1)
    m = size(B, 2)
    ensure_sylvester_doubling_buffers!(𝕊ℂ, n, m)
    
    𝐂  = 𝕊ℂ.𝐂_dbl
    𝐂¹ = 𝕊ℂ.𝐂¹
    𝐂B = 𝕊ℂ.𝐂B

    if 𝕊ℂ.pow_capture
        cache_set!(𝕊ℂ.𝐀_pow, 1, A, 𝕊ℂ.pow_transposed)
        cache_set!(𝕊ℂ.𝐁_pow, 1, B, 𝕊ℂ.pow_transposed)
        𝕊ℂ.pow_iters = 1
    end

    # 𝐂  = A * initial_guess * B + C - initial_guess
    fill!(𝐂B, 0)
    # mul_dense!(𝐂B, initial_guess, B)
    mul_dense!(𝐂, A, 𝐂B)
    ℒ.axpy!(1, C, 𝐂)
    # ℒ.axpy!(-1, initial_guess, 𝐂)
    iters = max_iter

    for i in 1:max_iter
        mul_dense!(𝐂B, 𝐂, 𝐁)
        mul_dense!(𝐂¹, 𝐀, 𝐂B)
        ℒ.axpy!(1, 𝐂, 𝐂¹)
        # 𝐂¹ = 𝐀 * 𝐂 * 𝐁 + 𝐂

        if 𝕊ℂ.pow_iters >= i + 1
            cachedA = 𝕊ℂ.𝐀_pow[i + 1]
            cachedB = 𝕊ℂ.𝐁_pow[i + 1]
            if (cachedA isa AbstractSparseMatrix) && size(𝐀) == size(cachedA) && eltype(𝐀) == eltype(cachedA)
                𝐀 = cachedA
            else
                𝐀 = convert(typeof(𝐀), cachedA)
            end
            if (cachedB isa AbstractSparseMatrix) && size(𝐁) == size(cachedB) && eltype(𝐁) == eltype(cachedB)
                𝐁 = cachedB
            else
                𝐁 = convert(typeof(𝐁), cachedB)
            end
        else
            mul_dense!(𝐀¹,𝐀,𝐀)
            copy!(𝐀,𝐀¹)
            mul_dense!(𝐁¹,𝐁,𝐁)
            copy!(𝐁,𝐁¹)
            # 𝐀 = 𝐀^2
            # 𝐁 = 𝐁^2

            droptol!(𝐀, eps())
            droptol!(𝐁, eps())

            if 𝕊ℂ.pow_capture
                target_k = i + 1
                cache_set!(𝕊ℂ.𝐀_pow, target_k, 𝐀, 𝕊ℂ.pow_transposed)
                cache_set!(𝕊ℂ.𝐁_pow, target_k, 𝐁, 𝕊ℂ.pow_transposed)
                𝕊ℂ.pow_iters = target_k
            end
        end

        if i % 2 == 0
            copyto!(𝐂B, 𝐂¹)
            ℒ.axpy!(-1, 𝐂, 𝐂B)
            normdiff = ℒ.norm(𝐂B)
            if !isfinite(normdiff) || normdiff / max(ℒ.norm(𝐂), ℒ.norm(𝐂¹)) < tol.rtol
            # if isapprox(𝐂¹, 𝐂, rtol = tol)
                iters = i
                break 
            end
        end

        copy!(𝐂,𝐂¹)
    end

    # ℒ.axpy!(1, initial_guess, 𝐂)

    mul_dense!(𝐂B, 𝐂, B)
    mul_dense!(𝐂¹, A, 𝐂B)
    ℒ.axpy!(1, C, 𝐂¹)
    ℒ.axpy!(-1, 𝐂, 𝐂¹)
    
    reached_tol = ℒ.norm(𝐂¹) / max(ℒ.norm(𝐂), ℒ.norm(C))

    return 𝐂, iters, reached_tol # return info on convergence
end




function solve_sylvester_equation(  A::Matrix{T},
                                    B::AbstractSparseMatrix{T},
                                    C::Matrix{T},
                                    ::Val{:doubling},
                                    𝕊ℂ::sylvester_workspace;
                                    initial_guess::AbstractMatrix{<:AbstractFloat} = zeros(0,0),
                                    # timer::TimerOutput = TimerOutput(),
                                    preconditioner::Symbol = :none,
                                    verbose::Bool = false,
                                    max_iter::Int = 50,
                                    tol::SolverTolerances = SolverTolerances())::Tuple{Matrix{T}, Int, T} where T <: AbstractFloat
                                    # see doi:10.1016/j.aml.2009.01.012
    # Ownership: returns workspace-backed dense buffer 𝕊ℂ.𝐂_dbl.
    # @timeit_debug timer "Doubling solve" begin
    # @timeit_debug timer "Setup buffers" begin

    # guess_provided = true

    # if length(initial_guess) == 0
    #     # guess_provided = false
    #     initial_guess = zero(C)
    # end
    # Use workspace for dense matrices A and C
    n = size(A, 1)
    m = size(B, 2)
    ensure_sylvester_doubling_buffers!(𝕊ℂ, n, m)
    
    𝐀  = 𝕊ℂ.𝐀
    𝐀¹ = 𝕊ℂ.𝐀¹
    copyto!(𝐀, A)
    
    𝐁  = copy(B)
    
    𝐂  = 𝕊ℂ.𝐂_dbl
    𝐂¹ = 𝕊ℂ.𝐂¹
    𝐂B = 𝕊ℂ.𝐂B

    if 𝕊ℂ.pow_capture
        cache_set!(𝕊ℂ.𝐀_pow, 1, A, 𝕊ℂ.pow_transposed)
        cache_set!(𝕊ℂ.𝐁_pow, 1, B, 𝕊ℂ.pow_transposed)
        𝕊ℂ.pow_iters = 1
    end
    
    # 𝐂  = A * initial_guess * B + C - initial_guess
    fill!(𝐂B, 0)
    # mul_dense!(𝐂B, initial_guess, B)
    mul_dense!(𝐂, A, 𝐂B)
    ℒ.axpy!(1, C, 𝐂)
    # ℒ.axpy!(-1, initial_guess, 𝐂)
    iters = max_iter

    # end # timeit_debug

    for i in 1:max_iter
        # @timeit_debug timer "Update C" begin
        mul_dense!(𝐂B, 𝐂, 𝐁)
        mul_dense!(𝐂¹, 𝐀, 𝐂B)
        ℒ.axpy!(1, 𝐂, 𝐂¹)
        # 𝐂¹ = 𝐀 * 𝐂 * 𝐁 + 𝐂
        # end # timeit_debug

        if 𝕊ℂ.pow_iters >= i + 1
            cachedA = 𝕊ℂ.𝐀_pow[i + 1]
            cachedB = 𝕊ℂ.𝐁_pow[i + 1]
            if size(𝐀) == size(cachedA) && eltype(𝐀) == eltype(cachedA) && !(cachedA isa AbstractSparseMatrix)
                copyto!(𝐀, cachedA)
            else
                copyto!(𝐀, convert(typeof(𝐀), cachedA))
            end
            if (cachedB isa AbstractSparseMatrix) && size(𝐁) == size(cachedB) && eltype(𝐁) == eltype(cachedB)
                𝐁 = cachedB
            else
                𝐁 = convert(typeof(𝐁), cachedB)
            end
        else
            # @timeit_debug timer "Square A" begin
            mul_dense!(𝐀¹,𝐀,𝐀)
            copy!(𝐀,𝐀¹)
            # end # timeit_debug

            # 𝐀 = 𝐀^2
            # @timeit_debug timer "Square B" begin
            𝐁 = 𝐁^2
            # mul_dense!(𝐁¹,𝐁,𝐁)
            # copy!(𝐁,𝐁¹)
            # end # timeit_debug


            # droptol!(𝐀, eps())
            # @timeit_debug timer "droptol B" begin
            droptol!(𝐁, eps())
            # end # timeit_debug

            if 𝕊ℂ.pow_capture
                target_k = i + 1
                cache_set!(𝕊ℂ.𝐀_pow, target_k, 𝐀, 𝕊ℂ.pow_transposed)
                cache_set!(𝕊ℂ.𝐁_pow, target_k, 𝐁, 𝕊ℂ.pow_transposed)
                𝕊ℂ.pow_iters = target_k
            end
        end

        if i % 2 == 0
            copyto!(𝐂B, 𝐂¹)
            ℒ.axpy!(-1, 𝐂, 𝐂B)
            normdiff = ℒ.norm(𝐂B)
            if !isfinite(normdiff) || normdiff / max(ℒ.norm(𝐂), ℒ.norm(𝐂¹)) < tol.rtol
            # if isapprox(𝐂¹, 𝐂, rtol = tol)
                iters = i
                break 
            end
        end

        # @timeit_debug timer "Copy C" begin
        copy!(𝐂,𝐂¹)
        # end # timeit_debug
    end

    # ℒ.axpy!(1, initial_guess, 𝐂)

    mul_dense!(𝐂B, 𝐂, B)
    mul_dense!(𝐂¹, A, 𝐂B)
    ℒ.axpy!(1, C, 𝐂¹)
    ℒ.axpy!(-1, 𝐂, 𝐂¹)
    
    reached_tol = ℒ.norm(𝐂¹) / max(ℒ.norm(𝐂), ℒ.norm(C))

    return 𝐂, iters, reached_tol # return info on convergence
end


function solve_sylvester_equation(  A::AbstractSparseMatrix{T},
                                    B::Matrix{T},
                                    C::Matrix{T},
                                    ::Val{:doubling},
                                    𝕊ℂ::sylvester_workspace;
                                    initial_guess::AbstractMatrix{T} = zeros(0,0),
                                    # timer::TimerOutput = TimerOutput(),
                                    preconditioner::Symbol = :none,
                                    verbose::Bool = false,
                                    max_iter::Int = 50,
                                    tol::SolverTolerances = SolverTolerances())::Tuple{Matrix{T}, Int, T} where T <: AbstractFloat
                                    # see doi:10.1016/j.aml.2009.01.012  On Smith-type iterative algorithms for the Stein matrix equation
    # guess_provided = true

    # if length(initial_guess) == 0
    #     # guess_provided = false
    #     initial_guess = zero(C)
    # end

    𝐀  = copy(A)    

    # Use workspace for dense B and C buffers
    n = size(A, 1)
    m = size(B, 2)
    ensure_sylvester_doubling_buffers!(𝕊ℂ, n, m)
    
    𝐁  = 𝕊ℂ.𝐁
    𝐁¹ = 𝕊ℂ.𝐁¹
    copyto!(𝐁, B)
    
    𝐂  = 𝕊ℂ.𝐂_dbl
    𝐂¹ = 𝕊ℂ.𝐂¹
    𝐂B = 𝕊ℂ.𝐂B

    if 𝕊ℂ.pow_capture
        cache_set!(𝕊ℂ.𝐀_pow, 1, A, 𝕊ℂ.pow_transposed)
        cache_set!(𝕊ℂ.𝐁_pow, 1, B, 𝕊ℂ.pow_transposed)
        𝕊ℂ.pow_iters = 1
    end
    
    # 𝐂  = A * initial_guess * B + C - initial_guess
    fill!(𝐂B, 0)
    # mul_dense!(𝐂B, initial_guess, B)
    mul_dense!(𝐂, A, 𝐂B)
    ℒ.axpy!(1, C, 𝐂)
    # ℒ.axpy!(-1, initial_guess, 𝐂)
    iters = max_iter

    for i in 1:max_iter
        mul_dense!(𝐂B, 𝐂, 𝐁)
        mul_dense!(𝐂¹, 𝐀, 𝐂B)
        ℒ.axpy!(1, 𝐂, 𝐂¹)
        # 𝐂¹ = 𝐀 * 𝐂 * 𝐁 + 𝐂

        if 𝕊ℂ.pow_iters >= i + 1
            cachedA = 𝕊ℂ.𝐀_pow[i + 1]
            cachedB = 𝕊ℂ.𝐁_pow[i + 1]
            if (cachedA isa AbstractSparseMatrix) && size(𝐀) == size(cachedA) && eltype(𝐀) == eltype(cachedA)
                𝐀 = cachedA
            else
                𝐀 = convert(typeof(𝐀), cachedA)
            end
            if size(𝐁) == size(cachedB) && eltype(𝐁) == eltype(cachedB) && !(cachedB isa AbstractSparseMatrix)
                copyto!(𝐁, cachedB)
            else
                copyto!(𝐁, convert(typeof(𝐁), cachedB))
            end
        else
            𝐀 = 𝐀^2
            mul_dense!(𝐁¹,𝐁,𝐁)
            copy!(𝐁,𝐁¹)
            # 𝐁 = 𝐁^2

            droptol!(𝐀, eps())
            # droptol!(𝐁, eps())

            if 𝕊ℂ.pow_capture
                target_k = i + 1
                cache_set!(𝕊ℂ.𝐀_pow, target_k, 𝐀, 𝕊ℂ.pow_transposed)
                cache_set!(𝕊ℂ.𝐁_pow, target_k, 𝐁, 𝕊ℂ.pow_transposed)
                𝕊ℂ.pow_iters = target_k
            end
        end

        if i % 2 == 0
            copyto!(𝐂B, 𝐂¹)
            ℒ.axpy!(-1, 𝐂, 𝐂B)
            normdiff = ℒ.norm(𝐂B)
            if !isfinite(normdiff) || normdiff / max(ℒ.norm(𝐂), ℒ.norm(𝐂¹)) < tol.rtol
            # if isapprox(𝐂¹, 𝐂, rtol = tol)
                iters = i
                break 
            end
        end

        copy!(𝐂,𝐂¹)
    end

    # ℒ.axpy!(1, initial_guess, 𝐂)

    mul_dense!(𝐂B, 𝐂, B)
    mul_dense!(𝐂¹, A, 𝐂B)
    ℒ.axpy!(1, C, 𝐂¹)
    ℒ.axpy!(-1, 𝐂, 𝐂¹)
    
    reached_tol = ℒ.norm(𝐂¹) / max(ℒ.norm(𝐂), ℒ.norm(C))

    return 𝐂, iters, reached_tol # return info on convergence
end



function solve_sylvester_equation(  A::Matrix{T},
                                    B::Matrix{T},
                                    C::AbstractSparseMatrix{T},
                                    ::Val{:doubling},
                                    𝕊ℂ::sylvester_workspace;
                                    initial_guess::AbstractMatrix{<:AbstractFloat} = zeros(0,0),
                                    # timer::TimerOutput = TimerOutput(),
                                    preconditioner::Symbol = :none,
                                    verbose::Bool = false,
                                    max_iter::Int = 50,
                                    tol::SolverTolerances = SolverTolerances())::Tuple{Matrix{T}, Int, T} where T <: AbstractFloat
                                    # see doi:10.1016/j.aml.2009.01.012
    # guess_provided = true

    # if length(initial_guess) == 0
    #     # guess_provided = false
    #     initial_guess = zero(C)
    # end

    # Use workspace for dense A and B buffers
    n = size(A, 1)
    m = size(B, 2)
    ensure_sylvester_doubling_buffers!(𝕊ℂ, n, m)
    
    𝐀  = 𝕊ℂ.𝐀
    𝐀¹ = 𝕊ℂ.𝐀¹
    𝐁  = 𝕊ℂ.𝐁
    𝐁¹ = 𝕊ℂ.𝐁¹
    copyto!(𝐀, A)
    copyto!(𝐁, B)
    
    𝐂  = copy(C) # - initial_guess #copy(C)
    𝐂¹ = similar(𝐂)

    if 𝕊ℂ.pow_capture
        cache_set!(𝕊ℂ.𝐀_pow, 1, A, 𝕊ℂ.pow_transposed)
        cache_set!(𝕊ℂ.𝐁_pow, 1, B, 𝕊ℂ.pow_transposed)
        𝕊ℂ.pow_iters = 1
    end
    iters = max_iter

    for i in 1:max_iter
        # mul_dense!(𝐂B, 𝐂, 𝐁)
        # mul_dense!(𝐂¹, 𝐀, 𝐂B)
        # ℒ.axpy!(1, 𝐂, 𝐂¹)
        𝐂¹ = 𝐀 * 𝐂 * 𝐁 + 𝐂

        if 𝕊ℂ.pow_iters >= i + 1
            cachedA = 𝕊ℂ.𝐀_pow[i + 1]
            cachedB = 𝕊ℂ.𝐁_pow[i + 1]
            if size(𝐀) == size(cachedA) && eltype(𝐀) == eltype(cachedA) && !(cachedA isa AbstractSparseMatrix)
                copyto!(𝐀, cachedA)
            else
                copyto!(𝐀, convert(typeof(𝐀), cachedA))
            end
            if size(𝐁) == size(cachedB) && eltype(𝐁) == eltype(cachedB) && !(cachedB isa AbstractSparseMatrix)
                copyto!(𝐁, cachedB)
            else
                copyto!(𝐁, convert(typeof(𝐁), cachedB))
            end
        else
            mul_dense!(𝐀¹,𝐀,𝐀)
            copy!(𝐀,𝐀¹)
            # 𝐀 = 𝐀^2
            mul_dense!(𝐁¹,𝐁,𝐁)
            copy!(𝐁,𝐁¹)
            # 𝐁 = 𝐁^2

            # droptol!(𝐀, eps())
            # droptol!(𝐁, eps())

            if 𝕊ℂ.pow_capture
                target_k = i + 1
                cache_set!(𝕊ℂ.𝐀_pow, target_k, 𝐀, 𝕊ℂ.pow_transposed)
                cache_set!(𝕊ℂ.𝐁_pow, target_k, 𝐁, 𝕊ℂ.pow_transposed)
                𝕊ℂ.pow_iters = target_k
            end
        end

        if i % 2 == 0
            𝐂B = 𝕊ℂ.𝐂B
            copyto!(𝐂B, 𝐂¹)
            ℒ.axpy!(-1, 𝐂, 𝐂B)
            normdiff = ℒ.norm(𝐂B)
            if !isfinite(normdiff) || normdiff / max(ℒ.norm(𝐂), ℒ.norm(𝐂¹)) < tol.rtol
            # if isapprox(𝐂¹, 𝐂, rtol = tol)
                iters = i
                break 
            end
        end

        # copy!(𝐂,𝐂¹)
        𝐂 = 𝐂¹
    end

    # 𝐂 += initial_guess

    𝐂B = 𝕊ℂ.𝐂B
    𝐂_tmp = 𝕊ℂ.𝐂_dbl
    mul_dense!(𝐂B, 𝐂, B)
    mul_dense!(𝐂_tmp, A, 𝐂B)
    ℒ.axpy!(1, C, 𝐂_tmp)
    ℒ.axpy!(-1, 𝐂, 𝐂_tmp)
    
    reached_tol = ℒ.norm(𝐂_tmp) / max(ℒ.norm(𝐂), ℒ.norm(C))

    return 𝐂, iters, reached_tol # return info on convergence
end



function solve_sylvester_equation(  A::AbstractSparseMatrix{T},
                                    B::Matrix{T},
                                    C::AbstractSparseMatrix{T},
                                    ::Val{:doubling},
                                    𝕊ℂ::sylvester_workspace;
                                    initial_guess::AbstractMatrix{<:AbstractFloat} = zeros(0,0),
                                    # timer::TimerOutput = TimerOutput(),
                                    preconditioner::Symbol = :none,
                                    verbose::Bool = false,
                                    max_iter::Int = 50,
                                    tol::SolverTolerances = SolverTolerances())::Tuple{Matrix{T}, Int, T} where T <: AbstractFloat
                                    # see doi:10.1016/j.aml.2009.01.012
    # guess_provided = true

    # if length(initial_guess) == 0
    #     # guess_provided = false
    #     initial_guess = zero(C)
    # end

    𝐀  = copy(A)    

    # Use workspace for dense B buffers
    n = size(A, 1)
    m = size(B, 2)
    ensure_sylvester_doubling_buffers!(𝕊ℂ, n, m)
    
    𝐁  = 𝕊ℂ.𝐁
    𝐁¹ = 𝕊ℂ.𝐁¹
    copyto!(𝐁, B)
    
    𝐂  = copy(C) # - initial_guess
    𝐂¹ = similar(𝐂)

    if 𝕊ℂ.pow_capture
        cache_set!(𝕊ℂ.𝐀_pow, 1, A, 𝕊ℂ.pow_transposed)
        cache_set!(𝕊ℂ.𝐁_pow, 1, B, 𝕊ℂ.pow_transposed)
        𝕊ℂ.pow_iters = 1
    end
    iters = max_iter

    for i in 1:max_iter
        # mul_dense!(𝐂B, 𝐂, 𝐁)
        # mul_dense!(𝐂¹, 𝐀, 𝐂B)
        # ℒ.axpy!(1, 𝐂, 𝐂¹)
        𝐂¹ = 𝐀 * 𝐂 * 𝐁 + 𝐂

        if 𝕊ℂ.pow_iters >= i + 1
            cachedA = 𝕊ℂ.𝐀_pow[i + 1]
            cachedB = 𝕊ℂ.𝐁_pow[i + 1]
            if (cachedA isa AbstractSparseMatrix) && size(𝐀) == size(cachedA) && eltype(𝐀) == eltype(cachedA)
                𝐀 = cachedA
            else
                𝐀 = convert(typeof(𝐀), cachedA)
            end
            if size(𝐁) == size(cachedB) && eltype(𝐁) == eltype(cachedB) && !(cachedB isa AbstractSparseMatrix)
                copyto!(𝐁, cachedB)
            else
                copyto!(𝐁, convert(typeof(𝐁), cachedB))
            end
        else
            # mul_dense!(𝐀¹,𝐀,𝐀)
            # copy!(𝐀,𝐀¹)
            𝐀 = 𝐀^2
            mul_dense!(𝐁¹,𝐁,𝐁)
            copy!(𝐁,𝐁¹)
            # 𝐁 = 𝐁^2

            droptol!(𝐀, eps())
            # droptol!(𝐁, eps())

            if 𝕊ℂ.pow_capture
                target_k = i + 1
                cache_set!(𝕊ℂ.𝐀_pow, target_k, 𝐀, 𝕊ℂ.pow_transposed)
                cache_set!(𝕊ℂ.𝐁_pow, target_k, 𝐁, 𝕊ℂ.pow_transposed)
                𝕊ℂ.pow_iters = target_k
            end
        end

        if i % 2 == 0
            𝐂B = 𝕊ℂ.𝐂B
            copyto!(𝐂B, 𝐂¹)
            ℒ.axpy!(-1, 𝐂, 𝐂B)
            normdiff = ℒ.norm(𝐂B)
            if !isfinite(normdiff) || normdiff / max(ℒ.norm(𝐂), ℒ.norm(𝐂¹)) < tol.rtol
            # if isapprox(𝐂¹, 𝐂, rtol = tol)
                iters = i
                break 
            end
        end

        # copy!(𝐂,𝐂¹)
        𝐂 = 𝐂¹
    end

    # 𝐂 += initial_guess

    𝐂B = 𝕊ℂ.𝐂B
    𝐂_tmp = 𝕊ℂ.𝐂_dbl
    mul_dense!(𝐂B, 𝐂, B)
    mul_dense!(𝐂_tmp, A, 𝐂B)
    ℒ.axpy!(1, C, 𝐂_tmp)
    ℒ.axpy!(-1, 𝐂, 𝐂_tmp)
    
    reached_tol = ℒ.norm(𝐂_tmp) / max(ℒ.norm(𝐂), ℒ.norm(C))

    return 𝐂, iters, reached_tol # return info on convergence
end


function solve_sylvester_equation(  A::Matrix{T},
                                    B::AbstractSparseMatrix{T},
                                    C::AbstractSparseMatrix{T},
                                    ::Val{:doubling},
                                    𝕊ℂ::sylvester_workspace;
                                    initial_guess::AbstractMatrix{<:AbstractFloat} = zeros(0,0),
                                    # timer::TimerOutput = TimerOutput(),
                                    preconditioner::Symbol = :none,
                                    verbose::Bool = false,
                                    max_iter::Int = 50,
                                    tol::SolverTolerances = SolverTolerances())::Tuple{Matrix{T}, Int, T} where T <: AbstractFloat
                                    # see doi:10.1016/j.aml.2009.01.012
    # Ownership: returns owned dense storage created locally in this method.
    # guess_provided = true

    # if length(initial_guess) == 0
    #     # guess_provided = false
    #     initial_guess = zero(C)
    # end
    # Use workspace for dense A buffers
    n = size(A, 1)
    m = size(B, 2)
    ensure_sylvester_doubling_buffers!(𝕊ℂ, n, m)
    
    𝐀  = 𝕊ℂ.𝐀
    𝐀¹ = 𝕊ℂ.𝐀¹
    copyto!(𝐀, A)
    
    𝐁  = copy(B)
    
    𝐂  = copy(C)# - initial_guess
    𝐂¹ = similar(𝐂)

    if 𝕊ℂ.pow_capture
        cache_set!(𝕊ℂ.𝐀_pow, 1, A, 𝕊ℂ.pow_transposed)
        cache_set!(𝕊ℂ.𝐁_pow, 1, B, 𝕊ℂ.pow_transposed)
        𝕊ℂ.pow_iters = 1
    end
    iters = max_iter

    for i in 1:max_iter
        # mul_dense!(𝐂B, 𝐂, 𝐁)
        # mul_dense!(𝐂¹, 𝐀, 𝐂B)
        # ℒ.axpy!(1, 𝐂, 𝐂¹)
        𝐂¹ = 𝐀 * 𝐂 * 𝐁 + 𝐂

        if 𝕊ℂ.pow_iters >= i + 1
            cachedA = 𝕊ℂ.𝐀_pow[i + 1]
            cachedB = 𝕊ℂ.𝐁_pow[i + 1]
            if size(𝐀) == size(cachedA) && eltype(𝐀) == eltype(cachedA) && !(cachedA isa AbstractSparseMatrix)
                copyto!(𝐀, cachedA)
            else
                copyto!(𝐀, convert(typeof(𝐀), cachedA))
            end
            if (cachedB isa AbstractSparseMatrix) && size(𝐁) == size(cachedB) && eltype(𝐁) == eltype(cachedB)
                𝐁 = cachedB
            else
                𝐁 = convert(typeof(𝐁), cachedB)
            end
        else
            mul_dense!(𝐀¹,𝐀,𝐀)
            copy!(𝐀,𝐀¹)
            # 𝐀 = 𝐀^2
            # mul_dense!(𝐁¹,𝐁,𝐁)
            # copy!(𝐁,𝐁¹)
            𝐁 = 𝐁^2

            # droptol!(𝐀, eps())
            droptol!(𝐁, eps())

            if 𝕊ℂ.pow_capture
                target_k = i + 1
                cache_set!(𝕊ℂ.𝐀_pow, target_k, 𝐀, 𝕊ℂ.pow_transposed)
                cache_set!(𝕊ℂ.𝐁_pow, target_k, 𝐁, 𝕊ℂ.pow_transposed)
                𝕊ℂ.pow_iters = target_k
            end
        end

        if i % 2 == 0
            𝐂B = 𝕊ℂ.𝐂B
            copyto!(𝐂B, 𝐂¹)
            ℒ.axpy!(-1, 𝐂, 𝐂B)
            normdiff = ℒ.norm(𝐂B)
            if !isfinite(normdiff) || normdiff / max(ℒ.norm(𝐂), ℒ.norm(𝐂¹)) < tol.rtol
            # if isapprox(𝐂¹, 𝐂, rtol = tol)
                iters = i
                break 
            end
        end

        # copy!(𝐂,𝐂¹)
        𝐂 = 𝐂¹
    end

    # 𝐂 += initial_guess

    𝐂B = 𝕊ℂ.𝐂B
    𝐂_tmp = 𝕊ℂ.𝐂_dbl
    mul_dense!(𝐂B, 𝐂, B)
    mul_dense!(𝐂_tmp, A, 𝐂B)
    ℒ.axpy!(1, C, 𝐂_tmp)
    ℒ.axpy!(-1, 𝐂, 𝐂_tmp)
    
    reached_tol = ℒ.norm(𝐂_tmp) / max(ℒ.norm(𝐂), ℒ.norm(C))

    return 𝐂, iters, reached_tol # return info on convergence
end


function solve_sylvester_equation(  A::Union{ℒ.Adjoint{T, Matrix{T}}, DenseMatrix{T}},
                                    B::Union{ℒ.Adjoint{T, Matrix{T}}, DenseMatrix{T}},
                                    C::Union{ℒ.Adjoint{T, Matrix{T}}, DenseMatrix{T}},
                                    ::Val{:doubling},
                                    𝕊ℂ::sylvester_workspace;
                                    initial_guess::AbstractMatrix{<:AbstractFloat} = zeros(0,0),
                                    # timer::TimerOutput = TimerOutput(),
                                    preconditioner::Symbol = :none,
                                    verbose::Bool = false,
                                    max_iter::Int = 50,
                                    tol::SolverTolerances = SolverTolerances())::Tuple{Matrix{T}, Int, T} where T <: AbstractFloat
                                    # see doi:10.1016/j.aml.2009.01.012
    # Ownership: returns workspace-backed dense buffer 𝕊ℂ.𝐂_dbl.
    # @timeit_debug timer "Setup buffers" begin
    
    # guess_provided = true

    # if length(initial_guess) == 0
    #     # guess_provided = false
    #     initial_guess = zero(C)
    # end
    
    # Ensure workspaces are allocated
    n = size(A, 1)
    m = size(B, 2)
    ensure_sylvester_doubling_buffers!(𝕊ℂ, n, m)
    
    # Use workspaces
    𝐀  = 𝕊ℂ.𝐀
    𝐀¹ = 𝕊ℂ.𝐀¹
    𝐁  = 𝕊ℂ.𝐁
    𝐁¹ = 𝕊ℂ.𝐁¹
    𝐂  = 𝕊ℂ.𝐂_dbl
    𝐂¹ = 𝕊ℂ.𝐂¹
    𝐂B = 𝕊ℂ.𝐂B
    
    copyto!(𝐀, A)
    copyto!(𝐁, B)

    if 𝕊ℂ.pow_capture
        if 𝕊ℂ.pow_iters < 1
            cache_set!(𝕊ℂ.𝐀_pow, 1, A, 𝕊ℂ.pow_transposed)
            cache_set!(𝕊ℂ.𝐁_pow, 1, B, 𝕊ℂ.pow_transposed)
            𝕊ℂ.pow_iters = 1
        end
    end

    # 𝐂  = A * initial_guess * B + C - initial_guess
    fill!(𝐂B, 0)
    # mul_dense!(𝐂B, initial_guess, B)
    mul_dense!(𝐂, A, 𝐂B)
    ℒ.axpy!(1, C, 𝐂)
    # ℒ.axpy!(-1, initial_guess, 𝐂)
    iters = max_iter

    # end # timeit_debug

    for i in 1:max_iter
        # @timeit_debug timer "Update C" begin
        mul_dense!(𝐂B, 𝐂, 𝐁)
        mul_dense!(𝐂¹, 𝐀, 𝐂B)
        ℒ.axpy!(1, 𝐂, 𝐂¹)
        # 𝐂¹ = 𝐀 * 𝐂 * 𝐁 + 𝐂
        # end # timeit_debug

        if 𝕊ℂ.pow_iters >= i + 1
            cachedA = 𝕊ℂ.𝐀_pow[i + 1]
            cachedB = 𝕊ℂ.𝐁_pow[i + 1]
            if size(𝐀) == size(cachedA) && eltype(𝐀) == eltype(cachedA) && !(cachedA isa AbstractSparseMatrix)
                copyto!(𝐀, cachedA)
            else
                𝐀 = Matrix{eltype(𝐀)}(cachedA)
                𝕊ℂ.𝐀 = 𝐀
                𝐀¹ = 𝕊ℂ.𝐀¹
            end
            if size(𝐁) == size(cachedB) && eltype(𝐁) == eltype(cachedB) && !(cachedB isa AbstractSparseMatrix)
                copyto!(𝐁, cachedB)
            else
                𝐁 = Matrix{eltype(𝐁)}(cachedB)
                𝕊ℂ.𝐁 = 𝐁
                𝐁¹ = 𝕊ℂ.𝐁¹
            end
        else
            # @timeit_debug timer "Square A" begin
            mul_dense!(𝐀¹,𝐀,𝐀)
            copy!(𝐀,𝐀¹)
            # end # timeit_debug
            # @timeit_debug timer "Square B" begin
            mul_dense!(𝐁¹,𝐁,𝐁)
            copy!(𝐁,𝐁¹)
            # end # timeit_debug
            # 𝐀 = 𝐀^2
            # 𝐁 = 𝐁^2

            if 𝕊ℂ.pow_capture
                target_k = i + 1
                cache_set!(𝕊ℂ.𝐀_pow, target_k, 𝐀, 𝕊ℂ.pow_transposed)
                cache_set!(𝕊ℂ.𝐁_pow, target_k, 𝐁, 𝕊ℂ.pow_transposed)
                𝕊ℂ.pow_iters = target_k
            end
        end

        # droptol!(𝐀, eps())
        # droptol!(𝐁, eps())

        if i % 2 == 0
            copyto!(𝐂B, 𝐂¹)
            ℒ.axpy!(-1, 𝐂, 𝐂B)
            normdiff = ℒ.norm(𝐂B)
            if !isfinite(normdiff) || normdiff / max(ℒ.norm(𝐂), ℒ.norm(𝐂¹)) < tol.rtol
            # if isapprox(𝐂¹, 𝐂, rtol = tol)
                iters = i
                break 
            end
        end

        # @timeit_debug timer "Copy C" begin
        copy!(𝐂,𝐂¹)
        # end # timeit_debug
    end

    # @timeit_debug timer "Finalise" begin
        
    # mul_dense!(𝐂B, 𝐂, 𝐁)
    # mul_dense!(𝐂¹, 𝐀, 𝐂B)
    # ℒ.axpy!(1, 𝐂, 𝐂¹)
    # 𝐂¹ = 𝐀 * 𝐂 * 𝐁 + 𝐂

    # denom = max(ℒ.norm(𝐂), ℒ.norm(𝐂¹))

    # ℒ.axpy!(-1, 𝐂, 𝐂¹)

    # reached_tol = denom == 0 ? 0.0 : ℒ.norm(𝐂¹) / denom

    # ℒ.axpy!(1, initial_guess, 𝐂)

    mul_dense!(𝐂B, 𝐂, B)
    mul_dense!(𝐂¹, A, 𝐂B)
    ℒ.axpy!(1, C, 𝐂¹)
    ℒ.axpy!(-1, 𝐂, 𝐂¹)
    
    reached_tol = ℒ.norm(𝐂¹) / max(ℒ.norm(𝐂), ℒ.norm(C))

    return 𝐂, iters, reached_tol # return info on convergence
end


# Adjoint Sylvester via cached doubling powers.
# Solves: X = A' · X · B' + ∂P  using cached A^(2^k), B^(2^k) (transposed on the fly).





function solve_sylvester_equation(A::DenseMatrix{T},
                                    B::AbstractMatrix{T},
                                    C::DenseMatrix{T},
                                    ::Val{:bicgstab},
                                    𝕊ℂ::sylvester_workspace;
                                    initial_guess::AbstractMatrix{<:AbstractFloat} = zeros(0,0),
                                    # timer::TimerOutput = TimerOutput(),
                                    preconditioner::Symbol = :ilu,
                                    verbose::Bool = false,
                                    tol::SolverTolerances = SolverTolerances())::Tuple{Matrix{T}, Int, T} where T <: AbstractFloat
    # Ownership: returns workspace-backed dense Krylov buffer 𝕊ℂ.𝐗.
    # @timeit_debug timer "Preallocate matrices" begin

    # guess_provided = true

    if length(initial_guess) == 0
        # guess_provided = false
        initial_guess = zero(C)
    end

    # Ensure workspaces are allocated
    n = size(C, 1)
    m = size(C, 2)
    ensure_sylvester_krylov_buffers!(𝕊ℂ, n, m)
    
    𝐂¹ = 𝕊ℂ.𝐂
    tmp̄ = 𝕊ℂ.tmp
    𝐗 = 𝕊ℂ.𝐗 

    # end # timeit_debug  

    mul_dense!(𝐗, initial_guess, B)
    mul_dense!(tmp̄, A, 𝐗)
    ℒ.axpy!(1, C, tmp̄)

    # denom = max(ℒ.norm(𝐗), ℒ.norm(tmp̄))

    ℒ.axpy!(-1, initial_guess, tmp̄)

    copyto!(𝐂¹, tmp̄)

    # println(ℒ.norm(𝐂¹))

    # idxs = findall(abs.(C) .> eps()) # this does not work since the problem is incomplete

    function sylvester!(sol,𝐱)
        # @timeit_debug timer "Copy1" begin
        # @inbounds 𝐗[idxs] = 𝐱
        copyto!(𝐗, 𝐱)
        # end # timeit_debug
        # 𝐗 = @view reshape(𝐱, size(𝐗))
        # @timeit_debug timer "Mul1" begin
        # tmp̄ = A * 𝐗 * B 
        mul_dense!(tmp̄, A, 𝐗)
        # end # timeit_debug
        # @timeit_debug timer "Mul2" begin
        mul_dense!(𝐗, tmp̄, B, -1, 1)
        # ℒ.axpby!(-1, tmp̄, 1, 𝐗)
        # end # timeit_debug
        # @timeit_debug timer "Copy2" begin
        # @inbounds @views copyto!(sol, 𝐗[idxs])
        copyto!(sol, 𝐗)
        # end # timeit_debug
        # sol = @view reshape(𝐗, size(sol))
    end

    # sylvester = LinearOperators.LinearOperator(Float64, length(idxs), length(idxs), true, true, sylvester!)
    sylvester = matrix_free_operator(Float64, length(C), sylvester!)
    
    # unclear if this helps in most cases
    # # ==== Preconditioner Setup ====
    # # Approximate the diagonal of the Sylvester operator J = A ⊗ B - I
    # # For AXB - X, the diagonal can be approximated as diag(A) * diag(B) - 1
    # diag_J_matrix = ℒ.diag(B) * ℒ.diag(A)' .+ 1
    # diag_J_matrix .+= ℒ.norm(C)
    # # println(ℒ.norm(C))
    # diag_J = vec(diag_J_matrix)

    # # # To avoid division by zero, set a minimum threshold
    # # diag_J = max.(abs.(diag_J), 1e-6)

    # # Compute the inverse of the diagonal preconditioner
    # inv_diag_J = 1.0 ./ diag_J

    # # println(length(inv_diag_J))
    # # Define the preconditioner as a LinearOperator
    # function preconditioner!(y, x)
    #     # ℒ.ldiv!(y, 1e4, x)
    #     # mul_dense!(y, inv_diag_J, x)
    #     @. y = inv_diag_J * x
    # end

    # precond = LinearOperators.LinearOperator(Float64, length(C), length(C), true, true, preconditioner!)

    if 𝕊ℂ.krylov.bicgstab.m == 0
        𝕊ℂ.krylov.bicgstab =  BicgstabWorkspace(length(C), length(C), Vector{T})
    end
    preconditioner = :ilu
    # Build ILU right preconditioner for large problems (opt-in)
    N_precond = preconditioner == :ilu ? build_ilu_preconditioner(A, B) : ℒ.I

    Krylov.bicgstab!(   𝕊ℂ.krylov.bicgstab,
                            sylvester, [vec(𝐂¹);], 
                            N = N_precond,
                            ldiv = false,
                            itmax = min(5000,max(500,Int(round(sqrt(length(𝐂¹)*10))))),
                            timemax = 10.0,
                            rtol = tol.rtol, 
                            atol = tol.atol)
    # else
    #     𝐂, info = Krylov.bicgstab(sylvester, [vec(C);], [vec(init);], rtol = tol / 10)
    # end
    # end # timeit_debug

    # @timeit_debug timer "Postprocess" begin

    # # @inbounds 𝕊ℂ.𝐗[idxs] = 𝐂
    copyto!(𝐗, 𝕊ℂ.krylov.bicgstab.x)

    # mul_dense!(tmp̄, A, 𝐗 * B)
    # ℒ.axpy!(1, C, tmp̄)

    # denom = max(ℒ.norm(𝐗), ℒ.norm(tmp̄))

    # ℒ.axpy!(-1, 𝐗, tmp̄)

    # reached_tol = denom == 0 ? 0.0 : ℒ.norm(tmp̄) / denom
    𝐗 += initial_guess # problematic with copyto! above. can't be axpy!

    mul_dense!(tmp̄, 𝐗, B)
    mul_dense!(𝐂¹, A, tmp̄)
    ℒ.axpy!(1, C, 𝐂¹)
    ℒ.axpy!(-1, 𝐗, 𝐂¹)
    
    reached_tol = ℒ.norm(𝐂¹) / max(ℒ.norm(𝐗), ℒ.norm(C))
    # reached_tol = ℒ.norm(A * 𝐗 * B + C - 𝐗) / max(ℒ.norm(𝐗), ℒ.norm(C))

    # end # timeit_debug
    
    if !(typeof(C) <: DenseMatrix)
        𝐗 = choose_matrix_format(𝐗, density_threshold = 1.0)
    end

    # if reached_tol > tol
    #     println("Sylvester: bicgstab $reached_tol")
    # end
    
    # iter = info.niter
    iter = 𝕊ℂ.krylov.bicgstab.stats.niter

    # return 𝕊ℂ.𝐗, iter, reached_tol
    return 𝐗, iter, reached_tol
end


function solve_sylvester_equation(A::DenseMatrix{T},
                                    B::AbstractMatrix{T},
                                    C::DenseMatrix{T},
                                    ::Val{:dqgmres},
                                    𝕊ℂ::sylvester_workspace;
                                    initial_guess::AbstractMatrix{<:AbstractFloat} = zeros(0,0),
                                    # timer::TimerOutput = TimerOutput(),
                                    preconditioner::Symbol = :ilu,
                                    verbose::Bool = false,
                                    tol::SolverTolerances = SolverTolerances())::Tuple{Matrix{T}, Int, T} where T <: AbstractFloat
    # Ownership: returns workspace-backed dense Krylov buffer 𝕊ℂ.𝐗.
    # @timeit_debug timer "Preallocate matrices" begin

    # guess_provided = true

    if length(initial_guess) == 0
        # guess_provided = false
        initial_guess = zero(C)
    end

    # Ensure workspaces are allocated
    n = size(C, 1)
    m = size(C, 2)
    ensure_sylvester_krylov_buffers!(𝕊ℂ, n, m)
    
    𝐂¹ = 𝕊ℂ.𝐂
    tmp̄ = 𝕊ℂ.tmp
    𝐗 = 𝕊ℂ.𝐗 

    # end # timeit_debug  

    mul_dense!(𝐗, initial_guess, B)
    mul_dense!(tmp̄, A, 𝐗)
    ℒ.axpy!(1, C, tmp̄)

    # denom = max(ℒ.norm(𝐗), ℒ.norm(tmp̄))

    ℒ.axpy!(-1, initial_guess, tmp̄)

    copyto!(𝐂¹, tmp̄)

    # println(ℒ.norm(𝐂¹))

    # idxs = findall(abs.(C) .> eps()) # this does not work since the problem is incomplete

    function sylvester!(sol,𝐱)
        # @timeit_debug timer "Copy1" begin
        # @inbounds 𝐗[idxs] = 𝐱
        copyto!(𝐗, 𝐱)
        # end # timeit_debug
        # 𝐗 = @view reshape(𝐱, size(𝐗))
        # @timeit_debug timer "Mul1" begin
        # tmp̄ = A * 𝐗 * B 
        mul_dense!(tmp̄, A, 𝐗)
        # end # timeit_debug
        # @timeit_debug timer "Mul2" begin
        mul_dense!(𝐗, tmp̄, B, -1, 1)
        # ℒ.axpby!(-1, tmp̄, 1, 𝐗)
        # end # timeit_debug
        # @timeit_debug timer "Copy2" begin
        # @inbounds @views copyto!(sol, 𝐗[idxs])
        copyto!(sol, 𝐗)
        # end # timeit_debug
        # sol = @view reshape(𝐗, size(sol))
    end

    # sylvester = LinearOperators.LinearOperator(Float64, length(idxs), length(idxs), true, true, sylvester!)
    sylvester = matrix_free_operator(Float64, length(C), sylvester!)
    
    # unclear if this helps in most cases
    # # ==== Preconditioner Setup ====
    # # Approximate the diagonal of the Sylvester operator J = A ⊗ B - I
    # # For AXB - X, the diagonal can be approximated as diag(A) * diag(B) - 1
    # diag_J_matrix = ℒ.diag(B) * ℒ.diag(A)' .+ 1
    # diag_J_matrix .+= ℒ.norm(C)
    # # println(ℒ.norm(C))
    # diag_J = vec(diag_J_matrix)

    # # # To avoid division by zero, set a minimum threshold
    # # diag_J = max.(abs.(diag_J), 1e-6)

    # # Compute the inverse of the diagonal preconditioner
    # inv_diag_J = 1.0 ./ diag_J

    # # println(length(inv_diag_J))
    # # Define the preconditioner as a LinearOperator
    # function preconditioner!(y, x)
    #     # ℒ.ldiv!(y, 1e4, x)
    #     # mul_dense!(y, inv_diag_J, x)
    #     @. y = inv_diag_J * x
    # end

    # precond = LinearOperators.LinearOperator(Float64, length(C), length(C), true, true, preconditioner!)

    if 𝕊ℂ.krylov.dqgmres.m == 0
        𝕊ℂ.krylov.dqgmres =  DqgmresWorkspace(length(C), length(C), Vector{T})
    end

    # Build ILU right preconditioner for large problems (opt-in)
    N_precond = preconditioner == :ilu ? build_ilu_preconditioner(A, B) : ℒ.I

    Krylov.dqgmres!(𝕊ℂ.krylov.dqgmres,
                        sylvester, [vec(𝐂¹);], 
                        N = N_precond,
                        ldiv = false,
                        itmax = min(5000,max(500,Int(round(sqrt(length(𝐂¹)*10))))),
                        timemax = 10.0,
                        rtol = tol.rtol, 
                        atol = tol.atol)
    # else
    #     𝐂, info = Krylov.dqgmres(sylvester, [vec(C);], [vec(init);], rtol = tol / 10)
    # end
    # end # timeit_debug

    # @timeit_debug timer "Postprocess" begin

    # # @inbounds 𝕊ℂ.𝐗[idxs] = 𝐂
    copyto!(𝐗, 𝕊ℂ.krylov.dqgmres.x)

    # mul_dense!(tmp̄, A, 𝐗 * B)
    # ℒ.axpy!(1, C, tmp̄)

    # denom = max(ℒ.norm(𝐗), ℒ.norm(tmp̄))

    # ℒ.axpy!(-1, 𝐗, tmp̄)

    # reached_tol = denom == 0 ? 0.0 : ℒ.norm(tmp̄) / denom
    𝐗 += initial_guess # problematic with copyto! above. can't be axpy!

    mul_dense!(tmp̄, 𝐗, B)
    mul_dense!(𝐂¹, A, tmp̄)
    ℒ.axpy!(1, C, 𝐂¹)
    ℒ.axpy!(-1, 𝐗, 𝐂¹)
    
    reached_tol = ℒ.norm(𝐂¹) / max(ℒ.norm(𝐗), ℒ.norm(C))
    # reached_tol = ℒ.norm(A * 𝐗 * B + C - 𝐗) / max(ℒ.norm(𝐗), ℒ.norm(C))

    # end # timeit_debug
    
    if !(typeof(C) <: DenseMatrix)
        𝐗 = choose_matrix_format(𝐗, density_threshold = 1.0)
    end

    # if reached_tol > tol
    #     println("Sylvester: dqgmres $reached_tol")
    # end
    
    # iter = info.niter
    iter = 𝕊ℂ.krylov.dqgmres.stats.niter

    # return 𝕊ℂ.𝐗, iter, reached_tol
    return 𝐗, iter, reached_tol
end


function solve_sylvester_equation(A::DenseMatrix{T},
                                    B::AbstractMatrix{T},
                                    C::DenseMatrix{T},
                                    ::Val{:gmres},
                                    𝕊ℂ::sylvester_workspace;
                                    initial_guess::AbstractMatrix{<:AbstractFloat} = zeros(0,0),
                                    # timer::TimerOutput = TimerOutput(),
                                    preconditioner::Symbol = :none,
                                    verbose::Bool = false,
                                    tol::SolverTolerances = SolverTolerances())::Tuple{Matrix{T}, Int, T} where T <: AbstractFloat
    # Ownership: returns workspace-backed dense Krylov buffer 𝕊ℂ.𝐗.
    # @timeit_debug timer "Preallocate matrices" begin

    # guess_provided = true

    if length(initial_guess) == 0
        # guess_provided = false
        initial_guess = zero(C)
    end

    # Ensure workspaces are allocated
    n = size(C, 1)
    m = size(C, 2)
    ensure_sylvester_krylov_buffers!(𝕊ℂ, n, m)
    
    𝐂¹ = 𝕊ℂ.𝐂
    tmp̄ = 𝕊ℂ.tmp
    𝐗 = 𝕊ℂ.𝐗 

    # end # timeit_debug  

    mul_dense!(𝐗, initial_guess, B)
    mul_dense!(tmp̄, A, 𝐗)
    ℒ.axpy!(1, C, tmp̄)

    # denom = max(ℒ.norm(𝐗), ℒ.norm(tmp̄))

    ℒ.axpy!(-1, initial_guess, tmp̄)

    copyto!(𝐂¹, tmp̄)

    # println(ℒ.norm(𝐂¹))

    # idxs = findall(abs.(C) .> eps()) # this does not work since the problem is incomplete

    function sylvester!(sol,𝐱)
        # @timeit_debug timer "Copy1" begin
        # @inbounds 𝐗[idxs] = 𝐱
        copyto!(𝐗, 𝐱)
        # end # timeit_debug
        # 𝐗 = @view reshape(𝐱, size(𝐗))
        # @timeit_debug timer "Mul1" begin
        # tmp̄ = A * 𝐗 * B 
        mul_dense!(tmp̄, A, 𝐗)
        # end # timeit_debug
        # @timeit_debug timer "Mul2" begin
        mul_dense!(𝐗, tmp̄, B, -1, 1)
        # ℒ.axpby!(-1, tmp̄, 1, 𝐗)
        # end # timeit_debug
        # @timeit_debug timer "Copy2" begin
        # @inbounds @views copyto!(sol, 𝐗[idxs])
        copyto!(sol, 𝐗)
        # end # timeit_debug
        # sol = @view reshape(𝐗, size(sol))
    end

    # sylvester = LinearOperators.LinearOperator(Float64, length(idxs), length(idxs), true, true, sylvester!)
    sylvester = matrix_free_operator(Float64, length(C), sylvester!)
    
    # unclear if this helps in most cases
    # # ==== Preconditioner Setup ====
    # # Approximate the diagonal of the Sylvester operator J = A ⊗ B - I
    # # For AXB - X, the diagonal can be approximated as diag(A) * diag(B) - 1
    # diag_J_matrix = ℒ.diag(B) * ℒ.diag(A)' .+ 1
    # diag_J_matrix .+= ℒ.norm(C)
    # # println(ℒ.norm(C))
    # diag_J = vec(diag_J_matrix)

    # # # To avoid division by zero, set a minimum threshold
    # # diag_J = max.(abs.(diag_J), 1e-6)

    # # Compute the inverse of the diagonal preconditioner
    # inv_diag_J = 1.0 ./ diag_J

    # # println(length(inv_diag_J))
    # # Define the preconditioner as a LinearOperator
    # function preconditioner!(y, x)
    #     # ℒ.ldiv!(y, 1e4, x)
    #     # mul_dense!(y, inv_diag_J, x)
    #     @. y = inv_diag_J * x
    # end

    # precond = LinearOperators.LinearOperator(Float64, length(C), length(C), true, true, preconditioner!)

    if 𝕊ℂ.krylov.gmres.m == 0
        𝕊ℂ.krylov.gmres =  GmresWorkspace(length(C), length(C), Vector{T})
    end

    # Build ILU right preconditioner for large problems (opt-in)
    N_precond = preconditioner == :ilu ? build_ilu_preconditioner(A, B) : ℒ.I

    Krylov.gmres!(𝕊ℂ.krylov.gmres,
                        sylvester, [vec(𝐂¹);], 
                        N = N_precond,
                        ldiv = false,
                        itmax = min(5000,max(500,Int(round(sqrt(length(𝐂¹)*10))))),
                        timemax = 10.0,
                        rtol = tol.rtol, 
                        atol = tol.atol)
    # else
    #     𝐂, info = Krylov.gmres(sylvester, [vec(C);], [vec(init);], rtol = tol / 10)
    # end
    # end # timeit_debug

    # @timeit_debug timer "Postprocess" begin

    # # @inbounds 𝕊ℂ.𝐗[idxs] = 𝐂
    copyto!(𝐗, 𝕊ℂ.krylov.gmres.x)

    # mul_dense!(tmp̄, A, 𝐗 * B)
    # ℒ.axpy!(1, C, tmp̄)

    # denom = max(ℒ.norm(𝐗), ℒ.norm(tmp̄))

    # ℒ.axpy!(-1, 𝐗, tmp̄)

    # reached_tol = denom == 0 ? 0.0 : ℒ.norm(tmp̄) / denom
    𝐗 += initial_guess # problematic with copyto! above. can't be axpy!

    mul_dense!(tmp̄, 𝐗, B)
    mul_dense!(𝐂¹, A, tmp̄)
    ℒ.axpy!(1, C, 𝐂¹)
    ℒ.axpy!(-1, 𝐗, 𝐂¹)
    
    reached_tol = ℒ.norm(𝐂¹) / max(ℒ.norm(𝐗), ℒ.norm(C))
    # reached_tol = ℒ.norm(A * 𝐗 * B + C - 𝐗) / max(ℒ.norm(𝐗), ℒ.norm(C))

    # end # timeit_debug
    
    if !(typeof(C) <: DenseMatrix)
        𝐗 = choose_matrix_format(𝐗, density_threshold = 1.0)
    end

    # if reached_tol > tol
    #     println("Sylvester: gmres $reached_tol")
    # end
    
    # iter = info.niter
    iter = 𝕊ℂ.krylov.gmres.stats.niter

    # return 𝕊ℂ.𝐗, iter, reached_tol
    return 𝐗, iter, reached_tol
end


# function solve_sylvester_equation(A::AbstractMatrix{Float64},
#                                     B::AbstractMatrix{Float64},
#                                     C::AbstractMatrix{Float64},
#                                     ::Val{:iterative};
#                                     initial_guess::AbstractMatrix{<:AbstractFloat} = zeros(0,0),
#                                     timer::TimerOutput = TimerOutput(),
#                                     verbose::Bool = false,
#                                     tol::AbstractFloat = 1e-14)
#     # guess_provided = true

#     if length(initial_guess) == 0
#         # guess_provided = false
#         initial_guess = zero(C)
#     end

#     𝐂  = A * initial_guess * B + C - initial_guess
#     𝐂⁰  = copy(𝐂)
#     # 𝐂  = copy(C)
 
#     𝐂¹ = similar(C)
#     𝐂B = similar(C)
    
#     max_iter = 10000
    
#     iters = max_iter

#     for i in 1:max_iter
#         # @timeit_debug timer "Update" begin
#         mul_dense!(𝐂B, 𝐂, B)
#         mul_dense!(𝐂¹, A, 𝐂B)
#         ℒ.axpy!(1, 𝐂⁰, 𝐂¹)
    
#         if i % 10 == 0
#             normdiff = ℒ.norm(𝐂¹ - 𝐂)
#             if !isfinite(normdiff) || normdiff / max(ℒ.norm(𝐂), ℒ.norm(𝐂¹)) < tol
#             # if isapprox(𝐂¹, 𝐂, rtol = tol)
#                 iters = i
#                 break
#             end
#         end
    
#         copyto!(𝐂, 𝐂¹)
#         # end # timeit_debug
#     end

#     # mul_dense!(𝐂B, 𝐂, B)
#     # mul_dense!(𝐂¹, A, 𝐂B)
#     # ℒ.axpy!(1, C, 𝐂¹)

#     # denom = max(ℒ.norm(𝐂), ℒ.norm(𝐂¹))

#     # ℒ.axpy!(-1, 𝐂, 𝐂¹)

#     # reached_tol = denom == 0 ? 0.0 : ℒ.norm(𝐂¹) / denom

#     𝐂 += initial_guess

#     reached_tol = ℒ.norm(A * 𝐂 * B + C - 𝐂) / max(ℒ.norm(𝐂), ℒ.norm(C))

#     # if reached_tol > tol
#     #     println("Sylvester: iterative $reached_tol")
#     # end

#     return 𝐂, iters, reached_tol # return info on convergence
# end


# function solve_sylvester_equation(A::AbstractMatrix{Float64},
#                                     B::AbstractMatrix{Float64},
#                                     C::AbstractMatrix{Float64},
#                                     ::Val{:speedmapping};
#                                     initial_guess::AbstractMatrix{<:AbstractFloat} = zeros(0,0),
#                                     timer::TimerOutput = TimerOutput(),
#                                     verbose::Bool = false,
#                                     tol::AbstractFloat = 1e-14)
#     # guess_provided = true

#     if length(initial_guess) == 0
#         # guess_provided = false
#         initial_guess = zero(C)
#     end

#     𝐂  = A * initial_guess * B + C - initial_guess 
#     # 𝐂 = copy(C)

#     if !(C isa DenseMatrix)
#         C = collect(C)
#     end

#     CB = similar(C)

#     soll = speedmapping(-𝐂; 
#             m! = (X, x) -> begin
#                 mul_dense!(CB, x, B)
#                 mul_dense!(X, A, CB)
#                 ℒ.axpy!(1, 𝐂, X)
#             end, stabilize = false, maps_limit = 10000, tol = tol)

#     𝐂 = soll.minimizer

#     𝐂 += initial_guess

#     reached_tol = ℒ.norm(A * 𝐂 * B + C - 𝐂) / max(ℒ.norm(𝐂), ℒ.norm(C))

#     # if reached_tol > tol
#     #     println("Sylvester: speedmapping $reached_tol")
#     # end

#     return 𝐂, soll.maps, reached_tol
# end


end # @stable
