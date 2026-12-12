@stable default_mode = "disable" begin



function calculate_first_order_solution(∇₁::Matrix{R},
                                        constants::constants,
                                        workspaces::workspaces,
                                        cache::caches;
                                        opts::CalculationOptions = merge_calculation_options(),
                                        use_fastlapack_qr::Bool = true,
                                        use_fastlapack_lu::Bool = true,
                                        initial_guess::AbstractMatrix{R} = zeros(0,0),
                                        parameter_values::AbstractVector{<:Real} = Float64[],
                                        caching::Bool = true)::Tuple{Matrix{R}, Matrix{R}, Bool} where {R <: AbstractFloat}
    # Cache hit: return cached first-order solution if valid for current parameters
    if caching && R === Float64 && !isempty(parameter_values) &&
       cache_valid_for_parameters(cache.valid_for.first_order_solution, parameter_values)
        S₁_cached = cache.first_order_solution_matrix
        qme_cached = cache.qme_solution
        if S₁_cached isa Matrix{R} && !isempty(S₁_cached) && qme_cached isa Matrix{R} && !isempty(qme_cached)
            return S₁_cached, qme_cached, true
        end
    end
    # @timeit_debug timer "Calculate 1st order solution" begin
    # @timeit_debug timer "Preprocessing" begin

    T = constants.post_model_macro
    ensure_first_order_constants!(constants)
    idx_constants = constants.post_complete_parameters

    dynIndex = idx_constants.dyn_index
    reverse_dynamic_order = idx_constants.reverse_dynamic_order
    comb = idx_constants.comb
    future_not_past_and_mixed_in_comb = idx_constants.future_not_past_and_mixed_in_comb
    past_not_future_and_mixed_in_comb = idx_constants.past_not_future_and_mixed_in_comb
    past_not_future_and_mixed_in_present_but_not_only = idx_constants.past_not_future_and_mixed_in_present_but_not_only
    Ir = idx_constants.Ir

    qme_ws = workspaces.first_order

    ensure_first_order_workspace_buffers!(qme_ws, T, length(dynIndex), length(comb))

    ∇₊ = @view ∇₁[:,1:T.nFuture_not_past_and_mixed]
    ∇₀ = qme_ws.∇₀
    copyto!(∇₀, @view(∇₁[:,idx_constants.nabla_zero_cols]))
    ∇₋ = @view ∇₁[:,idx_constants.nabla_minus_cols]
    ∇ₑ = qme_ws.∇ₑ
    copyto!(∇ₑ, @view(∇₁[:,idx_constants.nabla_e_start:end]))
    
    # end # timeit_debug
    # @timeit_debug timer "Invert ∇₀" begin

    A₊ = qme_ws.𝐀₊
    A₀ = qme_ws.𝐀₀
    A₋ = qme_ws.𝐀₋
    ∇₀_present = @view ∇₀[:, T.present_only_idx]
    # Old way (≤v0.1.42):
    #   Q = qr(∇₀[:, present_only_idx])
    #   A₊ = Q' * ∇₊;  A₀ = Q' * ∇₀;  A₋ = Q' * ∇₋
    # Current code reuses QR/ORM workspaces to avoid allocations.
    qr_factors, qr_ws = ensure_first_order_fast_qr_workspace!(qme_ws, ∇₀_present)
    Q = factorize_qr!((use_fastlapack_qr ? Val(:FastLapack) : Val(:Julia)), ∇₀_present, qr_factors, qr_ws)                 # Q = qr(∇₀_present)

    qme_ws.fast_qr_orm_ws_plus, qme_ws.fast_qr_orm_dims_plus = apply_qr_transpose_left!(A₊, ∇₊, Q,           # A₊ = Q' * ∇₊
                                                                                        qme_ws.fast_qr_orm_ws_plus,
                                                                                        qme_ws.fast_qr_orm_dims_plus,
                                                                                        qr_ws;
                                                                                        use_fastlapack_qr = use_fastlapack_qr)
    qme_ws.fast_qr_orm_ws_zero, qme_ws.fast_qr_orm_dims_zero = apply_qr_transpose_left!(A₀, ∇₀, Q,           # A₀ = Q' * ∇₀
                                                                                        qme_ws.fast_qr_orm_ws_zero,
                                                                                        qme_ws.fast_qr_orm_dims_zero,
                                                                                        qr_ws;
                                                                                        use_fastlapack_qr = use_fastlapack_qr)
    qme_ws.fast_qr_orm_ws_minus, qme_ws.fast_qr_orm_dims_minus = apply_qr_transpose_left!(A₋, ∇₋, Q,         # A₋ = Q' * ∇₋
                                                                                           qme_ws.fast_qr_orm_ws_minus,
                                                                                           qme_ws.fast_qr_orm_dims_minus,
                                                                                           qr_ws;
                                                                                           use_fastlapack_qr = use_fastlapack_qr)
    
    # end # timeit_debug
    # @timeit_debug timer "Sort matrices" begin

    Ã₊ = qme_ws.𝐀̃₊
    ℒ.mul!(Ã₊, @view(A₊[dynIndex,:]), @view(Ir[future_not_past_and_mixed_in_comb,:]))  # Ã₊ = A₊[dynIndex,:] * Ir

    Ã₀ = qme_ws.𝐀̃₀
    copyto!(Ã₀, @view(A₀[dynIndex, comb]))

    Ã₋ = qme_ws.𝐀̃₋
    ℒ.mul!(Ã₋, @view(A₋[dynIndex,:]), @view(Ir[past_not_future_and_mixed_in_comb,:]))  # Ã₋ = A₋[dynIndex,:] * Ir

    # end # timeit_debug
    # @timeit_debug timer "Quadratic matrix equation solve" begin

    sol, solved = solve_quadratic_matrix_equation(Ã₊, Ã₀, Ã₋, constants, workspaces, cache;
                                                    initial_guess = initial_guess,
                                                    quadratic_matrix_equation_algorithm = opts.quadratic_matrix_equation_algorithm,
                                                    use_fastlapack_lu = use_fastlapack_lu,
                                                    tol = opts.tol.first_order.qme,
                                                    verbose = opts.verbose,
                                                    caching = caching)

    if !solved
        if opts.verbose println("Quadratic matrix equation solution failed.") end
        return fill(R(NaN), T.nVars, T.nPast_not_future_and_mixed + T.nExo), sol, false
    end

    # Detect unit roots from QME solution eigenvalues when the Schur QME path
    # did not already set the flag (e.g. doubling solver was used).
    if caching && !cache.has_unit_roots
        detect_unit_roots_from_solution!(cache, sol)
    end

    # end # timeit_debug
    # @timeit_debug timer "Postprocessing" begin
    # @timeit_debug timer "Setup matrices" begin

    sol_compact = @view sol[reverse_dynamic_order, past_not_future_and_mixed_in_comb]

    n_dyn = length(reverse_dynamic_order)
    𝐃 = @view sol[@view(reverse_dynamic_order[n_dyn - T.nFuture_not_past_and_mixed + 1:n_dyn]), past_not_future_and_mixed_in_comb]

    L = @view sol[past_not_future_and_mixed_in_present_but_not_only, past_not_future_and_mixed_in_comb]

    Ā₀ᵤ = qme_ws.𝐀̄₀ᵤ
    copyto!(Ā₀ᵤ, @view(A₀[1:T.nPresent_only, T.present_only_idx]))

    A₊ᵤ = qme_ws.𝐀₊ᵤ
    copyto!(A₊ᵤ, @view(A₊[1:T.nPresent_only,:]))

    Ã₀ᵤ = qme_ws.𝐀̃₀ᵤ
    copyto!(Ã₀ᵤ, @view(A₀[1:T.nPresent_only, T.present_but_not_only_idx]))

    A₋ᵤ = qme_ws.𝐀₋ᵤ
    copyto!(A₋ᵤ, @view(A₋[1:T.nPresent_only,:]))

    # end # timeit_debug
    # @timeit_debug timer "Invert Ā₀ᵤ" begin

    qme_ws.fast_lu_ws_a0u, qme_ws.fast_lu_dims_a0u, solved_Ā₀ᵤ, Ā̂₀ᵤ = factorize_lu!((use_fastlapack_lu ? Val(:FastLapack) : Val(:Julia)), Ā₀ᵤ,
                                                                                       qme_ws.fast_lu_ws_a0u,
                                                                                       qme_ws.fast_lu_dims_a0u)

    if !solved_Ā₀ᵤ
        if opts.verbose println("Factorisation of Ā₀ᵤ failed") end
        return fill(R(NaN), T.nVars, T.nPast_not_future_and_mixed + T.nExo), sol, false
    end

    # Old way (≤v0.1.42): A₋ᵤ = -(Ā₀ᵤ \ (A₊ᵤ * D * L + Ã₀ᵤ * sol + A₋ᵤ))
    if T.nPresent_only > 0
        ℒ.mul!(A₋ᵤ, Ã₀ᵤ, @view(sol[:,past_not_future_and_mixed_in_comb]), 1, 1)  # A₋ᵤ = A₋ᵤ + Ã₀ᵤ * sol
        nₚ₋ = qme_ws.𝐧ₚ₋
        ℒ.mul!(nₚ₋, A₊ᵤ, 𝐃)                                                    # nₚ₋ = A₊ᵤ * D
        ℒ.mul!(A₋ᵤ, nₚ₋, L, 1, 1)                                                # A₋ᵤ = A₋ᵤ + nₚ₋ * L
        solve_lu_left!(Ā₀ᵤ, A₋ᵤ, qme_ws.fast_lu_ws_a0u, Ā̂₀ᵤ;                 # A₋ᵤ = Ā₀ᵤ \ A₋ᵤ
                       use_fastlapack_lu = use_fastlapack_lu)
        ℒ.rmul!(A₋ᵤ, -1)                                                       # A₋ᵤ = -A₋ᵤ
    end

    A = qme_ws.𝐀
    # Old way (≤v0.1.42): A = vcat(A₋ᵤ, sol_compact)[reorder, :]
    # Expanded loop below writes into preallocated A without temporary concatenation.
    n_cols = size(A, 2)
    
    for i in 1:T.nVars
        src = T.reorder[i]
        if src <= T.nPresent_only
            for j in 1:n_cols
                @inbounds A[i, j] = A₋ᵤ[src, j]
            end
        else
            src_idx = src - T.nPresent_only
            for j in 1:n_cols
                @inbounds A[i, j] = sol_compact[src_idx, j]
            end
        end
    end

    # end # timeit_debug
    # end # timeit_debug
    # @timeit_debug timer "Exogenous part solution" begin

    M = qme_ws.𝐌
    # Old way (≤v0.1.42):
    #   M = A[future_idx, :] * expand_past
    #   ∇₀ = ∇₊ * M + ∇₀
    ℒ.mul!(M, @view(A[T.future_not_past_and_mixed_idx,:]), idx_constants.expand_past)  # M = A[future_idx,:] * expand_past

    ℒ.mul!(∇₀, @view(∇₁[:,1:T.nFuture_not_past_and_mixed]), M, 1, 1)                 # ∇₀ = ∇₊ * M + ∇₀

    # Old way (≤v0.1.42): C = lu(∇₀)
    qme_ws.fast_lu_ws_nabla0, qme_ws.fast_lu_dims_nabla0, solved_∇₀, C = factorize_lu!((use_fastlapack_lu ? Val(:FastLapack) : Val(:Julia)), ∇₀,
                                                                                         qme_ws.fast_lu_ws_nabla0,
                                                                                         qme_ws.fast_lu_dims_nabla0)

    if !solved_∇₀
        if opts.verbose println("Factorisation of ∇₀ failed") end
        return fill(R(NaN), T.nVars, T.nPast_not_future_and_mixed + T.nExo), sol, false
    end

    # Old way (≤v0.1.42): ∇ₑ = -(∇₀ \ ∇ₑ)
    solve_lu_left!(∇₀, ∇ₑ, qme_ws.fast_lu_ws_nabla0, C;                                # ∇ₑ = ∇₀ \ ∇ₑ
                   use_fastlapack_lu = use_fastlapack_lu)
    ℒ.rmul!(∇ₑ, -1)

    # end # timeit_debug
    # end # timeit_debug

    n_rows = size(A, 1)
    n_cols_A = size(A, 2)
    n_cols_ϵ = size(∇ₑ, 2)
    total_cols = n_cols_A + n_cols_ϵ

    S₁ = if caching
        S₁_existing = cache.first_order_solution_matrix
        if S₁_existing isa Matrix{R} && size(S₁_existing) == (n_rows, total_cols)
            copyto!(@view(S₁_existing[:, 1:n_cols_A]), A)
            copyto!(@view(S₁_existing[:, n_cols_A+1:total_cols]), ∇ₑ)
            S₁_existing
        else
            S₁_tmp = hcat(A, ∇ₑ)
            cache.first_order_solution_matrix = S₁_tmp
            S₁_tmp
        end
    else
        hcat(A, ∇ₑ)
    end

    # Stamp cache validity for current parameters
    if caching && !isempty(parameter_values)
        cache.valid_for.first_order_solution = Float64.(primal.(parameter_values))
    end

    return S₁, sol, true
end


@unstable function calculate_second_order_solution(∇₁::AbstractMatrix{S}, #first order derivatives
                                            ∇₂::SparseMatrixCSC{S}, #second order derivatives
                                            𝑺₁::AbstractMatrix{S},#first order solution
                                            constants::constants,
                                            workspaces::workspaces,
                                            cache::caches;
                                            initial_guess::AbstractMatrix{R} = zeros(0,0),
                                            opts::CalculationOptions = merge_calculation_options(),
                                            parameter_values::AbstractVector{<:Real} = Float64[],
                                            caching::Bool = true)::Union{Tuple{Matrix{S}, Bool}, Tuple{SparseMatrixCSC{S, Int}, Bool}} where {R <: Real, S <: Real}
    # Always make sure the higher-order workspace matches the current eltype
    # before any cache short-circuit, so downstream consumers (e.g. rrules that
    # grab buffers from the workspace) never see a stale eltype after a previous
    # call with a different eltype (e.g. ForwardDiff.Dual).
    if !(eltype(workspaces.second_order.Ŝ) == S)
        workspaces.second_order = Higher_order_workspace(S)
    end
    # Cache hit: return cached second-order solution if valid for current parameters
    if caching && S === Float64 && !isempty(parameter_values) &&
       cache_valid_for_parameters(cache.valid_for.second_order_solution, parameter_values)
        cached = cache.second_order_solution
        if cached isa Matrix{S} && !isempty(cached)
            return cached, true
        end
    end
    ℂ = workspaces.second_order
    M₂ = constants.second_order
    T = constants.post_model_macro
    # @timeit_debug timer "Calculate second order solution" begin

    # inspired by Levintal

    # Indices and number of variables
    i₊ = T.future_not_past_and_mixed_idx;
    i₋ = T.past_not_future_and_mixed_idx;

    n₋ = T.nPast_not_future_and_mixed
    n₊ = T.nFuture_not_past_and_mixed
    nₑ = T.nExo;
    n  = T.nVars
    nₑ₋ = n₋ + 1 + nₑ

    ensure_higher_order_solution_buffers!(ℂ, n, nₑ₋)

    initial_guess_sylv = if length(initial_guess) == 0
        zeros(S, 0, 0)
    elseif eltype(initial_guess) <: AbstractFloat
        initial_guess isa Matrix{S} ? initial_guess : Matrix{S}(initial_guess)
    else
        zeros(S, 0, 0)
    end

    # @timeit_debug timer "Setup matrices" begin

    # 1st order solution
    𝐒₁ = ℂ.𝐒₁::Matrix{S}
    copyto!(@view(𝐒₁[:,1:n₋]), @view(𝑺₁[:,1:n₋]))
    fill!(@view(𝐒₁[:,n₋+1]), zero(S))
    copyto!(@view(𝐒₁[:,n₋+2:end]), @view(𝑺₁[:,n₋+1:end]))
    # droptol!(𝐒₁,tol)
    
    𝐒₁₋╱𝟏ₑ = ℂ.𝐒₁₋╱𝟏ₑ::Matrix{S}
    copyto!(@view(𝐒₁₋╱𝟏ₑ[1:n₋,:]), @view(𝐒₁[i₋,:]))
    fill!(@view(𝐒₁₋╱𝟏ₑ[n₋+1:end,:]), zero(S))
    @inbounds 𝐒₁₋╱𝟏ₑ[n₋+1,n₋+1] = one(S)
    # droptol!(𝐒₁₋╱𝟏ₑ,tol)
    𝐒₁₋╱𝟏ₑ = choose_matrix_format(𝐒₁₋╱𝟏ₑ, density_threshold = 1.0)

    ⎸𝐒₁𝐒₁₋╱𝟏ₑ⎹╱𝐒₁╱𝟏ₑ₋ = @views [(𝐒₁ * 𝐒₁₋╱𝟏ₑ)[i₊,:]
                                𝐒₁
                                ℒ.I(nₑ₋)[[range(1,n₋)...,n₋ + 1 .+ range(1,nₑ)...],:]] #|> sparse
    # droptol!(⎸𝐒₁𝐒₁₋╱𝟏ₑ⎹╱𝐒₁╱𝟏ₑ₋,tol)

    𝐒₁₊╱𝟎 = @views [𝐒₁[i₊,:]
                    zeros(n₋ + n + nₑ, nₑ₋)]# |> sparse
    # droptol!(⎸𝐒₁𝐒₁₋╱𝟏ₑ⎹╱𝐒₁╱𝟏ₑ₋,tol)

    ∇₁₊𝐒₁➕∇₁₀ = collect(@views -∇₁[:,1:n₊] * 𝐒₁[i₊,1:n₋] * M₂.𝐈ₙ₋ - ∇₁[:,range(1,n) .+ n₊])

    # end # timeit_debug

    # @timeit_debug timer "Invert matrix" begin

    qme_ws = workspaces.first_order

    lu_handle = nothing
    ∇₁₊𝐒₁➕∇₁₀lu = nothing

    if S === Float64
        qme_ws.fast_lu_ws_nabla0, qme_ws.fast_lu_dims_nabla0, solved_∇lu, lu_handle =
            factorize_lu!(Val(:FastLapack), ∇₁₊𝐒₁➕∇₁₀, qme_ws.fast_lu_ws_nabla0, qme_ws.fast_lu_dims_nabla0)

        if !solved_∇lu
            if opts.verbose println("Second order solution: inversion failed") end
            return ∇₁₊𝐒₁➕∇₁₀, false
        end
    else
        ∇₁₊𝐒₁➕∇₁₀lu = ℒ.lu(∇₁₊𝐒₁➕∇₁₀, check = false)

        if !ℒ.issuccess(∇₁₊𝐒₁➕∇₁₀lu)
            if opts.verbose println("Second order solution: inversion failed") end
            return ∇₁₊𝐒₁➕∇₁₀, false
        end
    end

    # spinv = inv(∇₁₊𝐒₁➕∇₁₀)
    # spinv = choose_matrix_format(spinv)

    # end # timeit_debug
    # @timeit_debug timer "Setup second order matrices" begin
    # @timeit_debug timer "A" begin

    ∇₁₊ = @views ∇₁[:,1:n₊] * M₂.𝐈ₙ₊

    if S === Float64
        A = ∇₁₊
        solve_lu_left!(∇₁₊𝐒₁➕∇₁₀, A, qme_ws.fast_lu_ws_nabla0, lu_handle) # A = ∇₁₊𝐒₁➕∇₁₀ \ ∇₁₊
    else
        A = ∇₁₊𝐒₁➕∇₁₀lu \ ∇₁₊
    end
    
    # end # timeit_debug
    # @timeit_debug timer "C" begin

    # Build first forcing term directly in compressed Hessian space:
    #   ∇₂ * compressed_kron²(⎸𝐒₁𝐒₁₋╱𝟏ₑ⎹╱𝐒₁╱𝟏ₑ₋)
    # This skips explicit right-compression by M₂.𝐂₂ for this term.
    term1 = if S === Float64
        # Dense, equation by equation (see second_order_schur.jl).
        second_order_hessian_forcing(∇₂, ⎸𝐒₁𝐒₁₋╱𝟏ₑ⎹╱𝐒₁╱𝟏ₑ₋)
    else
        kron_compressed = compressed_kron²(⎸𝐒₁𝐒₁₋╱𝟏ₑ⎹╱𝐒₁╱𝟏ₑ₋,
                                            rowmask = M₂.∇₂_nonempty_col_as_kron_rowmask,
                                            sparse_preallocation = ℂ.tmp_sparse_prealloc2)
        ∇₂ * kron_compressed
    end

    # Build second forcing term in compressed Hessian space with extra pruning.
    # We only keep compressed-kron columns that can survive right multiplication by σc₂.
    kron_sigma_compressed = compressed_kron²(𝐒₁₊╱𝟎,
                                            rowmask = M₂.∇₂_nonempty_col_as_kron_rowmask,
                                            colmask = M₂.𝛔𝐂₂_nonempty_row_as_kron_colmask,
                                            sparse_preallocation = ℂ.tmp_sparse_prealloc3)

    term2 = (∇₂ * kron_sigma_compressed) * M₂.𝛔c₂

    ∇₂⎸k⎸𝐒₁𝐒₁₋╱𝟏ₑ⎹╱𝐒₁╱𝟏ₑ₋➕𝛔k𝐒₁₊╱𝟎⎹ = term1 + term2

    if S === Float64
        C = collect(∇₂⎸k⎸𝐒₁𝐒₁₋╱𝟏ₑ⎹╱𝐒₁╱𝟏ₑ₋➕𝛔k𝐒₁₊╱𝟎⎹)
        solve_lu_left!(∇₁₊𝐒₁➕∇₁₀, C, qme_ws.fast_lu_ws_nabla0, lu_handle)
    else
        C = ∇₁₊𝐒₁➕∇₁₀lu \ ∇₂⎸k⎸𝐒₁𝐒₁₋╱𝟏ₑ⎹╱𝐒₁╱𝟏ₑ₋➕𝛔k𝐒₁₊╱𝟎⎹
    end

    # end # timeit_debug
    # @timeit_debug timer "B" begin

    # State-block Schur path (see second_order_schur.jl): solves only the
    # forward-looking block and never forms B.
    solved = false
    𝐒₂ = C
    if S === Float64 && opts.sylvester_algorithm² ∈ STRUCTURED_STEIN_ALGORITHMS && n₋ > 0
        𝐒₂, solved, _ = second_order_schur_solve(Matrix{Float64}(A[:, i₊]), 𝐒₁₋╱𝟏ₑ, C, i₊, n₋, nₑ,
                                                tol = opts.tol.second_order.sylvester.acceptance_tol,
                                                stein_algorithm = opts.sylvester_algorithm²)
        if opts.verbose println("Second order solution: structured solve ($(opts.sylvester_algorithm²)) - solved: $solved") end
    elseif opts.sylvester_algorithm² ∈ STRUCTURED_STEIN_ALGORITHMS && n₋ > 0
        # AD numbers (ForwardDiff.Dual): Schur solve for the values and each partial
        𝐒₂, solved = schur_perturbation_solve_dual(Val(2), A[:, i₊], 𝐒₁₋╱𝟏ₑ, C, i₊, n₋, nₑ,
                                                    tol = opts.tol.second_order.sylvester.acceptance_tol,
                                                    stein_algorithm = opts.sylvester_algorithm²)
    end

    if !solved
        # 𝐒₁₋╱𝟏ₑ = choose_matrix_format(𝐒₁₋╱𝟏ₑ, density_threshold = 0.0)
        𝐒₁₋╱𝟏ₑ = choose_matrix_format(𝐒₁₋╱𝟏ₑ, density_threshold = 0.0)
        B = compressed_kron²(𝐒₁₋╱𝟏ₑ, sparse_preallocation = ℂ.tmp_sparse_prealloc1) + M₂.𝛔c₂

        # end # timeit_debug
        # end # timeit_debug
        # @timeit_debug timer "Solve sylvester equation" begin

        𝐒₂, solved = solve_sylvester_equation(A, B, C, ℂ.sylvester_workspace,
                                                initial_guess = initial_guess_sylv,
                                                sylvester_algorithm = opts.sylvester_algorithm²,
                                                preconditioner = opts.sylvester_preconditioner,
                                                tol = opts.tol.second_order.sylvester,
                                                verbose = opts.verbose)
    end

    # end # timeit_debug
    # # @timeit_debug timer "Refine sylvester equation" begin

    # # if !solved && !(sylvester_algorithm == :doubling)
    # #     𝐒₂, solved = solve_sylvester_equation(A, B, C, 
    # #                                             # init = 𝐒₂, 
    # #                                             # sylvester_algorithm = :gmres, 
    # #                                             initial_guess = initial_guess,
    # #                                             sylvester_algorithm = :doubling, 
    # #                                             verbose = verbose, 
    # #                                             # tol = tol, 
    # #                                             timer = timer)
    # # end

    # # end # timeit_debug
    # @timeit_debug timer "Post-process" begin

    # 𝐒₂ *= M₂.𝐔₂

    𝐒₂ = choose_matrix_format(𝐒₂, multithreaded = false)

    # end # timeit_debug
    # end # timeit_debug

    if solved && caching && S === Float64
        if 𝐒₂ isa Matrix{S} && cache.second_order_solution isa Matrix{S} && size(cache.second_order_solution) == size(𝐒₂)
            copyto!(cache.second_order_solution, 𝐒₂)
        elseif 𝐒₂ isa SparseMatrixCSC{S, Int} && cache.second_order_solution isa SparseMatrixCSC{S, Int} &&
               size(cache.second_order_solution) == size(𝐒₂) &&
               cache.second_order_solution.colptr == 𝐒₂.colptr &&
               cache.second_order_solution.rowval == 𝐒₂.rowval
            copyto!(cache.second_order_solution.nzval, 𝐒₂.nzval)
        else
            cache.second_order_solution = copy(𝐒₂)
        end
        if !isempty(parameter_values)
            cache.valid_for.second_order_solution = Float64.(primal.(parameter_values))
            cache.valid_for.pruned_second_order_solution = Float64[]
        end
    end

    return 𝐒₂, solved
end


@unstable function calculate_third_order_solution(∇₁::AbstractMatrix{S}, #first order derivatives
                                            ∇₂::SparseMatrixCSC{S}, #second order derivatives
                                            ∇₃::SparseMatrixCSC{S}, #third order derivatives
                                            𝑺₁::AbstractMatrix{S}, #first order solution
                                            𝐒₂::AbstractMatrix{S}, #second order solution (compressed)
                                            constants::constants,
                                            workspaces::workspaces,
                                            cache::caches;
                                            initial_guess::AbstractMatrix{R} = zeros(0,0),
                                            opts::CalculationOptions = merge_calculation_options(),
                                            parameter_values::AbstractVector{<:Real} = Float64[],
                                            caching::Bool = true)::Union{Tuple{Matrix{S}, Bool}, Tuple{SparseMatrixCSC{S, Int}, Bool}}  where {S <: Real,R <: Real}
    # Always make sure the higher-order workspace matches the current eltype
    # before any cache short-circuit, so downstream consumers (e.g. rrules that
    # grab buffers from the workspace) never see a stale eltype after a previous
    # call with a different eltype (e.g. ForwardDiff.Dual).
    if !(eltype(workspaces.third_order.Ŝ) == S)
        workspaces.third_order = Higher_order_workspace(S)
    end
    # Cache hit: return cached third-order solution if valid for current parameters
    if caching && S === Float64 && !isempty(parameter_values) &&
       cache_valid_for_parameters(cache.valid_for.third_order_solution, parameter_values)
        cached = cache.third_order_solution
        if cached isa Matrix{S} && !isempty(cached)
            return cached, true
        end
    end
    ℂ = workspaces.third_order
    M₂ = constants.second_order
    M₃ = constants.third_order
    T = constants.post_model_macro
    # @timeit_debug timer "Calculate third order solution" begin

    # Expand compressed hessian to full space
    ∇₂ = ∇₂ * M₂.𝐔∇₂

    # Expand compressed second-order solution to full space
    𝐒₂ = (sparse(𝐒₂) * M₂.𝐔₂)::SparseMatrixCSC{S, Int}  # was: dense_to_sparse

    # inspired by Levintal

    # Indices and number of variables
    i₊ = T.future_not_past_and_mixed_idx;
    i₋ = T.past_not_future_and_mixed_idx;

    n₋ = T.nPast_not_future_and_mixed
    n₊ = T.nFuture_not_past_and_mixed
    nₑ = T.nExo;
    n = T.nVars
    nₑ₋ = n₋ + 1 + nₑ

    ensure_higher_order_solution_buffers!(ℂ, n, nₑ₋)

    initial_guess_sylv = if length(initial_guess) == 0
        zeros(S, 0, 0)
    elseif eltype(initial_guess) <: AbstractFloat
        initial_guess isa Matrix{S} ? initial_guess : Matrix{S}(initial_guess)
    else
        zeros(S, 0, 0)
    end

    # @timeit_debug timer "Setup matrices" begin

    # 1st order solution
    𝐒₁ = ℂ.𝐒₁::Matrix{S}
    copyto!(@view(𝐒₁[:,1:n₋]), @view(𝑺₁[:,1:n₋]))
    fill!(@view(𝐒₁[:,n₋+1]), zero(S))
    copyto!(@view(𝐒₁[:,n₋+2:end]), @view(𝑺₁[:,n₋+1:end]))
    
    𝐒₁₋╱𝟏ₑ = ℂ.𝐒₁₋╱𝟏ₑ::Matrix{S}
    copyto!(@view(𝐒₁₋╱𝟏ₑ[1:n₋,:]), @view(𝐒₁[i₋,:]))
    fill!(@view(𝐒₁₋╱𝟏ₑ[n₋+1:end,:]), zero(S))
    @inbounds 𝐒₁₋╱𝟏ₑ[n₋+1,n₋+1] = one(S)

    𝐒₁₋╱𝟏ₑ = choose_matrix_format(𝐒₁₋╱𝟏ₑ, density_threshold = 1.0, min_length = 10, tol = opts.tol.third_order.droptol)

    ⎸𝐒₁𝐒₁₋╱𝟏ₑ⎹╱𝐒₁╱𝟏ₑ₋ = @views [(𝐒₁ * 𝐒₁₋╱𝟏ₑ)[i₊,:]
                                𝐒₁
                                ℒ.I(nₑ₋)[[range(1,n₋)...,n₋ + 1 .+ range(1,nₑ)...],:]] #|> sparse

    𝐒₁₊╱𝟎 = @views [𝐒₁[i₊,:]
                    zeros(n₋ + n + nₑ, nₑ₋)]# |> sparse
    𝐒₁₊╱𝟎 = choose_matrix_format(𝐒₁₊╱𝟎, density_threshold = 1.0, min_length = 10, tol = opts.tol.third_order.droptol)

    ∇₁₊𝐒₁➕∇₁₀ = collect(@views -∇₁[:,1:n₊] * 𝐒₁[i₊,1:n₋] * ℒ.I(n)[i₋,:] - ∇₁[:,range(1,n) .+ n₊])

    # end # timeit_debug
    # @timeit_debug timer "Invert matrix" begin

    qme_ws = workspaces.first_order

    lu_handle = nothing
    ∇₁₊𝐒₁➕∇₁₀lu = nothing

    if S === Float64
        qme_ws.fast_lu_ws_nabla0, qme_ws.fast_lu_dims_nabla0, solved_∇lu, lu_handle =
            factorize_lu!(Val(:FastLapack), ∇₁₊𝐒₁➕∇₁₀, qme_ws.fast_lu_ws_nabla0, qme_ws.fast_lu_dims_nabla0)

        if !solved_∇lu
            if opts.verbose println("Second order solution: inversion failed") end
            return (∇₁₊𝐒₁➕∇₁₀, false)
        end
    else
        ∇₁₊𝐒₁➕∇₁₀lu = ℒ.lu(∇₁₊𝐒₁➕∇₁₀, check = false)

        if !ℒ.issuccess(∇₁₊𝐒₁➕∇₁₀lu)
            if opts.verbose println("Second order solution: inversion failed") end
            return (∇₁₊𝐒₁➕∇₁₀, false)
        end
    end

    # spinv = inv(∇₁₊𝐒₁➕∇₁₀)
    # spinv = choose_matrix_format(spinv)

    # end # timeit_debug

    ∇₁₊ = @views ∇₁[:,1:n₊] * M₂.𝐈ₙ₊

    if S === Float64
        A = copy(∇₁₊) # solve in-place into a buffer; ∇₁₊ is reused later
        solve_lu_left!(∇₁₊𝐒₁➕∇₁₀, A, qme_ws.fast_lu_ws_nabla0, lu_handle)
    else
        A = ∇₁₊𝐒₁➕∇₁₀lu \ ∇₁₊
    end

    # @timeit_debug timer "Setup B" begin
    # @timeit_debug timer "Add tmpkron" begin

    # tmpkron = ℒ.kron(𝐒₁₋╱𝟏ₑ, M₂.𝛔)
    # B = tmpkron + M₃.𝐏₁ₗ̄ * tmpkron * M₃.𝐏₁ᵣ̃ + M₃.𝐏₂ₗ̄ * tmpkron * M₃.𝐏₂ᵣ̃
    # B *= M₃.𝐂₃
    # B = choose_matrix_format(M₃.𝐔₃ * B, tol = opts.tol.third_order.droptol, multithreaded = false)
        # println("size(𝐒₁₋╱𝟏ₑ) = ",size(𝐒₁₋╱𝟏ₑ))
    𝐒₁₋╱𝟏ₑ_for_B = 𝐒₁₋╱𝟏ₑ
    build_B₃() = compressed_permuted_mixed_kron(𝐒₁₋╱𝟏ₑ_for_B, M₂.𝛔,
                                       sparse_preallocation = ℂ.tmp_sparse_prealloc7) +
                 compressed_kron³(𝐒₁₋╱𝟏ₑ_for_B, tol = opts.tol.third_order.droptol, sparse_preallocation = ℂ.tmp_sparse_prealloc1)
    # println("size(B) = ",size(B))
    # end # timeit_debug
    # @timeit_debug timer "3rd Kronecker power" begin
    # B += mat_mult_kron(M₃.𝐔₃, collect(𝐒₁₋╱𝟏ₑ), collect(ℒ.kron(𝐒₁₋╱𝟏ₑ, 𝐒₁₋╱𝟏ₑ)), M₃.𝐂₃) # slower than direct compression


    # end # timeit_debug
    # end # timeit_debug
    # @timeit_debug timer "Setup C" begin
    # @timeit_debug timer "Initialise smaller matrices" begin

    # 𝐒₂[i₊, :] * kron(𝐒₁₋╱𝟏ₑ, 𝐒₁₋╱𝟏ₑ) without forming the Kronecker product
    # Second derivatives of the arguments, only on packed pairs (y ≥ z):
    # [𝐒₂₊ (s ⊗ s) + 𝐒₁₊ 𝐒₂₋ ; 𝐒₂ ; 0] (rows: leads, present, lags, shocks)
    pair_cols = packed_pair_columns(nₑ₋)
    𝐒₁₋╱𝟏ₑᵈ = Matrix(𝐒₁₋╱𝟏ₑ)
    𝐒₂₊k𝐒₁₋╱𝟏ₑ = kron_right(Matrix(𝐒₂[i₊, :]), 𝐒₁₋╱𝟏ₑᵈ, 𝐒₁₋╱𝟏ₑᵈ)
    ⎸𝐒₂k𝐒₁₋╱𝟏ₑ➕𝐒₁𝐒₂₋⎹╱𝐒₂╱𝟎ᵖ = zeros(S, n₊ + n + n₋ + nₑ, length(pair_cols))
    ⎸𝐒₂k𝐒₁₋╱𝟏ₑ➕𝐒₁𝐒₂₋⎹╱𝐒₂╱𝟎ᵖ[1:n₊, :] = 𝐒₂₊k𝐒₁₋╱𝟏ₑ[:, pair_cols] + 𝐒₁[i₊, 1:n₋] * Matrix(𝐒₂[i₋, pair_cols])
    ⎸𝐒₂k𝐒₁₋╱𝟏ₑ➕𝐒₁𝐒₂₋⎹╱𝐒₂╱𝟎ᵖ[n₊ + 1:n₊ + n, :] = Matrix(𝐒₂[:, pair_cols])
    𝐒₂₊k𝐒₁₋╱𝟏ₑ = nothing
        
    𝐒₂₊╱𝟎 = [𝐒₂[i₊,:]
            spzeros(S, n₋ + n + nₑ, nₑ₋^2)]

    aux = M₃.𝐒𝐏 * ⎸𝐒₁𝐒₁₋╱𝟏ₑ⎹╱𝐒₁╱𝟏ₑ₋
    # aux = choose_matrix_format(aux, density_threshold = 1.0, min_length = 10)

    # end # timeit_debug
    # @timeit_debug timer "∇₃" begin   

    # if length(ℂ.tmpkron0) > 0 && eltype(ℂ.tmpkron0) == S
    #     ℒ.kron!(ℂ.tmpkron0, 𝐒₁₊╱𝟎, 𝐒₁₊╱𝟎)
    # else
    #     ℂ.tmpkron0 = ℒ.kron(𝐒₁₊╱𝟎, 𝐒₁₊╱𝟎)
    # end
    
    # if length(ℂ.tmpkron22) > 0 && eltype(ℂ.tmpkron22) == S
    #     ℒ.kron!(ℂ.tmpkron22, ⎸𝐒₁𝐒₁₋╱𝟏ₑ⎹╱𝐒₁╱𝟏ₑ₋, ℂ.tmpkron0 * M₂.𝛔)
    # else
    #     ℂ.tmpkron22 = ℒ.kron(⎸𝐒₁𝐒₁₋╱𝟏ₑ⎹╱𝐒₁╱𝟏ₑ₋, ℂ.tmpkron0 * M₂.𝛔)
    # end

    # # tmpkron = ℒ.kron(⎸𝐒₁𝐒₁₋╱𝟏ₑ⎹╱𝐒₁╱𝟏ₑ₋, ℒ.kron(𝐒₁₊╱𝟎, 𝐒₁₊╱𝟎) * M₂.𝛔)

    # 𝐔∇₃ = ∇₃ * M₃.𝐔∇₃

    # 𝐗₃ = 𝐔∇₃ * ℂ.tmpkron22 + 𝐔∇₃ * M₃.𝐏₁ₗ̂ * ℂ.tmpkron22 * M₃.𝐏₁ᵣ̃ + 𝐔∇₃ * M₃.𝐏₂ₗ̂ * ℂ.tmpkron22 * M₃.𝐏₂ᵣ̃

    # end # timeit_debug
    # @timeit_debug timer "∇₂ & ∇₁₊" begin

    𝐒₂₊╱𝟎 = choose_matrix_format(𝐒₂₊╱𝟎, density_threshold = 1.0, min_length = 10, tol = opts.tol.third_order.droptol)

    ∇₁₊ = choose_matrix_format(∇₁₊, density_threshold = 1.0, min_length = 10, tol = opts.tol.third_order.droptol)

    𝐒₂₋╱𝟎 = [𝐒₂[i₋,:] ; zeros(size(𝐒₁)[2] - n₋, nₑ₋^2)]

    # Terms (a)+(b): ∇₂ * kron(𝐒₁₊╱𝟎, 𝐒₂₊╱𝟎) * [tmpkron2 + 𝐏₁ₗ * tmpkron2 * 𝐏₁ᵣ] * 𝐏𝐂₃
    # Compute D_ab to avoid materializing kron(𝐒₁₊╱𝟎, 𝐒₂₊╱𝟎)
    # 𝛔 selects the shock diagonal (e, e) into (σ, σ), so only the Kronecker
    # columns (σ, σ, z') and (σ, z', σ) are reached:
    #   X_ab = V (𝐏𝐂₃[(σ,σ,·), :] + 𝐏𝐂₃[(σ,·,σ), :]),
    #   V[eq, :] = Σ_e Σ_ab H_eq[a,b] 𝐒₁₊[a,e] 𝐒₂₊[b,(e,·)] s
    𝐗₃ᵗ = sigma_pair_term(∇₂, collect(𝐒₁₊╱𝟎), 𝐒₂₊╱𝟎, Matrix(𝐒₁₋╱𝟏ₑ), M₃.𝐏𝐂₃ᵀ, n₋, nₑ)

    # Terms (c) and (d): ∇₂ * kron(⎸𝐒₁..⎹, W) * 𝐏𝐂₃ with W = ⎸𝐒₂k..⎹ and
    # W = 𝐒₂₊╱𝟎 * 𝛔, both symmetric in their pair index: packed-cube kernel,
    # accumulated densely (packed triples × equations).
    add_sym_pair_term!(𝐗₃ᵗ, ∇₂, ⎸𝐒₁𝐒₁₋╱𝟏ₑ⎹╱𝐒₁╱𝟏ₑ₋, ⎸𝐒₂k𝐒₁₋╱𝟏ₑ➕𝐒₁𝐒₂₋⎹╱𝐒₂╱𝟎ᵖ)
    add_sym_pair_term!(𝐗₃ᵗ, ∇₂, ⎸𝐒₁𝐒₁₋╱𝟏ₑ⎹╱𝐒₁╱𝟏ₑ₋, Matrix((𝐒₂₊╱𝟎 * M₂.𝛔)[:, pair_cols]))

    # Term (e): ∇₁₊ * 𝐒₂ * kron(𝐒₁₋╱𝟏ₑ, 𝐒₂₋╱𝟎) * 𝐏𝐂₃
    𝐒₁₋╱𝟏ₑ = choose_matrix_format(𝐒₁₋╱𝟏ₑ, density_threshold = 0.0, tol = opts.tol.third_order.droptol)
    
    # ∇₁₊ 𝐒₂ = ∇₁[:, 1:n₊] 𝐒₂[i₊, :]: the n₊ lead rows on packed cubes (same
    # kernel as terms (c), (d): 𝐒₂₋╱𝟎 is symmetric in its pair index), then mixed.
    𝐗₃ᵗ₊ = zeros(S, size(M₃.𝐏𝐂₃, 2), n₊)
    add_sym_pair_term!(𝐗₃ᵗ₊, sparse(𝐒₂[i₊, :]), Matrix(𝐒₁₋╱𝟏ₑ), Matrix(𝐒₂₋╱𝟎[:, pair_cols]))
    ℒ.mul!(𝐗₃ᵗ, 𝐗₃ᵗ₊, transpose(∇₁[:, 1:n₊]), true, true)
    𝐗₃ᵗ₊ = nothing

    if length(ℂ.tmpkron0) > 0 && eltype(ℂ.tmpkron0) == S
        ℒ.kron!(ℂ.tmpkron0, 𝐒₁₊╱𝟎, 𝐒₁₊╱𝟎)
    else
        ℂ.tmpkron0 = ℒ.kron(𝐒₁₊╱𝟎, 𝐒₁₊╱𝟎)
    end

    ℂ.tmpkron0 *= M₂.𝛔
    # ℒ.rmul!(ℂ.tmpkron0, M₂.𝛔)

    𝐗₃ = mul_compressed_permuted_mixed_kron(∇₃, ⎸𝐒₁𝐒₁₋╱𝟏ₑ⎹╱𝐒₁╱𝟏ₑ₋,
                                                ℂ.tmpkron0,
                                                sparse_preallocation = ℂ.tmp_sparse_prealloc6)
    # end # timeit_debug
    # end # timeit_debug
    # @timeit_debug timer "3rd Kronecker power" begin

    # 𝐗₃ += mat_mult_kron(∇₃, collect(aux), collect(ℒ.kron(aux, aux)), M₃.𝐂₃) # slower than direct compression
    # third derivatives against Z on packed cubes, per equation (Rust: slices M_a)
    add_kron3_term!(𝐗₃ᵗ, ∇₃, Matrix(aux))
    
    # end # timeit_debug
    # @timeit_debug timer "Mult 2" begin

    # C = 𝐗₃ + 𝐗₃ᵗᵀ: blocked transpose of the dense packed-row accumulator,
    # then the non-zeros of the sparse mixed ∇₃ term
    C = permutedims(𝐗₃ᵗ)
    𝐗₃ᵗ = nothing
    let rv = SparseArrays.rowvals(𝐗₃), nz = SparseArrays.nonzeros(𝐗₃)
        @inbounds for col in axes(𝐗₃, 2), q in SparseArrays.nzrange(𝐗₃, col)
            C[rv[q], col] += nz[q]
        end
    end
    𝐗₃ = nothing
    if S === Float64
        solve_lu_left!(∇₁₊𝐒₁➕∇₁₀, C, qme_ws.fast_lu_ws_nabla0, lu_handle)
    else
        C = ∇₁₊𝐒₁➕∇₁₀lu \ C
    end

    # end # timeit_debug
    # end # timeit_debug
    # @timeit_debug timer "Solve sylvester equation" begin

    solved = false
    𝐒₃ = C
    if S === Float64 && opts.sylvester_algorithm³ ∈ STRUCTURED_STEIN_ALGORITHMS && n₋ > 0
        𝐒₃, solved, _ = third_order_schur_solve(Matrix{Float64}(A[:, i₊]), Matrix{Float64}(𝐒₁₋╱𝟏ₑ), Matrix{Float64}(C), i₊, n₋, nₑ,
                                                tol = opts.tol.third_order.sylvester.acceptance_tol,
                                                stein_algorithm = opts.sylvester_algorithm³)
        if opts.verbose println("Third order solution: structured solve ($(opts.sylvester_algorithm³)) - solved: $solved") end
    elseif opts.sylvester_algorithm³ ∈ STRUCTURED_STEIN_ALGORITHMS && n₋ > 0
        # AD numbers (ForwardDiff.Dual): Schur solve for the values and each partial
        𝐒₃, solved = schur_perturbation_solve_dual(Val(3), A[:, i₊], 𝐒₁₋╱𝟏ₑ, C, i₊, n₋, nₑ,
                                                    tol = opts.tol.third_order.sylvester.acceptance_tol,
                                                    stein_algorithm = opts.sylvester_algorithm³)
    end

    if !solved
        B = build_B₃()
        𝐒₃, solved = solve_sylvester_equation(A, B, C, ℂ.sylvester_workspace,
                                                initial_guess = initial_guess_sylv,
                                                sylvester_algorithm = opts.sylvester_algorithm³,
                                                preconditioner = opts.sylvester_preconditioner,
                                                tol = opts.tol.third_order.sylvester,
                                                verbose = opts.verbose)
    end
    
    # end # timeit_debug
    # # @timeit_debug timer "Refine sylvester equation" begin

    # if !solved
    #     𝐒₃, solved = solve_sylvester_equation(A, B, C, 
    #                                             sylvester_algorithm = :doubling, 
    #                                             verbose = verbose, 
    #                                             initial_guess = initial_guess, 
    #                                             # tol = tol,
    #                                             timer = timer)
    # end

    # if !solved
    #     return 𝐒₃, solved
    # end

    # # end # timeit_debug
    # @timeit_debug timer "Post-process" begin

    # 𝐒₃ *= M₃.𝐔₃

    𝐒₃ = choose_matrix_format(𝐒₃, multithreaded = false, tol = opts.tol.third_order.droptol)

    # end # timeit_debug
    # end # timeit_debug

    if solved && caching && S === Float64
        if 𝐒₃ isa Matrix{S} && cache.third_order_solution isa Matrix{S} && size(cache.third_order_solution) == size(𝐒₃)
            copyto!(cache.third_order_solution, 𝐒₃)
        elseif 𝐒₃ isa SparseMatrixCSC{S, Int} && cache.third_order_solution isa SparseMatrixCSC{S, Int} &&
               size(cache.third_order_solution) == size(𝐒₃) &&
               cache.third_order_solution.colptr == 𝐒₃.colptr &&
               cache.third_order_solution.rowval == 𝐒₃.rowval
            copyto!(cache.third_order_solution.nzval, 𝐒₃.nzval)
        else
            cache.third_order_solution = copy(𝐒₃)
        end
        if !isempty(parameter_values)
            cache.valid_for.third_order_solution = Float64.(primal.(parameter_values))
            cache.valid_for.pruned_third_order_solution = Float64[]
        end
    end

    return 𝐒₃, solved
end



# ── Compressed Kronecker & matrix utilities (moved from MacroModelling.jl) ──

# Extract unique nonzero row indices, column indices, and nnz count from a dense
# matrix without allocating a sparse copy.  Returns sorted unique indices.
function dense_nz_structure(â::AbstractMatrix{T}) where T
    nrows, ncols = size(â)
    row_has_nz = falses(nrows)
    col_has_nz = falses(ncols)
    lennz = 0
    @inbounds for j in 1:ncols
        for i in 1:nrows
            if !iszero(â[i, j])
                lennz += 1
                row_has_nz[i] = true
                col_has_nz[j] = true
            end
        end
    end
    ui = findall(row_has_nz)
    uj = findall(col_has_nz)
    return ui, uj, lennz
end

function create_second_order_auxiliary_matrices(constants::constants)
    T = constants.post_model_macro
    

    # Indices and number of variables
    n₋ = T.nPast_not_future_and_mixed
    n = T.nVars
    nₑ = T.nExo

    # setup compression matrices for hessian matrix
    nₑ₋ = T.nPast_not_future_and_mixed + T.nVars + T.nFuture_not_past_and_mixed + T.nExo
    colls2 = [nₑ₋ * (i-1) + k for i in 1:nₑ₋ for k in 1:i]
    𝐂∇₂ = sparse(colls2, 1:length(colls2), 1)
    𝐔∇₂ = 𝐂∇₂' * sparse([i <= k ? (k - 1) * nₑ₋ + i : (i - 1) * nₑ₋ + k for k in 1:nₑ₋ for i in 1:nₑ₋], 1:nₑ₋^2, 1)

    # set up vector to capture volatility effect
    nₑ₋ = n₋ + 1 + nₑ
    redu = sparsevec(nₑ₋ - nₑ + 1:nₑ₋, 1)
    redu_idxs = findnz(ℒ.kron(redu, redu))[1]
    𝛔 = @views sparse(redu_idxs[Int.(range(1,nₑ^2,nₑ))], fill(n₋ * (nₑ₋ + 1) + 1, nₑ), 1, nₑ₋^2, nₑ₋^2)
    # setup compression matrices for transition matrix
    colls2 = [nₑ₋ * (i-1) + k for i in 1:nₑ₋ for k in 1:i]
    𝐂₂ = sparse(colls2, 1:length(colls2), 1)
    𝐔₂ = 𝐂₂' * sparse([i <= k ? (k - 1) * nₑ₋ + i : (i - 1) * nₑ₋ + k for k in 1:nₑ₋ for i in 1:nₑ₋], 1:nₑ₋^2, 1)

    # Build symmetrised volatility: 𝛔_sym = 𝛔 + P_swap * 𝛔 * P_swap
    # P_swap is the commutation matrix swapping axes 1 and 2 in nₑ₋² space
    swap_rows = Vector{Int}(undef, nₑ₋^2)
    swap_cols = Vector{Int}(undef, nₑ₋^2)
    @inbounds for a in 1:nₑ₋, b in 1:nₑ₋
        idx = (a - 1) * nₑ₋ + b
        swap_rows[idx] = idx
        swap_cols[idx] = (b - 1) * nₑ₋ + a
    end
    P_swap = sparse(swap_rows, swap_cols, ones(Int, nₑ₋^2), nₑ₋^2, nₑ₋^2)
    𝛔_sym = 𝛔 + P_swap * 𝛔 * P_swap

    so = constants.second_order
    so.𝛔 = 𝛔
    so.𝛔_sym = 𝛔_sym
    so.𝛔c₂ = 𝐔₂ * 𝛔 * 𝐂₂
    so.𝛔𝐂₂ = 𝛔 * 𝐂₂
    so.𝐂₂ = 𝐂₂
    so.𝐔₂ = 𝐔₂
    so.𝐔∇₂ = 𝐔∇₂
    so.𝐈ₙ₊ = sparse(1:T.nFuture_not_past_and_mixed, T.future_not_past_and_mixed_idx, 1, T.nFuture_not_past_and_mixed, n)
    so.𝐈ₙ₋ = sparse(1:T.nPast_not_future_and_mixed, T.past_not_future_and_mixed_idx, 1, T.nPast_not_future_and_mixed, n)
    so.∇₂_nonempty_col_as_kron_rowmask = Int[]
    sigma_row_lookup = falses(size(so.𝛔c₂, 1))
    @inbounds for r in so.𝛔c₂.rowval
        sigma_row_lookup[r] = true
    end
    so.𝛔𝐂₂_nonempty_row_as_kron_colmask = findall(sigma_row_lookup)
    # Pre-transposed constants for rrule pullback (computed once)
    so.𝛔ᵀ = sparse(𝛔')
    so.𝐂₂ᵀ = sparse(𝐂₂')
    so.𝐔₂ᵀ = sparse(𝐔₂')
    so.𝐔∇₂ᵀ = sparse(𝐔∇₂')
    return so
end



function add_sparse_entries!(P, perm)
    n = size(P, 1)
    for i in 1:n
        P[perm[i], i] += 1.0
    end
end

# Sum of the permutation matrices with entries (perm[i], i), built in one pass
# (inserting into a SparseMatrixCSC entry by entry is quadratic in nnz).
function sum_of_permutation_matrices(N::Int, perms...)
    I = Vector{Int}(undef, N * length(perms))
    J = Vector{Int}(undef, N * length(perms))
    o = 0
    for perm in perms
        @inbounds for i in 1:N
            I[o + i] = perm[i]
            J[o + i] = i
        end
        o += N
    end
    return sparse(I, J, ones(length(I)), N, N)
end

# Row permutation of the identity: Matrix(I)[perm, :] (entries (i, perm[i])).
row_permutation_matrix(perm::AbstractVector{Int}) = sparse(collect(1:length(perm)), collect(perm), ones(length(perm)), length(perm), length(perm))
# Column permutation of the identity: Matrix(I)[:, perm] (entries (perm[j], j)).
col_permutation_matrix(perm::AbstractVector{Int}) = sparse(collect(perm), collect(1:length(perm)), ones(length(perm)), length(perm), length(perm))

# Index of the sorted triple (k, j, i) in the uncompressed cube of side m,
# for all (k, j, i) in column-major order of (i, j, k).
function sorted_triple_indices(m::Int)
    idxs = Vector{Int}(undef, m^3)
    t = 0
    @inbounds for k in 1:m, j in 1:m, i in 1:m
        a, b, c = k, j, i
        if a > b; a, b = b, a; end
        if b > c; b, c = c, b; end
        if a > b; a, b = b, a; end
        t += 1
        idxs[t] = (c - 1) * m^2 + (b - 1) * m + a
    end
    return idxs
end


# Selector from uncompressed third-order columns (m³, column-major (l, k, i))
# to compressed columns (i ≥ k ≥ l): column u has a one at the compressed index
# of the sorted triple of u.
const THIRD_ORDER_DERIVATIVE_SELECTOR_MAX_COLUMNS = 10_000_000

function compressed_triple_selector(m::Int)
    N = m^3
    rows = Vector{Int}(undef, N)
    t = 0
    @inbounds for k in 1:m, j in 1:m, i in 1:m
        a, b, c = k, j, i
        if a > b; a, b = b, a; end
        if b > c; b, c = c, b; end
        if a > b; a, b = b, a; end
        t += 1
        rows[t] = (c - 1) * c * (c + 1) ÷ 6 + (b - 1) * b ÷ 2 + a
    end
    return SparseMatrixCSC{Int, Int}(m * (m + 1) * (m + 2) ÷ 6, N, collect(1:N + 1), rows, ones(Int, N))
end

function create_third_order_auxiliary_matrices(constants::constants, ∇₃_col_indices::Vector{Int})
    T = constants.post_model_macro
    

    # Indices and number of variables
    n₋ = T.nPast_not_future_and_mixed
    n₊ = T.nFuture_not_past_and_mixed
    n = T.nVars
    nₑ = T.nExo

    n̄ = n₋ + n + n₊ + nₑ

    # compression matrices for third order derivatives matrix
    nₑ₋ = T.nPast_not_future_and_mixed + T.nVars + T.nFuture_not_past_and_mixed + T.nExo
    # 𝐂∇₃ and 𝐔∇₃ (compress / uncompress the third-order derivative columns)
    # are not used by the solution code. They have n̄³ columns (6.6e7 for NAWM,
    # about 1.9 GB together), so they are only stored for smaller models.
    if nₑ₋^3 ≤ THIRD_ORDER_DERIVATIVE_SELECTOR_MAX_COLUMNS
        colls3 = [nₑ₋^2 * (i-1) + nₑ₋ * (k-1) + l for i in 1:nₑ₋ for k in 1:i for l in 1:k]
        𝐂∇₃ = sparse(colls3, 1:length(colls3) , 1.0)
        # 𝐔∇₃ maps every uncompressed column (any order of the triple) to its
        # compressed column; built directly (the product 𝐂∇₃' * selector
        # needs several n̄³-sized temporaries).
        𝐔∇₃ = compressed_triple_selector(nₑ₋)
    else
        𝐂∇₃ = spzeros(Int, 0, 0)
        𝐔∇₃ = spzeros(Int, 0, 0)
    end

    # compression matrices for third order transition matrix
    nₑ₋ = n₋ + 1 + nₑ
    colls3 = [nₑ₋^2 * (i-1) + nₑ₋ * (k-1) + l for i in 1:nₑ₋ for k in 1:i for l in 1:k]
    𝐂₃ = sparse(colls3, 1:length(colls3) , 1.0)
    
    idxs = sorted_triple_indices(nₑ₋)
    
    𝐔₃ = 𝐂₃' * sparse(idxs,1:nₑ₋ ^ 3, 1)
    
    # Precompute 𝐈₃
    𝐈₃ = Dict{Vector{Int}, Int}()
    idx = 1
    for i in 1:nₑ₋
        for k in 1:i 
            for l in 1:k
                𝐈₃[[i,k,l]] = idx
                idx += 1
            end
        end
    end

    # permutation matrices
    M = reshape(1:nₑ₋^3,1,nₑ₋,nₑ₋,nₑ₋)

    𝐏 = sum_of_permutation_matrices(nₑ₋^3, vec(PermutedDimsArray(M, (1, 4, 2, 3))),
                                            vec(PermutedDimsArray(M, (1, 2, 4, 3))),
                                            vec(PermutedDimsArray(M, (1, 2, 3, 4))))

    # 𝐏 = @views sparse(reshape(spdiagm(ones(nₑ₋^3))[:,PermutedDimsArray(M,[1, 4, 2, 3])],nₑ₋^3,nₑ₋^3)
    #                     + reshape(spdiagm(ones(nₑ₋^3))[:,PermutedDimsArray(M,[1, 2, 4, 3])],nₑ₋^3,nₑ₋^3)
    #                     + reshape(spdiagm(ones(nₑ₋^3))[:,PermutedDimsArray(M,[1, 2, 3, 4])],nₑ₋^3,nₑ₋^3))

    𝐏₁ₗ = row_permutation_matrix(vec(permutedims(reshape(1:nₑ₋^3,nₑ₋,nₑ₋,nₑ₋),(2,1,3))))
    𝐏₁ᵣ = col_permutation_matrix(vec(permutedims(reshape(1:nₑ₋^3,nₑ₋,nₑ₋,nₑ₋),(2,1,3))))

    # 𝐏₁ₗ̂ and 𝐏₂ₗ̂ (n̄³ × n̄³ permutations) are not used anywhere; they are
    # left empty (about 1.6 GB each for NAWM).
    𝐏₁ₗ̂  = spzeros(Int, 0, 0)
    𝐏₂ₗ̂  = spzeros(Int, 0, 0)

    𝐏₁ₗ̄ = row_permutation_matrix(vec(permutedims(reshape(1:nₑ₋^3,nₑ₋,nₑ₋,nₑ₋),(1,3,2))))
    𝐏₂ₗ̄ = row_permutation_matrix(vec(permutedims(reshape(1:nₑ₋^3,nₑ₋,nₑ₋,nₑ₋),(3,1,2))))


    𝐏₁ᵣ̃ = col_permutation_matrix(vec(permutedims(reshape(1:nₑ₋^3,nₑ₋,nₑ₋,nₑ₋),(1,3,2))))
    𝐏₂ᵣ̃ = col_permutation_matrix(vec(permutedims(reshape(1:nₑ₋^3,nₑ₋,nₑ₋,nₑ₋),(3,1,2))))

    # variables that appear in a structurally nonzero third-order derivative
    # column (compressed triples i ≥ k ≥ l of the n̄ variables)
    wanted = falses(n̄ * (n̄ + 1) * (n̄ + 2) ÷ 6)
    wanted[∇₃_col_indices] .= true
    nonnull = falses(n̄)
    idx = 0
    @inbounds for i in 1:n̄, k in 1:i, l in 1:k
        idx += 1
        if wanted[idx]
            nonnull[i] = true; nonnull[k] = true; nonnull[l] = true
        end
    end
    nonnull_columns = findall(nonnull)

    𝐒𝐏 = sparse(collect(nonnull_columns), collect(nonnull_columns), 1, n̄, n̄)

    to = constants.third_order
    to.𝐂₃ = 𝐂₃
    to.𝐔₃ = 𝐔₃
    to.𝐈₃ = 𝐈₃
    to.𝐂∇₃ = 𝐂∇₃
    to.𝐔∇₃ = 𝐔∇₃
    to.∇₃_rowmask = sort!(unique(∇₃_col_indices))
    to.𝐏 = 𝐏
    to.𝐏𝐂₃ = 𝐏 * 𝐂₃
    to.𝐏₁ₗ = 𝐏₁ₗ
    to.𝐏₁ᵣ = 𝐏₁ᵣ
    to.𝐏₁ₗ̂ = 𝐏₁ₗ̂
    to.𝐏₂ₗ̂ = 𝐏₂ₗ̂
    to.𝐏₁ₗ̄ = 𝐏₁ₗ̄
    to.𝐏₂ₗ̄ = 𝐏₂ₗ̄
    to.𝐏₁ᵣ̃ = 𝐏₁ᵣ̃
    to.𝐏₂ᵣ̃ = 𝐏₂ᵣ̃
    to.𝐒𝐏 = 𝐒𝐏
    # Pre-transposed constants for rrule pullback (computed once)
    to.𝐂₃ᵀ = sparse(𝐂₃')
    to.𝐔₃ᵀ = sparse(𝐔₃')
    to.𝐏𝐂₃ᵀ = sparse((to.𝐏𝐂₃)')
    to.𝐏₁ₗᵀ = sparse(𝐏₁ₗ')
    to.𝐏₁ᵣᵀ = sparse(𝐏₁ᵣ')
    to.𝐏₁ₗ̄ᵀ = sparse(𝐏₁ₗ̄')
    to.𝐏₂ₗ̄ᵀ = sparse(𝐏₂ₗ̄')
    to.𝐏₁ᵣ̃ᵀ = sparse(𝐏₁ᵣ̃')
    to.𝐏₂ᵣ̃ᵀ = sparse(𝐏₂ᵣ̃')
    return to
end

# Packed-cube kernels for the third-order right-hand side (as in the Rust
# port, `higher_order/third.rs`). Packed pairs are (y ≥ z) in the order
# `for y in 1:m, z in 1:y`; packed triples (i ≥ k ≥ l) in the order
# `for i in 1:m, k in 1:i, l in 1:k` (the columns of 𝐂₃).

packed_pair_index(y::Int, z::Int) = (y * (y - 1)) ÷ 2 + z   # y ≥ z

# Columns (y ≥ z) of a full m² pair layout ((y-1)m + z).
function packed_pair_columns(m::Int)
    cols = Vector{Int}(undef, m * (m + 1) ÷ 2)
    p = 0
    @inbounds for y in 1:m, z in 1:y
        p += 1
        cols[p] = (y - 1) * m + z
    end
    return cols
end

# Row structure of a sparse matrix as (row => [(col, val)...]) lists.
function sparse_rows(A::SparseMatrixCSC{T}) where T
    rows = [Tuple{Int, T}[] for _ in 1:size(A, 1)]
    rv = SparseArrays.rowvals(A); nz = SparseArrays.nonzeros(A)
    @inbounds for col in 1:size(A, 2), q in SparseArrays.nzrange(A, col)
        push!(rows[rv[q]], (col, nz[q]))
    end
    return rows
end

#     add_sym_pair_term!(Xt, ∇₂, Z, Wp)
#
# Adds `(∇₂ * kron(Z, W) * 𝐏𝐂₃)'` to `Xt` (packed triples × equations), with
# `W` symmetric in its pair index and given on packed pairs as `Wp`
# (`n_args × m(m+1)/2`). Per equation `k`, with `Y_c = Σ_b H_k[b, c] Z[b, :]`
# over the arguments the equation references, `G = Yᵀ Wp` and
#
#     Xt[(i,k,l), eq] += G[i, (k,l)] + G[k, (i,l)] + G[l, (i,k)].
#
# No m³-sized product and no permutation matrix.
function add_sym_pair_term!(Xt::AbstractMatrix{T}, ∇₂::SparseMatrixCSC, Z::AbstractMatrix, Wp::AbstractMatrix) where T
    Zd = Z isa Matrix ? Z : Matrix(Z)
    Wd = Wp isa Matrix ? Wp : Matrix(Wp)
    Z_rowused = vec(any(!iszero, Zd, dims = 2))
    W_rowused = vec(any(!iszero, Wd, dims = 2))
    eq_rows = sparse_rows(∇₂)
    # equations in chunks, each chunk reuses its own buffers (no per-equation allocations)
    nchunks = min(length(eq_rows), 4 * Threads.nthreads())
    nchunks == 0 && return Xt
    @sync for chunk in Iterators.partition(eachindex(eq_rows), cld(length(eq_rows), nchunks))
        Threads.@spawn add_sym_pair_term_chunk!(Xt, eq_rows, chunk, Zd, Wd, Z_rowused, W_rowused)
    end
    return Xt
end

# `a × b` matrix on the first `a * b` entries of `buf` (grown if needed);
# contiguous, so BLAS takes it directly
function buffer_matrix(buf::Vector{T}, a::Int, b::Int) where T
    length(buf) < a * b && resize!(buf, a * b)
    return reshape(view(buf, 1:(a * b)), a, b)
end

function add_sym_pair_term_chunk!(Xt::AbstractMatrix{T}, eq_rows, chunk, Z::Matrix, Wp::Matrix,
                                  Z_rowused::AbstractVector{Bool}, W_rowused::AbstractVector{Bool}) where T
    n_args_W = size(Wp, 1)
    m = size(Z, 2)
    P = size(Wp, 2)
    rb_list = Int[]; rc_list = Int[]
    rb_pos = zeros(Int, size(Z, 1)); rc_pos = zeros(Int, n_args_W)
    H_buf = T[]; Zs_buf = T[]; Y_buf = T[]; Ws_buf = T[]
    G = Matrix{T}(undef, m, P)
    for eq in chunk
        entries = eq_rows[eq]
        isempty(entries) && continue
        empty!(rb_list); empty!(rc_list)
        for (col, _) in entries
            lin = col - 1
            rc = lin % n_args_W + 1; rb = lin ÷ n_args_W + 1
            (Z_rowused[rb] && W_rowused[rc]) || continue
            rc_pos[rc] == 0 && (push!(rc_list, rc); rc_pos[rc] = length(rc_list))
            rb_pos[rb] == 0 && (push!(rb_list, rb); rb_pos[rb] = length(rb_list))
        end
        if !isempty(rc_list)
            nb = length(rb_list); nc = length(rc_list)
            H = buffer_matrix(H_buf, nb, nc)
            fill!(H, zero(T))
            for (col, v) in entries
                lin = col - 1
                rc = lin % n_args_W + 1; rb = lin ÷ n_args_W + 1
                (Z_rowused[rb] && W_rowused[rc]) || continue
                H[rb_pos[rb], rc_pos[rc]] += v
            end
            Zs = buffer_matrix(Zs_buf, nb, m)               # Z[rb_list, :]
            @inbounds for j in 1:m, (r, rb) in enumerate(rb_list)
                Zs[r, j] = Z[rb, j]
            end
            Ws = buffer_matrix(Ws_buf, nc, P)               # Wp[rc_list, :]
            @inbounds for j in 1:P, (r, rc) in enumerate(rc_list)
                Ws[r, j] = Wp[rc, j]
            end
            Y = buffer_matrix(Y_buf, nc, m)
            ℒ.mul!(Y, H', Zs)                              # Y = Hᵀ Z[rb_list, :]       (|rc| × m)
            ℒ.mul!(G, Y', Ws)                              # G = Yᵀ Wp[rc_list, :]      (m × m(m+1)/2)
            x = view(Xt, :, eq)
            t = 0
            @inbounds for i in 1:m, k in 1:i, l in 1:k
                t += 1
                x[t] += G[i, packed_pair_index(k, l)] + G[k, packed_pair_index(i, l)] + G[l, packed_pair_index(i, k)]
            end
        end
        for rb in rb_list; rb_pos[rb] = 0; end
        for rc in rc_list; rc_pos[rc] = 0; end
    end
    return Xt
end

# Terms (a)+(b) of the third-order right-hand side (see the call site).
function sigma_pair_term(∇₂::SparseMatrixCSC, Z1::AbstractMatrix{T}, Z2::AbstractMatrix,
                         s::AbstractMatrix, PC3t::SparseMatrixCSC, n₋::Int, nₑ::Int) where T
    m = size(s, 1)                     # nₑ₋
    n_args = size(Z1, 1)
    σ = n₋ + 1
    shocks = n₋ + 2:m
    n = size(∇₂, 1)
    # M_e = Z2[:, (e, ·)] s  (n_args × m) for each shock e
    Ms = [Matrix(Z2[:, (e - 1) * m + 1:e * m]) * s for e in shocks]
    V = zeros(T, n, m)
    rv = SparseArrays.rowvals(∇₂); nz = SparseArrays.nonzeros(∇₂)
    @inbounds for col in 1:size(∇₂, 2)
        lin = col - 1
        b = lin % n_args + 1; a = lin ÷ n_args + 1
        for (ie, e) in enumerate(shocks)
            z1 = Z1[a, e]
            iszero(z1) && continue
            Me = Ms[ie]
            any(!iszero, view(Me, b, :)) || continue
            for q in SparseArrays.nzrange(∇₂, col)
                w = nz[q] * z1
                r = rv[q]
                for z in 1:m
                    V[r, z] += w * Me[b, z]
                end
            end
        end
    end
    # T = 𝛔 ⊗ s reaches (σ, σ, z'); the 𝐏₁ₗ T 𝐏₁ᵣ copy swaps the two fastest
    # Kronecker indices and reaches (σ, z', σ), with the same values
    rows1 = [((σ - 1) * m + (σ - 1)) * m + z for z in 1:m]
    rows2 = [((σ - 1) * m + (z - 1)) * m + σ for z in 1:m]
    # rows of 𝐏𝐂₃ as columns of its stored transpose (row slices of a CSC
    # matrix with m³ rows are slow); returned transposed (packed triples × n)
    return (PC3t[:, rows1] + PC3t[:, rows2]) * transpose(V)
end

# Inverse of the packed triple index (i ≥ j ≥ k ↦ (i-1)i(i+1)/6 + (j-1)j/2 + k).
function packed_triple_from_index(idx::Int)
    i = 1
    while i * (i + 1) * (i + 2) ÷ 6 < idx
        i += 1
    end
    r = idx - (i - 1) * i * (i + 1) ÷ 6
    j = 1
    while j * (j + 1) ÷ 2 < r
        j += 1
    end
    k = r - (j - 1) * j ÷ 2
    return i, j, k
end

# Adds (multiplicity-weighted) Σ_{abc} f_abc Z_a ⊗ Z_b ⊗ Z_c on packed triples
# per equation: the third-derivative term `mul_compressed_kron³(∇₃, Z)`
# as three GEMM contractions of the small symmetric derivative cube of the
# arguments the equation references (Rust: slices M_a = Σ_bc f_abc Z_b Z_cᵀ).
function add_kron3_term!(Xt::AbstractMatrix{T}, ∇₃::SparseMatrixCSC, Z::AbstractMatrix) where T
    Zd = Z isa Matrix ? Z : Matrix(Z)
    Z_rowused = vec(any(!iszero, Zd, dims = 2))
    eq_rows = sparse_rows(∇₃)
    # equations in chunks, each chunk reuses its own buffers (no per-equation allocations)
    nchunks = min(length(eq_rows), 4 * Threads.nthreads())
    nchunks == 0 && return Xt
    @sync for chunk in Iterators.partition(eachindex(eq_rows), cld(length(eq_rows), nchunks))
        Threads.@spawn add_kron3_term_chunk!(Xt, eq_rows, chunk, Zd, Z_rowused, eltype(∇₃))
    end
    return Xt
end

function add_kron3_term_chunk!(Xt::AbstractMatrix{T}, eq_rows, chunk, Z::Matrix,
                               Z_rowused::AbstractVector{Bool}, ::Type{V}) where {T, V}
    m = size(Z, 2)
    args = Int[]; pos = zeros(Int, size(Z, 1))
    decoded = Tuple{Int, Int, Int, V}[]
    F_buf = T[]; Zs_buf = T[]; T1_buf = T[]; T2_buf = T[]
    G = Matrix{T}(undef, m, m * m)
    for eq in chunk
        entries = eq_rows[eq]
        isempty(entries) && continue
        empty!(args); empty!(decoded)
        for (col, v) in entries
            i, j, k = packed_triple_from_index(col)
            (Z_rowused[i] && Z_rowused[j] && Z_rowused[k]) || continue
            for a in (i, j, k)
                pos[a] == 0 && (push!(args, a); pos[a] = length(args))
            end
            push!(decoded, (i, j, k, v))
        end
        if !isempty(args)
            q = length(args)
            F = buffer_matrix(F_buf, q * q, q)              # symmetric cube, (a,b) × c
            fill!(F, zero(T))
            for (i, j, k, v) in decoded
                a, b, c = pos[i], pos[j], pos[k]
                for (x, y, z) in ((a, b, c), (a, c, b), (b, a, c), (b, c, a), (c, a, b), (c, b, a))
                    F[x + (y - 1) * q, z] = v
                end
            end
            Zs = buffer_matrix(Zs_buf, q, m)                # Z[args, :]
            @inbounds for j in 1:m, (r, a) in enumerate(args)
                Zs[r, j] = Z[a, j]
            end
            T1 = buffer_matrix(T1_buf, q * q, m)
            ℒ.mul!(T1, F, Zs)                              # T1[(a,b), l] = Σ_c F[a,b,c] Z[c,l]
            T2 = buffer_matrix(T2_buf, q, m * m)            # a × (k, l)
            for l in 1:m
                ℒ.mul!(view(T2, :, ((l - 1) * m + 1):(l * m)), reshape(view(T1_buf, ((l - 1) * q * q + 1):(l * q * q)), q, q), Zs)  # T2[a, k, l] = Σ_b T1[a,b,l] Z[b,k]
            end
            ℒ.mul!(G, Zs', T2)                             # G[i, (k,l)] = Σ_a Z[a,i] T2[a,k,l]
            x = view(Xt, :, eq)
            t = 0
            @inbounds for i in 1:m, k in 1:i, l in 1:k
                t += 1
                x[t] += G[i, (l - 1) * m + k]
            end
        end
        for a in args; pos[a] = 0; end
    end
    return Xt
end

@unstable function mat_mult_kron(A::AbstractSparseMatrix{R},
                        B::AbstractMatrix{T},
                        C::AbstractMatrix{T},
                        D::AbstractMatrix{S};
                        sparse_preallocation::Tuple{Vector{Int}, Vector{Int}, Vector{T}, Vector{Int}, Vector{Int}, Vector{Int}, Vector{T}} = (Int[], Int[], T[], Int[], Int[], Int[], T[]),
                        sparse::Bool = false) where {R <: Real, T <: Real, S <: Real}
    n_rowB = size(B,1)
    n_colB = size(B,2)

    n_rowC = size(C,1)
    n_colC = size(C,2)

    estimated_nnz = 0
    I = Vector{Int}()
    J = Vector{Int}()
    V = Vector{T}()
    X = zeros(T, 0, 0)
    reused_sparse_buffers = sparse && length(sparse_preallocation[1]) > 0

    if sparse
        nnzA = nnz(A)
        nnzB = sum(abs.(B) .> eps())
        nnzC = sum(abs.(C) .> eps())
        nnzD = sum(abs.(D) .> eps())

        p = Float64(nnzA) * Float64(nnzB) * Float64(nnzC) * Float64(nnzD) / (Float64(length(A)) * Float64(length(B)) * Float64(length(C)) * Float64(length(D)))

        if length(sparse_preallocation[1]) == 0
            estimated_nnz = Int(ceil((1 - (1 - p)^size(A,1)) * size(A,1) * size(D,2)))

            resize!(sparse_preallocation[1], estimated_nnz)
            resize!(sparse_preallocation[2], estimated_nnz)
            resize!(sparse_preallocation[3], estimated_nnz)

            I = sparse_preallocation[1]
            J = sparse_preallocation[2]
            V = sparse_preallocation[3]
        else
            estimated_nnz = length(sparse_preallocation[3])

            resize!(sparse_preallocation[1], estimated_nnz)
            resize!(sparse_preallocation[2], estimated_nnz)
            resize!(sparse_preallocation[3], estimated_nnz)

            I = sparse_preallocation[1]
            J = sparse_preallocation[2]
            V = sparse_preallocation[3]
        end
    else
        X = zeros(T, size(A,1), size(D,2))
    end

    Ā = zeros(T, n_rowC, n_rowB)
    ĀB = zeros(T, n_rowC, n_colB)
    CĀB = zeros(T, n_colC, n_colB)
    vCĀB = zeros(T, n_colB * n_colC)
    vCĀBD = zeros(T, size(D,2))

    # Linked-list row index: O(nnz_in_row) per row instead of O(nnz) for A[row,:]
    A_csc = A isa SparseMatrixCSC ? A : A.A
    A_rv   = SparseArrays.rowvals(A_csc)
    A_nzv  = nonzeros(A_csc)
    A_cp   = SparseArrays.getcolptr(A_csc)
    nnzA_ll = nnz(A_csc)
    n_cols_A = size(A_csc, 2)
    row_head = zeros(Int, size(A_csc, 1))
    row_next = zeros(Int, nnzA_ll)
    nz_col   = Vector{Int}(undef, nnzA_ll)
    @inbounds for col in n_cols_A:-1:1
        for idx in A_cp[col]:(A_cp[col + 1] - 1)
            r = A_rv[idx]
            row_next[idx] = row_head[r]
            row_head[r] = idx
            nz_col[idx] = col
        end
    end

    α = .7
    k = 0

    # Each row of A (one equation's derivatives) references only a few
    # arguments: restrict B and C to the rows those arguments select
    # (Z_k in the Rust port) instead of multiplying the dense n_rowC × n_rowB
    # slice. Cost per row: |rc| · n_colC · n_colB instead of n_rowC · n_colC · n_colB.
    rb_pos = zeros(Int, n_rowB)
    rc_pos = zeros(Int, n_rowC)
    rb_list = Int[]
    rc_list = Int[]
    # entries of A that meet a zero row of B or C contribute nothing
    B_rowused = vec(any(!iszero, B, dims = 2))
    C_rowused = vec(any(!iszero, C, dims = 2))
    @inbounds for row in eachindex(row_head)
        row_head[row] == 0 && continue
        empty!(rb_list); empty!(rc_list)
        p = row_head[row]
        while p != 0
            lin = nz_col[p] - 1
            rc = lin % n_rowC + 1
            rb = lin ÷ n_rowC + 1
            if !(B_rowused[rb] && C_rowused[rc])
                p = row_next[p]
                continue
            end
            if rc_pos[rc] == 0
                push!(rc_list, rc); rc_pos[rc] = length(rc_list)
            end
            if rb_pos[rb] == 0
                push!(rb_list, rb); rb_pos[rb] = length(rb_list)
            end
            p = row_next[p]
        end
        Ā_sub = zeros(T, length(rc_list), length(rb_list))
        p = row_head[row]
        while p != 0
            lin = nz_col[p] - 1
            ic = rc_pos[lin % n_rowC + 1]; ib = rb_pos[lin ÷ n_rowC + 1]
            (ic > 0 && ib > 0) && (Ā_sub[ic, ib] += T(A_nzv[p]))
            p = row_next[p]
        end
        if isempty(rc_list)
            fill!(vCĀB, zero(T))
        else
            ĀB_sub = Ā_sub * Matrix(B[rb_list, :])
            # dense slice of C: BLAS instead of a sparse-transpose product
            CĀB_sub = Matrix(C[rc_list, :])' * ĀB_sub
            copyto!(vCĀB, CĀB_sub)
        end
        for rb in rb_list; rb_pos[rb] = 0; end
        for rc in rc_list; rc_pos[rc] = 0; end
        ℒ.mul!(vCĀBD, D', vCĀB)

        if sparse
            for (i,v) in enumerate(vCĀBD)
                if abs(v) > eps()
                    k += 1

                    if k > estimated_nnz
                        increment = max(10000, Int(ceil((α - 1) * estimated_nnz + (1 - α) * size(A,1) * size(D,2))))
                        estimated_nnz += min(size(A,1) * size(D,2), increment)

                        resize!(I, estimated_nnz)
                        resize!(J, estimated_nnz)
                        resize!(V, estimated_nnz)
                    end

                    I[k] = row
                    J[k] = i
                    V[k] = v
                end
            end
        else
            @views copyto!(X[row,:], vCĀBD)
        end
    end

    if sparse
        resize!(I, k)
        resize!(J, k)
        resize!(V, k)

        klasttouch = sparse_preallocation[4]
        csrrowptr  = sparse_preallocation[5]
        csrcolval  = sparse_preallocation[6]
        csrnzval   = sparse_preallocation[7]

        resize!(klasttouch, size(D,2))
        resize!(csrrowptr, size(A, 1) + 1)
        resize!(csrcolval, length(I))
        resize!(csrnzval, length(I))

        if length(I) >= size(D,2) + 1
            out = sparse!(I, J, V, size(A, 1), size(D,2), +, klasttouch, csrrowptr, csrcolval, csrnzval, I, J, V)
        else
            out = SparseArrays.sparse(I, J, V, size(A, 1), size(D,2))
        end
        # if reused_sparse_buffers
        #     out = copy(out)
        # end
    else
        out = choose_matrix_format(X)
    end

    return out
end




@unstable function mat_mult_kron(A::DenseMatrix{R},
                        B::AbstractMatrix{T},
                        C::AbstractMatrix{T},
                        D::AbstractMatrix{S};
                        sparse_preallocation::Tuple{Vector{Int}, Vector{Int}, Vector{T}, Vector{Int}, Vector{Int}, Vector{Int}, Vector{T}} = (Int[], Int[], T[], Int[], Int[], Int[], T[]),
                        sparse::Bool = false) where {R <: Real, T <: Real, S <: Real}
    n_rowB = size(B,1)
    n_colB = size(B,2)

    n_rowC = size(C,1)
    n_colC = size(C,2)

    X = zeros(T, size(A,1), size(D,2))

    # vals = T[]
    # rows = Int[]
    # cols = Int[]

    Ā = zeros(T, n_rowC, n_rowB)
    ĀB = zeros(T, n_rowC, n_colB)
    CĀB = zeros(T, n_colC, n_colB)
    vCĀB = zeros(T, n_colB * n_colC)
    # vCĀBD = zeros(size(D,2))

    # rv = A isa SparseMatrixCSC ? A.rowval : A.A.rowval

    # Polyester.@batch threadlocal = (Vector{T}(), Vector{Int}(), Vector{Int}()) for row in rv |> unique
    r = 1
    @inbounds for row in eachrow(A)
        @views copyto!(Ā, row)
        ℒ.mul!(ĀB, Ā, B)
        ℒ.mul!(CĀB, C', ĀB)
        copyto!(vCĀB, CĀB)
        @views ℒ.mul!(X[r,:], D', vCĀB)
        r += 1
    end

    return choose_matrix_format(X)
    #     ℒ.mul!(vCĀBD, D', vCĀB)

    #     for (i,v) in enumerate(vCĀBD)
    #         if abs(v) > eps()
    #             push!(rows, row)
    #             push!(cols, i)
    #             push!(vals, v)
    #         end
    #     end
    # end

    # if VERSION >= v"1.10"
    #     return sparse!(rows, cols, vals, size(A,1), size(D,2))   
    # else
    #     return sparse(rows, cols, vals, size(A,1), size(D,2))   
    # end
end

@unstable function mat_mult_kron(A::AbstractSparseMatrix{R},
                        B::AbstractMatrix{T},
                        C::AbstractMatrix{T};
                        sparse_preallocation::Tuple{Vector{Int}, Vector{Int}, Vector{T}, Vector{Int}, Vector{Int}, Vector{Int}, Vector{T}} = (Int[], Int[], T[], Int[], Int[], Int[], T[]),
                        sparse::Bool = false) where {R <: Real, T <: Real}
    n_rowB = size(B,1)
    n_colB = size(B,2)

    n_rowC = size(C,1)
    n_colC = size(C,2)

    estimated_nnz = 0
    I = Vector{Int}()
    J = Vector{Int}()
    V = Vector{T}()
    X = zeros(T, 0, 0)
    reused_sparse_buffers = sparse && length(sparse_preallocation[1]) > 0

    if sparse
        nnzA = nnz(A)
        nnzB = sum(abs.(B) .> eps())
        nnzC = sum(abs.(C) .> eps())

        p = nnzA * nnzB * nnzC / (length(A) * length(B) * length(C))
        
        if length(sparse_preallocation[1]) == 0
            estimated_nnz = Int(ceil((1-(1-p)^size(A,1))*size(A,1) * n_colB * n_colC))

            resize!(sparse_preallocation[1], estimated_nnz)
            resize!(sparse_preallocation[2], estimated_nnz)
            resize!(sparse_preallocation[3], estimated_nnz)

            I = sparse_preallocation[1]
            J = sparse_preallocation[2]
            V = sparse_preallocation[3]
        else
            estimated_nnz = length(sparse_preallocation[3])

            resize!(sparse_preallocation[1], estimated_nnz)
            resize!(sparse_preallocation[2], estimated_nnz)
            resize!(sparse_preallocation[3], estimated_nnz)

            I = sparse_preallocation[1]
            J = sparse_preallocation[2]
            V = sparse_preallocation[3]
        end
    else
        X = zeros(T, size(A,1), n_colB * n_colC)
    end

    Ā = zeros(T, n_rowC, n_rowB)
    ĀB = zeros(T, n_rowC, n_colB)
    CĀB = zeros(T, n_colC, n_colB)

    # Linked-list row index: O(nnz_in_row) per row instead of O(nnz) for A[row,:]
    A_csc = A isa SparseMatrixCSC ? A : A.A
    A_rv   = SparseArrays.rowvals(A_csc)
    A_nzv  = nonzeros(A_csc)
    A_cp   = SparseArrays.getcolptr(A_csc)
    nnzA_ll = nnz(A_csc)
    n_cols_A = size(A_csc, 2)
    row_head = zeros(Int, size(A_csc, 1))
    row_next = zeros(Int, nnzA_ll)
    nz_col   = Vector{Int}(undef, nnzA_ll)
    @inbounds for col in n_cols_A:-1:1
        for idx in A_cp[col]:(A_cp[col + 1] - 1)
            r = A_rv[idx]
            row_next[idx] = row_head[r]
            row_head[r] = idx
            nz_col[idx] = col
        end
    end

    α = .7 # speed of Vector increase
    k = 0

    @inbounds for row in eachindex(row_head)
        row_head[row] == 0 && continue
        fill!(Ā, zero(T))
        p = row_head[row]
        while p != 0
            Ā[nz_col[p]] = T(A_nzv[p])
            p = row_next[p]
        end
        ℒ.mul!(ĀB, Ā, B)
        ℒ.mul!(CĀB, C', ĀB)
        
        if sparse
            for (i,v) in enumerate(CĀB)
                if abs(v) > eps()
                    k += 1

                    if k > estimated_nnz
                        estimated_nnz += min(size(A,1) * n_colB * n_colC, max(10000, Int(ceil((α - 1) * estimated_nnz + (1 - α) * size(A,1) * n_colB * n_colC))))
                        
                        resize!(I, estimated_nnz)
                        resize!(J, estimated_nnz)
                        resize!(V, estimated_nnz)
                    end

                    I[k] = row
                    J[k] = i
                    V[k] = v
                end
            end
        else
            @views copyto!(X[row,:], CĀB)
        end
    end

    if sparse
        resize!(I, k)
        resize!(J, k)
        resize!(V, k)

        klasttouch = sparse_preallocation[4] # Vector{Ti}(undef, n)
        csrrowptr  = sparse_preallocation[5] # Vector{Ti}(undef, m + 1)
        csrcolval  = sparse_preallocation[6] # Vector{Ti}(undef, length(I))
        csrnzval   = sparse_preallocation[7] # Vector{Tv}(undef, length(I))

        resize!(klasttouch, n_colB * n_colC)
        resize!(csrrowptr, size(A, 1) + 1)
        resize!(csrcolval, length(I))
        resize!(csrnzval, length(I))

        if length(I) >= n_colB * n_colC + 1
            out = sparse!(I, J, V, size(A, 1), n_colB * n_colC, +, klasttouch, csrrowptr, csrcolval, csrnzval, I, J, V)
        else
            out = SparseArrays.sparse(I, J, V, size(A, 1), n_colB * n_colC)
        end
        # if reused_sparse_buffers
        #     out = copy(out)
        # end
        # out = sparse!(I, J, V, size(A, 1), n_colB * n_colC)   
    else
        out = choose_matrix_format(X)
    end
    
    return out
end




@unstable function mat_mult_kron(A::DenseMatrix{R},
                        B::AbstractMatrix{T},
                        C::AbstractMatrix{T};
                        sparse_preallocation::Tuple{Vector{Int}, Vector{Int}, Vector{T}, Vector{Int}, Vector{Int}, Vector{Int}, Vector{T}} = (Int[], Int[], T[], Int[], Int[], Int[], T[]),
                        sparse::Bool = false) where {R <: Real, T <: Real}
    n_rowB = size(B,1)
    n_colB = size(B,2)

    n_rowC = size(C,1)
    n_colC = size(C,2)

    X = zeros(T, size(A,1), n_colB * n_colC)

    # vals = T[]
    # rows = Int[]
    # cols = Int[]

    Ā = zeros(T, n_rowC, n_rowB)
    ĀB = zeros(T, n_rowC, n_colB)
    CĀB = zeros(T, n_colC, n_colB)

    # Polyester.@batch threadlocal = (Vector{T}(), Vector{Int}(), Vector{Int}()) for row in rv |> unique
    r = 1
    @inbounds for row in eachrow(A)
        @views copyto!(Ā, row)
        ℒ.mul!(ĀB, Ā, B)
        ℒ.mul!(CĀB, C', ĀB)
        
        @views copyto!(X[r,:], CĀB)
        r += 1
    end

    return choose_matrix_format(X)
    #     for (i,v) in enumerate(CĀB)
    #         if abs(v) > eps()
    #             push!(rows, row)
    #             push!(cols, i)
    #             push!(vals, v)
    #         end
    #     end
    # end

    # if VERSION >= v"1.10"
    #     return sparse!(rows,cols,vals,size(A,1),n_colB*n_colC)   
    # else
    #     return sparse(rows,cols,vals,size(A,1),n_colB*n_colC)   
    # end
end

# Loop-based compressed permuted mixed Kronecker product.
# Computes  U₃ * (kron(A,σ) + P₁ₗ̄*kron(A,σ)*P₁ᵣ̃ + P₂ₗ̄*kron(A,σ)*P₂ᵣ̃) * C₃
# directly in compressed (sorted-triple) space without forming any n³×n³ intermediates.
#
# A is nr×nc (may be rectangular),  σ is nr²×nc².
# Output is mr₃×mc₃ sparse where mr₃ = nr(nr+1)(nr+2)/6, mc₃ = nc(nc+1)(nc+2)/6.
#
# The uncompressed entry at row (i,j,k) col (a,b,c) of the sum is:
#   A[i,a]*σ[(j-1)*nr+k,(b-1)*nc+c]                   (identity)
# + A[j,b]*σ[(i-1)*nr+k,(a-1)*nc+c]                   (P₁: swap i↔j rows, a↔b cols)
# + A[j,b]*σ[(k-1)*nr+i,(c-1)*nc+a]                   (P₂: cycle (i,j,k)→(j,k,i), (a,b,c)→(b,c,a))
#
# Compression: U₃ sums over all row permutations that sort to (i₁≥j₁≥k₁);
#              C₃ selects the sorted column representative (α≥β≥γ).
function compressed_permuted_mixed_kron(A::AbstractMatrix{T}, σ::AbstractMatrix;
                    tol::AbstractFloat = eps(),
                    sparse_preallocation::Tuple{Vector{Int}, Vector{Int}, Vector{T}, Vector{Int}, Vector{Int}, Vector{Int}, Vector{T}} = (Int[], Int[], T[], Int[], Int[], Int[], T[])) where T <: Real

    nr = size(A, 1)
    nc = size(A, 2)
    size(σ) == (nr^2, nc^2) || throw(DimensionMismatch("σ must be $(nr^2)×$(nc^2), got $(size(σ))"))

    # Sparse copies for support-aware iteration.
    As = A isa SparseMatrixCSC{T, Int} ? A : sparse(T.(A))
    σs = σ isa SparseMatrixCSC{T, Int} ? σ : sparse(T.(σ))

    rv_A = SparseArrays.rowvals(As)
    nzv_A = nonzeros(As)
    rv_σ = SparseArrays.rowvals(σs)
    nzv_σ = nonzeros(σs)

    ranges_A = Vector{UnitRange{Int}}(undef, nc)
    ranges_σ = Vector{UnitRange{Int}}(undef, nc^2)
    @inbounds for col in 1:nc
        ranges_A[col] = SparseArrays.nzrange(As, col)
    end
    @inbounds for col in 1:(nc^2)
        ranges_σ[col] = SparseArrays.nzrange(σs, col)
    end

    mr₃ = nr * (nr + 1) * (nr + 2) ÷ 6
    mc₃ = nc * (nc + 1) * (nc + 2) ÷ 6

    # --- sparse buffer management (same pattern as compressed_kron³) ---
    if length(sparse_preallocation[1]) == 0
        estimated_nnz = max(min(mr₃, mc₃), 10000)

        resize!(sparse_preallocation[1], estimated_nnz)
        resize!(sparse_preallocation[2], estimated_nnz)
        resize!(sparse_preallocation[3], estimated_nnz)
    else
        estimated_nnz = length(sparse_preallocation[3])

        resize!(sparse_preallocation[1], estimated_nnz)
        resize!(sparse_preallocation[2], estimated_nnz)
        resize!(sparse_preallocation[3], estimated_nnz)
    end

    II = sparse_preallocation[1]
    JJ = sparse_preallocation[2]
    VV = sparse_preallocation[3]

    cnt = 0   # non-zero counter

    # Iterate sorted output columns first (α ≥ β ≥ γ). For each column triple,
    # only traverse non-zero supports from the relevant A and σ columns.
    for α in 1:nc
        rng_Aα = ranges_A[α]
        for β in 1:α
            rng_Aβ = ranges_A[β]
            for γ in 1:β
                rng_Aγ = ranges_A[γ]

                σ_col_βγ = (β - 1) * nc + γ
                σ_col_αγ = (α - 1) * nc + γ
                σ_col_αβ = (α - 1) * nc + β

                rng_σβγ = ranges_σ[σ_col_βγ]
                rng_σαγ = ranges_σ[σ_col_αγ]
                rng_σαβ = ranges_σ[σ_col_αβ]

                has_t1 = !isempty(rng_Aα) && !isempty(rng_σβγ)
                has_t2 = !isempty(rng_Aβ) && !isempty(rng_σαγ)
                has_t3 = !isempty(rng_Aγ) && !isempty(rng_σαβ)

                (has_t1 || has_t2 || has_t3) || continue

                col = (α - 1) * α * (α + 1) ÷ 6 + (β - 1) * β ÷ 2 + γ

                # term 1: A[p, α] * σ[(q, r), (β, γ)]
                if has_t1
                    @inbounds for ia in rng_Aα
                        p = rv_A[ia]
                        a_val = nzv_A[ia]

                        for is in rng_σβγ
                            qr = rv_σ[is]
                            q = (qr - 1) ÷ nr + 1
                            r = qr - (q - 1) * nr

                            val = a_val * nzv_σ[is]
                            abs(val) > tol || continue

                            i1 = p
                            j1 = q
                            k1 = r

                            if i1 < j1
                                i1, j1 = j1, i1
                            end
                            if j1 < k1
                                j1, k1 = k1, j1
                            end
                            if i1 < j1
                                i1, j1 = j1, i1
                            end

                            row = (i1 - 1) * i1 * (i1 + 1) ÷ 6 + (j1 - 1) * j1 ÷ 2 + k1

                            cnt += 1
                            if cnt > estimated_nnz
                                estimated_nnz += Int(ceil(max(1000, estimated_nnz * 0.1)))
                                estimated_nnz = min(mr₃ * mc₃, estimated_nnz)
                                resize!(II, estimated_nnz)
                                resize!(JJ, estimated_nnz)
                                resize!(VV, estimated_nnz)
                            end

                            II[cnt] = row
                            JJ[cnt] = col
                            VV[cnt] = val
                        end
                    end
                end

                # term 2: A[q, β] * σ[(p, r), (α, γ)]
                if has_t2
                    @inbounds for ia in rng_Aβ
                        q = rv_A[ia]
                        a_val = nzv_A[ia]

                        for is in rng_σαγ
                            pr = rv_σ[is]
                            p = (pr - 1) ÷ nr + 1
                            r = pr - (p - 1) * nr

                            val = a_val * nzv_σ[is]
                            abs(val) > tol || continue

                            i1 = p
                            j1 = q
                            k1 = r

                            if i1 < j1
                                i1, j1 = j1, i1
                            end
                            if j1 < k1
                                j1, k1 = k1, j1
                            end
                            if i1 < j1
                                i1, j1 = j1, i1
                            end

                            row = (i1 - 1) * i1 * (i1 + 1) ÷ 6 + (j1 - 1) * j1 ÷ 2 + k1

                            cnt += 1
                            if cnt > estimated_nnz
                                estimated_nnz += Int(ceil(max(1000, estimated_nnz * 0.1)))
                                estimated_nnz = min(mr₃ * mc₃, estimated_nnz)
                                resize!(II, estimated_nnz)
                                resize!(JJ, estimated_nnz)
                                resize!(VV, estimated_nnz)
                            end

                            II[cnt] = row
                            JJ[cnt] = col
                            VV[cnt] = val
                        end
                    end
                end

                # term 3: A[r, γ] * σ[(p, q), (α, β)]
                if has_t3
                    @inbounds for ia in rng_Aγ
                        r = rv_A[ia]
                        a_val = nzv_A[ia]

                        for is in rng_σαβ
                            pq = rv_σ[is]
                            p = (pq - 1) ÷ nr + 1
                            q = pq - (p - 1) * nr

                            val = a_val * nzv_σ[is]
                            abs(val) > tol || continue

                            i1 = p
                            j1 = q
                            k1 = r

                            if i1 < j1
                                i1, j1 = j1, i1
                            end
                            if j1 < k1
                                j1, k1 = k1, j1
                            end
                            if i1 < j1
                                i1, j1 = j1, i1
                            end

                            row = (i1 - 1) * i1 * (i1 + 1) ÷ 6 + (j1 - 1) * j1 ÷ 2 + k1

                            cnt += 1
                            if cnt > estimated_nnz
                                estimated_nnz += Int(ceil(max(1000, estimated_nnz * 0.1)))
                                estimated_nnz = min(mr₃ * mc₃, estimated_nnz)
                                resize!(II, estimated_nnz)
                                resize!(JJ, estimated_nnz)
                                resize!(VV, estimated_nnz)
                            end

                            II[cnt] = row
                            JJ[cnt] = col
                            VV[cnt] = val
                        end
                    end
                end
            end
        end
    end

    resize!(II, cnt)
    resize!(JJ, cnt)
    resize!(VV, cnt)

    # Assemble sparse matrix using preallocated CSR workspace
    klasttouch = sparse_preallocation[4]
    csrrowptr  = sparse_preallocation[5]
    csrcolval  = sparse_preallocation[6]
    csrnzval   = sparse_preallocation[7]

    resize!(klasttouch, mc₃)
    resize!(csrrowptr, mr₃ + 1)
    resize!(csrcolval, length(II))
    resize!(csrnzval, length(II))

    out = if length(II) >= mc₃ + 1
        sparse!(II, JJ, VV, mr₃, mc₃, +, klasttouch, csrrowptr, csrcolval, csrnzval, II, JJ, VV)
    else
        SparseArrays.sparse(II, JJ, VV, mr₃, mc₃)
    end

    if tol > 0
        droptol!(out, tol)
    end

    return out
end

# Fused  M * compressed_permuted_mixed_kron(A, σ)
# Computes the product without materializing the large mr₃×mc₃ intermediate.
# M is m × mr₃ sparse, A is nr × nc, σ is nr² × nc².  Output: m × mc₃ sparse.
function mul_compressed_permuted_mixed_kron(M::SparseMatrixCSC, A::AbstractMatrix{T}, σ::AbstractMatrix;
                    tol::AbstractFloat = eps(),
                    sparse_preallocation::Tuple{Vector{Int}, Vector{Int}, Vector{T}, Vector{Int}, Vector{Int}, Vector{Int}, Vector{T}} = (Int[], Int[], T[], Int[], Int[], Int[], T[])) where T <: Real

    nr = size(A, 1)
    nc = size(A, 2)
    m  = size(M, 1)
    mr₃ = nr * (nr + 1) * (nr + 2) ÷ 6
    mc₃ = nc * (nc + 1) * (nc + 2) ÷ 6

    size(σ) == (nr^2, nc^2) || throw(DimensionMismatch("σ must be $(nr^2)×$(nc^2), got $(size(σ))"))
    size(M, 2) == mr₃ || throw(DimensionMismatch("M must have $mr₃ columns, got $(size(M, 2))"))

    # Sparse copies for support-aware iteration
    As = A isa SparseMatrixCSC{T, Int} ? A : sparse(T.(A))
    σs = σ isa SparseMatrixCSC{T, Int} ? σ : sparse(T.(σ))

    rv_A = SparseArrays.rowvals(As)
    nzv_A = nonzeros(As)
    rv_σ = SparseArrays.rowvals(σs)
    nzv_σ = nonzeros(σs)
    rv_M = SparseArrays.rowvals(M)
    nzv_M = nonzeros(M)

    ranges_A = Vector{UnitRange{Int}}(undef, nc)
    ranges_σ = Vector{UnitRange{Int}}(undef, nc^2)
    @inbounds for col in 1:nc
        ranges_A[col] = SparseArrays.nzrange(As, col)
    end
    @inbounds for col in 1:(nc^2)
        ranges_σ[col] = SparseArrays.nzrange(σs, col)
    end

    # Small result buffer (size m, not mr₃)
    result_col = zeros(T, m)

    # --- sparse IJV buffer management ---
    if length(sparse_preallocation[1]) == 0
        estimated_nnz = max(min(m * mc₃ ÷ 4, m * mc₃), 10000)
        resize!(sparse_preallocation[1], estimated_nnz)
        resize!(sparse_preallocation[2], estimated_nnz)
        resize!(sparse_preallocation[3], estimated_nnz)
    else
        estimated_nnz = length(sparse_preallocation[3])
        resize!(sparse_preallocation[1], estimated_nnz)
        resize!(sparse_preallocation[2], estimated_nnz)
        resize!(sparse_preallocation[3], estimated_nnz)
    end

    II = sparse_preallocation[1]
    JJ = sparse_preallocation[2]
    VV = sparse_preallocation[3]
    cnt = 0

    for α in 1:nc
        rng_Aα = ranges_A[α]
        for β in 1:α
            rng_Aβ = ranges_A[β]
            for γ in 1:β
                rng_Aγ = ranges_A[γ]

                σ_col_βγ = (β - 1) * nc + γ
                σ_col_αγ = (α - 1) * nc + γ
                σ_col_αβ = (α - 1) * nc + β

                rng_σβγ = ranges_σ[σ_col_βγ]
                rng_σαγ = ranges_σ[σ_col_αγ]
                rng_σαβ = ranges_σ[σ_col_αβ]

                has_t1 = !isempty(rng_Aα) && !isempty(rng_σβγ)
                has_t2 = !isempty(rng_Aβ) && !isempty(rng_σαγ)
                has_t3 = !isempty(rng_Aγ) && !isempty(rng_σαβ)

                (has_t1 || has_t2 || has_t3) || continue

                col = (α - 1) * α * (α + 1) ÷ 6 + (β - 1) * β ÷ 2 + γ

                fill!(result_col, zero(T))

                # term 1: A[p, α] * σ[(q,r), (β,γ)] — scatter through M
                if has_t1
                    @inbounds for ia in rng_Aα
                        p = rv_A[ia]
                        a_val = nzv_A[ia]
                        for is in rng_σβγ
                            qr = rv_σ[is]
                            q = (qr - 1) ÷ nr + 1
                            r = qr - (q - 1) * nr
                            val = a_val * nzv_σ[is]
                            abs(val) > tol || continue
                            i1 = p; j1 = q; k1 = r
                            if i1 < j1; i1, j1 = j1, i1; end
                            if j1 < k1; j1, k1 = k1, j1; end
                            if i1 < j1; i1, j1 = j1, i1; end
                            row = (i1 - 1) * i1 * (i1 + 1) ÷ 6 + (j1 - 1) * j1 ÷ 2 + k1
                            rng_M = SparseArrays.nzrange(M, row)
                            for p_M in rng_M
                                result_col[rv_M[p_M]] += nzv_M[p_M] * val
                            end
                        end
                    end
                end

                # term 2: A[q, β] * σ[(p,r), (α,γ)] — scatter through M
                if has_t2
                    @inbounds for ia in rng_Aβ
                        q = rv_A[ia]
                        a_val = nzv_A[ia]
                        for is in rng_σαγ
                            pr = rv_σ[is]
                            p = (pr - 1) ÷ nr + 1
                            r = pr - (p - 1) * nr
                            val = a_val * nzv_σ[is]
                            abs(val) > tol || continue
                            i1 = p; j1 = q; k1 = r
                            if i1 < j1; i1, j1 = j1, i1; end
                            if j1 < k1; j1, k1 = k1, j1; end
                            if i1 < j1; i1, j1 = j1, i1; end
                            row = (i1 - 1) * i1 * (i1 + 1) ÷ 6 + (j1 - 1) * j1 ÷ 2 + k1
                            rng_M = SparseArrays.nzrange(M, row)
                            for p_M in rng_M
                                result_col[rv_M[p_M]] += nzv_M[p_M] * val
                            end
                        end
                    end
                end

                # term 3: A[r, γ] * σ[(p,q), (α,β)] — scatter through M
                if has_t3
                    @inbounds for ia in rng_Aγ
                        r = rv_A[ia]
                        a_val = nzv_A[ia]
                        for is in rng_σαβ
                            pq = rv_σ[is]
                            p = (pq - 1) ÷ nr + 1
                            q = pq - (p - 1) * nr
                            val = a_val * nzv_σ[is]
                            abs(val) > tol || continue
                            i1 = p; j1 = q; k1 = r
                            if i1 < j1; i1, j1 = j1, i1; end
                            if j1 < k1; j1, k1 = k1, j1; end
                            if i1 < j1; i1, j1 = j1, i1; end
                            row = (i1 - 1) * i1 * (i1 + 1) ÷ 6 + (j1 - 1) * j1 ÷ 2 + k1
                            rng_M = SparseArrays.nzrange(M, row)
                            for p_M in rng_M
                                result_col[rv_M[p_M]] += nzv_M[p_M] * val
                            end
                        end
                    end
                end

                # Extract nonzeros into IJV
                @inbounds for i in 1:m
                    v = result_col[i]
                    if abs(v) > tol
                        cnt += 1
                        if cnt > estimated_nnz
                            estimated_nnz += Int(ceil(max(1000, estimated_nnz * 0.1)))
                            estimated_nnz = min(m * mc₃, estimated_nnz)
                            resize!(II, estimated_nnz)
                            resize!(JJ, estimated_nnz)
                            resize!(VV, estimated_nnz)
                        end
                        II[cnt] = i
                        JJ[cnt] = col
                        VV[cnt] = v
                    end
                end
            end
        end
    end

    resize!(II, cnt)
    resize!(JJ, cnt)
    resize!(VV, cnt)

    # Sparse assembly
    klasttouch = sparse_preallocation[4]
    csrrowptr  = sparse_preallocation[5]
    csrcolval  = sparse_preallocation[6]
    csrnzval   = sparse_preallocation[7]

    resize!(klasttouch, mc₃)
    resize!(csrrowptr, m + 1)
    resize!(csrcolval, length(II))
    resize!(csrnzval, length(II))

    out = if length(II) >= mc₃ + 1
        sparse!(II, JJ, VV, m, mc₃, +, klasttouch, csrrowptr, csrcolval, csrnzval, II, JJ, VV)
    else
        SparseArrays.sparse(II, JJ, VV, m, mc₃)
    end

    if tol > 0
        droptol!(out, tol)
    end

    return out
end

function compressed_kron³(a::AbstractMatrix{T};
                    rowmask::Vector{Int} = Int[],
                    colmask::Vector{Int} = Int[],
                    # timer::TimerOutput = TimerOutput(),
                    tol::AbstractFloat = eps(),
                    sparse_preallocation::Tuple{Vector{Int}, Vector{Int}, Vector{T}, Vector{Int}, Vector{Int}, Vector{Int}, Vector{T}} = (Int[], Int[], T[], Int[], Int[], Int[], T[])) where T <: Real
    # @timeit_debug timer "Compressed 3rd kronecker power" begin
          
    # @timeit_debug timer "Preallocation" begin
    
    a_is_adjoint = typeof(a) <: ℒ.Adjoint{T,Matrix{T}}
    reused_sparse_buffers = length(sparse_preallocation[1]) > 0
    
    if a_is_adjoint
        â = copy(a')
        
        rmask = colmask
        colmask = rowmask
        rowmask = rmask
    elseif typeof(a) <: DenseMatrix{T}
        â = copy(a)
    else
        â = convert(Matrix, a)  # Convert to dense matrix for faster access
    end
    # Get the number of rows and columns
    n_rows, n_cols = size(â)
    
    # Calculate the number of unique triplet indices for rows and columns
    m3_rows = n_rows * (n_rows + 1) * (n_rows + 2) ÷ 6    # For rows: i ≤ j ≤ k
    m3_cols = n_cols * (n_cols + 1) * (n_cols + 2) ÷ 6    # For columns: i ≤ j ≤ k

    if rowmask == Int[0] || colmask == Int[0]
        if a_is_adjoint
            return spzeros(T, m3_cols, m3_rows)
        else
            return spzeros(T, m3_rows, m3_cols)
        end
    end
    # Extract unique nonzero row/col indices directly from dense matrix
    ui, uj, lennz = dense_nz_structure(â)

    m3_c = length(colmask) > 0 ? length(colmask) : m3_cols
    m3_r = length(rowmask) > 0 ? length(rowmask) : m3_rows

    m3_exp = (length(colmask) > 0 || length(rowmask) > 0) ? 3 : 4

    if length(sparse_preallocation[1]) == 0
        estimated_nnz = floor(Int, max(m3_r * m3_c * (lennz / length(â)) ^ m3_exp, 10000))

        resize!(sparse_preallocation[1], estimated_nnz)
        resize!(sparse_preallocation[2], estimated_nnz)
        resize!(sparse_preallocation[3], estimated_nnz)

        I = sparse_preallocation[1]
        J = sparse_preallocation[2]
        V = sparse_preallocation[3]
    else
        estimated_nnz = length(sparse_preallocation[3])

        resize!(sparse_preallocation[1], estimated_nnz)
        resize!(sparse_preallocation[2], estimated_nnz)
        resize!(sparse_preallocation[3], estimated_nnz)

        I = sparse_preallocation[1]
        J = sparse_preallocation[2]
        V = sparse_preallocation[3]
    end

    # k = Threads.Atomic{Int}(0)  # Counter for non-zero entries
    # k̄ = Threads.Atomic{Int}(0)  # effectively slower than the non-threaded version

    k = 0


    # @timeit_debug timer "Loop" begin
    # Triple nested loops for (i1 ≤ j1 ≤ k1) and (i2 ≤ j2 ≤ k2)
    # Polyester.@batch threadlocal=(Vector{Int}(), Vector{Int}(), Vector{T}()) for i1 in ui
    # Polyester.@batch minbatch = 10 for i1 in ui
    # Threads.@threads for i1 in ui
    norowmask = length(rowmask) == 0
    nocolmask = length(colmask) == 0
    rowmask_lookup = norowmask ? BitVector() : falses(m3_rows)
    colmask_lookup = nocolmask ? BitVector() : falses(m3_cols)

    if !norowmask && rowmask != Int[0]
        @inbounds for r in rowmask
            if 1 <= r <= m3_rows
                rowmask_lookup[r] = true
            end
        end
    end
    if !nocolmask && colmask != Int[0]
        @inbounds for c in colmask
            if 1 <= c <= m3_cols
                colmask_lookup[c] = true
            end
        end
    end

    n_ui = length(ui)
    n_uj = length(uj)

    for idx_i1 in 1:n_ui
        @inbounds i1 = ui[idx_i1]
        for idx_j1 in 1:idx_i1
            @inbounds j1 = ui[idx_j1]
            for idx_k1 in 1:idx_j1
                @inbounds k1 = ui[idx_k1]

                row = (i1-1) * i1 * (i1+1) ÷ 6 + (j1-1) * j1 ÷ 2 + k1

                if norowmask || rowmask_lookup[row]
                    # Divisor depends only on the row triple
                    if i1 == j1
                        divisor = i1 == k1 ? 6 : 2
                    else
                        divisor = (i1 ≠ k1 && j1 ≠ k1) ? 1 : 2
                    end

                    for idx_i2 in 1:n_uj
                        @inbounds i2 = uj[idx_i2]
                        # Hoist i2-dependent reads
                        @inbounds aii = â[i1, i2]
                        @inbounds aji = â[j1, i2]
                        @inbounds aki = â[k1, i2]

                        for idx_j2 in 1:idx_i2
                            @inbounds j2 = uj[idx_j2]
                            # Hoist j2-dependent reads
                            @inbounds aij = â[i1, j2]
                            @inbounds ajj = â[j1, j2]
                            @inbounds akj = â[k1, j2]

                            # Precompute sub-expressions for the k2 inner loop
                            p1 = aii * ajj + aij * aji  # coefficient of akk
                            p2 = aii * akj + aij * aki  # coefficient of ajk
                            p3 = aji * akj + ajj * aki  # coefficient of aik
                            col_partial = (i2-1) * i2 * (i2+1) ÷ 6 + (j2-1) * j2 ÷ 2

                            for idx_k2 in 1:idx_j2
                                @inbounds k2 = uj[idx_k2]
                                @inbounds aik = â[i1, k2]
                                @inbounds ajk = â[j1, k2]
                                @inbounds akk = â[k1, k2]

                                val = akk * p1 + ajk * p2 + aik * p3

                                if abs(val) > tol
                                    col = col_partial + k2

                                    if nocolmask || colmask_lookup[col]
                                        k += 1

                                        if k > estimated_nnz
                                            estimated_nnz += Int(ceil(max(1000, estimated_nnz * .1)))
                                            estimated_nnz = min(m3_cols * m3_rows, estimated_nnz)
                                            resize!(I, estimated_nnz)
                                            resize!(J, estimated_nnz)
                                            resize!(V, estimated_nnz)
                                        end

                                        I[k] = row
                                        J[k] = col
                                        V[k] = val / divisor
                                    end
                                end
                            end
                        end
                    end
                end
            end
        end
    end

    # end # timeit_debug

    # @timeit_debug timer "Resize" begin

    # out = map(fetch, threadlocal)

    # I = mapreduce(v -> v[1], vcat, out)
    # J = mapreduce(v -> v[2], vcat, out)
    # V = mapreduce(v -> v[3], vcat, out)

    # # Resize the index and value arrays to the actual number of entries
    # resize!(I, k̄[])
    # resize!(J, k̄[])
    # resize!(V, k̄[]) 
    resize!(I, k)
    resize!(J, k)
    resize!(V, k)

    # end # timeit_debug
    # end # timeit_debug

    # Create the sparse matrix from the collected indices and values
    if a_is_adjoint
        klasttouch = sparse_preallocation[4] # Vector{Ti}(undef, n)
        csrrowptr  = sparse_preallocation[5] # Vector{Ti}(undef, m + 1)
        csrcolval  = sparse_preallocation[6] # Vector{Ti}(undef, length(I))
        csrnzval   = sparse_preallocation[7] # Vector{Tv}(undef, length(I))

        resize!(klasttouch, m3_rows)
        resize!(csrrowptr, m3_cols + 1)
        resize!(csrcolval, length(J))
        resize!(csrnzval, length(J))

        out = sparse!(J, I, V, m3_cols, m3_rows, +, klasttouch, csrrowptr, csrcolval, csrnzval, J, I, V)
        # out = sparse!(J, I, V, m3_cols, m3_rows)
    else
        klasttouch = sparse_preallocation[4] # Vector{Ti}(undef, n)
        csrrowptr  = sparse_preallocation[5] # Vector{Ti}(undef, m + 1)
        csrcolval  = sparse_preallocation[6] # Vector{Ti}(undef, length(I))
        csrnzval   = sparse_preallocation[7] # Vector{Tv}(undef, length(I))

        resize!(klasttouch, m3_cols)
        resize!(csrrowptr, m3_rows + 1)
        resize!(csrcolval, length(I))
        resize!(csrnzval, length(I))

        out = sparse!(I, J, V, m3_rows, m3_cols, +, klasttouch, csrrowptr, csrcolval, csrnzval, I, J, V)
        # out = sparse!(I, J, V, m3_rows, m3_cols)
    end

    # if reused_sparse_buffers
    #     out = copy(out)
    # end

    return out
end

# Fused  M * compressed_kron³(a)
# Computes the product without materializing the large mr₃×mc₃ intermediate.
# M is m × mr₃ sparse, a is n_rows × n_cols.  Output: m × mc₃ sparse.
# Row-outer / col-inner with sorted bounded ranges + direct IJV scatter.
# nzrange(M, row) checked once per row triple — skips ALL col iterations.
# Duplicate (I,J) entries resolved by sparse!(+).
function mul_compressed_kron³(M::SparseMatrixCSC, a::AbstractMatrix{T};
                    tol::AbstractFloat = eps(),
                    dense_max_elements::Int = 250_000_000,
                    sparse_preallocation::Tuple{Vector{Int}, Vector{Int}, Vector{T}, Vector{Int}, Vector{Int}, Vector{Int}, Vector{T}} = (Int[], Int[], T[], Int[], Int[], Int[], T[])) where T <: Real

    if typeof(a) <: DenseMatrix{T}
        â = a
    else
        â = convert(Matrix, a)
    end

    n_rows, n_cols = size(â)
    m = size(M, 1)
    m3_rows = n_rows * (n_rows + 1) * (n_rows + 2) ÷ 6
    m3_cols = n_cols * (n_cols + 1) * (n_cols + 2) ÷ 6

    size(M, 2) == m3_rows || throw(DimensionMismatch("M must have $m3_rows columns, got $(size(M, 2))"))

    rv_M = SparseArrays.rowvals(M)
    nzv_M = nonzeros(M)

    # Extract unique nonzero row/col indices directly from dense matrix
    ui, uj, lennz = dense_nz_structure(â)
    n_ui = length(ui)
    n_uj = length(uj)

    # Row-slice cache: pack â[row, uj[:]] into compact contiguous vectors
    # for cache-friendly access in the inner kernel (stride-1 vs stride-nrows)
    row_cache_i = Vector{T}(undef, n_uj)
    row_cache_j = Vector{T}(undef, n_uj)
    row_cache_k = Vector{T}(undef, n_uj)

    # Dense accumulator when the output fits (m × m3_cols elements). The IJV
    # scatter below stores one entry per (row triple, column triple, nonzero
    # of M) before duplicates are summed; on large models (NAWM: m = 230,
    # m3_cols = 357,760) that is far more than the output itself and runs out
    # of memory.
    dense_out = m * m3_cols ≤ dense_max_elements
    out_d = dense_out ? zeros(T, m, m3_cols) : zeros(T, 0, 0)

    # --- sparse IJV buffer management ---
    if dense_out
        estimated_nnz = 0
    elseif length(sparse_preallocation[1]) == 0
        estimated_nnz = floor(Int, max(m * m3_cols * (lennz / length(â)) ^ 4, 10000))
        resize!(sparse_preallocation[1], estimated_nnz)
        resize!(sparse_preallocation[2], estimated_nnz)
        resize!(sparse_preallocation[3], estimated_nnz)
    else
        estimated_nnz = length(sparse_preallocation[3])
        resize!(sparse_preallocation[1], estimated_nnz)
        resize!(sparse_preallocation[2], estimated_nnz)
        resize!(sparse_preallocation[3], estimated_nnz)
    end

    I = sparse_preallocation[1]
    J = sparse_preallocation[2]
    V = sparse_preallocation[3]
    k = 0

    # Row-outer loop: row triples (i1 ≥ j1 ≥ k1) with bounded index ranges
    for idx_i1 in 1:n_ui
        @inbounds i1 = ui[idx_i1]
        for idx_j1 in 1:idx_i1                 # j1 ≤ i1 by construction
            @inbounds j1 = ui[idx_j1]
            for idx_k1 in 1:idx_j1             # k1 ≤ j1 by construction
                @inbounds k1 = ui[idx_k1]

                row = (i1 - 1) * i1 * (i1 + 1) ÷ 6 + (j1 - 1) * j1 ÷ 2 + k1

                # nzrange checked ONCE per row triple — skips ALL col iterations
                rng_M = SparseArrays.nzrange(M, row)
                isempty(rng_M) && continue

                # Divisor depends only on row triple; precompute reciprocal
                # to replace division with multiplication in the inner loop
                if i1 == j1
                    divisor = i1 == k1 ? 6 : 2
                else
                    divisor = (i1 ≠ k1 && j1 ≠ k1) ? 1 : 2
                end
                inv_divisor = one(T) / divisor

                # Fill row caches for this (i1, j1, k1) triple —
                # sequential stride-1 reads instead of indirect stride-nrows
                @inbounds for c in 1:n_uj
                    col_idx = uj[c]
                    row_cache_i[c] = â[i1, col_idx]
                    row_cache_j[c] = â[j1, col_idx]
                    row_cache_k[c] = â[k1, col_idx]
                end

                # Col-inner loop: column triples (i2 ≥ j2 ≥ k2) with bounded ranges
                for idx_i2 in 1:n_uj
                    @inbounds i2 = uj[idx_i2]
                    # Hoist i2-dependent reads from row cache
                    @inbounds aii = row_cache_i[idx_i2]
                    @inbounds aji = row_cache_j[idx_i2]
                    @inbounds aki = row_cache_k[idx_i2]

                    for idx_j2 in 1:idx_i2
                        @inbounds j2 = uj[idx_j2]
                        # Hoist j2-dependent reads from row cache
                        @inbounds aij = row_cache_i[idx_j2]
                        @inbounds ajj = row_cache_j[idx_j2]
                        @inbounds akj = row_cache_k[idx_j2]

                        # Precompute sub-expressions for the k2 inner loop
                        p1 = aii * ajj + aij * aji
                        p2 = aii * akj + aij * aki
                        p3 = aji * akj + ajj * aki
                        col_partial = (i2 - 1) * i2 * (i2 + 1) ÷ 6 + (j2 - 1) * j2 ÷ 2

                        for idx_k2 in 1:idx_j2
                            @inbounds k2 = uj[idx_k2]
                            @inbounds aik = row_cache_i[idx_k2]
                            @inbounds ajk = row_cache_j[idx_k2]
                            @inbounds akk = row_cache_k[idx_k2]

                            val = akk * p1 + ajk * p2 + aik * p3

                            if abs(val) > tol
                                scaled_val = val * inv_divisor
                                col = col_partial + k2

                                if dense_out
                                    @inbounds for p_M in rng_M
                                        out_d[rv_M[p_M], col] += nzv_M[p_M] * scaled_val
                                    end
                                    continue
                                end
                                # Direct IJV scatter through M[:, row]
                                for p_M in rng_M
                                    k += 1
                                    if k > estimated_nnz
                                        estimated_nnz = k + max(1000, k ÷ 10)
                                        resize!(I, estimated_nnz)
                                        resize!(J, estimated_nnz)
                                        resize!(V, estimated_nnz)
                                    end
                                    I[k] = @inbounds rv_M[p_M]
                                    J[k] = col
                                    V[k] = @inbounds(nzv_M[p_M]) * scaled_val
                                end
                            end
                        end
                    end
                end
            end
        end
    end

    if dense_out
        if tol > 0
            @inbounds for idx in eachindex(out_d)
                abs(out_d[idx]) ≤ tol && (out_d[idx] = zero(T))
            end
        end
        return sparse(out_d)
    end

    resize!(I, k)
    resize!(J, k)
    resize!(V, k)

    # Sparse assembly — sparse!(+) resolves duplicate (I,J) entries
    klasttouch = sparse_preallocation[4]
    csrrowptr  = sparse_preallocation[5]
    csrcolval  = sparse_preallocation[6]
    csrnzval   = sparse_preallocation[7]

    resize!(klasttouch, m3_cols)
    resize!(csrrowptr, m + 1)
    resize!(csrcolval, length(I))
    resize!(csrnzval, length(I))

    out = if length(I) >= m3_cols + 1
        sparse!(I, J, V, m, m3_cols, +, klasttouch, csrrowptr, csrcolval, csrnzval, I, J, V)
    else
        SparseArrays.sparse(I, J, V, m, m3_cols)
    end

    if tol > 0
        droptol!(out, tol)
    end

    return out
end

function compressed_kron²(a::AbstractMatrix{T};
                    rowmask::Vector{Int} = Int[],
                    colmask::Vector{Int} = Int[],
                    tol::AbstractFloat = eps(),
                    sparse_preallocation::Tuple{Vector{Int}, Vector{Int}, Vector{T}, Vector{Int}, Vector{Int}, Vector{Int}, Vector{T}} = (Int[], Int[], T[], Int[], Int[], Int[], T[])) where T <: Real

    a_is_adjoint = typeof(a) <: ℒ.Adjoint{T,Matrix{T}}
    reused_sparse_buffers = length(sparse_preallocation[1]) > 0

    if a_is_adjoint
        â = copy(a')

        rmask = colmask
        colmask = rowmask
        rowmask = rmask
    elseif typeof(a) <: DenseMatrix{T}
        â = copy(a)
    else
        â = convert(Matrix, a)  # Convert to dense matrix for faster access
    end

    # Get the number of rows and columns
    n_rows, n_cols = size(â)

    # Calculate the number of unique pair indices for rows and columns
    m2_rows = n_rows * (n_rows + 1) ÷ 2    # For rows: i ≤ j
    m2_cols = n_cols * (n_cols + 1) ÷ 2    # For columns: i ≤ j

    if rowmask == Int[0] || colmask == Int[0]
        if a_is_adjoint
            return spzeros(T, m2_cols, m2_rows)
        else
            return spzeros(T, m2_rows, m2_cols)
        end
    end

    # Initialize arrays to collect indices and values
    # Extract unique nonzero row/col indices directly from dense matrix
    ui, uj, lennz = dense_nz_structure(â)

    m2_c = length(colmask) > 0 ? length(colmask) : m2_cols
    m2_r = length(rowmask) > 0 ? length(rowmask) : m2_rows

    m2_exp = (length(colmask) > 0 || length(rowmask) > 0) ? 2 : 3

    if length(sparse_preallocation[1]) == 0
        estimated_nnz = floor(Int, max(m2_r * m2_c * (lennz / length(â)) ^ m2_exp, 10000))

        resize!(sparse_preallocation[1], estimated_nnz)
        resize!(sparse_preallocation[2], estimated_nnz)
        resize!(sparse_preallocation[3], estimated_nnz)

        I = sparse_preallocation[1]
        J = sparse_preallocation[2]
        V = sparse_preallocation[3]
    else
        estimated_nnz = length(sparse_preallocation[3])

        resize!(sparse_preallocation[1], estimated_nnz)
        resize!(sparse_preallocation[2], estimated_nnz)
        resize!(sparse_preallocation[3], estimated_nnz)

        I = sparse_preallocation[1]
        J = sparse_preallocation[2]
        V = sparse_preallocation[3]
    end

    k = 0


    norowmask = length(rowmask) == 0
    nocolmask = length(colmask) == 0
    rowmask_lookup = norowmask ? BitVector() : falses(m2_rows)
    colmask_lookup = nocolmask ? BitVector() : falses(m2_cols)

    if !norowmask && rowmask != Int[0]
        @inbounds for r in rowmask
            if 1 <= r <= m2_rows
                rowmask_lookup[r] = true
            end
        end
    end
    if !nocolmask && colmask != Int[0]
        @inbounds for c in colmask
            if 1 <= c <= m2_cols
                colmask_lookup[c] = true
            end
        end
    end

    n_ui = length(ui)
    n_uj = length(uj)

    for idx_i1 in 1:n_ui
        @inbounds i1 = ui[idx_i1]
        for idx_j1 in 1:idx_i1
            @inbounds j1 = ui[idx_j1]

            row = (i1 - 1) * i1 ÷ 2 + j1

            if norowmask || rowmask_lookup[row]
                divisor = i1 == j1 ? 2 : 1

                for idx_i2 in 1:n_uj
                    @inbounds i2 = uj[idx_i2]
                    @inbounds aii = â[i1, i2]
                    @inbounds aji = â[j1, i2]

                    for idx_j2 in 1:idx_i2
                        @inbounds j2 = uj[idx_j2]
                        @inbounds aij = â[i1, j2]
                        @inbounds ajj = â[j1, j2]

                        val = aii * ajj + aij * aji

                        if abs(val) > tol
                            col = (i2 - 1) * i2 ÷ 2 + j2

                            if nocolmask || colmask_lookup[col]
                                k += 1

                                if k > estimated_nnz
                                    estimated_nnz += Int(ceil(max(1000, estimated_nnz * .1)))
                                    estimated_nnz = min(m2_cols * m2_rows, estimated_nnz)
                                    resize!(I, estimated_nnz)
                                    resize!(J, estimated_nnz)
                                    resize!(V, estimated_nnz)
                                end

                                I[k] = row
                                J[k] = col
                                V[k] = val / divisor
                            end
                        end
                    end
                end
            end
        end
    end

    resize!(I, k)
    resize!(J, k)
    resize!(V, k)

    # Create the sparse matrix from the collected indices and values
    if a_is_adjoint
        klasttouch = sparse_preallocation[4]
        csrrowptr  = sparse_preallocation[5]
        csrcolval  = sparse_preallocation[6]
        csrnzval   = sparse_preallocation[7]

        resize!(klasttouch, m2_rows)
        resize!(csrrowptr, m2_cols + 1)
        resize!(csrcolval, length(J))
        resize!(csrnzval, length(J))

        out = sparse!(J, I, V, m2_cols, m2_rows, +, klasttouch, csrrowptr, csrcolval, csrnzval, J, I, V)
    else
        klasttouch = sparse_preallocation[4]
        csrrowptr  = sparse_preallocation[5]
        csrcolval  = sparse_preallocation[6]
        csrnzval   = sparse_preallocation[7]

        resize!(klasttouch, m2_cols)
        resize!(csrrowptr, m2_rows + 1)
        resize!(csrcolval, length(I))
        resize!(csrnzval, length(I))

        out = sparse!(I, J, V, m2_rows, m2_cols, +, klasttouch, csrrowptr, csrcolval, csrnzval, I, J, V)
    end

    # if reused_sparse_buffers
    #     out = copy(out)
    # end

    return out
end

"""Fill `out` with the compressed square of `a`.

The output is ordered like `𝐔₂ * kron(a, a)`, with diagonal entries `a[i]^2`
and off-diagonal entries `2a[i]a[j]`.  The dedicated name makes repeated-input
contractions explicit at their call sites and avoids the generic permutation
logic used for two different inputs.
"""
#
# `@simd` was tried on these inner loops and made things worse, so it is
# deliberately absent. Measured on the pair kernel, microseconds per call, best
# of 20 x 2000: n = 34, 0.13 plain against 0.21 with `@simd`; n = 64, 0.30
# against 0.80. The body carries a data-dependent branch (`i == j`, taken
# exactly once, on the last iteration, so the predictor gets it right every
# time) and `@simd` trades that perfectly predicted branch for a vectorised
# select and masked store. Peeling the diagonal out into its own statement so
# the inner loop is branch-free is a wash for the pair kernel and worth a few
# percent at best for the cube — not enough to justify two more loop bodies.
function compressed_kron²_power!(out::AbstractVector, a::AbstractVector)
    n = length(a)
    expected_length = n * (n + 1) ÷ 2
    length(out) == expected_length || throw(DimensionMismatch("compressed pair output must have length $expected_length"))

    p = 0
    @inbounds for i in 1:n
        ai = a[i]
        for j in 1:i
            p += 1
            out[p] = i == j ? ai * ai : 2 * ai * a[j]
        end
    end
    return out
end

function compressed_kron²_power(a::AbstractVector)
    T = eltype(a)
    out = Vector{T}(undef, length(a) * (length(a) + 1) ÷ 2)
    return compressed_kron²_power!(out, a)
end

compressed_kron²_same!(out::AbstractVector, a::AbstractVector) = compressed_kron²_power!(out, a)

function compressed_kron²!(out::AbstractVector, a::AbstractVector, b::AbstractVector)
    a === b && return compressed_kron²_power!(out, a)
    n = length(a)
    length(b) == n || throw(DimensionMismatch("compressed pair inputs must have equal length"))
    expected_length = n * (n + 1) ÷ 2
    length(out) == expected_length || throw(DimensionMismatch("compressed pair output must have length $expected_length"))

    p = 0
    @inbounds for i in 1:n
        for j in 1:i
            p += 1
            if i == j
                out[p] = a[i] * b[j]
            else
                out[p] = a[i] * b[j] + a[j] * b[i]
            end
        end
    end
    return out
end

function compressed_kron²(a::AbstractVector, b::AbstractVector)
    T = promote_type(eltype(a), eltype(b))
    out = Vector{T}(undef, length(a) * (length(a) + 1) ÷ 2)
    return compressed_kron²!(out, a, b)
end

# One vector against every column of a matrix — the shape the Jacobian of a
# compressed pair term takes when `b` is an identity block.
#
# Argument order does not matter: the underlying pair product is symmetric
# (`out[i,j] = a[i]b[j] + a[j]b[i]` off the diagonal, `a[i]b[i]` on it), so
# `compressed_kron²(x, J)` and `compressed_kron²(J, x)` agree entry for entry —
# `test/test_compressed_kron.jl` pins that, as it does for the fully symmetric
# triple. Only this argument order has a method, so call sites are written
# vector-first.
function compressed_kron²!(out::AbstractMatrix, a::AbstractVector, b::AbstractMatrix)
    n = length(a)
    size(b, 1) == n || throw(DimensionMismatch("compressed pair inputs must have equal row count"))
    expected_rows = n * (n + 1) ÷ 2
    size(out, 1) == expected_rows || throw(DimensionMismatch("compressed pair output has the wrong row count"))
    size(out, 2) == size(b, 2) || throw(DimensionMismatch("compressed pair output has the wrong column count"))
    @inbounds for column in axes(b, 2)
        compressed_kron²!(view(out, :, column), a, view(b, :, column))
    end
    return out
end

function compressed_kron²(a::AbstractVector, b::AbstractMatrix)
    T = promote_type(eltype(a), eltype(b))
    n = length(a)
    out = Matrix{T}(undef, n * (n + 1) ÷ 2, size(b, 2))
    return compressed_kron²!(out, a, b)
end

"""Fill `out` with the compressed cube of `a`.

The output is ordered like `𝐔₃ * kron(kron(a, a), a)`.  Repeated-index terms
use their exact multiplicities: `a[i]^3`, `3a[i]^2a[k]`, `3a[i]a[j]^2`, and
`6a[i]a[j]a[k]`.
"""
function compressed_kron³_power!(out::AbstractVector, a::AbstractVector)
    n = length(a)
    expected_length = n * (n + 1) * (n + 2) ÷ 6
    length(out) == expected_length || throw(DimensionMismatch("compressed triple output must have length $expected_length"))

    p = 0
    @inbounds for i in 1:n
        ai = a[i]
        for j in 1:i
            aj = a[j]
            for k in 1:j
                p += 1
                if i == j
                    out[p] = j == k ? ai * ai * ai : 3 * ai * ai * a[k]
                elseif j == k
                    out[p] = 3 * ai * aj * aj
                else
                    out[p] = 6 * ai * aj * a[k]
                end
            end
        end
    end
    return out
end

function compressed_kron³_power(a::AbstractVector)
    T = eltype(a)
    out = Vector{T}(undef, length(a) * (length(a) + 1) * (length(a) + 2) ÷ 6)
    return compressed_kron³_power!(out, a)
end

compressed_kron³_same!(out::AbstractVector, a::AbstractVector) = compressed_kron³_power!(out, a)

# Column-wise variants: column `j` of `out` is the compressed power (or product)
# of column `j` of the input, rather than one vector against every column the way
# `compressed_kron²!(::AbstractMatrix, ::AbstractVector, ::AbstractMatrix)` works.
# The particle filters carry their swarm as one column per particle and need this
# shape; the ordering is the vector kernels' own, which is what makes the swarm
# contractible against the same 𝐒₂/𝐒₃ the scalar paths use.
function compressed_kron²_power_columns!(out::AbstractMatrix, a::AbstractMatrix)
    size(out, 2) == size(a, 2) || throw(DimensionMismatch("compressed pair output has the wrong column count"))
    @inbounds for column in axes(a, 2)
        compressed_kron²_power!(view(out, :, column), view(a, :, column))
    end
    return out
end

function compressed_kron²_columns!(out::AbstractMatrix, a::AbstractMatrix, b::AbstractMatrix)
    size(out, 2) == size(a, 2) || throw(DimensionMismatch("compressed pair output has the wrong column count"))
    size(b, 2) == size(a, 2) || throw(DimensionMismatch("compressed pair inputs must have equal column count"))
    @inbounds for column in axes(a, 2)
        compressed_kron²!(view(out, :, column), view(a, :, column), view(b, :, column))
    end
    return out
end

function compressed_kron³_power_columns!(out::AbstractMatrix, a::AbstractMatrix)
    size(out, 2) == size(a, 2) || throw(DimensionMismatch("compressed triple output has the wrong column count"))
    @inbounds for column in axes(a, 2)
        compressed_kron³_power!(view(out, :, column), view(a, :, column))
    end
    return out
end

"""Fill `out` with the unique triple terms of `kron(kron(a, b), c)`.

The output uses the same ordering as `𝐔₃ * kron(kron(a, b), c)`: sorted index
triples `(i, j, k)` with `i ≥ j ≥ k`.  Repeated indices are handled by adding
each distinct permutation exactly once.
"""
function compressed_kron³!(out::AbstractVector, a::AbstractVector,
                           b::AbstractVector, c::AbstractVector)
    n = length(a)
    length(b) == n || throw(DimensionMismatch("compressed triple inputs must have equal length"))
    length(c) == n || throw(DimensionMismatch("compressed triple inputs must have equal length"))
    expected_length = n * (n + 1) * (n + 2) ÷ 6
    length(out) == expected_length || throw(DimensionMismatch("compressed triple output must have length $expected_length"))

    if a === b && b === c
        return compressed_kron³_power!(out, a)
    end

    p = 0
    @inbounds for i in 1:n
        for j in 1:i
            for k in 1:j
                p += 1
                if i == j
                    if j == k
                        out[p] = a[i] * b[i] * c[i]
                    else
                        out[p] = a[i] * b[i] * c[k] +
                                 a[i] * b[k] * c[i] +
                                 a[k] * b[i] * c[i]
                    end
                elseif j == k
                    out[p] = a[i] * b[j] * c[j] +
                             a[j] * b[i] * c[j] +
                             a[j] * b[j] * c[i]
                else
                    out[p] = a[i] * b[j] * c[k] +
                             a[i] * b[k] * c[j] +
                             a[j] * b[i] * c[k] +
                             a[j] * b[k] * c[i] +
                             a[k] * b[i] * c[j] +
                             a[k] * b[j] * c[i]
                end
            end
        end
    end
    return out
end

function compressed_kron²_vjp!(da::AbstractVector, db::AbstractVector,
                               cotangent::AbstractVector,
                               a::AbstractVector, b::AbstractVector,
                               scale = one(eltype(da)))
    n = length(a)
    length(b) == n == length(da) == length(db) ||
        throw(DimensionMismatch("compressed pair VJP inputs have incompatible lengths"))
    length(cotangent) == n * (n + 1) ÷ 2 ||
        throw(DimensionMismatch("compressed pair VJP cotangent has the wrong length"))
    fill!(da, zero(eltype(da)))
    fill!(db, zero(eltype(db)))
    p = 0
    @inbounds for i in 1:n
        for j in 1:i
            p += 1
            value = cotangent[p] * scale
            if i == j
                da[i] += value * b[i]
                db[i] += value * a[i]
            else
                da[i] += value * b[j]
                da[j] += value * b[i]
                db[i] += value * a[j]
                db[j] += value * a[i]
            end
        end
    end
    return da, db
end

function compressed_kron²_power_vjp!(da::AbstractVector, cotangent::AbstractVector,
                                     a::AbstractVector, scale = one(eltype(da)))
    n = length(a)
    length(da) == n || throw(DimensionMismatch("compressed pair VJP output has the wrong length"))
    length(cotangent) == n * (n + 1) ÷ 2 ||
        throw(DimensionMismatch("compressed pair VJP cotangent has the wrong length"))
    fill!(da, zero(eltype(da)))
    p = 0
    @inbounds for i in 1:n
        for j in 1:i
            p += 1
            value = scale * cotangent[p]
            if i == j
                da[i] += 2 * value * a[i]
            else
                da[i] += 2 * value * a[j]
                da[j] += 2 * value * a[i]
            end
        end
    end
    return da
end

compressed_kron²_same_vjp!(da::AbstractVector, cotangent::AbstractVector,
                           a::AbstractVector, scale = one(eltype(da))) =
    compressed_kron²_power_vjp!(da, cotangent, a, scale)

function compressed_kron³_vjp!(da::AbstractVector, db::AbstractVector,
                               dc::AbstractVector, cotangent::AbstractVector,
                               a::AbstractVector, b::AbstractVector, c::AbstractVector,
                               scale = one(eltype(da)))
    n = length(a)
    length(b) == n == length(c) == length(da) == length(db) == length(dc) ||
        throw(DimensionMismatch("compressed triple VJP inputs have incompatible lengths"))
    length(cotangent) == n * (n + 1) * (n + 2) ÷ 6 ||
        throw(DimensionMismatch("compressed triple VJP cotangent has the wrong length"))
    fill!(da, zero(eltype(da)))
    fill!(db, zero(eltype(db)))
    fill!(dc, zero(eltype(dc)))
    p = 0
    @inbounds for i in 1:n
        for j in 1:i
            for k in 1:j
                p += 1
                value = cotangent[p] * scale
                if i == j
                    if j == k
                        da[i] += value * b[i] * c[i]
                        db[i] += value * a[i] * c[i]
                        dc[i] += value * a[i] * b[i]
                    else
                        da[i] += value * (b[i] * c[k] + b[k] * c[i])
                        da[k] += value * b[i] * c[i]
                        db[i] += value * (a[i] * c[k] + a[k] * c[i])
                        db[k] += value * a[i] * c[i]
                        dc[i] += value * (a[i] * b[k] + a[k] * b[i])
                        dc[k] += value * a[i] * b[i]
                    end
                elseif j == k
                    da[i] += value * b[j] * c[j]
                    da[j] += value * (b[i] * c[j] + b[j] * c[i])
                    db[i] += value * a[j] * c[j]
                    db[j] += value * (a[i] * c[j] + a[j] * c[i])
                    dc[i] += value * a[j] * b[j]
                    dc[j] += value * (a[i] * b[j] + a[j] * b[i])
                else
                    da[i] += value * (b[j] * c[k] + b[k] * c[j])
                    da[j] += value * (b[i] * c[k] + b[k] * c[i])
                    da[k] += value * (b[i] * c[j] + b[j] * c[i])
                    db[i] += value * (a[j] * c[k] + a[k] * c[j])
                    db[j] += value * (a[i] * c[k] + a[k] * c[i])
                    db[k] += value * (a[i] * c[j] + a[j] * c[i])
                    dc[i] += value * (a[j] * b[k] + a[k] * b[j])
                    dc[j] += value * (a[i] * b[k] + a[k] * b[i])
                    dc[k] += value * (a[i] * b[j] + a[j] * b[i])
                end
            end
        end
    end
    return da, db, dc
end

function compressed_kron³_power_vjp!(da::AbstractVector, cotangent::AbstractVector,
                                     a::AbstractVector, scale = one(eltype(da)))
    n = length(a)
    length(da) == n || throw(DimensionMismatch("compressed triple VJP output has the wrong length"))
    length(cotangent) == n * (n + 1) * (n + 2) ÷ 6 ||
        throw(DimensionMismatch("compressed triple VJP cotangent has the wrong length"))
    fill!(da, zero(eltype(da)))
    p = 0
    @inbounds for i in 1:n
        for j in 1:i
            for k in 1:j
                p += 1
                value = scale * cotangent[p]
                if i == j
                    if j == k
                        da[i] += 3 * value * a[i] * a[i]
                    else
                        da[i] += 6 * value * a[i] * a[k]
                        da[k] += 3 * value * a[i] * a[i]
                    end
                elseif j == k
                    da[i] += 3 * value * a[j] * a[j]
                    da[j] += 6 * value * a[i] * a[j]
                else
                    da[i] += 6 * value * a[j] * a[k]
                    da[j] += 6 * value * a[i] * a[k]
                    da[k] += 6 * value * a[i] * a[j]
                end
            end
        end
    end
    return da
end

compressed_kron³_same_vjp!(da::AbstractVector, cotangent::AbstractVector,
                           a::AbstractVector, scale = one(eltype(da))) =
    compressed_kron³_power_vjp!(da, cotangent, a, scale)

"""Accumulate the VJP of `compressed_kron³(a, a, I)` with respect to `a`."""
function compressed_kron³_identity_vjp!(da::AbstractVector,
                                        cotangent::AbstractMatrix,
                                        a::AbstractVector,
                                        scale = one(eltype(da)))
    n = length(a)
    n_triple = n * (n + 1) * (n + 2) ÷ 6
    size(cotangent) == (n_triple, n) ||
        throw(DimensionMismatch("compressed triple identity VJP has the wrong size"))
    basis = zeros(promote_type(eltype(a), eltype(cotangent)), n)
    ∂a = similar(da)
    ∂b = similar(da)
    ∂c = similar(da)
    @inbounds for column in 1:n
        fill!(basis, zero(eltype(basis)))
        basis[column] = one(eltype(basis))
        compressed_kron³_vjp!(∂a, ∂b, ∂c, view(cotangent, :, column), a, a, basis, scale)
        da .+= ∂a
        da .+= ∂b
    end
    return da
end

"""Accumulate the analytical VJP of `compressed_kron²(a, I)` into `da`."""
function compressed_kron²_identity_vjp!(da::AbstractVector,
                                        cotangent::AbstractMatrix,
                                        a::AbstractVector,
                                        scale = one(eltype(da)))
    n = length(a)
    n_pair = n * (n + 1) ÷ 2
    size(cotangent) == (n_pair, n) ||
        throw(DimensionMismatch("compressed pair identity VJP has the wrong size"))
    p = 0
    @inbounds for i in 1:n
        for j in 1:i
            p += 1
            if i == j
                da[i] += scale * cotangent[p, j]
            else
                da[i] += scale * cotangent[p, j]
                da[j] += scale * cotangent[p, i]
            end
        end
    end
    return da
end

function compressed_kron³(a::AbstractVector, b::AbstractVector, c::AbstractVector)
    T = promote_type(eltype(a), eltype(b), eltype(c))
    n = length(a)
    out = Vector{T}(undef, n * (n + 1) * (n + 2) ÷ 6)
    return compressed_kron³!(out, a, b, c)
end

function compressed_kron³!(out::AbstractMatrix, a::AbstractVector,
                           b::AbstractVector, c::AbstractMatrix)
    n = length(a)
    length(b) == n || throw(DimensionMismatch("compressed triple inputs must have equal length"))
    size(c, 1) == n || throw(DimensionMismatch("compressed triple inputs must have equal row count"))
    expected_rows = n * (n + 1) * (n + 2) ÷ 6
    size(out, 1) == expected_rows || throw(DimensionMismatch("compressed triple output has the wrong row count"))
    size(out, 2) == size(c, 2) || throw(DimensionMismatch("compressed triple output has the wrong column count"))
    @inbounds for column in axes(c, 2)
        compressed_kron³!(view(out, :, column), a, b, view(c, :, column))
    end
    return out
end

function compressed_kron³(a::AbstractVector, b::AbstractVector, c::AbstractMatrix)
    T = promote_type(eltype(a), eltype(b), eltype(c))
    n = length(a)
    out = Matrix{T}(undef, n * (n + 1) * (n + 2) ÷ 6, size(c, 2))
    return compressed_kron³!(out, a, b, c)
end

"""Fill a symmetric pair Hessian from compressed quadratic coefficients."""
function compressed_pair_hessian!(out::AbstractMatrix, coefficients::AbstractVector)
    n = round(Int, (sqrt(8 * length(coefficients) + 1) - 1) / 2)
    n * (n + 1) ÷ 2 == length(coefficients) ||
        throw(DimensionMismatch("compressed pair coefficients have an invalid length"))
    size(out) == (n, n) || throw(DimensionMismatch("pair Hessian has the wrong size"))
    fill!(out, zero(eltype(out)))
    p = 0
    @inbounds for i in 1:n
        for j in 1:i
            p += 1
            out[i, j] = coefficients[p]
            out[j, i] = coefficients[p]
        end
    end
    return out
end

"""Add the symmetric Hessian of a compressed cubic polynomial to `out`."""
function compressed_triple_hessian!(out::AbstractMatrix,
                                   coefficients::AbstractVector,
                                   x::AbstractVector)
    n = length(x)
    expected_length = n * (n + 1) * (n + 2) ÷ 6
    length(coefficients) == expected_length ||
        throw(DimensionMismatch("compressed triple coefficients have the wrong length"))
    size(out) == (n, n) || throw(DimensionMismatch("triple Hessian has the wrong size"))

    p = 0
    @inbounds for i in 1:n
        for j in 1:i
            for k in 1:j
                p += 1
                coefficient = coefficients[p]
                if i == j
                    if j == k
                        out[i, i] += coefficient * x[i]
                    else
                        out[i, i] += coefficient * x[k]
                        out[i, k] += coefficient * x[i]
                        out[k, i] += coefficient * x[i]
                    end
                elseif j == k
                    out[j, j] += coefficient * x[i]
                    out[i, j] += coefficient * x[j]
                    out[j, i] += coefficient * x[j]
                else
                    out[i, j] += coefficient * x[k]
                    out[j, i] += coefficient * x[k]
                    out[i, k] += coefficient * x[j]
                    out[k, i] += coefficient * x[j]
                    out[j, k] += coefficient * x[i]
                    out[k, j] += coefficient * x[i]
                end
            end
        end
    end
    return out
end

function compressed_shock_state_state_rows(selected_indices,
                                           shock_offset::Int,
                                           n_state::Int,
                                           n_exo::Int)
    n_state_pair = n_state * (n_state + 1) ÷ 2
    rows = Vector{Int}(undef, n_exo * n_state_pair)
    p = 0
    @inbounds for q in 1:n_exo
        for i in 1:n_state
            for j in 1:i
                p += 1
                triple_index = compressed_triple_index(shock_offset + q, i, j)
                row = searchsortedfirst(selected_indices, triple_index)
                row <= length(selected_indices) && selected_indices[row] == triple_index ||
                    throw(ArgumentError("selected cubic indices do not contain a shock-state-state term"))
                rows[p] = row
            end
        end
    end
    return rows
end

function compressed_shock_shock_state_rows(selected_indices,
                                           shock_offset::Int,
                                           n_state::Int,
                                           n_exo::Int)
    n_shock_pair = n_exo * (n_exo + 1) ÷ 2
    rows = Vector{Int}(undef, n_shock_pair * n_state)
    p = 0
    @inbounds for i in 1:n_exo
        for j in 1:i
            for state_index in 1:n_state
                p += 1
                triple_index = compressed_triple_index(shock_offset + i,
                                                       shock_offset + j,
                                                       state_index)
                row = searchsortedfirst(selected_indices, triple_index)
                row <= length(selected_indices) && selected_indices[row] == triple_index ||
                    throw(ArgumentError("selected cubic indices do not contain a shock-shock-state term"))
                rows[p] = row
            end
        end
    end
    return rows
end

# The cubic index sets that mix shocks with states, and the row maps into them.
#
# Both depend only on the model's dimensions, so they live with the model's other
# index constants: `third_order_indices` holds them as `shock_state_state_idxs` /
# `shock_state_state_rows` and `shock_shock_state_idxs` / `shock_shock_state_rows`,
# filled once by `ensure_conditional_forecast_constants!`. Everything downstream —
# the inversion filter loops, the joint-warmup solvers and their pullbacks — takes
# them from there rather than rebuilding a comprehension over O(n_exo·n_state²)
# triples per call.
#
# These two builders are the single construction shared by that cache and by the
# handful of pullback entry points that can be called without the model's
# constants in scope, so the two can never disagree. The shock offset is always
# the state length (states, then the volatility slot, then the shocks), so it is
# not a separate argument. Sorting the loop-ordered indices and inverting the
# permutation yields both the sorted set and the loop-position-to-row map in one
# pass, which is what the callers index with.
function compressed_shock_state_state_index_map(n_state::Int, n_exo::Int)
    shock_offset = n_state
    loop_order = [compressed_triple_index(shock_offset + q, i, j)
                  for q in 1:n_exo for i in 1:n_state for j in 1:i]
    permutation = sortperm(loop_order)
    return loop_order[permutation], invperm(permutation)
end

function compressed_shock_shock_state_index_map(n_state::Int, n_exo::Int)
    shock_offset = n_state
    loop_order = [compressed_triple_index(shock_offset + i, shock_offset + j, k)
                  for i in 1:n_exo for j in 1:i for k in 1:n_state]
    permutation = sortperm(loop_order)
    return loop_order[permutation], invperm(permutation)
end

"""Fill a compressed matrix for fixing one state coordinate in a cubic term."""
function compressed_triple_state_to_pair!(output::AbstractMatrix,
                                          state::AbstractVector,
                                          n_global::Int,
                                          shock_offset::Int,
                                          n_exo::Int,
                                          selected_indices;
                                          index_rows = nothing)
    n_pair = n_exo * (n_exo + 1) ÷ 2
    size(output) == (length(selected_indices), n_pair) ||
        throw(DimensionMismatch("compressed state-to-pair output has the wrong size"))
    fill!(output, zero(eltype(output)))
    rows = isnothing(index_rows) ? compressed_shock_shock_state_rows(
        selected_indices, shock_offset, length(state), n_exo) : index_rows
    pair_index = 0
    row_index = 0
    @inbounds for i in 1:n_exo
        for j in 1:i
            pair_index += 1
            for state_index in eachindex(state)
                row_index += 1
                row = rows[row_index]
                output[row, pair_index] = state[state_index] / 2
            end
        end
    end
    return output
end

function compressed_triple_state_to_pair(state::AbstractVector,
                                         n_global::Int,
                                         shock_offset::Int,
                                         n_exo::Int,
                                         selected_indices;
                                         index_rows = nothing)
    n_pair = n_exo * (n_exo + 1) ÷ 2
    output = zeros(promote_type(eltype(state), Float64), length(selected_indices), n_pair)
    return compressed_triple_state_to_pair!(output, state, n_global, shock_offset, n_exo,
                                            selected_indices; index_rows = index_rows)
end

"""Accumulate the VJP of `compressed_triple_state_to_pair` into a state cotangent."""
function compressed_triple_state_to_pair_vjp!(dstate::AbstractVector,
                                              cotangent::AbstractMatrix,
                                              state::AbstractVector,
                                              n_global::Int,
                                              shock_offset::Int,
                                              n_exo::Int,
                                              selected_indices;
                                              index_rows = nothing)
    size(cotangent, 1) == length(selected_indices) ||
        throw(DimensionMismatch("compressed triple state-to-pair cotangent has the wrong row count"))
    size(cotangent, 2) == n_exo * (n_exo + 1) ÷ 2 ||
        throw(DimensionMismatch("compressed triple state-to-pair cotangent has the wrong column count"))
    pair_index = 0
    rows = isnothing(index_rows) ? compressed_shock_shock_state_rows(
        selected_indices, shock_offset, length(state), n_exo) : index_rows
    row_index = 0
    @inbounds for i in 1:n_exo
        for j in 1:i
            pair_index += 1
            for state_index in eachindex(state)
                row_index += 1
                row = rows[row_index]
                dstate[state_index] += cotangent[row, pair_index] / 2
            end
        end
    end
    return dstate
end

"""Build compressed shock-state-state cubic entries for selected global indices."""
function compressed_triple_shock_state_state(shock::AbstractVector,
                                             state::AbstractVector,
                                             shock_offset::Int,
                                             selected_indices;
                                             index_rows = nothing)
    output = zeros(promote_type(eltype(shock), eltype(state), Float64), length(selected_indices))
    rows = isnothing(index_rows) ? compressed_shock_state_state_rows(
        selected_indices, shock_offset, length(state), length(shock)) : index_rows
    row_index = 0
    @inbounds for shock_index in eachindex(shock)
        for i in eachindex(state)
            for j in 1:i
                row_index += 1
                row = rows[row_index]
                output[row] = shock[shock_index] * (i == j ? state[i] * state[i] : 2 * state[i] * state[j])
            end
        end
    end
    return output
end

"""Accumulate the VJP of compressed shock-state-state entries."""
function compressed_triple_shock_state_state_vjp!(dshock::AbstractVector,
                                                  dstate::AbstractVector,
                                                  cotangent::AbstractVector,
                                                  shock::AbstractVector,
                                                  state::AbstractVector,
                                                  shock_offset::Int,
                                                  selected_indices,
                                                  scale = 1;
                                                  index_rows = nothing)
    rows = isnothing(index_rows) ? compressed_shock_state_state_rows(
        selected_indices, shock_offset, length(state), length(shock)) : index_rows
    row_index = 0
    @inbounds for q in eachindex(shock)
        for i in eachindex(state)
            for j in 1:i
                row_index += 1
                row = rows[row_index]
                value = cotangent[row] * scale
                dshock[q] += value * (i == j ? state[i] * state[i] : 2 * state[i] * state[j])
                if i == j
                    dstate[i] += value * 2 * shock[q] * state[i]
                else
                    dstate[i] += value * 2 * shock[q] * state[j]
                    dstate[j] += value * 2 * shock[q] * state[i]
                end
            end
        end
    end
    return nothing
end

"""Build compressed shock-shock-state cubic entries for selected global indices."""
function compressed_triple_shock_shock_state(shock::AbstractVector,
                                             state::AbstractVector,
                                             shock_offset::Int,
                                             selected_indices;
                                             index_rows = nothing)
    output = zeros(promote_type(eltype(shock), eltype(state), Float64), length(selected_indices))
    rows = isnothing(index_rows) ? compressed_shock_shock_state_rows(
        selected_indices, shock_offset, length(state), length(shock)) : index_rows
    row_index = 0
    @inbounds for i in eachindex(shock)
        for j in 1:i
            pair_value = i == j ? shock[i] * shock[i] : 2 * shock[i] * shock[j]
            for state_index in eachindex(state)
                row_index += 1
                row = rows[row_index]
                output[row] = pair_value * state[state_index]
            end
        end
    end
    return output
end

"""Accumulate the VJP of compressed shock-shock-state entries."""
function compressed_triple_shock_shock_state_vjp!(dshock::AbstractVector,
                                                  dstate::AbstractVector,
                                                  cotangent::AbstractVector,
                                                  shock::AbstractVector,
                                                  state::AbstractVector,
                                                  shock_offset::Int,
                                                  selected_indices,
                                                  scale = 1;
                                                  index_rows = nothing)
    rows = isnothing(index_rows) ? compressed_shock_shock_state_rows(
        selected_indices, shock_offset, length(state), length(shock)) : index_rows
    row_index = 0
    @inbounds for i in eachindex(shock)
        for j in 1:i
            pair_value = i == j ? shock[i] * shock[i] : 2 * shock[i] * shock[j]
            for state_index in eachindex(state)
                row_index += 1
                row = rows[row_index]
                value = cotangent[row] * scale
                dstate[state_index] += value * pair_value
                if i == j
                    dshock[i] += value * 2 * shock[i] * state[state_index]
                else
                    dshock[i] += value * 2 * shock[j] * state[state_index]
                    dshock[j] += value * 2 * shock[i] * state[state_index]
                end
            end
        end
    end
    return nothing
end

"""Build the state Jacobian of compressed shock-shock-state entries."""
function compressed_triple_shock_shock_state_to_state(shock::AbstractVector,
                                                      state::AbstractVector,
                                                      shock_offset::Int,
                                                      selected_indices;
                                                      index_rows = nothing)
    output = zeros(promote_type(eltype(shock), eltype(state), Float64),
                   length(selected_indices), length(state))
    rows = isnothing(index_rows) ? compressed_shock_shock_state_rows(
        selected_indices, shock_offset, length(state), length(shock)) : index_rows
    row_index = 0
    @inbounds for i in eachindex(shock)
        for j in 1:i
            pair_value = i == j ? shock[i] * shock[i] : 2 * shock[i] * shock[j]
            for state_index in eachindex(state)
                row_index += 1
                row = rows[row_index]
                output[row, state_index] = pair_value
            end
        end
    end
    return output
end

"""Accumulate the VJP of the state Jacobian of shock-shock-state entries."""
function compressed_triple_shock_shock_state_to_state_vjp!(dshock::AbstractVector,
                                                           cotangent::AbstractMatrix,
                                                           shock::AbstractVector,
                                                           state::AbstractVector,
                                                           shock_offset::Int,
                                                           selected_indices,
                                                           scale = 1;
                                                           index_rows = nothing)
    rows = isnothing(index_rows) ? compressed_shock_shock_state_rows(
        selected_indices, shock_offset, length(state), length(shock)) : index_rows
    row_index = 0
    @inbounds for i in eachindex(shock)
        for j in 1:i
            for state_index in eachindex(state)
                row_index += 1
                row = rows[row_index]
                value = scale * cotangent[row, state_index]
                if i == j
                    dshock[i] += value * 2 * shock[i]
                else
                    dshock[i] += value * 2 * shock[j]
                    dshock[j] += value * 2 * shock[i]
                end
            end
        end
    end
    return nothing
end

"""Fill a compressed matrix for fixing two state coordinates in a cubic term."""
function compressed_triple_state_pair_to_shock!(output::AbstractMatrix,
                                                state_pair::AbstractVector,
                                                n_global::Int,
                                                shock_offset::Int,
                                                n_exo::Int,
                                                selected_indices;
                                                index_rows = nothing)
    n_state = round(Int, (sqrt(8 * length(state_pair) + 1) - 1) / 2)
    return compressed_triple_state_pair_to_shock!(output, state_pair, n_global, shock_offset,
                                                  n_exo, selected_indices, n_state;
                                                  index_rows = index_rows)
end

function compressed_triple_state_pair_to_shock!(output::AbstractMatrix,
                                                state_pair::AbstractVector,
                                                n_global::Int,
                                                shock_offset::Int,
                                                n_exo::Int,
                                                selected_indices,
                                                n_state::Int;
                                                index_rows = nothing)
    n_state * (n_state + 1) ÷ 2 == length(state_pair) ||
        throw(DimensionMismatch("compressed state-pair vector has an invalid length"))
    size(output) == (length(selected_indices), n_exo) ||
        throw(DimensionMismatch("compressed state-pair-to-shock output has the wrong size"))
    fill!(output, zero(eltype(output)))
    rows = isnothing(index_rows) ? compressed_shock_state_state_rows(
        selected_indices, shock_offset, n_state, n_exo) : index_rows
    @inbounds for shock_index in 1:n_exo
        row_index = (shock_index - 1) * (n_state * (n_state + 1) ÷ 2)
        pair_index = 0
        for i in 1:n_state
            for j in 1:i
                row_index += 1
                pair_index += 1
                row = rows[row_index]
                output[row, shock_index] = state_pair[pair_index] / 2
            end
        end
    end
    return output
end

function compressed_triple_state_pair_to_shock(state_pair::AbstractVector,
                                               n_global::Int,
                                               shock_offset::Int,
                                               n_exo::Int,
                                               selected_indices;
                                               index_rows = nothing)
    output = zeros(promote_type(eltype(state_pair), Float64), length(selected_indices), n_exo)
    n_state = round(Int, (sqrt(8 * length(state_pair) + 1) - 1) / 2)
    return compressed_triple_state_pair_to_shock!(output, state_pair, n_global, shock_offset,
                                                  n_exo, selected_indices, n_state;
                                                  index_rows = index_rows)
end

"""Accumulate the VJP of `compressed_triple_state_pair_to_shock` into a state cotangent."""
function compressed_triple_state_pair_to_shock_vjp!(dstate::AbstractVector,
                                                    cotangent::AbstractMatrix,
                                                    state::AbstractVector,
                                                    n_global::Int,
                                                    shock_offset::Int,
                                                    n_exo::Int,
                                                    selected_indices;
                                                    index_rows = nothing)
    n_state_pair = length(state) * (length(state) + 1) ÷ 2
    size(cotangent) == (length(selected_indices), n_exo) ||
        throw(DimensionMismatch("compressed triple state-pair-to-shock cotangent has the wrong size"))
    dstate_pair = zeros(promote_type(eltype(state), eltype(cotangent)), n_state_pair)
    rows = isnothing(index_rows) ? compressed_shock_state_state_rows(
        selected_indices, shock_offset, length(state), n_exo) : index_rows
    @inbounds for shock_index in 1:n_exo
        row_index = (shock_index - 1) * n_state_pair
        pair_index = 0
        for i in eachindex(state)
            for j in 1:i
                row_index += 1
                pair_index += 1
                row = rows[row_index]
                dstate_pair[pair_index] += cotangent[row, shock_index] / 2
            end
        end
    end
    # `compressed_kron²_power_vjp!` fills its output.  This helper has
    # accumulating semantics, so add the state-pair contribution explicitly
    # instead of overwriting cotangents already supplied by other terms.
    pair_index = 0
    @inbounds for i in eachindex(state)
        for j in 1:i
            pair_index += 1
            value = dstate_pair[pair_index]
            if i == j
                dstate[i] += 2 * value * state[i]
            else
                dstate[i] += 2 * value * state[j]
                dstate[j] += 2 * value * state[i]
            end
        end
    end
    return dstate
end

"""Build cubic derivatives for one fixed shock and two state coordinates."""
function compressed_triple_shock_state_to_state(shock::AbstractVector,
                                                state::AbstractVector,
                                                shock_offset::Int,
                                                selected_indices;
                                                index_rows = nothing)
    output = zeros(promote_type(eltype(shock), eltype(state), Float64),
                   length(selected_indices), length(state))
    rows = isnothing(index_rows) ? compressed_shock_state_state_rows(
        selected_indices, shock_offset, length(state), length(shock)) : index_rows
    row_index = 0
    @inbounds for shock_index in eachindex(shock)
        for i in eachindex(state)
            for j in 1:i
                row_index += 1
                row = rows[row_index]
                if i == j
                    output[row, i] = shock[shock_index] * state[i]
                else
                    output[row, i] = shock[shock_index] * state[j]
                    output[row, j] = shock[shock_index] * state[i]
                end
            end
        end
    end
    return output
end

"""Accumulate the VJP of compressed shock-state-state derivatives."""
function compressed_triple_shock_state_to_state_vjp!(dshock::AbstractVector,
                                                     dstate::AbstractVector,
                                                     cotangent::AbstractMatrix,
                                                     shock::AbstractVector,
                                                     state::AbstractVector,
                                                     shock_offset::Int,
                                                     selected_indices,
                                                     scale = 1;
                                                     index_rows = nothing)
    rows = isnothing(index_rows) ? compressed_shock_state_state_rows(
        selected_indices, shock_offset, length(state), length(shock)) : index_rows
    row_index = 0
    @inbounds for q in eachindex(shock)
        for i in eachindex(state)
            for j in 1:i
                row_index += 1
                row = rows[row_index]
                if i == j
                    dshock[q] += scale * cotangent[row, i] * state[i]
                    dstate[i] += scale * cotangent[row, i] * shock[q]
                else
                    dshock[q] += scale * (cotangent[row, i] * state[j] + cotangent[row, j] * state[i])
                    dstate[i] += scale * cotangent[row, j] * shock[q]
                    dstate[j] += scale * cotangent[row, i] * shock[q]
                end
            end
        end
    end
    return nothing
end

"""Build cubic derivatives for one fixed state and two shock coordinates."""
function compressed_triple_state_shock_to_shock(state::AbstractVector,
                                                shock::AbstractVector,
                                                shock_offset::Int,
                                                selected_indices;
                                                index_rows = nothing)
    output = zeros(promote_type(eltype(shock), eltype(state), Float64),
                   length(selected_indices), length(shock))
    rows = isnothing(index_rows) ? compressed_shock_shock_state_rows(
        selected_indices, shock_offset, length(state), length(shock)) : index_rows
    row_index = 0
    @inbounds for i in eachindex(shock)
        for j in 1:i
            for state_index in eachindex(state)
                row_index += 1
                row = rows[row_index]
                if i == j
                    output[row, i] = state[state_index] * shock[i]
                else
                    output[row, i] = state[state_index] * shock[j]
                    output[row, j] = state[state_index] * shock[i]
                end
            end
        end
    end
    return output
end

"""Accumulate the VJP of compressed state-shock-shock derivatives."""
function compressed_triple_state_shock_to_shock_vjp!(dstate::AbstractVector,
                                                     dshock::AbstractVector,
                                                     cotangent::AbstractMatrix,
                                                     state::AbstractVector,
                                                     shock::AbstractVector,
                                                     shock_offset::Int,
                                                     selected_indices,
                                                     scale = 1;
                                                     index_rows = nothing)
    rows = isnothing(index_rows) ? compressed_shock_shock_state_rows(
        selected_indices, shock_offset, length(state), length(shock)) : index_rows
    row_index = 0
    @inbounds for i in eachindex(shock)
        for j in 1:i
            for state_index in eachindex(state)
                row_index += 1
                row = rows[row_index]
                value = cotangent[row, :]
                if i == j
                    dstate[state_index] += scale * value[i] * shock[i]
                    dshock[i] += scale * value[i] * state[state_index]
                else
                    dstate[state_index] += scale * (value[i] * shock[j] + value[j] * shock[i])
                    dshock[i] += scale * value[j] * state[state_index]
                    dshock[j] += scale * value[i] * state[state_index]
                end
            end
        end
    end
    return nothing
end

@inline function compressed_pair_index(i::Int, j::Int)
    hi = max(i, j)
    lo = min(i, j)
    return (hi - 1) * hi ÷ 2 + lo
end

@inline function compressed_triple_index(i::Int, j::Int, k::Int)
    hi = max(i, j, k)
    lo = min(i, j, k)
    mid = i + j + k - hi - lo
    return (hi - 1) * hi * (hi + 1) ÷ 6 + (mid - 1) * mid ÷ 2 + lo
end

function compressed_pair_indices(full_indices, n::Int, offset::Int = 0)
    indices = Vector{Int}(undef, length(full_indices))
    @inbounds for p in eachindex(full_indices)
        full_index = full_indices[p] - 1
        i, j = full_index ÷ n + 1, full_index % n + 1
        indices[p] = compressed_pair_index(i - offset, j - offset)
    end
    sort!(indices)
    unique!(indices)
    return indices
end

function compressed_triple_indices(full_indices, n::Int, offset::Int = 0)
    indices = Vector{Int}(undef, length(full_indices))
    @inbounds for p in eachindex(full_indices)
        full_index = full_indices[p] - 1
        k = full_index % n + 1
        full_index ÷= n
        j = full_index % n + 1
        i = full_index ÷ n + 1
        indices[p] = compressed_triple_index(i - offset, j - offset, k - offset)
    end
    sort!(indices)
    unique!(indices)
    return indices
end

# Detect unit roots from QME solution without computing eigenvalues.
# If sol has an eigenvalue near 1, (I - sol) is nearly singular.
# Uses LU factorization: exactly singular (info > 0) or smallest absolute pivot < tol.
# Cost: O(n³/3) LU on the small nPfm × nPfm solution matrix.
function detect_unit_roots_from_solution!(cache::caches, sol::AbstractMatrix{R};
                                            tol::Float64 = 1e-8) where R <: AbstractFloat
    n = size(sol, 1)
    n == 0 && return nothing
    ImA = similar(sol)
    @turbo for j in 1:n, i in 1:n
        ImA[i, j] = ifelse(i == j, one(R), zero(R)) - sol[i, j]
    end
    F = ℒ.lu!(ImA; check = false)
    if F.info > 0
        cache.has_unit_roots = true
        return nothing
    end
    # Diagonal of packed LU factors = diagonal of U (L has unit diagonal).
    # Smallest absolute pivot indicates near-singularity ↔ eigenvalue of sol near 1.
    min_abs_pivot = typemax(R)
    @inbounds for i in 1:n
        v = abs(F.factors[i, i])
        if v < min_abs_pivot
            min_abs_pivot = v
        end
    end
    if min_abs_pivot < tol
        cache.has_unit_roots = true
    end
    return nothing
end



end # @stable
