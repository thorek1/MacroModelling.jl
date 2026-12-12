# `float64_matrix_if(T, A)` asserts `A::AbstractMatrix{Float64}` when the calling
# code works in `Float64` and returns `A` unchanged otherwise. Where a matrix's
# element type is not inferred, the assertion keeps inference off the
# ForwardDiff (`Dual`) methods of the solvers; without it, loading ForwardDiff
# (e.g. through Zygote) invalidates the precompiled moments code.
float64_matrix_if(::Type{Float64}, A) = A::AbstractMatrix{Float64}
float64_matrix_if(::Type, A) = A

@stable default_mode = "disable" begin


"""
    sparse_ABAt(A::SparseMatrixCSC{T}, B::SparseMatrixCSC{T};
                tol::Real = eps(T)) -> SparseMatrixCSC{T}

Compute `C = A * B * A'` returning a sparse symmetric matrix, where `B` is
symmetric.  Uses a column-by-column sparse-accumulator (SPA) kernel that
computes only the lower triangle with advancing-pointer row pruning, then
emits both `(i,j)` and `(j,i)` entries into COO vectors for direct CSC
assembly.

`tol` controls the drop tolerance during assembly (entries with `|v| < tol`
are discarded).
"""
function sparse_ABAt(A::SparseMatrixCSC{T}, B::SparseMatrixCSC{T};
                     tol::Real = eps(T)) where T <: Real
    m, n = size(A)
    @assert size(B) == (n, n) "B must be n×n where A is m×n"

    # Linked-list row index for A: avoids allocating sparse(A').
    # row_head[row] -> first nz index in that row; row_next[nz] -> next nz in same row;
    # row_col[nz] -> column of that nonzero entry.
    A_rv   = SparseArrays.rowvals(A)
    A_nz   = nonzeros(A)
    A_cp   = SparseArrays.getcolptr(A)
    nnzA   = nnz(A)
    row_head = zeros(Int, m)
    row_next = zeros(Int, nnzA)
    row_col  = Vector{Int}(undef, nnzA)
    @inbounds for col in n:-1:1
        for idx in A_cp[col]:(A_cp[col + 1] - 1)
            row = A_rv[idx]
            row_next[idx] = row_head[row]
            row_head[row] = idx
            row_col[idx]  = col
        end
    end

    B_rows  = SparseArrays.rowvals(B)
    B_vals  = nonzeros(B)

    A_rows  = A_rv
    A_vals  = A_nz
    A_colptr = A_cp

    # SPA workspace: generation-marker pattern avoids zeroing w each column
    w      = Vector{T}(undef, n)
    mark_w = zeros(Int, n)
    w_nz   = Vector{Int}(undef, n)

    # Dense accumulator for output column (lower triangle only)
    c = zeros(T, m)

    # Advancing pointers: A_start[k] tracks first unconsumed position in A[:,k].
    # Monotonic j means pointers only advance; total work bounded by nnz(A).
    A_start = A_colptr[1:n]

    # COO output: emit both (i,j) and (j,i) for off-diagonal entries.
    # Upper bound: m*(m+1)/2 lower-triangle entries + m*(m-1)/2 mirrors = m²
    max_entries = m * m
    coo_I = Vector{Int}(undef, max_entries)
    coo_J = Vector{Int}(undef, max_entries)
    coo_V = Vector{T}(undef, max_entries)
    cnt   = 0

    @inbounds for j in 1:m
        row_head[j] == 0 && continue

        # Phase A: w = B * Aᵀ[:,j]  via SPA (iterate row j of A via linked-list)
        w_cnt = 0
        p = row_head[j]
        while p != 0
            l    = row_col[p]
            a_jl = A_nz[p]
            for q in SparseArrays.nzrange(B, l)
                k    = B_rows[q]
                b_kl = B_vals[q]
                if mark_w[k] != j
                    mark_w[k] = j
                    w_cnt += 1
                    w_nz[w_cnt] = k
                    w[k] = b_kl * a_jl
                else
                    w[k] += b_kl * a_jl
                end
            end
            p = row_next[p]
        end

        # Sort for sequential A-column access (cache-friendly advancing pointers)
        sort!(w_nz, 1, w_cnt, QuickSort, Base.Order.Forward)

        # Phase B: c[i] += (A * w)[i] for i ≥ j  (lower triangle only)
        for idx in 1:w_cnt
            k    = w_nz[idx]
            wk   = w[k]
            hi_k = A_colptr[k + 1] - 1
            p    = A_start[k]
            while p ≤ hi_k && A_rows[p] < j
                p += 1
            end
            A_start[k] = p
            for q in p:hi_k
                c[A_rows[q]] += A_vals[q] * wk
            end
        end

        # Phase C: gather nonzeros from c[j:m], emit both (i,j) and (j,i)
        for i in j:m
            val  = c[i]
            c[i] = zero(T)
            if abs(val) >= tol
                cnt += 1
                coo_I[cnt] = i
                coo_J[cnt] = j
                coo_V[cnt] = val
                if i != j
                    cnt += 1
                    coo_I[cnt] = j
                    coo_J[cnt] = i
                    coo_V[cnt] = val
                end
            end
        end
    end

    resize!(coo_I, cnt)
    resize!(coo_J, cnt)
    resize!(coo_V, cnt)

    return sparse(coo_I, coo_J, coo_V, m, m)
end


"""
First-order covariance from the state block only (as in the Rust port).

With `A = P E` (`P = sol[:, 1:nPast]`, `E` selects the past states), the
Lyapunov equation `Σ = A Σ A' + CC` reduces exactly to

    Y = B Y B' + CC[past, past],   B = P[past, :]
    Σ = P Y P' + CC,

so only an `nPast × nPast` equation is solved and the full covariance is
lifted once. Use it only without unit roots: the deflated unit-root solve
needs the full system to place its NaN masks.
"""
const LYAPUNOV_RANK_REDUCTION = Ref(true)
# Below this many states the QR levels cost more than they save
# (SW07 26, QUEST3 58 states: slower; NAWM 106: 4.6 -> 3.1 ms).
const LYAPUNOV_RANK_REDUCTION_MIN_STATES = Ref(80)

use_lyapunov_reduction(n::Int) = LYAPUNOV_RANK_REDUCTION[] && n >= LYAPUNOV_RANK_REDUCTION_MIN_STATES[]

"""
Rank levels of the state transition `B` (as in the Rust port,
`lyapunov::state_covariance`). Each level factors `B_l = C_l D_l` through
its numerical rank and moves on with `B_{l+1} = D_l C_l`, until the
transition has full rank. Then `Y = B Y B' + Q` is solved as

    Q_{l+1} = D_l Q_l D_l',   Z = K Z K' + Q_core,   Y_l = C_l Y_{l+1} C_l' + Q_l

with `K` the full-rank core. The solution is the same as the full solve,
only the Lyapunov equation is smaller (NAWM: 62 instead of 106 states).
"""
struct LyapunovReduction
    C::Vector{Matrix{Float64}}
    D::Vector{Matrix{Float64}}
    core::Matrix{Float64}
end

function lyapunov_reduction(B::AbstractMatrix{Float64})
    Cs = Matrix{Float64}[]
    Ds = Matrix{Float64}[]
    K = Matrix{Float64}(B)
    while LYAPUNOV_RANK_REDUCTION[] && size(K, 1) > 0
        C, D, r = low_rank_factor(K)
        r == size(K, 1) && break
        push!(Cs, C)
        push!(Ds, D)
        K = D * C
    end
    return LyapunovReduction(Cs, Ds, K)
end

is_reduced(red::LyapunovReduction) = !isempty(red.C)

# Solve Y = B Y B' + Q (or, with `adjoint = true`, X = B' X B + Q) on the
# rank levels of `red`. `core_solve(K, Qcore)` solves the core equation and
# returns `(Z, solved)`; it gets `K` (or `K'` for the adjoint).
function reduced_lyapunov_solve(red::LyapunovReduction, Q::AbstractMatrix{Float64}, core_solve;
                                adjoint::Bool = false)
    nlev = length(red.C)
    Qs = Vector{Matrix{Float64}}(undef, nlev + 1)
    Qs[1] = Matrix{Float64}(Q)
    for l in 1:nlev
        # forward: Q ← D Q D'; adjoint (B' = D' C'): Q ← C' Q C
        Qs[l + 1] = adjoint ? red.C[l]' * Qs[l] * red.C[l] : red.D[l] * Qs[l] * red.D[l]'
    end
    K = adjoint ? Matrix(red.core') : red.core
    solved = true
    local Y::Matrix{Float64}
    if size(K, 1) == 0
        Y = zeros(0, 0)
    else
        Ycore, solved_core = core_solve(K, Qs[nlev + 1])
        Y = Matrix{Float64}(Ycore)
        solved = solved_core::Bool
    end
    for l in nlev:-1:1
        Y = adjoint ? red.D[l]' * Y * red.D[l] + Qs[l] : red.C[l] * Y * red.C[l]' + Qs[l]
    end
    return adjoint ? Y : (Y + Y') / 2, solved
end

function first_order_covariance_from_states(sol::AbstractMatrix{R},
                                            CC::AbstractMatrix{R},
                                            nPast::Int,
                                            past_idx,
                                            lyap_ws;
                                            initial_guess::AbstractMatrix{<:AbstractFloat} = zeros(0, 0),
                                            lyapunov_algorithm::Symbol = :doubling,
                                            tol = SolverTolerances(),
                                            verbose::Bool = false) where R <: Real
    nPast == 0 && return Matrix{R}(CC), true
    P = sol[:, 1:nPast]
    B = P[past_idx, :]
    CCs = CC[past_idx, past_idx]
    guess = size(initial_guess) == size(CC) ? initial_guess[past_idx, past_idx] : zeros(0, 0)
    if R === Float64 && use_lyapunov_reduction(nPast)
        red = lyapunov_reduction(B)
        if is_reduced(red)
            Y, solved = reduced_lyapunov_solve(red, CCs, (K, Qc) -> begin
                                                    ws = lyap_ws.n == size(K, 1) ? lyap_ws : Lyapunov_workspace(size(K, 1))
                                                    solve_lyapunov_equation(K, Qc, ws,
                                                                            lyapunov_algorithm = lyapunov_algorithm,
                                                                            tol = tol,
                                                                            verbose = verbose)
                                                end)
            Σ = P * Y * P' + CC
            return (Σ + Σ') / 2, solved
        end
    end
    Y, solved = solve_lyapunov_equation(B, CCs, lyap_ws,
                                        initial_guess = guess,
                                        lyapunov_algorithm = lyapunov_algorithm,
                                        tol = tol,
                                        verbose = verbose)
    Σ = P * Matrix(Y) * P' + CC
    return (Σ + Σ') / 2, solved
end


function calculate_covariance(parameters::Vector{R}, 
                                𝓂::ℳ; 
                                opts::CalculationOptions = merge_calculation_options())::Tuple{Matrix{R}, Matrix{R}, Matrix{R}, Vector{R}, Bool} where R <: Real
    # Initialize constants at entry point
    constants = initialise_constants!(𝓂)
    idx_constants = constants.post_complete_parameters
    T = constants.post_model_macro
    
    nsss_result = get_NSSS_and_parameters(𝓂, parameters, opts = opts)
    SS_and_pars = nsss_result[1]::Vector{R}
    solution_error = nsss_result[2][1]
    
    if solution_error > opts.tol.nsss.acceptance_tol
        return zeros(0,0), zeros(0,0), zeros(0,0), SS_and_pars, solution_error < opts.tol.nsss.acceptance_tol
    end

    ∇₁ = calculate_jacobian(parameters, SS_and_pars, 𝓂.caches, 𝓂.functions.jacobian, 𝓂.workspaces) 

    sol, qme_sol, solved = calculate_first_order_solution(∇₁,
                                                            constants,
                                                            𝓂.workspaces,
                                                            𝓂.caches;
                                                            initial_guess = 𝓂.caches.qme_solution,
                                                            opts = opts,
                                                            parameter_values = parameters)

    update_perturbation_counter!(𝓂.counters, solved, order = 1)

    # Direct constants access instead of model access
    A = @views sol[:, 1:T.nPast_not_future_and_mixed] * idx_constants.diag_nVars[T.past_not_future_and_mixed_idx,:]

    C = @views sol[:, T.nPast_not_future_and_mixed+1:end]
    
    CC = C * C'

    if !solved
        return CC, sol, ∇₁, SS_and_pars, solved
    end

    # Check Lyapunov cache: if valid for current parameters, skip the solve
    cached_covar = 𝓂.caches.covariance_first_order
    if R === Float64 && !isempty(parameters) &&
       cache_valid_for_parameters(𝓂.caches.valid_for.covariance_first_order, parameters) &&
       !isempty(cached_covar) && size(cached_covar) == (T.nVars, T.nVars)
        return cached_covar, sol, ∇₁, SS_and_pars, true
    end

    covar_raw, solved = if 𝓂.caches.has_unit_roots
        lyap_ws = ensure_lyapunov_workspace!(𝓂.workspaces, T.nVars, :first_order)
        solve_lyapunov_equation(A, CC, lyap_ws,
                                initial_guess = cached_covar,
                                lyapunov_algorithm = opts.lyapunov_algorithm,
                                tol = opts.tol.first_order.lyapunov,
                                verbose = opts.verbose,
                                has_unit_roots = true)
    else
        lyap_ws = ensure_lyapunov_workspace!(𝓂.workspaces, T.nPast_not_future_and_mixed, :first_order)
        # No warm start: the state block of a cached Σ is a solution, but lifting it again
        # moves Σ by round-off on every call, and the square roots of near-zero
        # variances (e.g. smoothed standard deviations) amplify that. A cold solve on
        # the nPast block is cheap and gives the same result on every call.
        first_order_covariance_from_states(sol, CC, T.nPast_not_future_and_mixed,
                                           T.past_not_future_and_mixed_idx, lyap_ws;
                                           lyapunov_algorithm = opts.lyapunov_algorithm,
                                           tol = opts.tol.first_order.lyapunov,
                                           verbose = opts.verbose)
    end

    # Safety net: if Lyapunov result contains NaN (deflation was used),
    # ensure the flag is set for subsequent calls even if QME didn't detect it
    if solved && any(isnan, covar_raw)
        𝓂.caches.has_unit_roots = true
    end

    # Cache the result for reuse
    if R === Float64 && solved
        if size(𝓂.caches.covariance_first_order) != size(covar_raw)
            𝓂.caches.covariance_first_order = Matrix{Float64}(undef, size(covar_raw)...)
        end
        copyto!(𝓂.caches.covariance_first_order, covar_raw)
        𝓂.caches.valid_for.covariance_first_order = Float64.(parameters)
    end

    covar_stable = covar_raw

    return covar_stable, sol , ∇₁, SS_and_pars, solved
end


function calculate_mean(parameters::Vector{R}, 
                        𝓂::ℳ; 
                        algorithm = :pruned_second_order, 
                        opts::CalculationOptions = merge_calculation_options())::Tuple{Vector{R}, Bool} where R <: Real
                        # Matrix{R}, Matrix{R}, AbstractSparseMatrix{R}, AbstractSparseMatrix{R}, 
                        
    # Theoretical mean identical for 2nd and 3rd order pruned solution.
    @assert algorithm ∈ [:first_order, :pruned_second_order, :pruned_third_order] "Theoretical mean available only for first order, pruned second and pruned third order perturbation solutions."

    # Initialize constants at entry point
    constants = initialise_constants!(𝓂)
    T = constants.post_model_macro
    
    nsss_result = get_NSSS_and_parameters(𝓂, parameters, opts = opts)
    SS_and_pars = nsss_result[1]::Vector{R}
    solution_error = nsss_result[2][1]
    
    if algorithm == :first_order
        mean_of_variables = SS_and_pars[1:T.nVars]

        solved = solution_error < opts.tol.nsss.acceptance_tol
    else
        ensure_moments_constants!(constants)
        so = constants.second_order
        ∇₁ = calculate_jacobian(parameters, SS_and_pars, 𝓂.caches, 𝓂.functions.jacobian, 𝓂.workspaces)# |> Matrix
        
        𝐒₁, qme_sol, solved = calculate_first_order_solution(∇₁,
                                                            constants,
                                                            𝓂.workspaces,
                                                            𝓂.caches;
                                                            initial_guess = 𝓂.caches.qme_solution,
                                                            opts = opts,
                                                            parameter_values = parameters)
        
        update_perturbation_counter!(𝓂.counters, solved, order = 1)

        if !solved 
            mean_of_variables = fill(R(NaN), T.nVars)
        else
            ∇₂ = calculate_hessian(parameters, SS_and_pars, 𝓂.caches, 𝓂.functions.hessian, 𝓂.workspaces)# * 𝓂.constants.second_order.𝐔∇₂
            
            𝐒₂, solved = calculate_second_order_solution(∇₁, ∇₂, 𝐒₁, 𝓂.constants, 𝓂.workspaces, 𝓂.caches;
                                                        opts = opts, parameter_values = parameters)

            update_perturbation_counter!(𝓂.counters, solved, order = 2)

            if !solved 
                mean_of_variables = fill(R(NaN), T.nVars)
            else
                𝐒₂ *= 𝓂.constants.second_order.𝐔₂

                𝐒₂ = sparse(𝐒₂) # ensure stable sparse type  # was: dense_to_sparse

                nᵉ = T.nExo
                nˢ = T.nPast_not_future_and_mixed

                kron_states = so.kron_states
                kron_shocks = so.kron_e_e
                kron_volatility = so.kron_v_v

                # first order
                states_to_variables¹ = sparse(𝐒₁[:,1:T.nPast_not_future_and_mixed])

                states_to_states¹ = 𝐒₁[T.past_not_future_and_mixed_idx, 1:T.nPast_not_future_and_mixed]
                shocks_to_states¹ = 𝐒₁[T.past_not_future_and_mixed_idx, (T.nPast_not_future_and_mixed + 1):end]

                # second order
                states_to_variables²        = 𝐒₂[:, kron_states]
                shocks_to_variables²        = 𝐒₂[:, kron_shocks]
                volatility_to_variables²    = 𝐒₂[:, kron_volatility]

                states_to_states²       = 𝐒₂[T.past_not_future_and_mixed_idx, kron_states] |> collect
                shocks_to_states²       = 𝐒₂[T.past_not_future_and_mixed_idx, kron_shocks]
                volatility_to_states²   = 𝐒₂[T.past_not_future_and_mixed_idx, kron_volatility]

                kron_states_to_states¹ = ℒ.kron(states_to_states¹, states_to_states¹) |> collect
                kron_shocks_to_states¹ = ℒ.kron(shocks_to_states¹, shocks_to_states¹)

                n_sts = T.nPast_not_future_and_mixed

                # Set up in pruned state transition matrices
                pruned_states_to_pruned_states = [  states_to_states¹       zeros(R,n_sts, n_sts)   zeros(R,n_sts, n_sts^2)
                                                    zeros(R,n_sts, n_sts)   states_to_states¹       states_to_states² / 2
                                                    zeros(R,n_sts^2, 2 * n_sts)                     kron_states_to_states¹   ]

                pruned_states_to_variables = [states_to_variables¹  states_to_variables¹  states_to_variables² / 2]

                vec_Iₑ = so.vec_Iₑ
                pruned_states_vol_and_shock_effect = [  zeros(R,n_sts) 
                                                        vec(volatility_to_states²) / 2 + shocks_to_states² / 2 * vec_Iₑ
                                                        kron_shocks_to_states¹ * vec_Iₑ]

                variables_vol_and_shock_effect = (vec(volatility_to_variables²) + shocks_to_variables² * vec_Iₑ) / 2

                ## First-order moments, ie mean of variables
                mean_of_pruned_states   = (ℒ.I(size(pruned_states_to_pruned_states, 1)) - pruned_states_to_pruned_states) \ pruned_states_vol_and_shock_effect
                mean_of_variables   = SS_and_pars[1:T.nVars] + pruned_states_to_variables * mean_of_pruned_states + variables_vol_and_shock_effect
            end
        end
    end

    return mean_of_variables, solved
    # return mean_of_variables, 𝐒₁, ∇₁, 𝐒₂, ∇₂, true
end


function calculate_second_order_moments(parameters::Vector{R}, 
                                        𝓂::ℳ;
                                        opts::CalculationOptions = merge_calculation_options())::Tuple{Vector{R}, Vector{R}, Matrix{R}, Matrix{R}, Vector{R}, Matrix{R}, Matrix{R}, AbstractSparseMatrix{R,Int}, AbstractSparseMatrix{R,Int}, Bool} where R <: Real

    Σʸ₁, 𝐒₁, ∇₁, SS_and_pars, solved = calculate_covariance(parameters, 𝓂, opts = opts)

    if solved
        # Initialize constants at entry point
        constants = initialise_constants!(𝓂)
        ensure_moments_constants!(constants)
        so = constants.second_order
        T = constants.post_model_macro
        nᵉ = T.nExo

        nˢ = T.nPast_not_future_and_mixed

        iˢ = 𝓂.constants.post_model_macro.past_not_future_and_mixed_idx

        Σᶻ₁ = Σʸ₁[iˢ, iˢ]

        # precalc second order
        ## mean
        I_plus_s_s = so.I_plus_s_s

        ## covariance
        e⁴ = so.e4

        # second order
        ∇₂ = calculate_hessian(parameters, SS_and_pars, 𝓂.caches, 𝓂.functions.hessian, 𝓂.workspaces)# * 𝓂.constants.second_order.𝐔∇₂

        𝐒₂, solved2 = calculate_second_order_solution(∇₁, ∇₂, 𝐒₁, 𝓂.constants, 𝓂.workspaces, 𝓂.caches;
                                opts = opts, parameter_values = parameters)
        
        update_perturbation_counter!(𝓂.counters, solved2, order = 2)

        if solved2
            𝐒₂ *= 𝓂.constants.second_order.𝐔₂

            𝐒₂ = sparse(𝐒₂) # ensure stable sparse type  # was: dense_to_sparse

            kron_s_s = so.kron_states
            kron_e_e = so.kron_e_e
            kron_v_v = so.kron_v_v
            kron_s_e = so.kron_s_e

            # first order
            s_to_y₁ = 𝐒₁[:, 1:nˢ]
            e_to_y₁ = 𝐒₁[:, (nˢ + 1):end]
            
            s_to_s₁ = 𝐒₁[iˢ, 1:nˢ]
            e_to_s₁ = 𝐒₁[iˢ, (nˢ + 1):end]


            # second order
            s_s_to_y₂ = 𝐒₂[:, kron_s_s]
            e_e_to_y₂ = 𝐒₂[:, kron_e_e]
            v_v_to_y₂ = 𝐒₂[:, kron_v_v]
            s_e_to_y₂ = 𝐒₂[:, kron_s_e]

            s_s_to_s₂ = 𝐒₂[iˢ, kron_s_s] |> collect
            e_e_to_s₂ = 𝐒₂[iˢ, kron_e_e]
            v_v_to_s₂ = 𝐒₂[iˢ, kron_v_v] |> collect
            s_e_to_s₂ = 𝐒₂[iˢ, kron_s_e]

            # Compression matrices
            sub_idx = ensure_moments_substate_indices!(𝓂, nˢ)
            D₂ˢ = sub_idx.D₂ˢ
            L₂ˢ = sub_idx.L₂ˢ
            n₂ˢ = size(D₂ˢ, 2)  # nˢ(nˢ+1)/2

            s_to_s₁_by_s_to_s₁ = L₂ˢ * ℒ.kron(s_to_s₁, s_to_s₁) * D₂ˢ
            e_to_s₁_by_e_to_s₁ = ℒ.kron(e_to_s₁, e_to_s₁)
            s_to_s₁_by_e_to_s₁ = ℒ.kron(s_to_s₁, e_to_s₁)

            # # Set up in pruned state transition matrices (block 3 compressed: nˢ² → n₂ˢ)
            ŝ_to_ŝ₂ = [ s_to_s₁             zeros(nˢ, nˢ + n₂ˢ)
                        zeros(nˢ, nˢ)       s_to_s₁             s_s_to_s₂ / 2 * D₂ˢ
                        zeros(n₂ˢ, 2*nˢ)    s_to_s₁_by_s_to_s₁                  ]

            ê_to_ŝ₂ = [ e_to_s₁         zeros(nˢ, nᵉ^2 + nᵉ * nˢ)
                        zeros(nˢ,nᵉ)    e_e_to_s₂ / 2       s_e_to_s₂
                        zeros(n₂ˢ,nᵉ)   L₂ˢ * e_to_s₁_by_e_to_s₁  L₂ˢ * I_plus_s_s * s_to_s₁_by_e_to_s₁]

            ŝ_to_y₂ = [s_to_y₁  s_to_y₁         s_s_to_y₂ / 2 * D₂ˢ]

            ê_to_y₂ = [e_to_y₁  e_e_to_y₂ / 2   s_e_to_y₂]

            vec_Iₑ = so.vec_Iₑ
            ŝv₂ = [ zeros(nˢ) 
                    vec(v_v_to_s₂) / 2 + e_e_to_s₂ / 2 * vec_Iₑ
                    L₂ˢ * e_to_s₁_by_e_to_s₁ * vec_Iₑ]

            yv₂ = (vec(v_v_to_y₂) + e_e_to_y₂ * vec_Iₑ) / 2

            ## Mean
            μˢ⁺₂ = (ℒ.I(size(ŝ_to_ŝ₂, 1)) - ŝ_to_ŝ₂) \ ŝv₂
            Δμˢ₂ = vec((ℒ.I(size(s_to_s₁, 1)) - s_to_s₁) \ (s_s_to_s₂ * vec(Σᶻ₁) / 2 + (v_v_to_s₂ + e_e_to_s₂ * vec_Iₑ) / 2))
            μʸ₂  = SS_and_pars[1:𝓂.constants.post_model_macro.nVars] + ŝ_to_y₂ * μˢ⁺₂ + yv₂

            slvd = solved && solved2
        else
            μʸ₂ = zeros(R,0)
            Δμˢ₂ = zeros(R,0)
            # Σʸ₁ = zeros(R,0,0)
            # Σᶻ₁ = zeros(R,0,0)
            # SS_and_pars = zeros(R,0)
            # 𝐒₁ = zeros(R,0,0)
            # ∇₁ = zeros(R,0,0)
            # 𝐒₂ = spzeros(R,0,0)
            # ∇₂ = spzeros(R,0,0)
            slvd = solved2
        end
    else
        μʸ₂ = zeros(R,0)
        Δμˢ₂ = zeros(R,0)
        # Σʸ₁ = zeros(R,0,0)
        Σᶻ₁ = zeros(R,0,0)
        # SS_and_pars = zeros(R,0)
        # 𝐒₁ = zeros(R,0,0)
        # ∇₁ = zeros(R,0,0)
        𝐒₂ = spzeros(R,0,0)
        ∇₂ = spzeros(R,0,0)
        slvd = solved
    end

    return μʸ₂, Δμˢ₂, Σʸ₁, Σᶻ₁, SS_and_pars, 𝐒₁, ∇₁, 𝐒₂, ∇₂, slvd
end



function calculate_second_order_moments_with_covariance(parameters::Vector{R}, 𝓂::ℳ;
                                                        opts::CalculationOptions = merge_calculation_options())::Tuple{Matrix{R}, Matrix{R}, Vector{R}, Vector{R}, Matrix{R}, Matrix{R}, Matrix{R}, Matrix{R}, Matrix{R}, Vector{R}, Matrix{R}, Matrix{R}, AbstractMatrix{R}, AbstractSparseMatrix{R,Int}, Bool} where R <: Real

    Σʸ₁, 𝐒₁, ∇₁, SS_and_pars, solved = calculate_covariance(parameters, 𝓂, opts = opts)

    if solved
        ensure_moments_constants!(𝓂.constants)
        so = 𝓂.constants.second_order
        nᵉ = 𝓂.constants.post_model_macro.nExo

        nˢ = 𝓂.constants.post_model_macro.nPast_not_future_and_mixed

        iˢ = 𝓂.constants.post_model_macro.past_not_future_and_mixed_idx

        Σᶻ₁ = Σʸ₁[iˢ, iˢ]

        # precalc second order
        ## mean
        I_plus_s_s = so.I_plus_s_s

        ## covariance
        e⁴ = so.e4

        # second order
        ∇₂ = calculate_hessian(parameters, SS_and_pars, 𝓂.caches, 𝓂.functions.hessian, 𝓂.workspaces)# * 𝓂.constants.second_order.𝐔∇₂

        𝐒₂_raw, solved2 = calculate_second_order_solution(∇₁, ∇₂, 𝐒₁, 𝓂.constants, 𝓂.workspaces, 𝓂.caches;
                                opts = opts, parameter_values = parameters)

        update_perturbation_counter!(𝓂.counters, solved2, order = 2)
        
        if solved2
            𝐒₂ = (sparse(𝐒₂_raw) * 𝓂.constants.second_order.𝐔₂)::SparseMatrixCSC{R, Int}  # was: dense_to_sparse

            kron_s_s = so.kron_states
            kron_e_e = so.kron_e_e
            kron_v_v = so.kron_v_v
            kron_s_e = so.kron_s_e

            # Substate duplication/elimination matrices for symmetric Kronecker compression
            sub_idx = ensure_moments_substate_indices!(𝓂, nˢ)
            D₂ˢ = sub_idx.D₂ˢ
            L₂ˢ = sub_idx.L₂ˢ
            n₂ˢ = size(D₂ˢ, 2)  # nˢ(nˢ+1)/2

            # first order
            s_to_y₁ = 𝐒₁[:, 1:nˢ]
            e_to_y₁ = 𝐒₁[:, (nˢ + 1):end]
            
            s_to_s₁ = 𝐒₁[iˢ, 1:nˢ]
            e_to_s₁ = 𝐒₁[iˢ, (nˢ + 1):end]


            # second order
            s_s_to_y₂ = 𝐒₂[:, kron_s_s]
            e_e_to_y₂ = 𝐒₂[:, kron_e_e]
            v_v_to_y₂ = 𝐒₂[:, kron_v_v]
            s_e_to_y₂ = 𝐒₂[:, kron_s_e]

            s_s_to_s₂ = 𝐒₂[iˢ, kron_s_s] |> collect
            e_e_to_s₂ = 𝐒₂[iˢ, kron_e_e]
            v_v_to_s₂ = 𝐒₂[iˢ, kron_v_v] |> collect
            s_e_to_s₂ = 𝐒₂[iˢ, kron_s_e]

            s_to_s₁_by_s_to_s₁ = L₂ˢ * ℒ.kron(s_to_s₁, s_to_s₁) * D₂ˢ
            e_to_s₁_by_e_to_s₁ = ℒ.kron(e_to_s₁, e_to_s₁)
            s_to_s₁_by_e_to_s₁ = ℒ.kron(s_to_s₁, e_to_s₁)

            # # Set up in pruned state transition matrices (block 3 compressed: nˢ² → n₂ˢ)
            ŝ_to_ŝ₂ = [ s_to_s₁             spzeros(nˢ, nˢ + n₂ˢ)
                        spzeros(nˢ, nˢ)     s_to_s₁             s_s_to_s₂ / 2 * D₂ˢ
                        spzeros(n₂ˢ, 2*nˢ)  s_to_s₁_by_s_to_s₁                  ]

            ê_to_ŝ₂ = [ e_to_s₁         spzeros(nˢ, nᵉ^2 + nᵉ * nˢ)
                        spzeros(nˢ,nᵉ)  e_e_to_s₂ / 2       s_e_to_s₂
                        spzeros(n₂ˢ,nᵉ) L₂ˢ * e_to_s₁_by_e_to_s₁  L₂ˢ * I_plus_s_s * s_to_s₁_by_e_to_s₁]

            ŝ_to_y₂ = [s_to_y₁  s_to_y₁         s_s_to_y₂ / 2 * D₂ˢ]

            ê_to_y₂ = [e_to_y₁  e_e_to_y₂ / 2   s_e_to_y₂]

            vec_Iₑ = so.vec_Iₑ
            ŝv₂ = [ zeros(nˢ) 
                    vec(v_v_to_s₂) / 2 + e_e_to_s₂ / 2 * vec_Iₑ
                    L₂ˢ * e_to_s₁_by_e_to_s₁ * vec_Iₑ]

            yv₂ = (vec(v_v_to_y₂) + e_e_to_y₂ * vec_Iₑ) / 2

            ## Mean
            μˢ⁺₂ = collect(ℒ.I(size(ŝ_to_ŝ₂, 1)) - ŝ_to_ŝ₂) \ ŝv₂
            Δμˢ₂ = vec((ℒ.I(size(s_to_s₁, 1)) - s_to_s₁) \ (s_s_to_s₂ * vec(Σᶻ₁) / 2 + (v_v_to_s₂ + e_e_to_s₂ * vec_Iₑ) / 2))
            μʸ₂  = SS_and_pars[1:𝓂.constants.post_model_macro.nVars] + ŝ_to_y₂ * μˢ⁺₂ + yv₂

            # Covariance
            Γ₂ = [ ℒ.I(nᵉ)             zeros(nᵉ, nᵉ^2 + nᵉ * nˢ)
                    zeros(nᵉ^2, nᵉ)    so.e4_minus_vecIₑ_outer     zeros(nᵉ^2, nᵉ * nˢ)
                    zeros(nˢ * nᵉ, nᵉ + nᵉ^2)    ℒ.kron(Σᶻ₁, ℒ.I(nᵉ))]

            C = ê_to_ŝ₂ * Γ₂ * ê_to_ŝ₂'

            # Check 2nd-order Lyapunov cache
            cached_covar_2nd = 𝓂.caches.covariance_second_order
            n_ŝ₂ = size(ŝ_to_ŝ₂, 1)
            if R === Float64 && !isempty(parameters) &&
               cache_valid_for_parameters(𝓂.caches.valid_for.covariance_second_order, parameters) &&
               !isempty(cached_covar_2nd) && size(cached_covar_2nd) == (n_ŝ₂, n_ŝ₂)
                Σᶻ₂ = cached_covar_2nd
                info = true
            else
                # Ensure second-order lyapunov workspace and solve
                lyap_ws_2nd = ensure_lyapunov_workspace!(𝓂.workspaces, n_ŝ₂, :second_order)

                Σᶻ₂, info = solve_lyapunov_equation(float64_matrix_if(R, ŝ_to_ŝ₂), float64_matrix_if(R, C), lyap_ws_2nd,
                                        initial_guess = cached_covar_2nd,
                                        lyapunov_algorithm = opts.lyapunov_algorithm,
                                        tol = opts.tol.second_order.lyapunov,
                                        verbose = opts.verbose,
                                        has_unit_roots = 𝓂.caches.has_unit_roots)

                # Cache the result for reuse
                if R === Float64 && info
                    if size(𝓂.caches.covariance_second_order) != size(Σᶻ₂)
                        𝓂.caches.covariance_second_order = Matrix{Float64}(undef, size(Σᶻ₂)...)
                    end
                    copyto!(𝓂.caches.covariance_second_order, Σᶻ₂)
                    𝓂.caches.valid_for.covariance_second_order = Float64.(parameters)
                end
            end

            if info
                Σʸ₂ = ŝ_to_y₂ * Σᶻ₂ * ŝ_to_y₂' + ê_to_y₂ * Γ₂ * ê_to_y₂'

                autocorr_tmp = ŝ_to_ŝ₂ * Σᶻ₂ * ŝ_to_y₂' + ê_to_ŝ₂ * Γ₂ * ê_to_y₂'

                slvd = solved && solved2 && info
            else
                nVars = 𝓂.constants.post_model_macro.nVars
                Σʸ₂ = fill(R(NaN), nVars, nVars)
                Σᶻ₂ = zeros(R,0,0)
                μʸ₂ = fill(R(NaN), nVars)
                Δμˢ₂ = zeros(R,0)
                autocorr_tmp = zeros(R,0,0)
                ŝ_to_ŝ₂ = zeros(R,0,0)
                ŝ_to_y₂ = zeros(R,0,0)
                slvd = info
            end
        else
            nVars = 𝓂.constants.post_model_macro.nVars
            Σʸ₂ = fill(R(NaN), nVars, nVars)
            Σᶻ₂ = zeros(R,0,0)
            μʸ₂ = fill(R(NaN), nVars)
            Δμˢ₂ = zeros(R,0)
            autocorr_tmp = zeros(R,0,0)
            ŝ_to_ŝ₂ = zeros(R,0,0)
            ŝ_to_y₂ = zeros(R,0,0)
            slvd = solved2
        end
    else
        nVars = 𝓂.constants.post_model_macro.nVars
        Σʸ₂ = fill(R(NaN), nVars, nVars)
        Σᶻ₂ = zeros(R,0,0)
        μʸ₂ = fill(R(NaN), nVars)
        Δμˢ₂ = zeros(R,0)
        autocorr_tmp = zeros(R,0,0)
        ŝ_to_ŝ₂ = zeros(R,0,0)
        ŝ_to_y₂ = zeros(R,0,0)
        # Σʸ₁ = zeros(R,0,0)
        Σᶻ₁ = zeros(R,0,0)
        # SS_and_pars = zeros(R,0)
        # 𝐒₁ = zeros(R,0,0)
        # ∇₁ = zeros(R,0,0)
        𝐒₂_raw = zeros(R,0,0)
        ∇₂ = spzeros(R,0,0)
        slvd = solved
    end

    return Σʸ₂, Σᶻ₂, μʸ₂, Δμˢ₂, autocorr_tmp, ŝ_to_ŝ₂, ŝ_to_y₂, Σʸ₁, Σᶻ₁, SS_and_pars, 𝐒₁, ∇₁, 𝐒₂_raw, ∇₂, slvd
end


"""
    calculate_per_shock_variance_second_order(parameters, 𝓂; opts)

Compute per-shock unconditional variance contributions for the pruned second-order
solution. Returns a tuple `(per_shock_var, total_var, slvd)` where:

- `per_shock_var :: Matrix{R}` is `nVars × nExo`. Column `i` contains
  `diag(Σʸ₂⁽ⁱ⁾)`, the unconditional variance of every endogenous variable
  attributable to shock `i` acting alone.
- `total_var :: Vector{R}` is `diag(Σʸ₂)` from the full-shock solution.
- `slvd :: Bool` indicates that all underlying solves succeeded.

The per-shock contribution is obtained by projecting the inner shock-cumulant
block `Γ₂` to a single shock `i`: replacing `I(nᵉ)` with `eᵢ eᵢᵀ`, the centered
4th-moment block with `2·(eᵢ⊗eᵢ)(eᵢ⊗eᵢ)ᵀ`, and `kron(Σᶻ₁, I)` with
`kron(Σᶻ₁, eᵢ eᵢᵀ)`, then re-solving the same pruned-state Lyapunov equation
`Σᶻ₂⁽ⁱ⁾ = ŝ_to_ŝ₂ Σᶻ₂⁽ⁱ⁾ ŝ_to_ŝ₂ᵀ + ê_to_ŝ₂ Γ₂⁽ⁱ⁾ ê_to_ŝ₂ᵀ`. The variable
covariance is then `Σʸ₂⁽ⁱ⁾ = ŝ_to_y₂ Σᶻ₂⁽ⁱ⁾ ŝ_to_y₂ᵀ + ê_to_y₂ Γ₂⁽ⁱ⁾ ê_to_y₂ᵀ`.

The residual `total_var - sum(per_shock_var; dims = 2)` corresponds to genuine
cross-shock interaction terms in the centered higher moments — non-zero when
products of distinct shocks appear in the model equations.
"""
function calculate_per_shock_variance_second_order(parameters::Vector{R},
                                                    𝓂::ℳ;
                                                    opts::CalculationOptions = merge_calculation_options()
                                                    )::Tuple{Matrix{R}, Vector{R}, Bool} where R <: Real
    moms = calculate_second_order_moments_with_covariance(parameters, 𝓂; opts = opts)
    Σʸ₂, Σᶻ₂, μʸ₂, Δμˢ₂, autocorr_tmp, ŝ_to_ŝ₂, ŝ_to_y₂, Σʸ₁, Σᶻ₁, SS_and_pars, 𝐒₁, ∇₁, 𝐒₂_raw, ∇₂, slvd = moms

    nVars = 𝓂.constants.post_model_macro.nVars
    nᵉ = 𝓂.constants.post_model_macro.nExo

    if !slvd
        return fill(R(NaN), nVars, nᵉ), fill(R(NaN), nVars), false
    end

    ensure_moments_constants!(𝓂.constants)
    so = 𝓂.constants.second_order
    nˢ = 𝓂.constants.post_model_macro.nPast_not_future_and_mixed
    iˢ = 𝓂.constants.post_model_macro.past_not_future_and_mixed_idx
    sub_idx = ensure_moments_substate_indices!(𝓂, nˢ)
    D₂ˢ = sub_idx.D₂ˢ
    L₂ˢ = sub_idx.L₂ˢ
    n₂ˢ = size(D₂ˢ, 2)

    𝐒₂ = sparse(𝐒₂_raw * 𝓂.constants.second_order.𝐔₂)::SparseMatrixCSC{R, Int}  # was: dense_to_sparse

    kron_e_e = so.kron_e_e
    kron_s_e = so.kron_s_e

    e_to_y₁ = 𝐒₁[:, (nˢ + 1):end]
    e_to_s₁ = 𝐒₁[iˢ, (nˢ + 1):end]

    e_e_to_y₂ = 𝐒₂[:, kron_e_e]
    s_e_to_y₂ = 𝐒₂[:, kron_s_e]
    e_e_to_s₂ = 𝐒₂[iˢ, kron_e_e]
    s_e_to_s₂ = 𝐒₂[iˢ, kron_s_e]

    I_plus_s_s = so.I_plus_s_s
    e_to_s₁_by_e_to_s₁ = ℒ.kron(e_to_s₁, e_to_s₁)
    s_to_s₁_by_e_to_s₁ = ℒ.kron(𝐒₁[iˢ, 1:nˢ], e_to_s₁)

    ê_to_ŝ₂ = [ e_to_s₁          spzeros(R, nˢ, nᵉ^2 + nᵉ * nˢ)
                spzeros(R, nˢ, nᵉ)   e_e_to_s₂ / 2       s_e_to_s₂
                spzeros(R, n₂ˢ, nᵉ)  L₂ˢ * e_to_s₁_by_e_to_s₁  L₂ˢ * I_plus_s_s * s_to_s₁_by_e_to_s₁]

    ê_to_y₂ = [e_to_y₁  e_e_to_y₂ / 2   s_e_to_y₂]

    n_ŝ₂ = size(ŝ_to_ŝ₂, 1)
    lyap_ws = ensure_lyapunov_workspace!(𝓂.workspaces, n_ŝ₂, :second_order)

    per_shock_var = zeros(R, nVars, nᵉ)
    all_ok = true

    # Pre-allocate loop buffers to avoid per-iteration allocations
    N_ê₂ = nᵉ + nᵉ^2 + nˢ * nᵉ
    Γᵢ_buf = zeros(R, N_ê₂, N_ê₂)
    ê_to_ŝ₂_dense = Matrix(ê_to_ŝ₂)
    ê_to_y₂_dense = Matrix(ê_to_y₂)
    Cᵢ_buf = Matrix{R}(undef, n_ŝ₂, n_ŝ₂)
    Σʸᵢ_buf = Matrix{R}(undef, nVars, nVars)
    tmp_ŝ = Matrix{R}(undef, n_ŝ₂, N_ê₂)
    tmp_y = Matrix{R}(undef, nVars, N_ê₂)

    for i in 1:nᵉ
        fill!(Γᵢ_buf, zero(R))
        # Block 1: eᵢeᵢᵀ (nᵉ × nᵉ) — only (i,i) is nonzero
        @inbounds Γᵢ_buf[i, i] = one(R)
        # Block 2: 2·(eᵢ⊗eᵢ)(eᵢ⊗eᵢ)ᵀ (nᵉ² × nᵉ²) — only ((i-1)*nᵉ+i, (i-1)*nᵉ+i) is nonzero
        idx_ee = nᵉ + (i - 1) * nᵉ + i
        @inbounds Γᵢ_buf[idx_ee, idx_ee] = 2 * one(R)
        # Block 3: kron(Σᶻ₁, eᵢeᵢᵀ) (nˢ·nᵉ × nˢ·nᵉ) — column i of each nᵉ-wide block
        off3 = nᵉ + nᵉ^2
        @inbounds for a in 1:nˢ, b in 1:nˢ
            Γᵢ_buf[off3 + (a - 1) * nᵉ + i, off3 + (b - 1) * nᵉ + i] = Σᶻ₁[a, b]
        end

        # Cᵢ = ê_to_ŝ₂ * Γᵢ * ê_to_ŝ₂' (in-place via tmp_ŝ)
        ℒ.mul!(tmp_ŝ, ê_to_ŝ₂_dense, Γᵢ_buf)
        ℒ.mul!(Cᵢ_buf, tmp_ŝ, ê_to_ŝ₂_dense')

        Σᶻᵢ, info = solve_lyapunov_equation(ŝ_to_ŝ₂, Cᵢ_buf, lyap_ws,
                                            lyapunov_algorithm = opts.lyapunov_algorithm,
                                            tol = opts.tol.second_order.lyapunov,
                                            verbose = opts.verbose,
                                            has_unit_roots = 𝓂.caches.has_unit_roots)

        if !info
            all_ok = false
            per_shock_var[:, i] .= R(NaN)
            continue
        end

        # Σʸᵢ = ŝ_to_y₂ * Σᶻᵢ * ŝ_to_y₂' + ê_to_y₂ * Γᵢ * ê_to_y₂'
        ℒ.mul!(tmp_y, ê_to_y₂_dense, Γᵢ_buf)
        ℒ.mul!(Σʸᵢ_buf, tmp_y, ê_to_y₂_dense')
        Σʸᵢ_buf .+= ŝ_to_y₂ * Σᶻᵢ * ŝ_to_y₂'
        @inbounds for j in 1:nVars
            per_shock_var[j, i] = Σʸᵢ_buf[j, j]
        end
    end

    return per_shock_var, ℒ.diag(Σʸ₂), all_ok
end


"""
    calculate_per_shock_variance_third_order(parameters, 𝓂; opts)

Compute per-shock unconditional variance contributions for the pruned third-order
solution. Returns a tuple `(per_shock_var, total_var, slvd)` where:

- `per_shock_var :: Matrix{R}` is `nVars × nExo`. Column `i` contains
  `diag(Σʸ₃⁽ⁱ⁾)`, the unconditional variance of every endogenous variable
  attributable to shock `i` acting alone.
- `total_var :: Vector{R}` is `diag(Σʸ₃)` from the full-shock solution.
- `slvd :: Bool` indicates that all underlying solves succeeded.

The per-shock contribution is obtained by zeroing every component of the inner
augmented-shock vector `ê` whose exogenous-shock indices are not all equal to
`i`. Concretely, a binary mask `m⁽ⁱ⁾` of length `length(ê)` is built from the
seven block sizes `(nᵉ, nᵉ², nˢ·nᵉ, nˢ·nᵉ, nˢ²·nᵉ, nˢ·nᵉ², nᵉ³)` so that
`m⁽ⁱ⁾[k] = 1` only when every shock index in component `k` equals `i`. Then
`Γ⁽ⁱ⁾ = diag(m⁽ⁱ⁾) Γ₃ diag(m⁽ⁱ⁾)` and `Eᴸᶻ⁽ⁱ⁾ = diag(m⁽ⁱ⁾) Eᴸᶻ`, and the same
pruned-state Lyapunov equation is re-solved.

The state-cumulant inputs (`Σᶻ₁`, `Σᶻ₂`, `Δμˢ₂`, `μˢ₃δμˢ₁`) are kept at their
full-shock values, so the per-shock share captures the contribution of shock
`i` against the realised dispersion of the pruned state. The residual
`total_var - sum(per_shock_var; dims = 2)` corresponds to genuine cross-shock
interaction terms in the higher centered moments.
"""
function calculate_per_shock_variance_third_order(parameters::Vector{R},
                                                    𝓂::ℳ;
                                                    opts::CalculationOptions = merge_calculation_options()
                                                    )::Tuple{Matrix{R}, Vector{R}, Bool} where R <: Real
    # Get the full third-order variance to use as denominator and to warm caches/derivatives
    Σʸ₃_total, _μʸ₂, _SS_and_pars, slvd_total = calculate_third_order_moments(parameters, :full_covar, 𝓂; opts = opts)

    nVars = 𝓂.constants.post_model_macro.nVars
    nᵉ = 𝓂.constants.post_model_macro.nExo

    if !slvd_total
        return fill(R(NaN), nVars, nᵉ), fill(R(NaN), nVars), false
    end

    # Recompute the same intermediates calculate_third_order_moments uses (cheap: cached).
    second = calculate_second_order_moments_with_covariance(parameters, 𝓂; opts = opts)
    Σʸ₂, Σᶻ₂_compressed, μʸ₂, Δμˢ₂, autocorr_tmp, ŝ_to_ŝ₂, ŝ_to_y₂, Σʸ₁, Σᶻ₁, SS_and_pars, 𝐒₁, ∇₁, 𝐒₂_raw, ∇₂, slvd2 = second

    if !slvd2
        return fill(R(NaN), nVars, nᵉ), fill(R(NaN), nVars), false
    end

    𝐒₂ = sparse(𝐒₂_raw * 𝓂.constants.second_order.𝐔₂)::SparseMatrixCSC{R, Int}  # was: dense_to_sparse

    ensure_moments_constants!(𝓂.constants)
    so = 𝓂.constants.second_order
    to = 𝓂.constants.third_order

    ∇₃ = calculate_third_order_derivatives(parameters, SS_and_pars, 𝓂.caches, 𝓂.functions.third_order_derivatives, 𝓂.workspaces)

    𝐒₃, solved3 = calculate_third_order_solution(∇₁, ∇₂, ∇₃, 𝐒₁, 𝐒₂_raw,
                                                𝓂.constants,
                                                𝓂.workspaces,
                                                𝓂.caches;
                                                initial_guess = 𝓂.caches.third_order_solution,
                                                opts = opts, parameter_values = parameters)

    if !solved3
        return fill(R(NaN), nVars, nᵉ), fill(R(NaN), nVars), false
    end

    𝐒₃ = sparse(𝐒₃ * 𝓂.constants.third_order.𝐔₃)

    nˢ = 𝓂.constants.post_model_macro.nPast_not_future_and_mixed
    iˢ = 𝓂.constants.post_model_macro.past_not_future_and_mixed_idx

    sub_idx = ensure_moments_substate_indices!(𝓂, nˢ)
    D₂ˢ = sub_idx.D₂ˢ
    L₂ˢ = sub_idx.L₂ˢ
    D₃ˢ = sub_idx.D₃ˢ
    L₃ˢ = sub_idx.L₃ˢ
    I_plus_s_s = sub_idx.I_plus_s_s
    e_es = sub_idx.e_es
    e_ss = sub_idx.e_ss
    ss_s = sub_idx.ss_s
    s_s = sub_idx.s_s
    n₂ˢ = size(D₂ˢ, 2)
    n₃ˢ = size(D₃ˢ, 2)

    # Expand compressed Σᶻ₂ back to full form (block 3 is vech-compressed).
    E₂_exp = [sparse(ℒ.I, 2*nˢ, 2*nˢ)  spzeros(2*nˢ, n₂ˢ)
              spzeros(nˢ^2, 2*nˢ)        D₂ˢ]
    Σᶻ₂ = E₂_exp * Σᶻ₂_compressed * E₂_exp'

    kron_e_e = so.kron_e_e
    kron_v_v = so.kron_v_v
    kron_e_v = to.kron_e_v
    e_in_s⁺ = so.e_in_s⁺
    v_in_s⁺ = so.v_in_s⁺

    vec_Iₑ = so.vec_Iₑ
    e4_nᵉ²_nᵉ² = so.e4_nᵉ²_nᵉ²
    e4_nᵉ_nᵉ³ = so.e4_nᵉ_nᵉ³
    e4_minus_vecIₑ_outer = so.e4_minus_vecIₑ_outer
    e6_nᵉ³_nᵉ³ = to.e6_nᵉ³_nᵉ³

    # Single-block (:full_covar): all variables, all states.
    obs_in_y = collect(1:nVars)
    dependencies_in_states_idx = collect(1:nˢ)
    dependencies_in_var_idx = iˢ

    Σ̂ᶻ₁ = Σʸ₁[iˢ, iˢ]
    Σ̂ᶻ₂ = Σᶻ₂
    Δ̂μˢ₂ = Δμˢ₂

    s_in_s⁺ = BitVector(vcat(trues(nˢ), zeros(Bool, nᵉ + 1)))

    # First order
    s_to_y₁ = 𝐒₁[obs_in_y, dependencies_in_states_idx]
    e_to_y₁ = 𝐒₁[obs_in_y, (nˢ + 1):end]
    s_to_s₁ = 𝐒₁[iˢ, dependencies_in_states_idx]
    e_to_s₁ = 𝐒₁[iˢ, (nˢ + 1):end]

    # Second order
    dep_kron = ensure_moments_dependency_kron_indices!(𝓂, 𝓂.constants.post_model_macro.past_not_future_and_mixed, s_in_s⁺)
    kron_s_s = dep_kron.kron_s_s
    kron_s_e = dep_kron.kron_s_e
    kron_s_v = dep_kron.kron_s_v

    s_s_to_y₂ = 𝐒₂[obs_in_y, kron_s_s]
    e_e_to_y₂ = 𝐒₂[obs_in_y, kron_e_e]
    s_e_to_y₂ = 𝐒₂[obs_in_y, kron_s_e]

    s_s_to_s₂ = 𝐒₂[iˢ, kron_s_s] |> collect
    e_e_to_s₂ = 𝐒₂[iˢ, kron_e_e]
    v_v_to_s₂ = 𝐒₂[iˢ, kron_v_v] |> collect
    s_e_to_s₂ = 𝐒₂[iˢ, kron_s_e]

    s_to_s₁_by_s_to_s₁ = ℒ.kron(s_to_s₁, s_to_s₁) |> collect
    e_to_s₁_by_e_to_s₁ = ℒ.kron(e_to_s₁, e_to_s₁)
    s_to_s₁_by_e_to_s₁ = ℒ.kron(s_to_s₁, e_to_s₁)
    s_to_s₁_by_s_to_s₁_c = L₂ˢ * s_to_s₁_by_s_to_s₁ * D₂ˢ

    # Third order
    s_s_s_to_y₃ = 𝐒₃[obs_in_y, ℒ.kron(kron_s_s, s_in_s⁺)]
    s_s_e_to_y₃ = 𝐒₃[obs_in_y, ℒ.kron(kron_s_s, e_in_s⁺)]
    s_e_e_to_y₃ = 𝐒₃[obs_in_y, ℒ.kron(kron_s_e, e_in_s⁺)]
    e_e_e_to_y₃ = 𝐒₃[obs_in_y, ℒ.kron(kron_e_e, e_in_s⁺)]
    s_v_v_to_y₃ = 𝐒₃[obs_in_y, ℒ.kron(kron_s_v, v_in_s⁺)]
    e_v_v_to_y₃ = 𝐒₃[obs_in_y, ℒ.kron(kron_e_v, v_in_s⁺)]

    s_s_s_to_s₃ = 𝐒₃[iˢ, ℒ.kron(kron_s_s, s_in_s⁺)]
    s_s_e_to_s₃ = 𝐒₃[iˢ, ℒ.kron(kron_s_s, e_in_s⁺)]
    s_e_e_to_s₃ = 𝐒₃[iˢ, ℒ.kron(kron_s_e, e_in_s⁺)]
    e_e_e_to_s₃ = 𝐒₃[iˢ, ℒ.kron(kron_e_e, e_in_s⁺)]
    s_v_v_to_s₃ = 𝐒₃[iˢ, ℒ.kron(kron_s_v, v_in_s⁺)]
    e_v_v_to_s₃ = 𝐒₃[iˢ, ℒ.kron(kron_e_v, v_in_s⁺)]

    N_upper = 2 * nˢ + n₂ˢ
    N_lower = nˢ + nˢ^2 + n₃ˢ

    A_UU = [s_to_s₁                spzeros(nˢ, nˢ + n₂ˢ)
            spzeros(nˢ, nˢ) s_to_s₁   s_s_to_s₂ / 2 * D₂ˢ
            spzeros(n₂ˢ, 2 * nˢ)               s_to_s₁_by_s_to_s₁_c]

    A_LU = [s_v_v_to_s₃ / 2                    spzeros(nˢ, nˢ + n₂ˢ)
            ℒ.kron(s_to_s₁,v_v_to_s₂ / 2)    spzeros(nˢ^2, nˢ + n₂ˢ)
            spzeros(n₃ˢ, 2 * nˢ + n₂ˢ)]

    A_LL = [s_to_s₁           s_s_to_s₂             s_s_s_to_s₃ / 6 * D₃ˢ
            spzeros(nˢ^2, nˢ) s_to_s₁_by_s_to_s₁  ℒ.kron(s_to_s₁,s_s_to_s₂ / 2) * D₃ˢ
            spzeros(n₃ˢ, nˢ + nˢ^2)               L₃ˢ * ℒ.kron(s_to_s₁,s_to_s₁_by_s_to_s₁) * D₃ˢ]

    ŝ_to_ŝ₃ = [A_UU spzeros(N_upper, N_lower); A_LU A_LL]

    ê_to_ŝ₃ = [ e_to_s₁   spzeros(nˢ,nᵉ^2 + 2*nᵉ * nˢ + nᵉ * nˢ^2 + nᵉ^2 * nˢ + nᵉ^3)
                                        spzeros(nˢ,nᵉ)  e_e_to_s₂ / 2   s_e_to_s₂   spzeros(nˢ,nᵉ * nˢ + nᵉ * nˢ^2 + nᵉ^2 * nˢ + nᵉ^3)
                                        spzeros(n₂ˢ,nᵉ)  L₂ˢ * e_to_s₁_by_e_to_s₁  L₂ˢ * I_plus_s_s * s_to_s₁_by_e_to_s₁  spzeros(n₂ˢ, nᵉ * nˢ + nᵉ * nˢ^2 + nᵉ^2 * nˢ + nᵉ^3)
                                        e_v_v_to_s₃ / 2    spzeros(nˢ,nᵉ^2 + nᵉ * nˢ)  s_e_to_s₂    s_s_e_to_s₃ / 2    s_e_e_to_s₃ / 2    e_e_e_to_s₃ / 6
                                        ℒ.kron(e_to_s₁, v_v_to_s₂ / 2)    spzeros(nˢ^2, nᵉ^2 + nᵉ * nˢ)      s_s * s_to_s₁_by_e_to_s₁    ℒ.kron(s_to_s₁, s_e_to_s₂) + s_s * ℒ.kron(s_s_to_s₂ / 2, e_to_s₁)  ℒ.kron(s_to_s₁, e_e_to_s₂ / 2) + s_s * ℒ.kron(s_e_to_s₂, e_to_s₁)  ℒ.kron(e_to_s₁, e_e_to_s₂ / 2)
                                        spzeros(n₃ˢ, nᵉ + nᵉ^2 + 2*nᵉ * nˢ) L₃ˢ * (ℒ.kron(s_to_s₁_by_s_to_s₁,e_to_s₁) + ℒ.kron(s_to_s₁, s_s * s_to_s₁_by_e_to_s₁) + ℒ.kron(e_to_s₁,s_to_s₁_by_s_to_s₁) * e_ss)   L₃ˢ * (ℒ.kron(s_to_s₁_by_e_to_s₁,e_to_s₁) + ℒ.kron(e_to_s₁,s_to_s₁_by_e_to_s₁) * e_es + ℒ.kron(e_to_s₁, s_s * s_to_s₁_by_e_to_s₁) * e_es)  L₃ˢ * ℒ.kron(e_to_s₁,e_to_s₁_by_e_to_s₁)]

    ŝ_to_y₃ = [s_to_y₁ + s_v_v_to_y₃ / 2  s_to_y₁  s_s_to_y₂ / 2 * D₂ˢ   s_to_y₁    s_s_to_y₂     s_s_s_to_y₃ / 6 * D₃ˢ]

    ê_to_y₃ = [e_to_y₁ + e_v_v_to_y₃ / 2  e_e_to_y₂ / 2  s_e_to_y₂   s_e_to_y₂     s_s_e_to_y₃ / 2    s_e_e_to_y₃ / 2    e_e_e_to_y₃ / 6]

    μˢ₃δμˢ₁ = reshape((ℒ.I(size(s_to_s₁_by_s_to_s₁, 1)) - s_to_s₁_by_s_to_s₁) \ vec(
                                (s_s_to_s₂  * reshape(ss_s * vec(Σ̂ᶻ₂[2 * nˢ + 1 : end, nˢ + 1:2*nˢ] + vec(Σ̂ᶻ₁) * Δ̂μˢ₂'),nˢ^2, nˢ) +
                                s_s_s_to_s₃ * reshape(Σ̂ᶻ₂[2 * nˢ + 1 : end , 2 * nˢ + 1 : end] + vec(Σ̂ᶻ₁) * vec(Σ̂ᶻ₁)', nˢ^3, nˢ) / 6 +
                                s_e_e_to_s₃ * ℒ.kron(Σ̂ᶻ₁, vec_Iₑ) / 2 +
                                s_v_v_to_s₃ * Σ̂ᶻ₁ / 2) * s_to_s₁' +
                                (s_e_to_s₂  * ℒ.kron(Δ̂μˢ₂,ℒ.I(nᵉ)) +
                                e_e_e_to_s₃ * e4_nᵉ_nᵉ³' / 6 +
                                s_s_e_to_s₃ * ℒ.kron(vec(Σ̂ᶻ₁), ℒ.I(nᵉ)) / 2 +
                                e_v_v_to_s₃ * ℒ.I(nᵉ) / 2) * e_to_s₁'
                                ), nˢ, nˢ)

    Γ₃ = [ ℒ.I(nᵉ)             spzeros(nᵉ, nᵉ^2 + nᵉ * nˢ)    ℒ.kron(Δ̂μˢ₂', ℒ.I(nᵉ))  ℒ.kron(vec(Σ̂ᶻ₁)', ℒ.I(nᵉ)) spzeros(nᵉ, nˢ * nᵉ^2)    e4_nᵉ_nᵉ³
            spzeros(nᵉ^2, nᵉ)    e4_minus_vecIₑ_outer     spzeros(nᵉ^2, 2*nˢ*nᵉ + nˢ^2*nᵉ + nˢ*nᵉ^2 + nᵉ^3)
            spzeros(nˢ * nᵉ, nᵉ + nᵉ^2)    ℒ.kron(Σ̂ᶻ₁, ℒ.I(nᵉ))   spzeros(nˢ * nᵉ, nˢ*nᵉ + nˢ^2*nᵉ + nˢ*nᵉ^2 + nᵉ^3)
            ℒ.kron(Δ̂μˢ₂,ℒ.I(nᵉ))    spzeros(nᵉ * nˢ, nᵉ^2 + nᵉ * nˢ)    ℒ.kron(Σ̂ᶻ₂[nˢ + 1:2*nˢ,nˢ + 1:2*nˢ] + Δ̂μˢ₂ * Δ̂μˢ₂',ℒ.I(nᵉ)) ℒ.kron(Σ̂ᶻ₂[nˢ + 1:2*nˢ,2 * nˢ + 1 : end] + Δ̂μˢ₂ * vec(Σ̂ᶻ₁)',ℒ.I(nᵉ))   spzeros(nᵉ * nˢ, nˢ * nᵉ^2) ℒ.kron(Δ̂μˢ₂, e4_nᵉ_nᵉ³)
            ℒ.kron(vec(Σ̂ᶻ₁), ℒ.I(nᵉ))  spzeros(nᵉ * nˢ^2, nᵉ^2 + nᵉ * nˢ)    ℒ.kron(Σ̂ᶻ₂[2 * nˢ + 1 : end, nˢ + 1:2*nˢ] + vec(Σ̂ᶻ₁) * Δ̂μˢ₂', ℒ.I(nᵉ))  ℒ.kron(Σ̂ᶻ₂[2 * nˢ + 1 : end, 2 * nˢ + 1 : end] + vec(Σ̂ᶻ₁) * vec(Σ̂ᶻ₁)', ℒ.I(nᵉ))   spzeros(nᵉ * nˢ^2, nˢ * nᵉ^2)  ℒ.kron(vec(Σ̂ᶻ₁), e4_nᵉ_nᵉ³)
            spzeros(nˢ*nᵉ^2, nᵉ + nᵉ^2 + 2*nᵉ * nˢ + nˢ^2*nᵉ)   ℒ.kron(Σ̂ᶻ₁, e4_nᵉ²_nᵉ²)    spzeros(nˢ*nᵉ^2,nᵉ^3)
            e4_nᵉ_nᵉ³'  spzeros(nᵉ^3, nᵉ^2 + nᵉ * nˢ)    ℒ.kron(Δ̂μˢ₂', e4_nᵉ_nᵉ³')     ℒ.kron(vec(Σ̂ᶻ₁)', e4_nᵉ_nᵉ³')  spzeros(nᵉ^3, nˢ*nᵉ^2)     e6_nᵉ³_nᵉ³]

    Eᴸᶻ = [ spzeros(nᵉ + nᵉ^2 + 2*nᵉ*nˢ + nᵉ*nˢ^2, 3*nˢ + n₂ˢ + nˢ^2 + n₃ˢ)
            ℒ.kron(Σ̂ᶻ₁,vec_Iₑ)   spzeros(nˢ*nᵉ^2, nˢ + n₂ˢ)  ℒ.kron(μˢ₃δμˢ₁',vec_Iₑ)    ℒ.kron(reshape(ss_s * vec(Σ̂ᶻ₂[nˢ + 1:2*nˢ,2 * nˢ + 1 : end] + Δ̂μˢ₂ * vec(Σ̂ᶻ₁)'), nˢ, nˢ^2), vec_Iₑ)  ℒ.kron(reshape(Σ̂ᶻ₂[2 * nˢ + 1 : end, 2 * nˢ + 1 : end] + vec(Σ̂ᶻ₁) * vec(Σ̂ᶻ₁)', nˢ, nˢ^3) * L₃ˢ', vec_Iₑ)
            spzeros(nᵉ^3, 3*nˢ + n₂ˢ + nˢ^2 + n₃ˢ)]

    droptol!(A_UU, eps())
    droptol!(A_LU, eps())
    droptol!(A_LL, eps())
    droptol!(ê_to_ŝ₃, eps())
    droptol!(Eᴸᶻ, eps())
    droptol!(Γ₃, eps())

    # Per-shock mask construction. ê has 7 blocks with sizes:
    #   (nᵉ, nᵉ², nˢ·nᵉ, nˢ·nᵉ, nˢ²·nᵉ, nˢ·nᵉ², nᵉ³).
    # All blocks except 1, 2, 7 carry "s outer, e inner" Kronecker layouts; block 6 carries
    # "s outer, e⊗e inner". A component k of ê is retained for shock i iff every shock
    # index in component k equals i. Build the mask once per i.
    block_sizes = (nᵉ, nᵉ^2, nˢ*nᵉ, nˢ*nᵉ, nˢ^2*nᵉ, nˢ*nᵉ^2, nᵉ^3)
    block_offsets = cumsum(collect((0, block_sizes[1:end-1]...,)))
    N_e_aug = sum(block_sizes)

    function build_per_shock_mask(i)
        m = falses(N_e_aug)
        # Block 1: e_j → keep j = i
        m[block_offsets[1] + i] = true
        # Block 2: kron(e, e), index = (j-1)*nᵉ + k → keep j = k = i
        m[block_offsets[2] + (i - 1) * nᵉ + i] = true
        # Block 3: kron(s, e), index = (a-1)*nᵉ + j → keep j = i, all a
        for a in 1:nˢ
            m[block_offsets[3] + (a - 1) * nᵉ + i] = true
        end
        # Block 4: kron(s, e), same as block 3
        for a in 1:nˢ
            m[block_offsets[4] + (a - 1) * nᵉ + i] = true
        end
        # Block 5: kron(vec(s⊗s), e) = nˢ²·nᵉ in (s⊗s)-outer, e-inner layout
        for p in 1:nˢ^2
            m[block_offsets[5] + (p - 1) * nᵉ + i] = true
        end
        # Block 6: kron(s, e⊗e), s-outer (size nˢ), e⊗e-inner (size nᵉ²) → keep e⊗e at (i,i)
        for a in 1:nˢ
            m[block_offsets[6] + (a - 1) * nᵉ^2 + (i - 1) * nᵉ + i] = true
        end
        # Block 7: kron(e, kron(e, e)) = nᵉ³ → keep (i, i, i)
        m[block_offsets[7] + (i - 1) * nᵉ^2 + (i - 1) * nᵉ + i] = true
        return m
    end

    n_ŝ₃ = size(ŝ_to_ŝ₃, 1)
    lyap_ws_3rd = ensure_lyapunov_workspace!(𝓂.workspaces, n_ŝ₃, :third_order)

    per_shock_var = zeros(R, nVars, nᵉ)
    all_ok = true

    # Γ₃ and Eᴸᶻ stay sparse (densifying them costs too much for large nᵉ/nˢ).
    # Per shock i we subset the sparse matrices to the mask support `midx` and
    # keep everything sparse all the way through `solve_lyapunov_equation` and
    # the final Σʸᵢ contraction (mirrors the pattern used in
    # `calculate_third_order_moments_with_autocorrelation`).
    # In plain math: Γ⁽ⁱ⁾ = diag(m) · Γ₃ · diag(m) = Γ₃[midx, midx] padded with
    # zeros, and ê · Γ⁽ⁱ⁾ · ê' = ê[:, midx] · Γ₃[midx, midx] · ê[:, midx]'.

    for i in 1:nᵉ
        m = build_per_shock_mask(i)
        midx = findall(m)

        Γᵢ_sp     = Γ₃[midx, midx]            # sparse, |midx|×|midx|
        Eᵢ_sp     = Eᴸᶻ[midx, :]              # sparse, narrow rows of Eᴸᶻ
        ê_ŝ_cols  = ê_to_ŝ₃[:, midx]          # sparse subset of ê_to_ŝ₃
        ê_y_cols  = ê_to_y₃[:, midx]          # sparse subset of ê_to_y₃

        # Aᵢ = ê_to_ŝ₃ · Eᴸᶻ⁽ⁱ⁾ · ŝ_to_ŝ₃' (= ê_to_ŝ₃[:, midx] · Eᴸᶻ[midx, :] · ŝ_to_ŝ₃')
        Aᵢ_sp = ê_ŝ_cols * Eᵢ_sp * ŝ_to_ŝ₃'
        droptol!(Aᵢ_sp, eps())
        # Cᵢ = ê_to_ŝ₃ · Γ⁽ⁱ⁾ · ê_to_ŝ₃' + Aᵢ + Aᵢ' (kept sparse; solver collects internally)
        Cᵢ_sp = sparse_ABAt(ê_ŝ_cols, Γᵢ_sp) + Aᵢ_sp + Aᵢ_sp'
        droptol!(Cᵢ_sp, eps())

        Σᶻᵢ, info = solve_lyapunov_equation(ŝ_to_ŝ₃, Cᵢ_sp, lyap_ws_3rd,
                                            lyapunov_algorithm = opts.lyapunov_algorithm,
                                            tol = opts.tol.third_order.lyapunov,
                                            verbose = opts.verbose,
                                            has_unit_roots = 𝓂.caches.has_unit_roots)

        if !info
            all_ok = false
            per_shock_var[:, i] .= R(NaN)
            continue
        end

        # Σʸᵢ = ŝ_to_y₃ · Σᶻᵢ · ŝ_to_y₃' + ê_to_y₃ · Γ⁽ⁱ⁾ · ê_to_y₃'
        #       + ê_to_y₃ · Eᴸᶻ⁽ⁱ⁾ · ŝ_to_y₃' + ŝ_to_y₃ · Eᴸᶻ⁽ⁱ⁾' · ê_to_y₃'
        # Same structure as Σʸ₃ in `calculate_third_order_moments_with_autocorrelation`.
        Σʸᵢ = ŝ_to_y₃ * Σᶻᵢ * ŝ_to_y₃' + sparse_ABAt(ê_y_cols, Γᵢ_sp) +
              ê_y_cols * Eᵢ_sp * ŝ_to_y₃' + ŝ_to_y₃ * Eᵢ_sp' * ê_y_cols'
        per_shock_var[:, i] .= ℒ.diag(Σʸᵢ)
    end

    return per_shock_var, ℒ.diag(Σʸ₃_total), all_ok
end







"""
$(SIGNATURES)
Allocate the pruned second-order variance to individual shocks via the
Aumann–Shapley path-integral representation of the Shapley value.

The production path starts from the 2-node Gauss–Legendre rule and
incrementally reruns with up to 7 nodes when the relative
Shapley-efficiency closure error exceeds `1e-3`.
"""
function calculate_aumann_shapley_second_order(parameters::Vector{R},
                                                𝓂::ℳ;
                                                opts::CalculationOptions = merge_calculation_options()
                                                )::Tuple{Matrix{R}, Vector{R}, Bool} where R <: Real
    n_nodes = 2
    shares, total_var, max_error = calculate_aumann_shapley_second_order_at_nodes(parameters, 𝓂, n_nodes; opts = opts)
    ok = isfinite(max_error)
    if ok && opts.verbose
        println("Aumann-Shapley second-order variance closure error with ", n_nodes, " nodes: ", max_error)
    end
    while ok && max_error > AUMANN_SHAPLEY_REFINEMENT_RTOL && n_nodes < AUMANN_SHAPLEY_REFINEMENT_MAX_NODES
        next_nodes = min(n_nodes + 1, AUMANN_SHAPLEY_REFINEMENT_MAX_NODES)
        if opts.verbose
            println("Aumann-Shapley second-order variance rerunning with ", next_nodes, " nodes after closure error ", max_error, " at ", n_nodes, " nodes")
        end
        n_nodes = next_nodes
        shares, total_var, max_error = calculate_aumann_shapley_second_order_at_nodes(parameters, 𝓂, n_nodes; opts = opts)
        ok = isfinite(max_error)
        if ok && opts.verbose
            println("Aumann-Shapley second-order variance closure error with ", n_nodes, " nodes: ", max_error)
        end
    end
    return shares, total_var, ok
end
function calculate_aumann_shapley_second_order_at_nodes(parameters::Vector{R},
                                                𝓂::ℳ,
                                                n_nodes::Int;
                                                opts::CalculationOptions = merge_calculation_options()
                                                )::Tuple{Matrix{R}, Vector{R}, R} where R <: Real
    moms = calculate_second_order_moments_with_covariance(parameters, 𝓂; opts = opts)
    Σʸ₂, Σᶻ₂, μʸ₂, Δμˢ₂, autocorr_tmp, ŝ_to_ŝ₂, ŝ_to_y₂, Σʸ₁, Σᶻ₁, SS_and_pars, 𝐒₁, ∇₁, 𝐒₂_raw, ∇₂, slvd = moms

    nVars = 𝓂.constants.post_model_macro.nVars
    nᵉ = 𝓂.constants.post_model_macro.nExo

    if !slvd
        return fill(R(NaN), nVars, nᵉ), fill(R(NaN), nVars), R(NaN)
    end

    total_var = ℒ.diag(Σʸ₂)

    if nᵉ == 1
        return reshape(copy(total_var), nVars, 1), total_var, zero(R)
    end

    ensure_moments_constants!(𝓂.constants)
    so = 𝓂.constants.second_order
    nˢ = 𝓂.constants.post_model_macro.nPast_not_future_and_mixed
    iˢ = 𝓂.constants.post_model_macro.past_not_future_and_mixed_idx
    sub_idx = ensure_moments_substate_indices!(𝓂, nˢ)
    D₂ˢ = sub_idx.D₂ˢ
    L₂ˢ = sub_idx.L₂ˢ
    n₂ˢ = size(D₂ˢ, 2)

    𝐒₂ = sparse(𝐒₂_raw * 𝓂.constants.second_order.𝐔₂)::SparseMatrixCSC{R, Int}  # was: dense_to_sparse

    kron_e_e = so.kron_e_e
    kron_s_e = so.kron_s_e

    e_to_y₁ = 𝐒₁[:, (nˢ + 1):end]
    e_to_s₁ = 𝐒₁[iˢ, (nˢ + 1):end]

    e_e_to_y₂ = 𝐒₂[:, kron_e_e]
    s_e_to_y₂ = 𝐒₂[:, kron_s_e]
    e_e_to_s₂ = 𝐒₂[iˢ, kron_e_e]
    s_e_to_s₂ = 𝐒₂[iˢ, kron_s_e]

    I_plus_s_s = so.I_plus_s_s
    e_to_s₁_by_e_to_s₁ = ℒ.kron(e_to_s₁, e_to_s₁)
    s_to_s₁_by_e_to_s₁ = ℒ.kron(𝐒₁[iˢ, 1:nˢ], e_to_s₁)

    ê_to_ŝ₂ = [ e_to_s₁          spzeros(R, nˢ, nᵉ^2 + nᵉ * nˢ)
                spzeros(R, nˢ, nᵉ)   e_e_to_s₂ / 2       s_e_to_s₂
                spzeros(R, n₂ˢ, nᵉ)  L₂ˢ * e_to_s₁_by_e_to_s₁  L₂ˢ * I_plus_s_s * s_to_s₁_by_e_to_s₁]

    ê_to_y₂ = [e_to_y₁  e_e_to_y₂ / 2   s_e_to_y₂]

    n_ŝ₂ = size(ŝ_to_ŝ₂, 1)
    lyap_ws = ensure_lyapunov_workspace!(𝓂.workspaces, n_ŝ₂, :second_order)

    Γ_full = sparse([ ℒ.I(nᵉ)                spzeros(R, nᵉ, nᵉ^2)         spzeros(R, nᵉ, nˢ * nᵉ)
                      spzeros(R, nᵉ^2, nᵉ)   so.e4_minus_vecIₑ_outer      spzeros(R, nᵉ^2, nˢ * nᵉ)
                      spzeros(R, nˢ * nᵉ, nᵉ)   spzeros(R, nˢ * nᵉ, nᵉ^2)   ℒ.kron(Σᶻ₁, ℒ.I(nᵉ)) ])

    nodes, weights = gausslegendre_unit_interval(n_nodes)
    shares = zeros(R, nVars, nᵉ)

    N_ê₂ = nᵉ + nᵉ^2 + nˢ * nᵉ
    ṁ_buf = Vector{R}(undef, N_ê₂)

    # Mirror the Lyapunov-RHS assembly pattern used in
    # `calculate_third_order_moments_with_autocorrelation`. The differentiated
    # mask piece ê·(Dṁ·Γ·Dm + Dm·Γ·Dṁ)·ê' has a symmetric inner block
    # `sym = Dṁ·Γ·Dm + (Dṁ·Γ·Dm)'`, so it is assembled with the specialised
    # `sparse_ABAt(ê, sym)` kernel — exactly the form used for `ê·Γ·ê'` in the
    # reference. Γ_full, ê_to_ŝ₂ and ê_to_y₂ stay sparse end-to-end;
    # `solve_lyapunov_equation` collects internally. Σ̇ʸ is also sparse, only
    # its diagonal is read.
    for (t, w) in zip(nodes, weights)
        x = fill(R(t), nᵉ)
        m = continuous_coalition_mask_second_order(x, nᵉ, nˢ)
        Dm = ℒ.Diagonal(m)
        Γ_Dm = Γ_full * Dm                                     # sparse: column scaling, reused across i
        for i in 1:nᵉ
            mask_directional_derivative_second_order!(ṁ_buf, x, i, nᵉ, nˢ)
            Dṁ = ℒ.Diagonal(ṁ_buf)
            # Symmetric inner block sym = Dṁ·Γ·Dm + (Dṁ·Γ·Dm)' (sparse).
            DṁΓDm = Dṁ * Γ_Dm
            sym = DṁΓDm + DṁΓDm'                              # SparseMatrixCSC + Adjoint -> SparseMatrixCSC
            droptol!(sym, eps())
            # Ċ = ê_to_ŝ₂ · sym · ê_to_ŝ₂' via specialised symmetric kernel
            Ċ_sp = sparse_ABAt(ê_to_ŝ₂, sym)
            droptol!(Ċ_sp, eps())
            Σ̇ᶻ, info = solve_lyapunov_equation(ŝ_to_ŝ₂, Ċ_sp, lyap_ws,
                                                lyapunov_algorithm = opts.lyapunov_algorithm,
                                                tol = opts.tol.second_order.lyapunov,
                                                verbose = opts.verbose,
                                                has_unit_roots = 𝓂.caches.has_unit_roots)
            if !info
                return fill(R(NaN), nVars, nᵉ), total_var, R(NaN)
            end
            # Σ̇ʸ = ŝ_to_y₂ · Σ̇ᶻ · ŝ_to_y₂' + sparse_ABAt(ê_to_y₂, sym)
            Σ̇ʸ = ŝ_to_y₂ * Σ̇ᶻ * ŝ_to_y₂' + sparse_ABAt(ê_to_y₂, sym)
            shares[:, i] .+= R(w) .* ℒ.diag(Σ̇ʸ)
        end
    end
    closure_residual = vec(sum(shares, dims = 2)) .- total_var
    T = float(R)
    scale = max(T(maximum(abs, total_var)), sqrt(eps(T)))
    max_error = T(maximum(abs, closure_residual)) / scale
    return shares, total_var, max_error
end



"""
$(SIGNATURES)

Aumann–Shapley driver for the pruned third-order variance decomposition.

Computes per-variable Shapley shares of the unconditional pruned 3rd-order
variance via the path-integral identity
`φᵢ = ∫₀¹ ∂Ṽ(t·𝟙)/∂xᵢ dt`, where `Ṽ` is the multilinear extension of the
coalition-variance functional. The production path starts from the 3-node
Gauss–Legendre rule and incrementally reruns with up to 7 nodes when the
relative Shapley-efficiency closure error exceeds `1e-3`.

Returns `(shares::Matrix, total_var::Vector, ok::Bool)`.
"""
function calculate_aumann_shapley_third_order(parameters::Vector{R},
                                              𝓂::ℳ;
                                              opts::CalculationOptions = merge_calculation_options()
                                              )::Tuple{Matrix{R}, Vector{R}, Bool} where R <: Real
    n_nodes = 3
    shares, total_var, max_error = calculate_aumann_shapley_third_order_at_nodes(parameters, 𝓂, n_nodes; opts = opts)
    ok = isfinite(max_error)
    if ok && opts.verbose
        println("Aumann-Shapley third-order variance closure error with ", n_nodes, " nodes: ", max_error)
    end
    while ok && max_error > AUMANN_SHAPLEY_REFINEMENT_RTOL && n_nodes < AUMANN_SHAPLEY_REFINEMENT_MAX_NODES
        next_nodes = min(n_nodes + 1, AUMANN_SHAPLEY_REFINEMENT_MAX_NODES)
        if opts.verbose
            println("Aumann-Shapley third-order variance rerunning with ", next_nodes, " nodes after closure error ", max_error, " at ", n_nodes, " nodes")
        end
        n_nodes = next_nodes
        shares, total_var, max_error = calculate_aumann_shapley_third_order_at_nodes(parameters, 𝓂, n_nodes; opts = opts)
        ok = isfinite(max_error)
        if ok && opts.verbose
            println("Aumann-Shapley third-order variance closure error with ", n_nodes, " nodes: ", max_error)
        end
    end
    return shares, total_var, ok
end

function calculate_aumann_shapley_third_order_at_nodes(parameters::Vector{R},
                                               𝓂::ℳ,
                                               n_nodes::Int;
                                               opts::CalculationOptions = merge_calculation_options()
                                               )::Tuple{Matrix{R}, Vector{R}, R} where R <: Real
    Σʸ₃_total, _μʸ₂, _SS_and_pars, slvd_total = calculate_third_order_moments(parameters, :full_covar, 𝓂; opts = opts)

    nVars = 𝓂.constants.post_model_macro.nVars
    nᵉ = 𝓂.constants.post_model_macro.nExo

    if !slvd_total
        return fill(R(NaN), nVars, nᵉ), fill(R(NaN), nVars), R(NaN)
    end

    total_var = ℒ.diag(Σʸ₃_total)

    if nᵉ == 1
        return reshape(copy(total_var), nVars, 1), total_var, zero(R)
    end

    second = calculate_second_order_moments_with_covariance(parameters, 𝓂; opts = opts)
    Σʸ₂, Σᶻ₂_compressed, μʸ₂, Δμˢ₂, autocorr_tmp, ŝ_to_ŝ₂, ŝ_to_y₂, Σʸ₁, Σᶻ₁, SS_and_pars, 𝐒₁, ∇₁, 𝐒₂_raw, ∇₂, slvd2 = second

    if !slvd2
        return fill(R(NaN), nVars, nᵉ), total_var, R(NaN)
    end

    𝐒₂ = sparse(𝐒₂_raw * 𝓂.constants.second_order.𝐔₂)::SparseMatrixCSC{R, Int}  # was: dense_to_sparse

    ensure_moments_constants!(𝓂.constants)
    so = 𝓂.constants.second_order
    to = 𝓂.constants.third_order

    ∇₃ = calculate_third_order_derivatives(parameters, SS_and_pars, 𝓂.caches, 𝓂.functions.third_order_derivatives, 𝓂.workspaces)

    𝐒₃, solved3 = calculate_third_order_solution(∇₁, ∇₂, ∇₃, 𝐒₁, 𝐒₂_raw,
                                                𝓂.constants,
                                                𝓂.workspaces,
                                                𝓂.caches;
                                                initial_guess = 𝓂.caches.third_order_solution,
                                                opts = opts, parameter_values = parameters)

    if !solved3
        return fill(R(NaN), nVars, nᵉ), total_var, R(NaN)
    end

    𝐒₃ = sparse(𝐒₃ * 𝓂.constants.third_order.𝐔₃)

    nˢ = 𝓂.constants.post_model_macro.nPast_not_future_and_mixed
    iˢ = 𝓂.constants.post_model_macro.past_not_future_and_mixed_idx

    sub_idx = ensure_moments_substate_indices!(𝓂, nˢ)
    D₂ˢ = sub_idx.D₂ˢ
    L₂ˢ = sub_idx.L₂ˢ
    D₃ˢ = sub_idx.D₃ˢ
    L₃ˢ = sub_idx.L₃ˢ
    I_plus_s_s = sub_idx.I_plus_s_s
    e_es = sub_idx.e_es
    e_ss = sub_idx.e_ss
    ss_s = sub_idx.ss_s
    s_s = sub_idx.s_s
    n₂ˢ = size(D₂ˢ, 2)
    n₃ˢ = size(D₃ˢ, 2)

    E₂_exp = [sparse(ℒ.I, 2*nˢ, 2*nˢ)  spzeros(2*nˢ, n₂ˢ)
              spzeros(nˢ^2, 2*nˢ)        D₂ˢ]
    Σᶻ₂ = E₂_exp * Σᶻ₂_compressed * E₂_exp'

    kron_e_e = so.kron_e_e
    kron_v_v = so.kron_v_v
    kron_e_v = to.kron_e_v
    e_in_s⁺ = so.e_in_s⁺
    v_in_s⁺ = so.v_in_s⁺

    vec_Iₑ = so.vec_Iₑ
    e4_nᵉ²_nᵉ² = so.e4_nᵉ²_nᵉ²
    e4_nᵉ_nᵉ³ = so.e4_nᵉ_nᵉ³
    e4_minus_vecIₑ_outer = so.e4_minus_vecIₑ_outer
    e6_nᵉ³_nᵉ³ = to.e6_nᵉ³_nᵉ³

    obs_in_y = collect(1:nVars)
    dependencies_in_states_idx = collect(1:nˢ)

    Σ̂ᶻ₁ = Σʸ₁[iˢ, iˢ]
    Σ̂ᶻ₂ = Σᶻ₂
    Δ̂μˢ₂ = Δμˢ₂

    s_in_s⁺ = BitVector(vcat(trues(nˢ), zeros(Bool, nᵉ + 1)))

    s_to_y₁ = 𝐒₁[obs_in_y, dependencies_in_states_idx]
    e_to_y₁ = 𝐒₁[obs_in_y, (nˢ + 1):end]
    s_to_s₁ = 𝐒₁[iˢ, dependencies_in_states_idx]
    e_to_s₁ = 𝐒₁[iˢ, (nˢ + 1):end]

    dep_kron = ensure_moments_dependency_kron_indices!(𝓂, 𝓂.constants.post_model_macro.past_not_future_and_mixed, s_in_s⁺)
    kron_s_s = dep_kron.kron_s_s
    kron_s_e = dep_kron.kron_s_e
    kron_s_v = dep_kron.kron_s_v

    s_s_to_y₂ = 𝐒₂[obs_in_y, kron_s_s]
    e_e_to_y₂ = 𝐒₂[obs_in_y, kron_e_e]
    s_e_to_y₂ = 𝐒₂[obs_in_y, kron_s_e]

    s_s_to_s₂ = 𝐒₂[iˢ, kron_s_s] |> collect
    e_e_to_s₂ = 𝐒₂[iˢ, kron_e_e]
    v_v_to_s₂ = 𝐒₂[iˢ, kron_v_v] |> collect
    s_e_to_s₂ = 𝐒₂[iˢ, kron_s_e]

    s_to_s₁_by_s_to_s₁ = ℒ.kron(s_to_s₁, s_to_s₁) |> collect
    e_to_s₁_by_e_to_s₁ = ℒ.kron(e_to_s₁, e_to_s₁)
    s_to_s₁_by_e_to_s₁ = ℒ.kron(s_to_s₁, e_to_s₁)
    s_to_s₁_by_s_to_s₁_c = L₂ˢ * s_to_s₁_by_s_to_s₁ * D₂ˢ

    s_s_s_to_y₃ = 𝐒₃[obs_in_y, ℒ.kron(kron_s_s, s_in_s⁺)]
    s_s_e_to_y₃ = 𝐒₃[obs_in_y, ℒ.kron(kron_s_s, e_in_s⁺)]
    s_e_e_to_y₃ = 𝐒₃[obs_in_y, ℒ.kron(kron_s_e, e_in_s⁺)]
    e_e_e_to_y₃ = 𝐒₃[obs_in_y, ℒ.kron(kron_e_e, e_in_s⁺)]
    s_v_v_to_y₃ = 𝐒₃[obs_in_y, ℒ.kron(kron_s_v, v_in_s⁺)]
    e_v_v_to_y₃ = 𝐒₃[obs_in_y, ℒ.kron(kron_e_v, v_in_s⁺)]

    s_s_s_to_s₃ = 𝐒₃[iˢ, ℒ.kron(kron_s_s, s_in_s⁺)]
    s_s_e_to_s₃ = 𝐒₃[iˢ, ℒ.kron(kron_s_s, e_in_s⁺)]
    s_e_e_to_s₃ = 𝐒₃[iˢ, ℒ.kron(kron_s_e, e_in_s⁺)]
    e_e_e_to_s₃ = 𝐒₃[iˢ, ℒ.kron(kron_e_e, e_in_s⁺)]
    s_v_v_to_s₃ = 𝐒₃[iˢ, ℒ.kron(kron_s_v, v_in_s⁺)]
    e_v_v_to_s₃ = 𝐒₃[iˢ, ℒ.kron(kron_e_v, v_in_s⁺)]

    N_upper = 2 * nˢ + n₂ˢ
    N_lower = nˢ + nˢ^2 + n₃ˢ

    A_UU = [s_to_s₁                spzeros(nˢ, nˢ + n₂ˢ)
            spzeros(nˢ, nˢ) s_to_s₁   s_s_to_s₂ / 2 * D₂ˢ
            spzeros(n₂ˢ, 2 * nˢ)               s_to_s₁_by_s_to_s₁_c]

    A_LU = [s_v_v_to_s₃ / 2                    spzeros(nˢ, nˢ + n₂ˢ)
            ℒ.kron(s_to_s₁,v_v_to_s₂ / 2)    spzeros(nˢ^2, nˢ + n₂ˢ)
            spzeros(n₃ˢ, 2 * nˢ + n₂ˢ)]

    A_LL = [s_to_s₁           s_s_to_s₂             s_s_s_to_s₃ / 6 * D₃ˢ
            spzeros(nˢ^2, nˢ) s_to_s₁_by_s_to_s₁  ℒ.kron(s_to_s₁,s_s_to_s₂ / 2) * D₃ˢ
            spzeros(n₃ˢ, nˢ + nˢ^2)               L₃ˢ * ℒ.kron(s_to_s₁,s_to_s₁_by_s_to_s₁) * D₃ˢ]

    ŝ_to_ŝ₃ = [A_UU spzeros(N_upper, N_lower); A_LU A_LL]

    ê_to_ŝ₃ = [ e_to_s₁   spzeros(nˢ,nᵉ^2 + 2*nᵉ * nˢ + nᵉ * nˢ^2 + nᵉ^2 * nˢ + nᵉ^3)
                                        spzeros(nˢ,nᵉ)  e_e_to_s₂ / 2   s_e_to_s₂   spzeros(nˢ,nᵉ * nˢ + nᵉ * nˢ^2 + nᵉ^2 * nˢ + nᵉ^3)
                                        spzeros(n₂ˢ,nᵉ)  L₂ˢ * e_to_s₁_by_e_to_s₁  L₂ˢ * I_plus_s_s * s_to_s₁_by_e_to_s₁  spzeros(n₂ˢ, nᵉ * nˢ + nᵉ * nˢ^2 + nᵉ^2 * nˢ + nᵉ^3)
                                        e_v_v_to_s₃ / 2    spzeros(nˢ,nᵉ^2 + nᵉ * nˢ)  s_e_to_s₂    s_s_e_to_s₃ / 2    s_e_e_to_s₃ / 2    e_e_e_to_s₃ / 6
                                        ℒ.kron(e_to_s₁, v_v_to_s₂ / 2)    spzeros(nˢ^2, nᵉ^2 + nᵉ * nˢ)      s_s * s_to_s₁_by_e_to_s₁    ℒ.kron(s_to_s₁, s_e_to_s₂) + s_s * ℒ.kron(s_s_to_s₂ / 2, e_to_s₁)  ℒ.kron(s_to_s₁, e_e_to_s₂ / 2) + s_s * ℒ.kron(s_e_to_s₂, e_to_s₁)  ℒ.kron(e_to_s₁, e_e_to_s₂ / 2)
                                        spzeros(n₃ˢ, nᵉ + nᵉ^2 + 2*nᵉ * nˢ) L₃ˢ * (ℒ.kron(s_to_s₁_by_s_to_s₁,e_to_s₁) + ℒ.kron(s_to_s₁, s_s * s_to_s₁_by_e_to_s₁) + ℒ.kron(e_to_s₁,s_to_s₁_by_s_to_s₁) * e_ss)   L₃ˢ * (ℒ.kron(s_to_s₁_by_e_to_s₁,e_to_s₁) + ℒ.kron(e_to_s₁,s_to_s₁_by_e_to_s₁) * e_es + ℒ.kron(e_to_s₁, s_s * s_to_s₁_by_e_to_s₁) * e_es)  L₃ˢ * ℒ.kron(e_to_s₁,e_to_s₁_by_e_to_s₁)]

    ŝ_to_y₃ = [s_to_y₁ + s_v_v_to_y₃ / 2  s_to_y₁  s_s_to_y₂ / 2 * D₂ˢ   s_to_y₁    s_s_to_y₂     s_s_s_to_y₃ / 6 * D₃ˢ]

    ê_to_y₃ = [e_to_y₁ + e_v_v_to_y₃ / 2  e_e_to_y₂ / 2  s_e_to_y₂   s_e_to_y₂     s_s_e_to_y₃ / 2    s_e_e_to_y₃ / 2    e_e_e_to_y₃ / 6]

    μˢ₃δμˢ₁ = reshape((ℒ.I(size(s_to_s₁_by_s_to_s₁, 1)) - s_to_s₁_by_s_to_s₁) \ vec(
                                (s_s_to_s₂  * reshape(ss_s * vec(Σ̂ᶻ₂[2 * nˢ + 1 : end, nˢ + 1:2*nˢ] + vec(Σ̂ᶻ₁) * Δ̂μˢ₂'),nˢ^2, nˢ) +
                                s_s_s_to_s₃ * reshape(Σ̂ᶻ₂[2 * nˢ + 1 : end , 2 * nˢ + 1 : end] + vec(Σ̂ᶻ₁) * vec(Σ̂ᶻ₁)', nˢ^3, nˢ) / 6 +
                                s_e_e_to_s₃ * ℒ.kron(Σ̂ᶻ₁, vec_Iₑ) / 2 +
                                s_v_v_to_s₃ * Σ̂ᶻ₁ / 2) * s_to_s₁' +
                                (s_e_to_s₂  * ℒ.kron(Δ̂μˢ₂,ℒ.I(nᵉ)) +
                                e_e_e_to_s₃ * e4_nᵉ_nᵉ³' / 6 +
                                s_s_e_to_s₃ * ℒ.kron(vec(Σ̂ᶻ₁), ℒ.I(nᵉ)) / 2 +
                                e_v_v_to_s₃ * ℒ.I(nᵉ) / 2) * e_to_s₁'
                                ), nˢ, nˢ)

    Γ₃ = [ ℒ.I(nᵉ)             spzeros(nᵉ, nᵉ^2 + nᵉ * nˢ)    ℒ.kron(Δ̂μˢ₂', ℒ.I(nᵉ))  ℒ.kron(vec(Σ̂ᶻ₁)', ℒ.I(nᵉ)) spzeros(nᵉ, nˢ * nᵉ^2)    e4_nᵉ_nᵉ³
            spzeros(nᵉ^2, nᵉ)    e4_minus_vecIₑ_outer     spzeros(nᵉ^2, 2*nˢ*nᵉ + nˢ^2*nᵉ + nˢ*nᵉ^2 + nᵉ^3)
            spzeros(nˢ * nᵉ, nᵉ + nᵉ^2)    ℒ.kron(Σ̂ᶻ₁, ℒ.I(nᵉ))   spzeros(nˢ * nᵉ, nˢ*nᵉ + nˢ^2*nᵉ + nˢ*nᵉ^2 + nᵉ^3)
            ℒ.kron(Δ̂μˢ₂,ℒ.I(nᵉ))    spzeros(nᵉ * nˢ, nᵉ^2 + nᵉ * nˢ)    ℒ.kron(Σ̂ᶻ₂[nˢ + 1:2*nˢ,nˢ + 1:2*nˢ] + Δ̂μˢ₂ * Δ̂μˢ₂',ℒ.I(nᵉ)) ℒ.kron(Σ̂ᶻ₂[nˢ + 1:2*nˢ,2 * nˢ + 1 : end] + Δ̂μˢ₂ * vec(Σ̂ᶻ₁)',ℒ.I(nᵉ))   spzeros(nᵉ * nˢ, nˢ * nᵉ^2) ℒ.kron(Δ̂μˢ₂, e4_nᵉ_nᵉ³)
            ℒ.kron(vec(Σ̂ᶻ₁), ℒ.I(nᵉ))  spzeros(nᵉ * nˢ^2, nᵉ^2 + nᵉ * nˢ)    ℒ.kron(Σ̂ᶻ₂[2 * nˢ + 1 : end, nˢ + 1:2*nˢ] + vec(Σ̂ᶻ₁) * Δ̂μˢ₂', ℒ.I(nᵉ))  ℒ.kron(Σ̂ᶻ₂[2 * nˢ + 1 : end, 2 * nˢ + 1 : end] + vec(Σ̂ᶻ₁) * vec(Σ̂ᶻ₁)', ℒ.I(nᵉ))   spzeros(nᵉ * nˢ^2, nˢ * nᵉ^2)  ℒ.kron(vec(Σ̂ᶻ₁), e4_nᵉ_nᵉ³)
            spzeros(nˢ*nᵉ^2, nᵉ + nᵉ^2 + 2*nᵉ * nˢ + nˢ^2*nᵉ)   ℒ.kron(Σ̂ᶻ₁, e4_nᵉ²_nᵉ²)    spzeros(nˢ*nᵉ^2,nᵉ^3)
            e4_nᵉ_nᵉ³'  spzeros(nᵉ^3, nᵉ^2 + nᵉ * nˢ)    ℒ.kron(Δ̂μˢ₂', e4_nᵉ_nᵉ³')     ℒ.kron(vec(Σ̂ᶻ₁)', e4_nᵉ_nᵉ³')  spzeros(nᵉ^3, nˢ*nᵉ^2)     e6_nᵉ³_nᵉ³]

    Eᴸᶻ = [ spzeros(nᵉ + nᵉ^2 + 2*nᵉ*nˢ + nᵉ*nˢ^2, 3*nˢ + n₂ˢ + nˢ^2 + n₃ˢ)
            ℒ.kron(Σ̂ᶻ₁,vec_Iₑ)   spzeros(nˢ*nᵉ^2, nˢ + n₂ˢ)  ℒ.kron(μˢ₃δμˢ₁',vec_Iₑ)    ℒ.kron(reshape(ss_s * vec(Σ̂ᶻ₂[nˢ + 1:2*nˢ,2 * nˢ + 1 : end] + Δ̂μˢ₂ * vec(Σ̂ᶻ₁)'), nˢ, nˢ^2), vec_Iₑ)  ℒ.kron(reshape(Σ̂ᶻ₂[2 * nˢ + 1 : end, 2 * nˢ + 1 : end] + vec(Σ̂ᶻ₁) * vec(Σ̂ᶻ₁)', nˢ, nˢ^3) * L₃ˢ', vec_Iₑ)
            spzeros(nᵉ^3, 3*nˢ + n₂ˢ + nˢ^2 + n₃ˢ)]

    droptol!(A_UU, eps())
    droptol!(A_LU, eps())
    droptol!(A_LL, eps())
    droptol!(ê_to_ŝ₃, eps())
    droptol!(Eᴸᶻ, eps())
    droptol!(Γ₃, eps())

    n_ŝ₃ = size(ŝ_to_ŝ₃, 1)
    lyap_ws_3rd = ensure_lyapunov_workspace!(𝓂.workspaces, n_ŝ₃, :third_order)

    nodes, weights = gausslegendre_unit_interval(n_nodes)
    shares = zeros(R, nVars, nᵉ)

    N_ê₃ = size(Γ₃, 1)
    ṁ_buf = Vector{R}(undef, N_ê₃)

    # Mirror the Lyapunov-RHS assembly pattern used in
    # `calculate_third_order_moments_with_autocorrelation`. Two pieces:
    #   * mask piece: ê·(Dṁ·Γ·Dm + Dm·Γ·Dṁ)·ê' has a symmetric inner block
    #     `sym = Dṁ·Γ·Dm + (Dṁ·Γ·Dm)'`, so it is assembled with the specialised
    #     `sparse_ABAt(ê, sym)` kernel — exactly the form used for `ê·Γ·ê'`
    #     in the reference.
    #   * cross piece: Ḃ = ê·(Dṁ·Eᴸᶻ)·ŝ' has different outer factors, so it is
    #     symmetrised as `Ḃ + Ḃ'` (mirrors the `A + A'` term in the reference).
    # Γ₃, Eᴸᶻ, ê_to_ŝ₃, ê_to_y₃ stay sparse end-to-end; `solve_lyapunov_equation`
    # collects internally. Σ̇ʸ is also sparse, only its diagonal is read.
    for (t, w) in zip(nodes, weights)
        x = fill(R(t), nᵉ)
        m = continuous_coalition_mask_third_order(x, nᵉ, nˢ)
        Dm = ℒ.Diagonal(m)
        Γ_Dm = Γ₃ * Dm                                         # sparse: column scaling, reused across i
        for i in 1:nᵉ
            mask_directional_derivative_third_order!(ṁ_buf, x, i, nᵉ, nˢ)
            Dṁ = ℒ.Diagonal(ṁ_buf)
            # Symmetric inner mask block sym = Dṁ·Γ·Dm + (Dṁ·Γ·Dm)' (sparse).
            DṁΓDm = Dṁ * Γ_Dm
            sym = DṁΓDm + DṁΓDm'
            droptol!(sym, eps())
            # Asymmetric cross piece Ḃᶻ = ê_to_ŝ₃ · Dṁ·Eᴸᶻ · ŝ_to_ŝ₃' (sparse).
            DṁEL  = Dṁ * Eᴸᶻ
            Ḃᶻ_sp = ê_to_ŝ₃ * DṁEL * ŝ_to_ŝ₃'
            droptol!(Ḃᶻ_sp, eps())
            # Ċ = sparse_ABAt(ê_to_ŝ₃, sym) + Ḃᶻ + Ḃᶻ' (symmetric Lyapunov RHS).
            Ċ_sp = sparse_ABAt(ê_to_ŝ₃, sym) + Ḃᶻ_sp + Ḃᶻ_sp'
            droptol!(Ċ_sp, eps())
            Σ̇ᶻ, info = solve_lyapunov_equation(ŝ_to_ŝ₃, Ċ_sp, lyap_ws_3rd,
                                                lyapunov_algorithm = opts.lyapunov_algorithm,
                                                tol = opts.tol.third_order.lyapunov,
                                                verbose = opts.verbose,
                                                has_unit_roots = 𝓂.caches.has_unit_roots)
            if !info
                return fill(R(NaN), nVars, nᵉ), total_var, R(NaN)
            end
            # Σ̇ʸ = ŝ_to_y₃ · Σ̇ᶻ · ŝ_to_y₃' + sparse_ABAt(ê_to_y₃, sym) + Ḃʸ + Ḃʸ'
            #       with Ḃʸ = ê_to_y₃ · Dṁ·Eᴸᶻ · ŝ_to_y₃'
            # Same structure as Σʸ₃ in `calculate_third_order_moments_with_autocorrelation`.
            Ḃʸ_sp = ê_to_y₃ * DṁEL * ŝ_to_y₃'
            Σ̇ʸ = ŝ_to_y₃ * Σ̇ᶻ * ŝ_to_y₃' + sparse_ABAt(ê_to_y₃, sym) + Ḃʸ_sp + Ḃʸ_sp'
            shares[:, i] .+= R(w) .* ℒ.diag(Σ̇ʸ)
        end
    end
    closure_residual = vec(sum(shares, dims = 2)) .- total_var
    T = float(R)
    scale = max(T(maximum(abs, total_var)), sqrt(eps(T)))
    max_error = T(maximum(abs, closure_residual)) / scale
    return shares, total_var, max_error
end


# Block-triangular Lyapunov solver for third-order pruned state covariance.
# Solves the block-triangular Lyapunov equation for the third-order pruned state covariance.
# Accepts pre-sliced sub-blocks of the transition matrix [A_UU 0; A_LU A_LL]
# and RHS matrix C (only C_LU and C_LL blocks needed).
# Reuses Σ̂ᶻ₂ for the upper block; Sylvester for the cross-block; Lyapunov for the lower block.
function solve_block_triangular_lyapunov(A_UU::AbstractMatrix{T},
                                          A_LU::AbstractMatrix{T},
                                          A_LL::AbstractMatrix{T},
                                          C_LU::AbstractMatrix{T},
                                          C_LL::AbstractMatrix{T},
                                          Σᶻ₂_upper::AbstractMatrix{T},
                                          𝓂_workspaces::workspaces,
                                          opts::CalculationOptions;
                                          n₃ˢ::Int = 0) where T <: Real
    N_upper = size(A_UU, 1)
    N_lower = size(A_LL, 1)

    # Step 1: X_UU = Σ̂ᶻ₂ (already solved)
    X_UU = Σᶻ₂_upper

    # Step 2: X_LU via discrete Sylvester  (A_LL X_LU A_UU' + RHS = X_LU)
    RHS_LU = A_LU * X_UU * A_UU' + C_LU
    
    sylv_ws = 𝓂_workspaces.sylvester_block
    X_LU, sylv_solved = solve_sylvester_equation(float64_matrix_if(T, A_LL), float64_matrix_if(T, A_UU'), RHS_LU, sylv_ws,
                                                  tol = opts.tol.third_order.sylvester,
                                                  verbose = opts.verbose)

    # Step 3: X_LL via Lyapunov with modified RHS
    C_LL_mod = C_LL +
               A_LU * X_UU  * A_LU' +
               A_LL * X_LU  * A_LU' +
               A_LU * X_LU' * A_LL'

    if n₃ˢ > 0 && N_lower > n₃ˢ
        # A_LL has sub-block structure: decompose into A₆₆ (lower-right n₃ˢ×n₃ˢ) and upper blocks
        n_upper_LL = N_lower - n₃ˢ
        ru_ll = 1:n_upper_LL
        rl_ll = (n_upper_LL+1):N_lower

        A_LL_UU = A_LL[ru_ll, ru_ll]
        A_LL_UL = A_LL[ru_ll, rl_ll]
        A_LL_LL = A_LL[rl_ll, rl_ll]

        C_mod_UU = C_LL_mod[ru_ll, ru_ll]
        C_mod_UL = C_LL_mod[ru_ll, rl_ll]
        C_mod_LL = C_LL_mod[rl_ll, rl_ll]

        # Step 3a: X₆₆ via standard Lyapunov
        lyap_ws_66 = ensure_lyapunov_workspace!(𝓂_workspaces, n₃ˢ, :block)
        X_66, _ = solve_lyapunov_equation(float64_matrix_if(T, A_LL_LL), float64_matrix_if(T, C_mod_LL), lyap_ws_66,
                              tol = opts.tol.third_order.lyapunov,
                              verbose = opts.verbose)

        # Step 3b: X_{upper,6} via Sylvester
        RHS_UL6 = A_LL_UL * X_66 * A_LL_LL' + C_mod_UL
        X_UL6, _ = solve_sylvester_equation(float64_matrix_if(T, A_LL_UU), float64_matrix_if(T, A_LL_LL'), RHS_UL6, sylv_ws,
                             tol = opts.tol.third_order.sylvester,
                             verbose = opts.verbose)

        # Step 3c: X_{upper,upper} via Lyapunov
        C_UU_mod2 = C_mod_UU +
                     A_LL_UL * X_66 * A_LL_UL' +
                     A_LL_UU * X_UL6 * A_LL_UL' +
                     A_LL_UL * X_UL6' * A_LL_UU'

        lyap_ws_inner = ensure_lyapunov_workspace!(𝓂_workspaces, n_upper_LL, :block)
        X_UU_LL, _ = solve_lyapunov_equation(float64_matrix_if(T, A_LL_UU), float64_matrix_if(T, C_UU_mod2), lyap_ws_inner,
                              tol = opts.tol.third_order.lyapunov,
                              verbose = opts.verbose)

        X_LL = zeros(T, N_lower, N_lower)
        X_LL[ru_ll, ru_ll] = X_UU_LL
        X_LL[ru_ll, rl_ll] = X_UL6
        X_LL[rl_ll, ru_ll] = X_UL6'
        X_LL[rl_ll, rl_ll] = X_66
    else
        # Standard Lyapunov on full lower block
        lyap_ws = ensure_lyapunov_workspace!(𝓂_workspaces, N_lower, :block)
        X_LL_result, _ = solve_lyapunov_equation(float64_matrix_if(T, A_LL), float64_matrix_if(T, C_LL_mod), lyap_ws,
                              tol = opts.tol.third_order.lyapunov,
                              verbose = opts.verbose)
        X_LL = X_LL_result
    end

    # Reassemble full solution
    N = N_upper + N_lower
    ru = 1:N_upper
    rl = (N_upper+1):N
    Σᶻ₃ = Matrix{T}(undef, N, N)
    Σᶻ₃[ru, ru] = X_UU
    Σᶻ₃[ru, rl] = X_LU'
    Σᶻ₃[rl, ru] = X_LU
    Σᶻ₃[rl, rl] = X_LL

    return Σᶻ₃, sylv_solved
end


# ── Structured solve of the pruned third-order covariance ──────────────────
#
# State order of the pruned third-order system:
#   [x_f (nˢ); x_s (nˢ); vech(x_f⊗x_f) (n₂ˢ); x_t (nˢ); x_f⊗x_s (nˢ²); vech₃(x_f⊗³) (n₃ˢ)]
# The Gaussian blocks G = (x_f, x_f⊗x_f, x_f⊗³) depend only on themselves, with
# the transition blockdiag(S, L₂(S⊗S)D₂, L₃(S⊗S⊗S)D₃), S = s_to_s₁. Their
# covariance has a closed form: the second-order moments give the x_f and x_f⊗x_f
# blocks, and Isserlis' theorem gives the x_f⊗³ blocks (odd moments vanish).
# Only the other blocks H = (x_s, x_t, x_f⊗x_s) need a solve:
#   Σ_HG = A_HH Σ_HG A_GGᵀ + A_HG Σ_GG A_GGᵀ + C_HG        (Sylvester, by doubling)
#   Σ_HH = A_HH Σ_HH A_HHᵀ + C_HH + A_HG Σ_GG A_HGᵀ
#          + A_HH Σ_HG A_HGᵀ + A_HG Σ_GH A_HHᵀ               (Lyapunov, size |H|)
# A_GGᵀ is applied with mode products of S, so the n₃ˢ × n₃ˢ block is never formed.

const PRUNED_THIRD_ORDER_STRUCTURED_COVARIANCE = Ref(true)

# W (m × nᵏ, column digits in kron order) ← W · (Sᵀ)⊗ᵏ, one mode at a time with gemm on
# contiguous slices (no permutation of the tensor).
function apply_kron_power_right(W::Matrix{Float64}, S::Matrix{Float64}, n::Int, k::Int)
    m = size(W, 1)
    St = Matrix(S')
    X = copy(W)
    Y = similar(W)
    x = vec(X)
    y = vec(Y)
    for p in 1:k
        # dims (m, n_k, …, n_1) in memory order; mode p counted from the fastest digit
        left = m * n^(p - 1)
        right = n^(k - p)
        blk = left * n
        for r in 1:right
            rng = ((r - 1) * blk + 1):(r * blk)
            src = reshape(view(x, rng), left, n)
            dst = reshape(view(y, rng), left, n)
            ℒ.mul!(dst, src, St)
        end
        X, Y = Y, X
        x, y = y, x
    end
    return X
end

# W ← W · (M_kᵀ ⊗ … ⊗ M_1ᵀ): mode p (counted from the fastest digit) gets mats[p].
function apply_kron_modes_right(W::Matrix{Float64}, mats::Vector{Matrix{Float64}}, n::Int)
    k = length(mats)
    m = size(W, 1)
    X = copy(W)
    Y = similar(W)
    x = vec(X)
    y = vec(Y)
    for p in 1:k
        Mt = Matrix(mats[p]')
        left = m * n^(p - 1)
        right = n^(k - p)
        blk = left * n
        for r in 1:right
            rng = ((r - 1) * blk + 1):(r * blk)
            ℒ.mul!(reshape(view(y, rng), left, n), reshape(view(x, rng), left, n), Mt)
        end
        X, Y = Y, X
        x, y = y, x
    end
    return X
end

# Derivative of apply_gaussian_transition_right in S along dS.
function apply_gaussian_transition_right_dS(X::Matrix{Float64}, S::Matrix{Float64}, dS::Matrix{Float64}, n::Int,
                                            d₂::Vector{Int}, l₂::Vector{Int},
                                            d₃::Vector{Int}, l₃::Vector{Int})
    n₂ = length(l₂)
    r1 = 1:n
    r2 = n .+ (1:n₂)
    r3 = (n + n₂ + 1):size(X, 2)
    out = similar(X)
    out[:, r1] = X[:, r1] * dS'
    X₂ = X[:, r2][:, d₂]
    t₂ = apply_kron_modes_right(X₂, [dS, S], n)
    t₂ .+= apply_kron_modes_right(X₂, [S, dS], n)
    out[:, r2] = t₂[:, l₂]
    X₃ = X[:, r3][:, d₃]
    t₃ = apply_kron_modes_right(X₃, [dS, S, S], n)
    t₃ .+= apply_kron_modes_right(X₃, [S, dS, S], n)
    t₃ .+= apply_kron_modes_right(X₃, [S, S, dS], n)
    out[:, r3] = t₃[:, l₃]
    return out
end

# Column map of a 0/1 matrix with one nonzero per row: M * Xᵀ… is a column gather
function single_entry_row_columns(M::SparseMatrixCSC{Float64, Int})
    Mt = sparse(M')
    cols = Vector{Int}(undef, size(M, 1))
    for r in 1:size(M, 1)
        rng = SparseArrays.nzrange(Mt, r)
        length(rng) == 1 && SparseArrays.nonzeros(Mt)[first(rng)] == 1 || return Int[]
        cols[r] = SparseArrays.rowvals(Mt)[first(rng)]
    end
    return cols
end

# X_G (m × |G|) ← X_G · A_GGᵀ for the transition S^(2ʲ) of the Gaussian blocks.
# dᵏ[c]: compressed index of full index c (rows of Dₖ); lᵏ[r]: full index kept in row r of Lₖ.
function apply_gaussian_transition_right(X::Matrix{Float64}, S::Matrix{Float64}, n::Int,
                                         d₂::Vector{Int}, l₂::Vector{Int},
                                         d₃::Vector{Int}, l₃::Vector{Int})
    n₂ = length(l₂)
    r1 = 1:n
    r2 = n .+ (1:n₂)
    r3 = (n + n₂ + 1):size(X, 2)
    out = similar(X)
    out[:, r1] = X[:, r1] * S'
    X₂ = X[:, r2]
    out[:, r2] = apply_kron_power_right(X₂[:, d₂], S, n, 2)[:, l₂]
    X₃ = X[:, r3]
    out[:, r3] = apply_kron_power_right(X₃[:, d₃], S, n, 3)[:, l₃]
    return out
end

# L * kron(A, B) for an elimination matrix L (one 1 per row): only the kept rows
# of the Kronecker product are formed.
function eliminated_kron(L::SparseMatrixCSC{Float64, Int}, A::AbstractMatrix, B::AbstractMatrix)
    rows = single_entry_row_columns(L)
    isempty(rows) && return L * ℒ.kron(A, B)
    Ad = Matrix(A)
    Bd = Matrix(B)
    mB, nB = size(Bd)
    nA = size(Ad, 2)
    out = zeros(promote_type(eltype(Ad), eltype(Bd)), length(rows), nA * nB)
    @inbounds for (k, r) in enumerate(rows)
        i = (r - 1) ÷ mB + 1
        j = (r - 1) % mB + 1
        for a in 1:nA
            αa = Ad[i, a]
            iszero(αa) && continue
            off = (a - 1) * nB
            for b in 1:nB
                out[k, off + b] = αa * Bd[j, b]
            end
        end
    end
    return out
end

# Representative index tuples of the rows of an elimination matrix Lₖ (one 1 per row)
function elimination_tuples(L::SparseMatrixCSC{Float64, Int}, n::Int, k::Int)
    Lt = sparse(L')
    tuples = Matrix{Int}(undef, k, size(L, 1))
    for r in 1:size(L, 1)
        c = SparseArrays.rowvals(Lt)[first(SparseArrays.nzrange(Lt, r))] - 1
        for d in k:-1:1
            tuples[d, r] = c % n + 1
            c ÷= n
        end
    end
    return tuples
end

function gaussian_block_covariance(Σ₁::Matrix{T}, Σ̂ᶻ₂::AbstractMatrix{T}, n::Int,
                                   L₂::SparseMatrixCSC{Float64, Int}, L₃::SparseMatrixCSC{Float64, Int}) where T <: Real
    n₂ = size(L₂, 1)
    n₃ = size(L₃, 1)
    nG = n + n₂ + n₃
    Σ = zeros(T, nG, nG)
    r1 = 1:n
    r2 = n .+ (1:n₂)
    r3 = (n + n₂ + 1):nG
    rff = (2 * n + 1):size(Σ̂ᶻ₂, 1)
    Σ[r1, r1] = Σ̂ᶻ₂[1:n, 1:n]
    Σ[r1, r2] = Σ̂ᶻ₂[1:n, rff] * L₂'
    Σ[r2, r1] = Σ[r1, r2]'
    Σ[r2, r2] = L₂ * Σ̂ᶻ₂[rff, rff] * L₂'

    t = elimination_tuples(L₃, n, 3)
    # E[x_i x_j x_k x_l] with l from x_f
    @inbounds for a in 1:n₃
        i, j, k = t[1, a], t[2, a], t[3, a]
        for l in 1:n
            v = Σ₁[i, j] * Σ₁[k, l] + Σ₁[i, k] * Σ₁[j, l] + Σ₁[i, l] * Σ₁[j, k]
            Σ[n + n₂ + a, l] = v
            Σ[l, n + n₂ + a] = v
        end
    end
    # E[x_i x_j x_k x_l x_m x_o] (15 pairings)
    @inbounds for b in 1:n₃
        l, m, o = t[1, b], t[2, b], t[3, b]
        for a in b:n₃
            i, j, k = t[1, a], t[2, a], t[3, a]
            v = Σ₁[i, j] * (Σ₁[k, l] * Σ₁[m, o] + Σ₁[k, m] * Σ₁[l, o] + Σ₁[k, o] * Σ₁[l, m]) +
                Σ₁[i, k] * (Σ₁[j, l] * Σ₁[m, o] + Σ₁[j, m] * Σ₁[l, o] + Σ₁[j, o] * Σ₁[l, m]) +
                Σ₁[i, l] * (Σ₁[j, k] * Σ₁[m, o] + Σ₁[j, m] * Σ₁[k, o] + Σ₁[j, o] * Σ₁[k, m]) +
                Σ₁[i, m] * (Σ₁[j, k] * Σ₁[l, o] + Σ₁[j, l] * Σ₁[k, o] + Σ₁[j, o] * Σ₁[k, l]) +
                Σ₁[i, o] * (Σ₁[j, k] * Σ₁[l, m] + Σ₁[j, l] * Σ₁[k, m] + Σ₁[j, m] * Σ₁[k, l])
            Σ[n + n₂ + a, n + n₂ + b] = v
            Σ[n + n₂ + b, n + n₂ + a] = v
        end
    end
    return Σ
end

"""
    solve_pruned_third_order_covariance_structured(...)

Covariance of the pruned third-order state, using the closed form of the Gaussian
blocks. Returns `(Σᶻ₃, solved)`; `solved = false` asks the caller to use the
generic Lyapunov solve.
"""
function solve_pruned_third_order_covariance_structured(ŝ_to_ŝ₃::SparseMatrixCSC{Float64, Int},
                                                        ê_to_ŝ₃::SparseMatrixCSC{Float64, Int},
                                                        Γ₃::SparseMatrixCSC{Float64, Int},
                                                        Eᴸᶻ::SparseMatrixCSC{Float64, Int},
                                                        s_to_s₁::AbstractMatrix{Float64},
                                                        Σ̂ᶻ₁::AbstractMatrix{Float64},
                                                        Σ̂ᶻ₂::AbstractMatrix{Float64},
                                                        n::Int,
                                                        D₂::SparseMatrixCSC{Float64, Int}, L₂::SparseMatrixCSC{Float64, Int},
                                                        D₃::SparseMatrixCSC{Float64, Int}, L₃::SparseMatrixCSC{Float64, Int},
                                                        𝓂_workspaces::workspaces, opts::CalculationOptions;
                                                        has_unit_roots::Bool = false,
                                                        max_iter::Int = 100)
    n₂ = size(D₂, 2)
    n₃ = size(D₃, 2)
    N = size(ŝ_to_ŝ₃, 1)
    N == 3 * n + n₂ + n^2 + n₃ || return zeros(0, 0), false

    G = vcat(1:n, (2 * n + 1):(2 * n + n₂), (N - n₃ + 1):N)
    H = vcat((n + 1):(2 * n), (2 * n + n₂ + 1):(N - n₃))

    S = Matrix{Float64}(s_to_s₁)
    maximum(abs, ℒ.eigvals(S)) < 1 - 1e-8 || return zeros(0, 0), false

    Σ_GG = gaussian_block_covariance(Matrix{Float64}(Σ̂ᶻ₁), Σ̂ᶻ₂, n, L₂, L₃)

    A_HH = Matrix(ŝ_to_ŝ₃[H, H])
    A_HG = Matrix(ŝ_to_ŝ₃[H, G])

    # rows H of C = ê Γ êᵀ + ê Eᴸᶻ Aᵀ + A Eᴸᶻᵀ êᵀ
    ê_H = ê_to_ŝ₃[H, :]
    C_H = Matrix(ê_H * Γ₃ * ê_to_ŝ₃' + ê_H * Eᴸᶻ * ŝ_to_ŝ₃' + ŝ_to_ŝ₃[H, :] * Eᴸᶻ' * ê_to_ŝ₃')
    C_HG = C_H[:, G]
    C_HH = C_H[:, H]

    A_HG_Σ_GG = A_HG * Σ_GG

    d₂ = single_entry_row_columns(D₂)
    l₂ = single_entry_row_columns(L₂)
    d₃ = single_entry_row_columns(D₃)
    l₃ = single_entry_row_columns(L₃)
    (isempty(d₂) || isempty(l₂) || isempty(d₃) || isempty(l₃)) && return zeros(0, 0), false

    # Σ_HG by doubling: X = Σⱼ A_HHʲ R (A_GGʲ)ᵀ
    X = apply_gaussian_transition_right(A_HG_Σ_GG, S, n, d₂, l₂, d₃, l₃) + C_HG
    Aₖ = A_HH
    Sₖ = S
    tol = opts.tol.third_order.lyapunov.atol
    converged = false
    for it in 1:max_iter
        Y = Aₖ * apply_gaussian_transition_right(X, Sₖ, n, d₂, l₂, d₃, l₃)
        X .+= Y
        if ℒ.norm(Y) <= max(tol, eps()) * ℒ.norm(X)
            converged = true
            break
        end
        Aₖ = Aₖ * Aₖ
        Sₖ = Sₖ * Sₖ
    end
    converged || return zeros(0, 0), false
    Σ_HG = X

    tmp = A_HH * Σ_HG * A_HG'
    C̃ = C_HH + A_HG_Σ_GG * A_HG' + tmp + tmp'
    C̃ = (C̃ + C̃') / 2

    lyap_ws = ensure_lyapunov_workspace!(𝓂_workspaces, length(H), :block)
    Σ_HH, info = solve_lyapunov_equation(A_HH, C̃, lyap_ws,
                                         lyapunov_algorithm = opts.lyapunov_algorithm,
                                         tol = opts.tol.third_order.lyapunov,
                                         verbose = opts.verbose,
                                         has_unit_roots = has_unit_roots)
    info || return zeros(0, 0), false

    Σᶻ₃ = zeros(N, N)
    Σᶻ₃[G, G] = Σ_GG
    Σᶻ₃[H, G] = Σ_HG
    Σᶻ₃[G, H] = Σ_HG'
    Σᶻ₃[H, H] = Σ_HH
    return Σᶻ₃, true
end

# Other number types use the generic Lyapunov solve; ForwardDiffExt adds a
# method for ForwardDiff.Dual.
solve_pruned_third_order_covariance_structured(args...; kwargs...) = (zeros(0, 0), false)


# X (m × |G|) ← X · A_GG (untransposed), the adjoint of apply_gaussian_transition_right
function apply_gaussian_transition_right_adjoint(X::Matrix{Float64}, S::Matrix{Float64}, n::Int,
                                                 d₂::Vector{Int}, l₂::Vector{Int},
                                                 d₃::Vector{Int}, l₃::Vector{Int})
    m = size(X, 1)
    n₂ = length(l₂)
    n₃ = length(l₃)
    r1 = 1:n
    r2 = n .+ (1:n₂)
    r3 = (n + n₂ + 1):size(X, 2)
    St = Matrix(S')
    out = zeros(m, size(X, 2))
    out[:, r1] = X[:, r1] * S
    for (rk, dk, lk, k, nk) in ((r2, d₂, l₂, 2, n₂), (r3, d₃, l₃, 3, n₃))
        W = zeros(m, n^k)
        W[:, lk] = X[:, rk]
        Z = apply_kron_power_right(W, St, n, k)
        acc = zeros(m, nk)
        @inbounds for c in 1:n^k
            dc = dk[c]
            @simd for i in 1:m
                acc[i, dc] += Z[i, c]
            end
        end
        out[:, rk] = acc
    end
    return out
end

const ISSERLIS_PAIRINGS_6 = let
    out = NTuple{6, Int}[]
    for b in 2:6
        rest = setdiff(2:6, b)
        c = rest[1]
        for d in rest[2:end]
            e, f = setdiff(rest[2:end], d)
            push!(out, (1, b, c, d, e, f))
        end
    end
    out
end

# Adjoint of gaussian_block_covariance: returns (∂Σ₁, ∂Σ̂ᶻ₂)
function gaussian_block_covariance_pullback(∂Σ::Matrix{Float64}, Σ₁::Matrix{Float64}, Σ̂ᶻ₂::AbstractMatrix{Float64},
                                            n::Int, L₂::SparseMatrixCSC{Float64, Int}, L₃::SparseMatrixCSC{Float64, Int})
    n₂ = size(L₂, 1)
    n₃ = size(L₃, 1)
    r1 = 1:n
    r2 = n .+ (1:n₂)
    rff = (2 * n + 1):size(Σ̂ᶻ₂, 1)
    o₃ = n + n₂
    ∂Σ₁ = zeros(n, n)
    ∂Σ̂ᶻ₂ = zeros(size(Σ̂ᶻ₂))
    ∂Σ̂ᶻ₂[1:n, 1:n] .+= ∂Σ[r1, r1]
    ∂Σ̂ᶻ₂[1:n, rff] .+= ∂Σ[r1, r2] * L₂ + Matrix(∂Σ[r2, r1]') * L₂
    ∂Σ̂ᶻ₂[rff, rff] .+= L₂' * ∂Σ[r2, r2] * L₂

    t = elimination_tuples(L₃, n, 3)
    @inbounds for a in 1:n₃
        i, j, k = t[1, a], t[2, a], t[3, a]
        for l in 1:n
            g = ∂Σ[o₃ + a, l] + ∂Σ[l, o₃ + a]
            iszero(g) && continue
            ∂Σ₁[i, j] += g * Σ₁[k, l];  ∂Σ₁[k, l] += g * Σ₁[i, j]
            ∂Σ₁[i, k] += g * Σ₁[j, l];  ∂Σ₁[j, l] += g * Σ₁[i, k]
            ∂Σ₁[i, l] += g * Σ₁[j, k];  ∂Σ₁[j, k] += g * Σ₁[i, l]
        end
    end
    idx = zeros(Int, 6)
    @inbounds for b in 1:n₃, a in b:n₃
        g = ∂Σ[o₃ + a, o₃ + b] + (a == b ? 0.0 : ∂Σ[o₃ + b, o₃ + a])
        iszero(g) && continue
        idx[1] = t[1, a]; idx[2] = t[2, a]; idx[3] = t[3, a]
        idx[4] = t[1, b]; idx[5] = t[2, b]; idx[6] = t[3, b]
        for p in ISSERLIS_PAIRINGS_6
            p1, p2 = idx[p[1]], idx[p[2]]
            q1, q2 = idx[p[3]], idx[p[4]]
            u1, u2 = idx[p[5]], idx[p[6]]
            x = Σ₁[p1, p2]; y = Σ₁[q1, q2]; z = Σ₁[u1, u2]
            ∂Σ₁[p1, p2] += g * y * z
            ∂Σ₁[q1, q2] += g * x * z
            ∂Σ₁[u1, u2] += g * x * y
        end
    end
    return ∂Σ₁, ∂Σ̂ᶻ₂
end

"""
    solve_pruned_third_order_covariance_structured_with_pullback(...)

Same as `solve_pruned_third_order_covariance_structured`, and also returns a pullback
`∂Σᶻ₃ ↦ (∂ŝ_to_ŝ₃, ∂C, ∂Σ̂ᶻ₁, ∂Σ̂ᶻ₂)`, with `∂C` the cotangent of
`C = ê Γ₃ êᵀ + ê Eᴸᶻ ŝ_to_ŝ₃ᵀ + ŝ_to_ŝ₃ Eᴸᶻᵀ êᵀ` (only rows of the non-Gaussian
states are nonzero). Returns `(Σᶻ₃, solved, pullback)`.
"""
function solve_pruned_third_order_covariance_structured_with_pullback(ŝ_to_ŝ₃::SparseMatrixCSC{Float64, Int},
                                                        ê_to_ŝ₃::SparseMatrixCSC{Float64, Int},
                                                        Γ₃::SparseMatrixCSC{Float64, Int},
                                                        Eᴸᶻ::SparseMatrixCSC{Float64, Int},
                                                        s_to_s₁::AbstractMatrix{Float64},
                                                        Σ̂ᶻ₁::AbstractMatrix{Float64},
                                                        Σ̂ᶻ₂::AbstractMatrix{Float64},
                                                        n::Int,
                                                        D₂::SparseMatrixCSC{Float64, Int}, L₂::SparseMatrixCSC{Float64, Int},
                                                        D₃::SparseMatrixCSC{Float64, Int}, L₃::SparseMatrixCSC{Float64, Int},
                                                        opts::CalculationOptions;
                                                        max_iter::Int = 100)
    fail = (zeros(0, 0), false, nothing)
    n₂ = size(D₂, 2)
    n₃ = size(D₃, 2)
    N = size(ŝ_to_ŝ₃, 1)
    N == 3 * n + n₂ + n^2 + n₃ || return fail

    G = vcat(1:n, (2 * n + 1):(2 * n + n₂), (N - n₃ + 1):N)
    H = vcat((n + 1):(2 * n), (2 * n + n₂ + 1):(N - n₃))

    S = Matrix{Float64}(s_to_s₁)
    maximum(abs, ℒ.eigvals(S)) < 1 - 1e-8 || return fail

    d₂ = single_entry_row_columns(D₂)
    l₂ = single_entry_row_columns(L₂)
    d₃ = single_entry_row_columns(D₃)
    l₃ = single_entry_row_columns(L₃)
    (isempty(d₂) || isempty(l₂) || isempty(d₃) || isempty(l₃)) && return fail

    Σ₁ = Matrix{Float64}(Σ̂ᶻ₁)
    Σ_GG = gaussian_block_covariance(Σ₁, Σ̂ᶻ₂, n, L₂, L₃)

    A_HH = Matrix(ŝ_to_ŝ₃[H, H])
    A_HG = Matrix(ŝ_to_ŝ₃[H, G])

    ê_H = ê_to_ŝ₃[H, :]
    C_H = Matrix(ê_H * Γ₃ * ê_to_ŝ₃' + ê_H * Eᴸᶻ * ŝ_to_ŝ₃' + ŝ_to_ŝ₃[H, :] * Eᴸᶻ' * ê_to_ŝ₃')
    C_HG = C_H[:, G]
    C_HH = C_H[:, H]

    P = A_HG * Σ_GG
    R = apply_gaussian_transition_right(P, S, n, d₂, l₂, d₃, l₃) + C_HG

    tol = max(opts.tol.third_order.lyapunov.atol, eps())

    # Sylvester X = A_HH X A_GGᵀ + R by doubling
    X = copy(R)
    Aₖ = A_HH
    Sₖ = S
    converged = false
    for _ in 1:max_iter
        Y = Aₖ * apply_gaussian_transition_right(X, Sₖ, n, d₂, l₂, d₃, l₃)
        X .+= Y
        if ℒ.norm(Y) <= tol * ℒ.norm(X)
            converged = true
            break
        end
        Aₖ = Aₖ * Aₖ
        Sₖ = Sₖ * Sₖ
    end
    converged || return fail

    tmp = A_HH * X * A_HG'
    C̃ = C_HH + P * A_HG' + tmp + tmp'
    C̃ = (C̃ + C̃') / 2

    lyap_ws = Lyapunov_workspace(length(H))
    lyap_out, lyap_pb = rrule(solve_lyapunov_equation, A_HH, C̃, lyap_ws,
                              lyapunov_algorithm = opts.lyapunov_algorithm,
                              tol = opts.tol.third_order.ad.lyapunov,
                              verbose = opts.verbose)
    Σ_HH = copy(lyap_out[1])
    lyap_out[2] || return fail

    Σᶻ₃ = zeros(N, N)
    Σᶻ₃[G, G] = Σ_GG
    Σᶻ₃[H, G] = X
    Σᶻ₃[G, H] = X'
    Σᶻ₃[H, H] = Σ_HH

    function structured_covariance_pullback(∂Σᶻ₃::AbstractMatrix)
        ∂Σ = Matrix{Float64}(∂Σᶻ₃)
        ∂Σ_GG = ∂Σ[G, G]
        ∂X = ∂Σ[H, G] + Matrix(∂Σ[G, H]')
        ∂A_HH = zeros(length(H), length(H))
        ∂A_HG = zeros(length(H), length(G))
        ∂A_GG = zeros(length(G), length(G))
        ∂C_HH = zeros(length(H), length(H))

        lg = lyap_pb((∂Σ[H, H], NoTangent()))
        if !(lg[2] isa AbstractZero)
            ∂A_HH .+= lg[2]
            ∂C̃ = lg[3]
            ∂C̃s = (∂C̃ + ∂C̃') / 2
            ∂C_HH .+= ∂C̃s
            # P A_HGᵀ
            ∂P = ∂C̃s * A_HG
            ∂A_HG .+= ∂C̃s' * P
            # tmp + tmpᵀ, tmp = A_HH X A_HGᵀ
            ∂tmp = ∂C̃s + ∂C̃s'
            XA = X * A_HG'
            ∂A_HH .+= ∂tmp * XA'
            ∂X .+= A_HH' * ∂tmp * A_HG
            ∂A_HG .+= ∂tmp' * (A_HH * X)
        else
            ∂P = zeros(size(P))
        end

        # adjoint Sylvester: Y = A_HHᵀ Y A_GG + ∂X
        Y = copy(∂X)
        Bₖ = Matrix(A_HH')
        Sₖ = S
        for _ in 1:max_iter
            Z = Bₖ * apply_gaussian_transition_right_adjoint(Y, Sₖ, n, d₂, l₂, d₃, l₃)
            Y .+= Z
            ℒ.norm(Z) <= tol * max(ℒ.norm(Y), floatmin()) && break
            Bₖ = Bₖ * Bₖ
            Sₖ = Sₖ * Sₖ
        end

        # X = A_HH X A_GGᵀ + R
        ∂A_HH .+= Y * apply_gaussian_transition_right(X, S, n, d₂, l₂, d₃, l₃)'
        ∂A_GG .+= Y' * (A_HH * X)
        # R = P A_GGᵀ + C_HG
        ∂C_HG = Y
        ∂P .+= apply_gaussian_transition_right_adjoint(Y, S, n, d₂, l₂, d₃, l₃)
        ∂A_GG .+= Y' * P
        # P = A_HG Σ_GG
        ∂A_HG .+= ∂P * Σ_GG
        ∂Σ_GG .+= A_HG' * ∂P

        ∂Σ₁, ∂Σ̂ᶻ₂ = gaussian_block_covariance_pullback(∂Σ_GG, Σ₁, Σ̂ᶻ₂, n, L₂, L₃)

        ∂A = zeros(N, N)
        ∂A[H, H] = ∂A_HH
        ∂A[H, G] = ∂A_HG
        ∂A[G, G] = ∂A_GG
        ∂C = zeros(N, N)
        ∂C[H, G] = ∂C_HG
        ∂C[H, H] = ∂C_HH
        return ∂A, ∂C, ∂Σ₁, ∂Σ̂ᶻ₂
    end

    return Σᶻ₃, true, structured_covariance_pullback
end


function calculate_third_order_moments_with_autocorrelation(parameters::Vector{T}, 
                                            observables::Union{Symbol_input,String_input},
                                            𝓂::ℳ; 
                                            autocorrelation_periods::U = 1:5,
                                            third_order_block_lyapunov_method::Bool = false,
                                            covariance::Union{Symbol_input,String_input} = Symbol[],
                                            opts::CalculationOptions = merge_calculation_options())::Tuple{Matrix{T}, Vector{T}, Matrix{T}, Vector{T}, Bool} where {U, T <: Real}

    second_order_moments = calculate_second_order_moments_with_covariance(parameters, 𝓂; opts = opts)

    Σʸ₂, Σᶻ₂, μʸ₂, Δμˢ₂, autocorr_tmp, ŝ_to_ŝ₂, ŝ_to_y₂, Σʸ₁, Σᶻ₁, SS_and_pars, 𝐒₁, ∇₁, 𝐒₂_raw, ∇₂, solved = second_order_moments

    if !solved
        return zeros(T,0,0), zeros(T,0), zeros(T,0,0), zeros(T,0), false
    end

    # Check 3rd-order autocorrelation cache
    nVars_ac = 𝓂.constants.post_model_macro.nVars
    obs_key_ac = if observables == :full_covar
        collect(1:nVars_ac)
    else
        obs_idx_ac = parse_variables_input_to_index(observables, 𝓂.constants) |> sort
        if covariance == Symbol[]
            collect(obs_idx_ac)
        else
            covar_idx_ac = parse_variables_input_to_index(covariance, 𝓂.constants) |> sort
            sort(union(obs_idx_ac, covar_idx_ac))
        end
    end
    ac_periods = collect(Int, autocorrelation_periods)
    cached_covar_ac = 𝓂.caches.covariance_third_order
    cached_autocorr = 𝓂.caches.covariance_third_order_autocorr
    if T === Float64 && !isempty(parameters) &&
       cache_valid_for_parameters(𝓂.caches.valid_for.covariance_third_order_autocorr, parameters) &&
       !isempty(cached_covar_ac) && size(cached_covar_ac) == (nVars_ac, nVars_ac) &&
       !isempty(cached_autocorr) && size(cached_autocorr, 1) == nVars_ac &&
       𝓂.caches.valid_for.covariance_third_order_autocorr_obs_key == obs_key_ac &&
       𝓂.caches.valid_for.covariance_third_order_autocorr_periods == ac_periods
        return cached_covar_ac, μʸ₂, cached_autocorr, SS_and_pars, true
    end

    # Expand compressed 𝐒₂_raw to full for moments computation
    𝐒₂ = (sparse(𝐒₂_raw) * 𝓂.constants.second_order.𝐔₂)::SparseMatrixCSC{T, Int}  # was: dense_to_sparse

    ensure_moments_constants!(𝓂.constants)
    so = 𝓂.constants.second_order
    to = 𝓂.constants.third_order

    ∇₃ = calculate_third_order_derivatives(parameters, SS_and_pars, 𝓂.caches, 𝓂.functions.third_order_derivatives, 𝓂.workspaces)# * 𝓂.constants.third_order.𝐔∇₃

    𝐒₃, solved3 = calculate_third_order_solution(∇₁, ∇₂, ∇₃, 𝐒₁, 𝐒₂_raw, 
                                                𝓂.constants,
                                                𝓂.workspaces,
                                                𝓂.caches;
                                                initial_guess = 𝓂.caches.third_order_solution,
                                                opts = opts, parameter_values = parameters)

    update_perturbation_counter!(𝓂.counters, solved3, order = 3)

    if !solved3
        return zeros(T,0,0), zeros(T,0), zeros(T,0,0), zeros(T,0), false
    end

    𝐒₃ *= 𝓂.constants.third_order.𝐔₃

    𝐒₃ = sparse(𝐒₃) # ensure stable sparse type
    
    orders = determine_efficient_order(𝐒₁, 𝐒₂, 𝐒₃, 𝓂.constants, observables, covariance = covariance, tol = opts.tol.third_order.dependencies_tol)

    nᵉ = 𝓂.constants.post_model_macro.nExo

    kron_e_e = so.kron_e_e
    kron_v_v = so.kron_v_v
    kron_e_v = to.kron_e_v
    e_in_s⁺ = so.e_in_s⁺
    v_in_s⁺ = so.v_in_s⁺

    # precalc second order
    ## covariance
    e⁴ = so.e4

    # precalc third order
    e⁶ = to.e6

    # cached reshaped matrices and vec(I)
    vec_Iₑ = so.vec_Iₑ
    e4_nᵉ²_nᵉ² = so.e4_nᵉ²_nᵉ²
    e4_nᵉ_nᵉ³ = so.e4_nᵉ_nᵉ³
    e4_minus_vecIₑ_outer = so.e4_minus_vecIₑ_outer
    e6_nᵉ³_nᵉ³ = to.e6_nᵉ³_nᵉ³

    # Expand compressed Σᶻ₂ (block 3 is vech-compressed) back to full form for third-order indexing
    nˢ_full = 𝓂.constants.post_model_macro.nPast_not_future_and_mixed
    sub_idx_full = ensure_moments_substate_indices!(𝓂, nˢ_full)
    D₂ˢ_full = sub_idx_full.D₂ˢ
    n₂ˢ_full = size(D₂ˢ_full, 2)
    E₂_exp = [sparse(ℒ.I, 2*nˢ_full, 2*nˢ_full)  spzeros(2*nˢ_full, n₂ˢ_full)
              spzeros(nˢ_full^2, 2*nˢ_full)        D₂ˢ_full]
    Σᶻ₂ = E₂_exp * Σᶻ₂ * E₂_exp'

    Σʸ₃ = zeros(T, size(Σʸ₂))

    autocorr = zeros(T, size(Σʸ₂,1), length(autocorrelation_periods))

    solved_lyapunov = true

    # Threads.@threads for ords in orders 
    for ords in orders 
        variance_observable, dependencies_all_vars = ords

        sort!(variance_observable)

        sort!(dependencies_all_vars)

        dependencies = intersect(𝓂.constants.post_model_macro.past_not_future_and_mixed, dependencies_all_vars)

        obs_in_y = indexin(variance_observable, 𝓂.constants.post_model_macro.var)

        dependencies_in_states_idx = indexin(dependencies, 𝓂.constants.post_model_macro.past_not_future_and_mixed)

        dependencies_in_var_idx = Int.(indexin(dependencies, 𝓂.constants.post_model_macro.var))

        nˢ = length(dependencies)

        iˢ = dependencies_in_var_idx

        Σ̂ᶻ₁ = Σʸ₁[iˢ, iˢ]

        dependencies_extended_idx = vcat(dependencies_in_states_idx, 
                dependencies_in_states_idx .+ 𝓂.constants.post_model_macro.nPast_not_future_and_mixed, 
                findall(ℒ.kron(𝓂.constants.post_model_macro.past_not_future_and_mixed .∈ (intersect(𝓂.constants.post_model_macro.past_not_future_and_mixed,dependencies),), 𝓂.constants.post_model_macro.past_not_future_and_mixed .∈ (intersect(𝓂.constants.post_model_macro.past_not_future_and_mixed,dependencies),))) .+ 2*𝓂.constants.post_model_macro.nPast_not_future_and_mixed)
        
        Σ̂ᶻ₂ = Σᶻ₂[dependencies_extended_idx, dependencies_extended_idx]
        
        Δ̂μˢ₂ = Δμˢ₂[dependencies_in_states_idx]

        s_in_s⁺ = BitVector(vcat(𝓂.constants.post_model_macro.past_not_future_and_mixed .∈ (dependencies,), zeros(Bool, nᵉ + 1)))

        substate_indices = ensure_moments_substate_indices!(𝓂, nˢ)
        I_plus_s_s = substate_indices.I_plus_s_s
        e_es = substate_indices.e_es
        e_ss = substate_indices.e_ss
        ss_s = substate_indices.ss_s
        s_s = substate_indices.s_s
        D₂ˢ = substate_indices.D₂ˢ
        L₂ˢ = substate_indices.L₂ˢ
        D₃ˢ = substate_indices.D₃ˢ
        L₃ˢ = substate_indices.L₃ˢ
        n₂ˢ = size(D₂ˢ, 2)
        n₃ˢ = size(D₃ˢ, 2)

        # first order
        s_to_y₁ = 𝐒₁[obs_in_y,:][:,dependencies_in_states_idx]
        e_to_y₁ = 𝐒₁[obs_in_y,:][:, (𝓂.constants.post_model_macro.nPast_not_future_and_mixed + 1):end]
        
        s_to_s₁ = 𝐒₁[iˢ, dependencies_in_states_idx]
        e_to_s₁ = 𝐒₁[iˢ, (𝓂.constants.post_model_macro.nPast_not_future_and_mixed + 1):end]

        # second order
        dep_kron = ensure_moments_dependency_kron_indices!(𝓂, dependencies, s_in_s⁺)
        kron_s_s = dep_kron.kron_s_s
        kron_s_e = dep_kron.kron_s_e

        s_s_to_y₂ = 𝐒₂[obs_in_y,:][:, kron_s_s]
        e_e_to_y₂ = 𝐒₂[obs_in_y,:][:, kron_e_e]
        s_e_to_y₂ = 𝐒₂[obs_in_y,:][:, kron_s_e]

        s_s_to_s₂ = 𝐒₂[iˢ, kron_s_s] |> collect
        e_e_to_s₂ = 𝐒₂[iˢ, kron_e_e]
        v_v_to_s₂ = 𝐒₂[iˢ, kron_v_v] |> collect
        s_e_to_s₂ = 𝐒₂[iˢ, kron_s_e]

        s_to_s₁_by_s_to_s₁ = ℒ.kron(s_to_s₁, s_to_s₁) |> collect
        e_to_s₁_by_e_to_s₁ = ℒ.kron(e_to_s₁, e_to_s₁)
        s_to_s₁_by_e_to_s₁ = ℒ.kron(s_to_s₁, e_to_s₁)
        s_to_s₁_by_s_to_s₁_c = L₂ˢ * s_to_s₁_by_s_to_s₁ * D₂ˢ

        # third order
        kron_s_v = dep_kron.kron_s_v

        𝐒₃_y = 𝐒₃[obs_in_y, :]
        𝐒₃_s = 𝐒₃[iˢ, :]

        s_s_s_to_y₃ = 𝐒₃_y[:, ℒ.kron(kron_s_s, s_in_s⁺)]
        s_s_e_to_y₃ = 𝐒₃_y[:, ℒ.kron(kron_s_s, e_in_s⁺)]
        s_e_e_to_y₃ = 𝐒₃_y[:, ℒ.kron(kron_s_e, e_in_s⁺)]
        e_e_e_to_y₃ = 𝐒₃_y[:, ℒ.kron(kron_e_e, e_in_s⁺)]
        s_v_v_to_y₃ = 𝐒₃_y[:, ℒ.kron(kron_s_v, v_in_s⁺)]
        e_v_v_to_y₃ = 𝐒₃_y[:, ℒ.kron(kron_e_v, v_in_s⁺)]

        s_s_s_to_s₃ = 𝐒₃_s[:, ℒ.kron(kron_s_s, s_in_s⁺)]
        s_s_e_to_s₃ = 𝐒₃_s[:, ℒ.kron(kron_s_s, e_in_s⁺)]
        s_e_e_to_s₃ = 𝐒₃_s[:, ℒ.kron(kron_s_e, e_in_s⁺)]
        e_e_e_to_s₃ = 𝐒₃_s[:, ℒ.kron(kron_e_e, e_in_s⁺)]
        s_v_v_to_s₃ = 𝐒₃_s[:, ℒ.kron(kron_s_v, v_in_s⁺)]
        e_v_v_to_s₃ = 𝐒₃_s[:, ℒ.kron(kron_e_v, v_in_s⁺)]

        # Set up pruned state transition sub-blocks
        N_upper = 2 * nˢ + n₂ˢ
        N_lower = nˢ + nˢ^2 + n₃ˢ

        A_UU = [s_to_s₁                spzeros(nˢ, nˢ + n₂ˢ)
                spzeros(nˢ, nˢ) s_to_s₁   s_s_to_s₂ / 2 * D₂ˢ
                spzeros(n₂ˢ, 2 * nˢ)               s_to_s₁_by_s_to_s₁_c]

        A_LU = [s_v_v_to_s₃ / 2                    spzeros(nˢ, nˢ + n₂ˢ)
                ℒ.kron(s_to_s₁,v_v_to_s₂ / 2)    spzeros(nˢ^2, nˢ + n₂ˢ)
                spzeros(n₃ˢ, 2 * nˢ + n₂ˢ)]

        A_LL = [s_to_s₁           s_s_to_s₂             s_s_s_to_s₃ / 6 * D₃ˢ
                spzeros(nˢ^2, nˢ) s_to_s₁_by_s_to_s₁  ℒ.kron(s_to_s₁,s_s_to_s₂ / 2) * D₃ˢ
                spzeros(n₃ˢ, nˢ + nˢ^2)               eliminated_kron(L₃ˢ, s_to_s₁, s_to_s₁_by_s_to_s₁) * D₃ˢ]

        ê_to_ŝ₃ = [ e_to_s₁   spzeros(nˢ,nᵉ^2 + 2*nᵉ * nˢ + nᵉ * nˢ^2 + nᵉ^2 * nˢ + nᵉ^3)
                                            spzeros(nˢ,nᵉ)  e_e_to_s₂ / 2   s_e_to_s₂   spzeros(nˢ,nᵉ * nˢ + nᵉ * nˢ^2 + nᵉ^2 * nˢ + nᵉ^3)
                                            spzeros(n₂ˢ,nᵉ)  L₂ˢ * e_to_s₁_by_e_to_s₁  L₂ˢ * I_plus_s_s * s_to_s₁_by_e_to_s₁  spzeros(n₂ˢ, nᵉ * nˢ + nᵉ * nˢ^2 + nᵉ^2 * nˢ + nᵉ^3)
                                            e_v_v_to_s₃ / 2    spzeros(nˢ,nᵉ^2 + nᵉ * nˢ)  s_e_to_s₂    s_s_e_to_s₃ / 2    s_e_e_to_s₃ / 2    e_e_e_to_s₃ / 6
                                            ℒ.kron(e_to_s₁, v_v_to_s₂ / 2)    spzeros(nˢ^2, nᵉ^2 + nᵉ * nˢ)      s_s * s_to_s₁_by_e_to_s₁    ℒ.kron(s_to_s₁, s_e_to_s₂) + s_s * ℒ.kron(s_s_to_s₂ / 2, e_to_s₁)  ℒ.kron(s_to_s₁, e_e_to_s₂ / 2) + s_s * ℒ.kron(s_e_to_s₂, e_to_s₁)  ℒ.kron(e_to_s₁, e_e_to_s₂ / 2)
                                            spzeros(n₃ˢ, nᵉ + nᵉ^2 + 2*nᵉ * nˢ) (eliminated_kron(L₃ˢ, s_to_s₁_by_s_to_s₁, e_to_s₁) + eliminated_kron(L₃ˢ, s_to_s₁, s_s * s_to_s₁_by_e_to_s₁) + eliminated_kron(L₃ˢ, e_to_s₁, s_to_s₁_by_s_to_s₁) * e_ss)   (eliminated_kron(L₃ˢ, s_to_s₁_by_e_to_s₁, e_to_s₁) + eliminated_kron(L₃ˢ, e_to_s₁, s_to_s₁_by_e_to_s₁) * e_es + eliminated_kron(L₃ˢ, e_to_s₁, s_s * s_to_s₁_by_e_to_s₁) * e_es)  eliminated_kron(L₃ˢ, e_to_s₁, e_to_s₁_by_e_to_s₁)]

        ŝ_to_y₃ = [s_to_y₁ + s_v_v_to_y₃ / 2  s_to_y₁  s_s_to_y₂ / 2 * D₂ˢ   s_to_y₁    s_s_to_y₂     s_s_s_to_y₃ / 6 * D₃ˢ]

        ê_to_y₃ = [e_to_y₁ + e_v_v_to_y₃ / 2  e_e_to_y₂ / 2  s_e_to_y₂   s_e_to_y₂     s_s_e_to_y₃ / 2    s_e_e_to_y₃ / 2    e_e_e_to_y₃ / 6]

        μˢ₃δμˢ₁ = reshape((ℒ.I(size(s_to_s₁_by_s_to_s₁, 1)) - s_to_s₁_by_s_to_s₁) \ vec( 
                                    (s_s_to_s₂  * reshape(ss_s * vec(Σ̂ᶻ₂[2 * nˢ + 1 : end, nˢ + 1:2*nˢ] + vec(Σ̂ᶻ₁) * Δ̂μˢ₂'),nˢ^2, nˢ) +
                                    s_s_s_to_s₃ * reshape(Σ̂ᶻ₂[2 * nˢ + 1 : end , 2 * nˢ + 1 : end] + vec(Σ̂ᶻ₁) * vec(Σ̂ᶻ₁)', nˢ^3, nˢ) / 6 +
                                    s_e_e_to_s₃ * ℒ.kron(Σ̂ᶻ₁, vec_Iₑ) / 2 +
                                    s_v_v_to_s₃ * Σ̂ᶻ₁ / 2) * s_to_s₁' +
                                    (s_e_to_s₂  * ℒ.kron(Δ̂μˢ₂,ℒ.I(nᵉ)) +
                                    e_e_e_to_s₃ * e4_nᵉ_nᵉ³' / 6 +
                                    s_s_e_to_s₃ * ℒ.kron(vec(Σ̂ᶻ₁), ℒ.I(nᵉ)) / 2 +
                                    e_v_v_to_s₃ * ℒ.I(nᵉ) / 2) * e_to_s₁'
                                    ), nˢ, nˢ)

        Γ₃ = [ ℒ.I(nᵉ)             spzeros(nᵉ, nᵉ^2 + nᵉ * nˢ)    ℒ.kron(Δ̂μˢ₂', ℒ.I(nᵉ))  ℒ.kron(vec(Σ̂ᶻ₁)', ℒ.I(nᵉ)) spzeros(nᵉ, nˢ * nᵉ^2)    e4_nᵉ_nᵉ³
                spzeros(nᵉ^2, nᵉ)    e4_minus_vecIₑ_outer     spzeros(nᵉ^2, 2*nˢ*nᵉ + nˢ^2*nᵉ + nˢ*nᵉ^2 + nᵉ^3)
                spzeros(nˢ * nᵉ, nᵉ + nᵉ^2)    ℒ.kron(Σ̂ᶻ₁, ℒ.I(nᵉ))   spzeros(nˢ * nᵉ, nˢ*nᵉ + nˢ^2*nᵉ + nˢ*nᵉ^2 + nᵉ^3)
                ℒ.kron(Δ̂μˢ₂,ℒ.I(nᵉ))    spzeros(nᵉ * nˢ, nᵉ^2 + nᵉ * nˢ)    ℒ.kron(Σ̂ᶻ₂[nˢ + 1:2*nˢ,nˢ + 1:2*nˢ] + Δ̂μˢ₂ * Δ̂μˢ₂',ℒ.I(nᵉ)) ℒ.kron(Σ̂ᶻ₂[nˢ + 1:2*nˢ,2 * nˢ + 1 : end] + Δ̂μˢ₂ * vec(Σ̂ᶻ₁)',ℒ.I(nᵉ))   spzeros(nᵉ * nˢ, nˢ * nᵉ^2) ℒ.kron(Δ̂μˢ₂, e4_nᵉ_nᵉ³)
                ℒ.kron(vec(Σ̂ᶻ₁), ℒ.I(nᵉ))  spzeros(nᵉ * nˢ^2, nᵉ^2 + nᵉ * nˢ)    ℒ.kron(Σ̂ᶻ₂[2 * nˢ + 1 : end, nˢ + 1:2*nˢ] + vec(Σ̂ᶻ₁) * Δ̂μˢ₂', ℒ.I(nᵉ))  ℒ.kron(Σ̂ᶻ₂[2 * nˢ + 1 : end, 2 * nˢ + 1 : end] + vec(Σ̂ᶻ₁) * vec(Σ̂ᶻ₁)', ℒ.I(nᵉ))   spzeros(nᵉ * nˢ^2, nˢ * nᵉ^2)  ℒ.kron(vec(Σ̂ᶻ₁), e4_nᵉ_nᵉ³)
                spzeros(nˢ*nᵉ^2, nᵉ + nᵉ^2 + 2*nᵉ * nˢ + nˢ^2*nᵉ)   ℒ.kron(Σ̂ᶻ₁, e4_nᵉ²_nᵉ²)    spzeros(nˢ*nᵉ^2,nᵉ^3)
                e4_nᵉ_nᵉ³'  spzeros(nᵉ^3, nᵉ^2 + nᵉ * nˢ)    ℒ.kron(Δ̂μˢ₂', e4_nᵉ_nᵉ³')     ℒ.kron(vec(Σ̂ᶻ₁)', e4_nᵉ_nᵉ³')  spzeros(nᵉ^3, nˢ*nᵉ^2)     e6_nᵉ³_nᵉ³]


        Eᴸᶻ = [ spzeros(nᵉ + nᵉ^2 + 2*nᵉ*nˢ + nᵉ*nˢ^2, 3*nˢ + n₂ˢ + nˢ^2 + n₃ˢ)
                ℒ.kron(Σ̂ᶻ₁,vec_Iₑ)   spzeros(nˢ*nᵉ^2, nˢ + n₂ˢ)  ℒ.kron(μˢ₃δμˢ₁',vec_Iₑ)    ℒ.kron(reshape(ss_s * vec(Σ̂ᶻ₂[nˢ + 1:2*nˢ,2 * nˢ + 1 : end] + Δ̂μˢ₂ * vec(Σ̂ᶻ₁)'), nˢ, nˢ^2), vec_Iₑ)  ℒ.kron(reshape(Σ̂ᶻ₂[2 * nˢ + 1 : end, 2 * nˢ + 1 : end] + vec(Σ̂ᶻ₁) * vec(Σ̂ᶻ₁)', nˢ, nˢ^3) * L₃ˢ', vec_Iₑ)
                spzeros(nᵉ^3, 3*nˢ + n₂ˢ + nˢ^2 + n₃ˢ)]
        
        droptol!(A_UU, eps())
        droptol!(A_LU, eps())
        droptol!(A_LL, eps())
        droptol!(ê_to_ŝ₃, eps())
        droptol!(Eᴸᶻ, eps())
        droptol!(Γ₃, eps())

        # Third-order Lyapunov solve
        if third_order_block_lyapunov_method
            # Block-triangular: reuse second-order covariance
            E₂_comp = [sparse(ℒ.I, 2*nˢ, 2*nˢ)  spzeros(2*nˢ, nˢ^2)
                        spzeros(n₂ˢ, 2*nˢ)       L₂ˢ]
            Σ̂ᶻ₂_compressed = E₂_comp * Σ̂ᶻ₂ * E₂_comp'

            # Compute C sub-blocks directly (avoid building full N×N matrix)
            ê_U = ê_to_ŝ₃[1:N_upper, :]
            ê_L = ê_to_ŝ₃[(N_upper+1):end, :]
            E_cU = Eᴸᶻ[:, 1:N_upper]
            E_cL = Eᴸᶻ[:, (N_upper+1):end]

            Q = E_cU * A_LU' + E_cL * A_LL'
            R = E_cU * A_UU'
            C_LU = ê_L * (Γ₃ * ê_U' + R) + Q' * ê_U'
            eQ = ê_L * Q
            C_LL = sparse_ABAt(ê_L, Γ₃) + eQ + eQ'
            droptol!(C_LU, eps())
            droptol!(C_LL, eps())

            Σᶻ₃, info = solve_block_triangular_lyapunov(float64_matrix_if(T, A_UU), float64_matrix_if(T, A_LU), float64_matrix_if(T, A_LL),
                                                          float64_matrix_if(T, C_LU), float64_matrix_if(T, C_LL),
                                                          float64_matrix_if(T, Σ̂ᶻ₂_compressed),
                                                          𝓂.workspaces, opts,
                                                          n₃ˢ = n₃ˢ)

            # Assemble full ŝ_to_ŝ₃ (needed for autocorrelation)
            ŝ_to_ŝ₃ = [A_UU spzeros(N_upper, N_lower); A_LU A_LL]
        else
            ŝ_to_ŝ₃ = [A_UU spzeros(N_upper, N_lower); A_LU A_LL]

            info = false
            Σᶻ₃ = zeros(T, 0, 0)   # placeholder, overwritten whenever `info` is false
            if PRUNED_THIRD_ORDER_STRUCTURED_COVARIANCE[]
                Σᶻ₃, info = solve_pruned_third_order_covariance_structured(float64_matrix_if(T, ŝ_to_ŝ₃), ê_to_ŝ₃, Γ₃, Eᴸᶻ,
                                        s_to_s₁, Σ̂ᶻ₁, Σ̂ᶻ₂, nˢ, D₂ˢ, L₂ˢ, D₃ˢ, L₃ˢ,
                                        𝓂.workspaces, opts,
                                        has_unit_roots = 𝓂.caches.has_unit_roots)
            end

            if !info
                A = ê_to_ŝ₃ * Eᴸᶻ * ŝ_to_ŝ₃'
                droptol!(A, eps())

                C = sparse_ABAt(ê_to_ŝ₃, Γ₃) + A + A'
                droptol!(C, eps())

                lyap_ws_3rd = ensure_lyapunov_workspace!(𝓂.workspaces, size(ŝ_to_ŝ₃, 1), :third_order)
                Σᶻ₃, info = solve_lyapunov_equation(float64_matrix_if(T, ŝ_to_ŝ₃), float64_matrix_if(T, C), lyap_ws_3rd,
                                            lyapunov_algorithm = opts.lyapunov_algorithm,
                                            tol = opts.tol.third_order.lyapunov,
                                            verbose = opts.verbose,
                                            has_unit_roots = 𝓂.caches.has_unit_roots)
            end
        end

        if !info
            return zeros(T,0,0), zeros(T,0), zeros(T,0,0), zeros(T,0), false
        end

        solved_lyapunov = solved_lyapunov && info

        Σʸ₃tmp = ŝ_to_y₃ * Σᶻ₃ * ŝ_to_y₃' + sparse_ABAt(ê_to_y₃, Γ₃) + ê_to_y₃ * Eᴸᶻ * ŝ_to_y₃' + ŝ_to_y₃ * Eᴸᶻ' * ê_to_y₃'

        for obs in variance_observable
            Σʸ₃[indexin([obs], 𝓂.constants.post_model_macro.var), indexin(variance_observable, 𝓂.constants.post_model_macro.var)] = Σʸ₃tmp[indexin([obs], variance_observable), :]
        end

        autocorr_tmp = ŝ_to_ŝ₃ * Eᴸᶻ' * ê_to_y₃' + ê_to_ŝ₃ * Γ₃ * ê_to_y₃'

        s_to_s₁ⁱ = zero(s_to_s₁)
        s_to_s₁ⁱ += ℒ.diagm(ones(nˢ))

        ŝ_to_ŝ₃ⁱ = zero(ŝ_to_ŝ₃)
        ŝ_to_ŝ₃ⁱ += ℒ.diagm(ones(size(Σᶻ₃,1)))

        Σᶻ₃ⁱ = Σᶻ₃

        for i in autocorrelation_periods
            Σᶻ₃ⁱ .= ŝ_to_ŝ₃ * Σᶻ₃ⁱ + ê_to_ŝ₃ * Eᴸᶻ
            s_to_s₁ⁱ *= s_to_s₁

            Eᴸᶻ = [ spzeros(nᵉ + nᵉ^2 + 2*nᵉ*nˢ + nᵉ*nˢ^2, 3*nˢ + n₂ˢ + nˢ^2 + n₃ˢ)
            ℒ.kron(s_to_s₁ⁱ * Σ̂ᶻ₁,vec_Iₑ)   spzeros(nˢ*nᵉ^2, nˢ + n₂ˢ)  ℒ.kron(s_to_s₁ⁱ * μˢ₃δμˢ₁',vec_Iₑ)    ℒ.kron(s_to_s₁ⁱ * reshape(ss_s * vec(Σ̂ᶻ₂[nˢ + 1:2*nˢ,2 * nˢ + 1 : end] + Δ̂μˢ₂ * vec(Σ̂ᶻ₁)'), nˢ, nˢ^2), vec_Iₑ)  ℒ.kron(s_to_s₁ⁱ * reshape(Σ̂ᶻ₂[2 * nˢ + 1 : end, 2 * nˢ + 1 : end] + vec(Σ̂ᶻ₁) * vec(Σ̂ᶻ₁)', nˢ, nˢ^3) * L₃ˢ', vec_Iₑ)
            spzeros(nᵉ^3, 3*nˢ + n₂ˢ + nˢ^2 + n₃ˢ)]

            for obs in variance_observable
                autocorr[indexin([obs], 𝓂.constants.post_model_macro.var), i] .= ℒ.diag(ŝ_to_y₃ * Σᶻ₃ⁱ * ŝ_to_y₃' + ŝ_to_y₃ * ŝ_to_ŝ₃ⁱ * autocorr_tmp + ê_to_y₃ * Eᴸᶻ * ŝ_to_y₃')[indexin([obs], variance_observable)] ./ max.(ℒ.diag(Σʸ₃tmp), eps(Float64))[indexin([obs], variance_observable)]

                autocorr[indexin([obs], 𝓂.constants.post_model_macro.var), i][ℒ.diag(Σʸ₃tmp)[indexin([obs], variance_observable)] .< opts.tol.third_order.lyapunov.acceptance_tol] .= 0
            end

            ŝ_to_ŝ₃ⁱ *= ŝ_to_ŝ₃
        end

    end

    # Compute obs_key for cache storage
    nVars_autocorr = 𝓂.constants.post_model_macro.nVars
    obs_key_autocorr = if observables == :full_covar
        collect(1:nVars_autocorr)
    else
        obs_idx = parse_variables_input_to_index(observables, 𝓂.constants) |> sort
        if covariance == Symbol[]
            collect(obs_idx)
        else
            covar_idx = parse_variables_input_to_index(covariance, 𝓂.constants) |> sort
            sort(union(obs_idx, covar_idx))
        end
    end

    # Cache the 3rd-order covariance for reuse (also benefits calculate_third_order_moments)
    all_solved = solved && solved3 && solved_lyapunov
    if T === Float64 && all_solved
        if size(𝓂.caches.covariance_third_order) != size(Σʸ₃)
            𝓂.caches.covariance_third_order = Matrix{Float64}(undef, size(Σʸ₃)...)
        end
        copyto!(𝓂.caches.covariance_third_order, Σʸ₃)
        𝓂.caches.valid_for.covariance_third_order = Float64.(parameters)
        𝓂.caches.valid_for.covariance_third_order_obs_key = obs_key_autocorr

        # Cache autocorrelation
        if size(𝓂.caches.covariance_third_order_autocorr) != size(autocorr)
            𝓂.caches.covariance_third_order_autocorr = Matrix{Float64}(undef, size(autocorr)...)
        end
        copyto!(𝓂.caches.covariance_third_order_autocorr, autocorr)
        𝓂.caches.valid_for.covariance_third_order_autocorr = Float64.(parameters)
        𝓂.caches.valid_for.covariance_third_order_autocorr_obs_key = obs_key_autocorr
        𝓂.caches.valid_for.covariance_third_order_autocorr_periods = collect(Int, autocorrelation_periods)
    end

    return Σʸ₃, μʸ₂, autocorr, SS_and_pars, all_solved
end

function calculate_third_order_moments(parameters::Vector{T}, 
                                            observables::Union{Symbol_input,String_input},
                                            𝓂::ℳ;
                                            covariance::Union{Symbol_input,String_input} = Symbol[],
                                            third_order_block_lyapunov_method::Bool = false,
                                            opts::CalculationOptions = merge_calculation_options())::Tuple{Matrix{T}, Vector{T}, Vector{T}, Bool} where T <: Real
    second_order_moments = calculate_second_order_moments_with_covariance(parameters, 𝓂; opts = opts)

    Σʸ₂, Σᶻ₂, μʸ₂, Δμˢ₂, autocorr_tmp, ŝ_to_ŝ₂, ŝ_to_y₂, Σʸ₁, Σᶻ₁, SS_and_pars, 𝐒₁, ∇₁, 𝐒₂_raw, ∇₂, solved = second_order_moments

    if !solved
        nVars = 𝓂.constants.post_model_macro.nVars
        return fill(T(NaN), nVars, nVars), fill(T(NaN), nVars), fill(T(NaN), nVars), false
    end

    # Check 3rd-order covariance cache: if valid for current parameters AND same observables/covariance, skip
    nVars_check = 𝓂.constants.post_model_macro.nVars
    obs_key = if observables == :full_covar
        collect(1:nVars_check)
    else
        obs_idx = parse_variables_input_to_index(observables, 𝓂.constants) |> sort
        if covariance == Symbol[]
            collect(obs_idx)
        else
            covar_idx = parse_variables_input_to_index(covariance, 𝓂.constants) |> sort
            sort(union(obs_idx, covar_idx))
        end
    end
    cached_covar_3rd = 𝓂.caches.covariance_third_order
    if T === Float64 && !isempty(parameters) &&
       cache_valid_for_parameters(𝓂.caches.valid_for.covariance_third_order, parameters) &&
       !isempty(cached_covar_3rd) && size(cached_covar_3rd) == (nVars_check, nVars_check) &&
       𝓂.caches.valid_for.covariance_third_order_obs_key == obs_key
        return cached_covar_3rd, μʸ₂, SS_and_pars, true
    end

    # Expand compressed 𝐒₂_raw to full for moments computation
    𝐒₂ = (sparse(𝐒₂_raw) * 𝓂.constants.second_order.𝐔₂)::SparseMatrixCSC{T, Int}  # was: dense_to_sparse

    ensure_moments_constants!(𝓂.constants)
    so = 𝓂.constants.second_order
    to = 𝓂.constants.third_order

    ∇₃ = calculate_third_order_derivatives(parameters, SS_and_pars, 𝓂.caches, 𝓂.functions.third_order_derivatives, 𝓂.workspaces)# * 𝓂.constants.third_order.𝐔∇₃

    𝐒₃, solved3 = calculate_third_order_solution(∇₁, ∇₂, ∇₃, 𝐒₁, 𝐒₂_raw, 
                                                𝓂.constants,
                                                𝓂.workspaces,
                                                𝓂.caches;
                                                initial_guess = 𝓂.caches.third_order_solution,
                                                opts = opts, parameter_values = parameters)

    update_perturbation_counter!(𝓂.counters, solved3, order = 3)
    
    if !solved3
        nVars = 𝓂.constants.post_model_macro.nVars
        return fill(T(NaN), nVars, nVars), fill(T(NaN), nVars), fill(T(NaN), nVars), false
    end

    𝐒₃ *= 𝓂.constants.third_order.𝐔₃

    𝐒₃ = sparse(𝐒₃) # ensure stable sparse type
    
    orders = determine_efficient_order(𝐒₁, 𝐒₂, 𝐒₃, 𝓂.constants, observables, covariance = covariance, tol = opts.tol.third_order.dependencies_tol)

    nᵉ = 𝓂.constants.post_model_macro.nExo

    kron_e_e = so.kron_e_e
    kron_v_v = so.kron_v_v
    kron_e_v = to.kron_e_v
    e_in_s⁺ = so.e_in_s⁺
    v_in_s⁺ = so.v_in_s⁺

    # precalc second order
    ## covariance
    e⁴ = so.e4

    # precalc third order
    e⁶ = to.e6

    # cached reshaped matrices and vec(I)
    vec_Iₑ = so.vec_Iₑ
    e4_nᵉ²_nᵉ² = so.e4_nᵉ²_nᵉ²
    e4_nᵉ_nᵉ³ = so.e4_nᵉ_nᵉ³
    e4_minus_vecIₑ_outer = so.e4_minus_vecIₑ_outer
    e6_nᵉ³_nᵉ³ = to.e6_nᵉ³_nᵉ³

    # Expand compressed Σᶻ₂ (block 3 is vech-compressed) back to full form for third-order indexing
    nˢ_full = 𝓂.constants.post_model_macro.nPast_not_future_and_mixed
    sub_idx_full = ensure_moments_substate_indices!(𝓂, nˢ_full)
    D₂ˢ_full = sub_idx_full.D₂ˢ
    n₂ˢ_full = size(D₂ˢ_full, 2)
    E₂_exp = [sparse(ℒ.I, 2*nˢ_full, 2*nˢ_full)  spzeros(2*nˢ_full, n₂ˢ_full)
              spzeros(nˢ_full^2, 2*nˢ_full)        D₂ˢ_full]
    Σᶻ₂ = E₂_exp * Σᶻ₂ * E₂_exp'

    Σʸ₃ = zeros(T, size(Σʸ₂))

    solved_lyapunov = true

    # Threads.@threads for ords in orders 
    for ords in orders 
        variance_observable, dependencies_all_vars = ords

        sort!(variance_observable)

        sort!(dependencies_all_vars)

        dependencies = intersect(𝓂.constants.post_model_macro.past_not_future_and_mixed, dependencies_all_vars)

        obs_in_y = indexin(variance_observable, 𝓂.constants.post_model_macro.var)

        dependencies_in_states_idx = indexin(dependencies, 𝓂.constants.post_model_macro.past_not_future_and_mixed)

        dependencies_in_var_idx = Int.(indexin(dependencies, 𝓂.constants.post_model_macro.var))

        nˢ = length(dependencies)

        iˢ = dependencies_in_var_idx

        Σ̂ᶻ₁ = Σʸ₁[iˢ, iˢ]

        dependencies_extended_idx = vcat(dependencies_in_states_idx, 
                dependencies_in_states_idx .+ 𝓂.constants.post_model_macro.nPast_not_future_and_mixed, 
                findall(ℒ.kron(𝓂.constants.post_model_macro.past_not_future_and_mixed .∈ (intersect(𝓂.constants.post_model_macro.past_not_future_and_mixed,dependencies),), 𝓂.constants.post_model_macro.past_not_future_and_mixed .∈ (intersect(𝓂.constants.post_model_macro.past_not_future_and_mixed,dependencies),))) .+ 2*𝓂.constants.post_model_macro.nPast_not_future_and_mixed)
        
        Σ̂ᶻ₂ = Σᶻ₂[dependencies_extended_idx, dependencies_extended_idx]
        
        Δ̂μˢ₂ = Δμˢ₂[dependencies_in_states_idx]

        s_in_s⁺ = BitVector(vcat(𝓂.constants.post_model_macro.past_not_future_and_mixed .∈ (dependencies,), zeros(Bool, nᵉ + 1)))

        substate_indices = ensure_moments_substate_indices!(𝓂, nˢ)
        I_plus_s_s = substate_indices.I_plus_s_s
        e_es = substate_indices.e_es
        e_ss = substate_indices.e_ss
        ss_s = substate_indices.ss_s
        s_s = substate_indices.s_s
        D₂ˢ = substate_indices.D₂ˢ
        L₂ˢ = substate_indices.L₂ˢ
        D₃ˢ = substate_indices.D₃ˢ
        L₃ˢ = substate_indices.L₃ˢ
        n₂ˢ = size(D₂ˢ, 2)
        n₃ˢ = size(D₃ˢ, 2)

        # first order
        s_to_y₁ = 𝐒₁[obs_in_y,:][:,dependencies_in_states_idx]
        e_to_y₁ = 𝐒₁[obs_in_y,:][:, (𝓂.constants.post_model_macro.nPast_not_future_and_mixed + 1):end]
        
        s_to_s₁ = 𝐒₁[iˢ, dependencies_in_states_idx]
        e_to_s₁ = 𝐒₁[iˢ, (𝓂.constants.post_model_macro.nPast_not_future_and_mixed + 1):end]

        # second order
        dep_kron = ensure_moments_dependency_kron_indices!(𝓂, dependencies, s_in_s⁺)
        kron_s_s = dep_kron.kron_s_s
        kron_s_e = dep_kron.kron_s_e

        s_s_to_y₂ = 𝐒₂[obs_in_y,:][:, kron_s_s]
        e_e_to_y₂ = 𝐒₂[obs_in_y,:][:, kron_e_e]
        s_e_to_y₂ = 𝐒₂[obs_in_y,:][:, kron_s_e]

        s_s_to_s₂ = 𝐒₂[iˢ, kron_s_s] |> collect
        e_e_to_s₂ = 𝐒₂[iˢ, kron_e_e]
        v_v_to_s₂ = 𝐒₂[iˢ, kron_v_v] |> collect
        s_e_to_s₂ = 𝐒₂[iˢ, kron_s_e]

        s_to_s₁_by_s_to_s₁ = ℒ.kron(s_to_s₁, s_to_s₁) |> collect
        e_to_s₁_by_e_to_s₁ = ℒ.kron(e_to_s₁, e_to_s₁)
        s_to_s₁_by_e_to_s₁ = ℒ.kron(s_to_s₁, e_to_s₁)
        s_to_s₁_by_s_to_s₁_c = L₂ˢ * s_to_s₁_by_s_to_s₁ * D₂ˢ

        # third order
        kron_s_v = dep_kron.kron_s_v

        𝐒₃_y = 𝐒₃[obs_in_y, :]
        𝐒₃_s = 𝐒₃[iˢ, :]

        s_s_s_to_y₃ = 𝐒₃_y[:, ℒ.kron(kron_s_s, s_in_s⁺)]
        s_s_e_to_y₃ = 𝐒₃_y[:, ℒ.kron(kron_s_s, e_in_s⁺)]
        s_e_e_to_y₃ = 𝐒₃_y[:, ℒ.kron(kron_s_e, e_in_s⁺)]
        e_e_e_to_y₃ = 𝐒₃_y[:, ℒ.kron(kron_e_e, e_in_s⁺)]
        s_v_v_to_y₃ = 𝐒₃_y[:, ℒ.kron(kron_s_v, v_in_s⁺)]
        e_v_v_to_y₃ = 𝐒₃_y[:, ℒ.kron(kron_e_v, v_in_s⁺)]

        s_s_s_to_s₃ = 𝐒₃_s[:, ℒ.kron(kron_s_s, s_in_s⁺)]
        s_s_e_to_s₃ = 𝐒₃_s[:, ℒ.kron(kron_s_s, e_in_s⁺)]
        s_e_e_to_s₃ = 𝐒₃_s[:, ℒ.kron(kron_s_e, e_in_s⁺)]
        e_e_e_to_s₃ = 𝐒₃_s[:, ℒ.kron(kron_e_e, e_in_s⁺)]
        s_v_v_to_s₃ = 𝐒₃_s[:, ℒ.kron(kron_s_v, v_in_s⁺)]
        e_v_v_to_s₃ = 𝐒₃_s[:, ℒ.kron(kron_e_v, v_in_s⁺)]

        # Set up pruned state transition sub-blocks
        N_upper = 2 * nˢ + n₂ˢ
        N_lower = nˢ + nˢ^2 + n₃ˢ

        A_UU = [s_to_s₁                spzeros(nˢ, nˢ + n₂ˢ)
                spzeros(nˢ, nˢ) s_to_s₁   s_s_to_s₂ / 2 * D₂ˢ
                spzeros(n₂ˢ, 2 * nˢ)               s_to_s₁_by_s_to_s₁_c]

        A_LU = [s_v_v_to_s₃ / 2                    spzeros(nˢ, nˢ + n₂ˢ)
                ℒ.kron(s_to_s₁,v_v_to_s₂ / 2)    spzeros(nˢ^2, nˢ + n₂ˢ)
                spzeros(n₃ˢ, 2 * nˢ + n₂ˢ)]

        A_LL = [s_to_s₁           s_s_to_s₂             s_s_s_to_s₃ / 6 * D₃ˢ
                spzeros(nˢ^2, nˢ) s_to_s₁_by_s_to_s₁  ℒ.kron(s_to_s₁,s_s_to_s₂ / 2) * D₃ˢ
                spzeros(n₃ˢ, nˢ + nˢ^2)               eliminated_kron(L₃ˢ, s_to_s₁, s_to_s₁_by_s_to_s₁) * D₃ˢ]

        ê_to_ŝ₃ = [ e_to_s₁   spzeros(nˢ,nᵉ^2 + 2*nᵉ * nˢ + nᵉ * nˢ^2 + nᵉ^2 * nˢ + nᵉ^3)
                                            spzeros(nˢ,nᵉ)  e_e_to_s₂ / 2   s_e_to_s₂   spzeros(nˢ,nᵉ * nˢ + nᵉ * nˢ^2 + nᵉ^2 * nˢ + nᵉ^3)
                                            spzeros(n₂ˢ,nᵉ)  L₂ˢ * e_to_s₁_by_e_to_s₁  L₂ˢ * I_plus_s_s * s_to_s₁_by_e_to_s₁  spzeros(n₂ˢ, nᵉ * nˢ + nᵉ * nˢ^2 + nᵉ^2 * nˢ + nᵉ^3)
                                            e_v_v_to_s₃ / 2    spzeros(nˢ,nᵉ^2 + nᵉ * nˢ)  s_e_to_s₂    s_s_e_to_s₃ / 2    s_e_e_to_s₃ / 2    e_e_e_to_s₃ / 6
                                            ℒ.kron(e_to_s₁, v_v_to_s₂ / 2)    spzeros(nˢ^2, nᵉ^2 + nᵉ * nˢ)      s_s * s_to_s₁_by_e_to_s₁    ℒ.kron(s_to_s₁, s_e_to_s₂) + s_s * ℒ.kron(s_s_to_s₂ / 2, e_to_s₁)  ℒ.kron(s_to_s₁, e_e_to_s₂ / 2) + s_s * ℒ.kron(s_e_to_s₂, e_to_s₁)  ℒ.kron(e_to_s₁, e_e_to_s₂ / 2)
                                            spzeros(n₃ˢ, nᵉ + nᵉ^2 + 2*nᵉ * nˢ) (eliminated_kron(L₃ˢ, s_to_s₁_by_s_to_s₁, e_to_s₁) + eliminated_kron(L₃ˢ, s_to_s₁, s_s * s_to_s₁_by_e_to_s₁) + eliminated_kron(L₃ˢ, e_to_s₁, s_to_s₁_by_s_to_s₁) * e_ss)   (eliminated_kron(L₃ˢ, s_to_s₁_by_e_to_s₁, e_to_s₁) + eliminated_kron(L₃ˢ, e_to_s₁, s_to_s₁_by_e_to_s₁) * e_es + eliminated_kron(L₃ˢ, e_to_s₁, s_s * s_to_s₁_by_e_to_s₁) * e_es)  eliminated_kron(L₃ˢ, e_to_s₁, e_to_s₁_by_e_to_s₁)]

        ŝ_to_y₃ = [s_to_y₁ + s_v_v_to_y₃ / 2  s_to_y₁  s_s_to_y₂ / 2 * D₂ˢ   s_to_y₁    s_s_to_y₂     s_s_s_to_y₃ / 6 * D₃ˢ]

        ê_to_y₃ = [e_to_y₁ + e_v_v_to_y₃ / 2  e_e_to_y₂ / 2  s_e_to_y₂   s_e_to_y₂     s_s_e_to_y₃ / 2    s_e_e_to_y₃ / 2    e_e_e_to_y₃ / 6]

        μˢ₃δμˢ₁ = reshape((ℒ.I(size(s_to_s₁_by_s_to_s₁, 1)) - s_to_s₁_by_s_to_s₁) \ vec( 
                                    (s_s_to_s₂  * reshape(ss_s * vec(Σ̂ᶻ₂[2 * nˢ + 1 : end, nˢ + 1:2*nˢ] + vec(Σ̂ᶻ₁) * Δ̂μˢ₂'),nˢ^2, nˢ) +
                                    s_s_s_to_s₃ * reshape(Σ̂ᶻ₂[2 * nˢ + 1 : end , 2 * nˢ + 1 : end] + vec(Σ̂ᶻ₁) * vec(Σ̂ᶻ₁)', nˢ^3, nˢ) / 6 +
                                    s_e_e_to_s₃ * ℒ.kron(Σ̂ᶻ₁, vec_Iₑ) / 2 +
                                    s_v_v_to_s₃ * Σ̂ᶻ₁ / 2) * s_to_s₁' +
                                    (s_e_to_s₂  * ℒ.kron(Δ̂μˢ₂,ℒ.I(nᵉ)) +
                                    e_e_e_to_s₃ * e4_nᵉ_nᵉ³' / 6 +
                                    s_s_e_to_s₃ * ℒ.kron(vec(Σ̂ᶻ₁), ℒ.I(nᵉ)) / 2 +
                                    e_v_v_to_s₃ * ℒ.I(nᵉ) / 2) * e_to_s₁'
                                    ), nˢ, nˢ)

        Γ₃ = [ ℒ.I(nᵉ)             spzeros(nᵉ, nᵉ^2 + nᵉ * nˢ)    ℒ.kron(Δ̂μˢ₂', ℒ.I(nᵉ))  ℒ.kron(vec(Σ̂ᶻ₁)', ℒ.I(nᵉ)) spzeros(nᵉ, nˢ * nᵉ^2)    e4_nᵉ_nᵉ³
                spzeros(nᵉ^2, nᵉ)    e4_minus_vecIₑ_outer     spzeros(nᵉ^2, 2*nˢ*nᵉ + nˢ^2*nᵉ + nˢ*nᵉ^2 + nᵉ^3)
                spzeros(nˢ * nᵉ, nᵉ + nᵉ^2)    ℒ.kron(Σ̂ᶻ₁, ℒ.I(nᵉ))   spzeros(nˢ * nᵉ, nˢ*nᵉ + nˢ^2*nᵉ + nˢ*nᵉ^2 + nᵉ^3)
                ℒ.kron(Δ̂μˢ₂,ℒ.I(nᵉ))    spzeros(nᵉ * nˢ, nᵉ^2 + nᵉ * nˢ)    ℒ.kron(Σ̂ᶻ₂[nˢ + 1:2*nˢ,nˢ + 1:2*nˢ] + Δ̂μˢ₂ * Δ̂μˢ₂',ℒ.I(nᵉ)) ℒ.kron(Σ̂ᶻ₂[nˢ + 1:2*nˢ,2 * nˢ + 1 : end] + Δ̂μˢ₂ * vec(Σ̂ᶻ₁)',ℒ.I(nᵉ))   spzeros(nᵉ * nˢ, nˢ * nᵉ^2) ℒ.kron(Δ̂μˢ₂, e4_nᵉ_nᵉ³)
                ℒ.kron(vec(Σ̂ᶻ₁), ℒ.I(nᵉ))  spzeros(nᵉ * nˢ^2, nᵉ^2 + nᵉ * nˢ)    ℒ.kron(Σ̂ᶻ₂[2 * nˢ + 1 : end, nˢ + 1:2*nˢ] + vec(Σ̂ᶻ₁) * Δ̂μˢ₂', ℒ.I(nᵉ))  ℒ.kron(Σ̂ᶻ₂[2 * nˢ + 1 : end, 2 * nˢ + 1 : end] + vec(Σ̂ᶻ₁) * vec(Σ̂ᶻ₁)', ℒ.I(nᵉ))   spzeros(nᵉ * nˢ^2, nˢ * nᵉ^2)  ℒ.kron(vec(Σ̂ᶻ₁), e4_nᵉ_nᵉ³)
                spzeros(nˢ*nᵉ^2, nᵉ + nᵉ^2 + 2*nᵉ * nˢ + nˢ^2*nᵉ)   ℒ.kron(Σ̂ᶻ₁, e4_nᵉ²_nᵉ²)    spzeros(nˢ*nᵉ^2,nᵉ^3)
                e4_nᵉ_nᵉ³'  spzeros(nᵉ^3, nᵉ^2 + nᵉ * nˢ)    ℒ.kron(Δ̂μˢ₂', e4_nᵉ_nᵉ³')     ℒ.kron(vec(Σ̂ᶻ₁)', e4_nᵉ_nᵉ³')  spzeros(nᵉ^3, nˢ*nᵉ^2)     e6_nᵉ³_nᵉ³]


        Eᴸᶻ = [ spzeros(nᵉ + nᵉ^2 + 2*nᵉ*nˢ + nᵉ*nˢ^2, 3*nˢ + n₂ˢ + nˢ^2 + n₃ˢ)
                ℒ.kron(Σ̂ᶻ₁,vec_Iₑ)   spzeros(nˢ*nᵉ^2, nˢ + n₂ˢ)  ℒ.kron(μˢ₃δμˢ₁',vec_Iₑ)    ℒ.kron(reshape(ss_s * vec(Σ̂ᶻ₂[nˢ + 1:2*nˢ,2 * nˢ + 1 : end] + Δ̂μˢ₂ * vec(Σ̂ᶻ₁)'), nˢ, nˢ^2), vec_Iₑ)  ℒ.kron(reshape(Σ̂ᶻ₂[2 * nˢ + 1 : end, 2 * nˢ + 1 : end] + vec(Σ̂ᶻ₁) * vec(Σ̂ᶻ₁)', nˢ, nˢ^3) * L₃ˢ', vec_Iₑ)
                spzeros(nᵉ^3, 3*nˢ + n₂ˢ + nˢ^2 + n₃ˢ)]
        
        droptol!(A_UU, eps())
        droptol!(A_LU, eps())
        droptol!(A_LL, eps())
        droptol!(ê_to_ŝ₃, eps())
        droptol!(Eᴸᶻ, eps())
        droptol!(Γ₃, eps())

        # Third-order Lyapunov solve
        if third_order_block_lyapunov_method
            # Block-triangular: reuse second-order covariance
            E₂_comp = [sparse(ℒ.I, 2*nˢ, 2*nˢ)  spzeros(2*nˢ, nˢ^2)
                        spzeros(n₂ˢ, 2*nˢ)       L₂ˢ]
            Σ̂ᶻ₂_compressed = E₂_comp * Σ̂ᶻ₂ * E₂_comp'

            # Compute C sub-blocks directly (avoid building full N×N matrix)
            ê_U = ê_to_ŝ₃[1:N_upper, :]
            ê_L = ê_to_ŝ₃[(N_upper+1):end, :]
            E_cU = Eᴸᶻ[:, 1:N_upper]
            E_cL = Eᴸᶻ[:, (N_upper+1):end]

            Q = E_cU * A_LU' + E_cL * A_LL'
            R = E_cU * A_UU'
            C_LU = ê_L * (Γ₃ * ê_U' + R) + Q' * ê_U'
            eQ = ê_L * Q
            C_LL = sparse_ABAt(ê_L, Γ₃) + eQ + eQ'
            droptol!(C_LU, eps())
            droptol!(C_LL, eps())

            Σᶻ₃, info = solve_block_triangular_lyapunov(float64_matrix_if(T, A_UU), float64_matrix_if(T, A_LU), float64_matrix_if(T, A_LL),
                                                          float64_matrix_if(T, C_LU), float64_matrix_if(T, C_LL),
                                                          float64_matrix_if(T, Σ̂ᶻ₂_compressed),
                                                          𝓂.workspaces, opts,
                                                          n₃ˢ = n₃ˢ)
        else
            ŝ_to_ŝ₃ = [A_UU spzeros(N_upper, N_lower); A_LU A_LL]

            info = false
            Σᶻ₃ = zeros(T, 0, 0)   # placeholder, overwritten whenever `info` is false
            if PRUNED_THIRD_ORDER_STRUCTURED_COVARIANCE[]
                Σᶻ₃, info = solve_pruned_third_order_covariance_structured(float64_matrix_if(T, ŝ_to_ŝ₃), ê_to_ŝ₃, Γ₃, Eᴸᶻ,
                                        s_to_s₁, Σ̂ᶻ₁, Σ̂ᶻ₂, nˢ, D₂ˢ, L₂ˢ, D₃ˢ, L₃ˢ,
                                        𝓂.workspaces, opts,
                                        has_unit_roots = 𝓂.caches.has_unit_roots)
            end

            if !info
                A = ê_to_ŝ₃ * Eᴸᶻ * ŝ_to_ŝ₃'
                droptol!(A, eps())

                C = sparse_ABAt(ê_to_ŝ₃, Γ₃) + A + A'
                droptol!(C, eps())

                lyap_ws_3rd = ensure_lyapunov_workspace!(𝓂.workspaces, size(ŝ_to_ŝ₃, 1), :third_order)
                Σᶻ₃, info = solve_lyapunov_equation(float64_matrix_if(T, ŝ_to_ŝ₃), float64_matrix_if(T, C), lyap_ws_3rd,
                                            lyapunov_algorithm = opts.lyapunov_algorithm,
                                            tol = opts.tol.third_order.lyapunov,
                                            verbose = opts.verbose,
                                            has_unit_roots = 𝓂.caches.has_unit_roots)
            end
        end

        if !info
            nVars = 𝓂.constants.post_model_macro.nVars
            return fill(T(NaN), nVars, nVars), fill(T(NaN), nVars), fill(T(NaN), nVars), false
        end
    
        solved_lyapunov = solved_lyapunov && info

        Σʸ₃tmp = ŝ_to_y₃ * Σᶻ₃ * ŝ_to_y₃' + sparse_ABAt(ê_to_y₃, Γ₃) + ê_to_y₃ * Eᴸᶻ * ŝ_to_y₃' + ŝ_to_y₃ * Eᴸᶻ' * ê_to_y₃'
        for obs in variance_observable
            Σʸ₃[indexin([obs], 𝓂.constants.post_model_macro.var), indexin(variance_observable, 𝓂.constants.post_model_macro.var)] = Σʸ₃tmp[indexin([obs], variance_observable), :]
        end
    end

    # Cache the 3rd-order result for reuse
    all_solved = solved && solved3 && solved_lyapunov
    if T === Float64 && all_solved
        if size(𝓂.caches.covariance_third_order) != size(Σʸ₃)
            𝓂.caches.covariance_third_order = Matrix{Float64}(undef, size(Σʸ₃)...)
        end
        copyto!(𝓂.caches.covariance_third_order, Σʸ₃)
        𝓂.caches.valid_for.covariance_third_order = Float64.(parameters)
        𝓂.caches.valid_for.covariance_third_order_obs_key = obs_key
    end

    return Σʸ₃, μʸ₂, SS_and_pars, all_solved
end



# For each row in `rows`, mark the states (of nˢ) that the row loads on in 𝐒₁ (state
# columns), 𝐒₂ (pairs over s⁺ = [states; volatility; shocks]) and 𝐒₃ (triples over s⁺).
# A pair or triple column marks every state it contains, also when combined with a shock
# or with the volatility.
function state_dependency_links(rows::AbstractVector{Int},
                                𝐒₁::AbstractMatrix{<:Real},
                                𝐒₂::Union{Nothing, AbstractMatrix{<:Real}},
                                𝐒₃::Union{Nothing, AbstractMatrix{<:Real}},
                                nˢ::Int, nᵉ::Int, tol::AbstractFloat)
    L = falses(length(rows), nˢ)
    n⁺ = nˢ + 1 + nᵉ
    for (r, row) in enumerate(rows), a in 1:nˢ
        abs(𝐒₁[row, a]) > tol && (L[r, a] = true)
    end
    𝐒₂ === nothing || add_kron_state_links!(L, rows, 𝐒₂, 2, n⁺, nˢ, tol)
    𝐒₃ === nothing || add_kron_state_links!(L, rows, 𝐒₃, 3, n⁺, nˢ, tol)
    return L
end

function add_kron_state_links!(L::BitMatrix, rows::AbstractVector{Int}, S::AbstractMatrix{<:Real},
                               order::Int, n⁺::Int, nˢ::Int, tol::AbstractFloat)
    Sr = sparse(S[rows, :])
    I_r, J_c, V = findnz(Sr)
    for k in eachindex(V)
        abs(V[k]) > tol || continue
        c = J_c[k] - 1
        for _ in 1:order
            idx = c % n⁺ + 1
            c ÷= n⁺
            idx <= nˢ && (L[I_r[k], idx] = true)
        end
    end
    return L
end

function determine_efficient_order(𝐒₁::Matrix{<: Real}, 
                                    constants::constants,
                                    variables::Union{Symbol_input,String_input};
                                    covariance::Union{Symbol_input,String_input} = Symbol[],
                                    tol::AbstractFloat = eps())

    T = constants.post_model_macro
    

    orders = Pair{Vector{Symbol}, Vector{Symbol}}[]

    nˢ = T.nPast_not_future_and_mixed
    
    if variables == :full_covar
        return [T.var => T.past_not_future_and_mixed]
    else
        var_idx = MacroModelling.parse_variables_input_to_index(variables, constants) |> sort
        observables = T.var[var_idx]
    end

    # Precompute state indices to avoid repeated indexin calls
    state_idx_in_var = indexin(T.past_not_future_and_mixed, T.var) .|> Int
    𝐒₁_states = 𝐒₁[state_idx_in_var, 1:nˢ]

    for obs in observables
        obs_in_var_idx = indexin([obs],T.var) .|> Int
        dependencies_in_states = vec(sum(abs, 𝐒₁[obs_in_var_idx,1:nˢ], dims=1) .> tol) .> 0

        # Iterative propagation without redundant allocations
        while true
            new_deps = dependencies_in_states .| vec(abs.(dependencies_in_states' * 𝐒₁_states) .> tol)
            if new_deps == dependencies_in_states
                break
            end
            dependencies_in_states = new_deps
        end

        dependencies = T.past_not_future_and_mixed[dependencies_in_states]

        push!(orders,[obs] => sort(dependencies))
    end
    
    # If covariance variables are specified, compute dependencies and add entries for those pairs
    if !(covariance == Symbol[])
        covar_var_idx = MacroModelling.parse_variables_input_to_index(covariance, constants) |> sort
        covariance_vars = T.var[covar_var_idx]
        
        # Compute dependencies for covariance variables (if not already computed)
        for covar_var in covariance_vars
            # Check if this variable's dependencies are already computed
            if isnothing(findfirst(x -> covar_var in x.first, orders))
                obs_in_var_idx = indexin([covar_var], T.var) .|> Int
                dependencies_in_states = vec(sum(abs, 𝐒₁[obs_in_var_idx,1:nˢ], dims=1) .> tol) .> 0

                # Iterative propagation without redundant allocations
                while true
                    new_deps = dependencies_in_states .| vec(abs.(dependencies_in_states' * 𝐒₁_states) .> tol)
                    if new_deps == dependencies_in_states
                        break
                    end
                    dependencies_in_states = new_deps
                end

                dependencies = T.past_not_future_and_mixed[dependencies_in_states]
                push!(orders,[covar_var] => sort(dependencies))
            end
        end
        
        # Build lookup dictionary for faster searches
        var_to_idx = Dict{Symbol, Int}()
        for (idx, order) in enumerate(orders)
            for var in order.first
                var_to_idx[var] = idx
            end
        end
        
        # Add entries for all pairs of covariance variables
        for i in 1:length(covariance_vars)
            for j in (i+1):length(covariance_vars)
                # Find dependencies for both variables using lookup dictionary
                idx_i = var_to_idx[covariance_vars[i]]
                idx_j = var_to_idx[covariance_vars[j]]
                
                deps_i = orders[idx_i].second
                deps_j = orders[idx_j].second
                # Union of dependencies for covariance computation
                combined_deps = sort(union(deps_i, deps_j))
                push!(orders, [covariance_vars[i], covariance_vars[j]] => combined_deps)
            end
        end
    end

    sort!(orders, by = x -> length(x[2]), rev = true)

    return combine_pairs(orders)
end


function determine_efficient_order(𝐒₁::Matrix{<: Real},
                                    𝐒₂::AbstractMatrix{<: Real},
                                    constants::constants,
                                    variables::Union{Symbol_input,String_input};
                                    covariance::Union{Symbol_input,String_input} = Symbol[],
                                    tol::AbstractFloat = eps())

    T = constants.post_model_macro
    

    orders = Pair{Vector{Symbol}, Vector{Symbol}}[]

    nˢ = T.nPast_not_future_and_mixed
    nᵉ = T.nExo
    
    if variables == :full_covar
        return [T.var => T.past_not_future_and_mixed]
    else
        var_idx = MacroModelling.parse_variables_input_to_index(variables, constants) |> sort
        observables = T.var[var_idx]
    end

    # Build selector for state variables in the augmented state vector [states; 1; shocks]
    s_in_s⁺ = BitVector(vcat(ones(Bool, nˢ), zeros(Bool, nᵉ + 1)))
    
    # Kronecker product indices for state-state interactions
    kron_s_s = ℒ.kron(s_in_s⁺, s_in_s⁺)
    
    # Precompute state indices and matrix slices to avoid repeated operations
    state_idx_in_var = indexin(T.past_not_future_and_mixed, T.var) .|> Int
    𝐒₁_states = 𝐒₁[state_idx_in_var, 1:nˢ]
    𝐒₂_states = nnz_or_length(𝐒₂) > 0 ? 𝐒₂[state_idx_in_var, kron_s_s] : nothing

    for obs in observables
        obs_in_var_idx = indexin([obs],T.var) .|> Int
        
        # First order dependencies
        dependencies_in_states = vec(sum(abs, 𝐒₁[obs_in_var_idx,1:nˢ], dims=1) .> tol) .> 0
        
        # Second order dependencies from quadratic terms (s ⊗ s)
        if nnz_or_length(𝐒₂) > 0
            s_s_to_y₂ = 𝐒₂[obs_in_var_idx, kron_s_s]
            
            # Check which state variable pairs have influence
            # Vectorized approach: reshape to nˢ×nˢ and check column/row sums
            s_s_matrix = reshape(vec(sum(abs, s_s_to_y₂, dims=1) .> tol), nˢ, nˢ)
            dependencies_in_states = dependencies_in_states .| vec(sum(s_s_matrix, dims=2) .> 0) .| vec(sum(s_s_matrix, dims=1) .> 0)
        end

        # Propagate dependencies through the system (iterative closure)
        # considering both first and second order propagation
        while true
            prev_dependencies = dependencies_in_states
            
            # First order propagation
            new_deps = dependencies_in_states .| vec(abs.(dependencies_in_states' * 𝐒₁_states) .> tol)
            
            # Second order propagation: if state i and state j are dependencies,
            # their product can affect states
            if !isnothing(𝐒₂_states)
                # Generate selector vector for columns where both states are dependencies
                selector = vec(ℒ.kron(prev_dependencies, prev_dependencies))
                if any(selector)
                    # Check which states are affected by the selected products
                    affected = vec(sum(abs, 𝐒₂_states[:, selector], dims=2) .> tol)
                    new_deps = new_deps .| affected
                end
            end
            
            if new_deps == dependencies_in_states
                break
            end
            dependencies_in_states = new_deps
        end

        dependencies = T.past_not_future_and_mixed[dependencies_in_states]

        push!(orders,[obs] => sort(dependencies))
    end
    
    # If covariance variables are specified, compute dependencies and add entries for those pairs
    if !(covariance == Symbol[])
        covar_var_idx = MacroModelling.parse_variables_input_to_index(covariance, constants) |> sort
        covariance_vars = T.var[covar_var_idx]
        
        # Compute dependencies for covariance variables (if not already computed)
        for covar_var in covariance_vars
            # Check if this variable's dependencies are already computed
            if isnothing(findfirst(x -> covar_var in x.first, orders))
                obs_in_var_idx = indexin([covar_var], T.var) .|> Int
                
                # First order dependencies
                dependencies_in_states = vec(sum(abs, 𝐒₁[obs_in_var_idx,1:nˢ], dims=1) .> tol) .> 0
                
                # Second order dependencies from quadratic terms (s ⊗ s)
                if nnz_or_length(𝐒₂) > 0
                    s_s_to_y₂ = 𝐒₂[obs_in_var_idx, kron_s_s]
                    # Vectorized approach: reshape to nˢ×nˢ and check column/row sums
                    s_s_matrix = reshape(vec(sum(abs, s_s_to_y₂, dims=1) .> tol), nˢ, nˢ)
                    dependencies_in_states = dependencies_in_states .| vec(sum(s_s_matrix, dims=2) .> 0) .| vec(sum(s_s_matrix, dims=1) .> 0)
                end

                # Propagate dependencies through the system
                # Precompute matrix slices
                𝐒₁_states_local = 𝐒₁[state_idx_in_var, 1:nˢ]
                𝐒₂_states_local = nnz_or_length(𝐒₂) > 0 ? 𝐒₂[state_idx_in_var, kron_s_s] : nothing
                
                while true
                    prev_dependencies = dependencies_in_states
                    
                    # First order propagation
                    new_deps = dependencies_in_states .| vec(abs.(dependencies_in_states' * 𝐒₁_states_local) .> tol)
                    
                    # Second order propagation
                    if !isnothing(𝐒₂_states_local)
                        # Generate selector vector for columns where both states are dependencies
                        selector = vec(ℒ.kron(prev_dependencies, prev_dependencies))
                        if any(selector)
                            affected = vec(sum(abs, 𝐒₂_states_local[:, selector], dims=2) .> tol)
                            new_deps = new_deps .| affected
                        end
                    end
                    
                    if new_deps == dependencies_in_states
                        break
                    end
                    dependencies_in_states = new_deps
                end

                dependencies = T.past_not_future_and_mixed[dependencies_in_states]
                push!(orders,[covar_var] => sort(dependencies))
            end
        end
        
        # Add entries for all pairs of covariance variables
        for i in 1:length(covariance_vars)
            for j in (i+1):length(covariance_vars)
                # Find dependencies for both variables (they should exist now)
                idx_i = findfirst(x -> covariance_vars[i] in x.first, orders)
                idx_j = findfirst(x -> covariance_vars[j] in x.first, orders)
                
                deps_i = orders[idx_i].second
                deps_j = orders[idx_j].second
                # Union of dependencies for covariance computation
                combined_deps = sort(union(deps_i, deps_j))
                push!(orders, [covariance_vars[i], covariance_vars[j]] => combined_deps)
            end
        end
    end

    sort!(orders, by = x -> length(x[2]), rev = true)

    return combine_pairs(orders)
end


function determine_efficient_order(𝐒₁::Matrix{<: Real},
                                    𝐒₂::AbstractSparseMatrix{<: Real},
                                    𝐒₃::AbstractSparseMatrix{<: Real},
                                    constants::constants,
                                    variables::Union{Symbol_input,String_input};
                                    covariance::Union{Symbol_input,String_input} = Symbol[],
                                    tol::AbstractFloat = eps())

    T = constants.post_model_macro
    

    orders = Pair{Vector{Symbol}, Vector{Symbol}}[]

    nˢ = T.nPast_not_future_and_mixed
    nᵉ = T.nExo
    
    if variables == :full_covar
        return [T.var => T.past_not_future_and_mixed]
    else
        var_idx = MacroModelling.parse_variables_input_to_index(variables, constants) |> sort
        observables = T.var[var_idx]
    end

    state_idx_in_var = indexin(T.past_not_future_and_mixed, T.var) .|> Int
    has_S₂ = nnz_or_length(𝐒₂) > 0
    has_S₃ = nnz_or_length(𝐒₃) > 0

    # State links of the state rows: L[i, a] is true when state i loads on state a in any
    # term of the solution, including terms that mix it with shocks or the volatility
    # (e.g. σ₋ ⊗ ε). Dropping those links loses states such as stochastic volatility.
    L_states = state_dependency_links(state_idx_in_var, 𝐒₁, has_S₂ ? 𝐒₂ : nothing, has_S₃ ? 𝐒₃ : nothing, nˢ, nᵉ, tol)

    function compute_dependencies(obs_in_var_idx::Vector{Int})
        L_obs = state_dependency_links(obs_in_var_idx, 𝐒₁, has_S₂ ? 𝐒₂ : nothing, has_S₃ ? 𝐒₃ : nothing, nˢ, nᵉ, tol)
        dependencies_in_states = vec(any(L_obs, dims = 1))

        # Closure: add every state that a dependency loads on
        while true
            new_deps = dependencies_in_states .| vec(any(L_states[dependencies_in_states, :], dims = 1))
            if new_deps == dependencies_in_states
                break
            end
            dependencies_in_states = new_deps
        end

        return T.past_not_future_and_mixed[dependencies_in_states]
    end

    for obs in observables
        obs_in_var_idx = indexin([obs],T.var) .|> Int
        dependencies = compute_dependencies(obs_in_var_idx)

        push!(orders,[obs] => sort(dependencies))
    end
    
    # If covariance variables are specified, compute dependencies and add entries for those pairs
    if !(covariance == Symbol[])
        covar_var_idx = MacroModelling.parse_variables_input_to_index(covariance, constants) |> sort
        covariance_vars = T.var[covar_var_idx]
        
        # Compute dependencies for covariance variables (if not already computed)
        for covar_var in covariance_vars
            # Check if this variable's dependencies are already computed
            if isnothing(findfirst(x -> covar_var in x.first, orders))
                obs_in_var_idx = indexin([covar_var], T.var) .|> Int
                dependencies = compute_dependencies(obs_in_var_idx)
                push!(orders,[covar_var] => sort(dependencies))
            end
        end
        
        # Add entries for all pairs of covariance variables
        for i in 1:length(covariance_vars)
            for j in (i+1):length(covariance_vars)
                # Find dependencies for both variables (they should exist now)
                idx_i = findfirst(x -> covariance_vars[i] in x.first, orders)
                idx_j = findfirst(x -> covariance_vars[j] in x.first, orders)
                
                deps_i = orders[idx_i].second
                deps_j = orders[idx_j].second
                # Union of dependencies for covariance computation
                combined_deps = sort(union(deps_i, deps_j))
                push!(orders, [covariance_vars[i], covariance_vars[j]] => combined_deps)
            end
        end
    end

    sort!(orders, by = x -> length(x[2]), rev = true)

    return combine_pairs(orders)
end



function combine_pairs(v::Vector{Pair{Vector{Symbol}, Vector{Symbol}}})
    i = 1
    while i <= length(v)
        subset_found = false
        for j in i+1:length(v)
            # Check if v[i].second and v[j].second are equal or if one is subset of the other
            if v[i].second == v[j].second
                # Exact match: combine first elements and remove duplicate
                v[i] = v[i].first ∪ v[j].first => v[i].second
                deleteat!(v, j)
                subset_found = true
                break
            elseif all(elem -> elem in v[j].second, v[i].second) || all(elem -> elem in v[i].second, v[j].second)
                # One is subset of the other: combine the first elements and assign to the one with the larger second element
                if length(v[i].second) > length(v[j].second)
                    v[i] = v[i].first ∪ v[j].first => v[i].second
                    deleteat!(v, j)
                else
                    v[j] = v[i].first ∪ v[j].first => v[j].second
                    deleteat!(v, i)
                end
                subset_found = true
                break
            end
        end
        # If no subset was found for v[i], move to the next element
        if !subset_found
            i += 1
        end
    end
    return v
end


end # @stable
