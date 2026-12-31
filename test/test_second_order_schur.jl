using Test
using MacroModelling
import LinearAlgebra as ℒ
import SparseArrays: sparse, sparsevec, findnz, spzeros, spdiagm
using Random
import Zygote
import ForwardDiff

const MMschur = MacroModelling

# Dense reference for the compressed second-order equation X = A X B + C and
# its adjoint, with the structure of the perturbation problem:
# A has nonzero columns only at i₊, B = 𝐔₂ (s ⊗ s + 𝛔) 𝐂₂, s = [hx 0 hu; 0 1 0; 0 0 0].
function schur_reference_problem(n, i₊, n₋, nₑ)
    nₑ₋ = n₋ + 1 + nₑ
    s = zeros(nₑ₋, nₑ₋)
    hx = randn(n₋, n₋)
    hx .*= 0.8 / maximum(abs.(ℒ.eigvals(hx)))
    s[1:n₋, 1:n₋] = hx
    s[1:n₋, n₋+2:end] = randn(n₋, nₑ)
    s[n₋+1, n₋+1] = 1
    Ā = randn(n, length(i₊))
    Ā .*= 0.7 / maximum(abs.(ℒ.eigvals(Ā[i₊, :])))
    A = zeros(n, n)
    A[:, i₊] = Ā
    colls2 = [nₑ₋ * (i-1) + k for i in 1:nₑ₋ for k in 1:i]
    𝐂₂ = sparse(colls2, 1:length(colls2), 1.0)
    𝐔₂ = 𝐂₂' * sparse([i <= k ? (k - 1) * nₑ₋ + i : (i - 1) * nₑ₋ + k for k in 1:nₑ₋ for i in 1:nₑ₋], 1:nₑ₋^2, 1.0)
    redu = sparsevec(nₑ₋ - nₑ + 1:nₑ₋, 1)
    redu_idxs = findnz(ℒ.kron(redu, redu))[1]
    𝛔 = sparse(redu_idxs[Int.(range(1, nₑ^2, nₑ))], fill(n₋ * (nₑ₋ + 1) + 1, nₑ), 1.0, nₑ₋^2, nₑ₋^2)
    B = Matrix(𝐔₂ * (ℒ.kron(s, s) + 𝛔) * 𝐂₂)
    return Ā, A, s, B
end

@testset "State-block Schur second-order solver" begin
    Random.seed!(7)
    for (n, i₊, n₋, nₑ) in [(8, [2, 4, 5, 7], 3, 2), (12, [1, 3, 6, 9, 10], 5, 3), (6, [2, 3], 1, 1)]
        Ā, A, s, B = schur_reference_problem(n, i₊, n₋, nₑ)
        nc = size(B, 1)
        C = randn(n, nc)
        Xref = reshape((ℒ.I - ℒ.kron(B', A)) \ vec(C), n, nc)
        X, ok, Z = MMschur.second_order_schur_solve(Ā, s, C, i₊, n₋, nₑ)
        @test ok
        @test isapprox(X, Xref, rtol = 1e-10)
        @test isapprox(Z, X[i₊, :] * B, rtol = 1e-10)

        G = randn(n, nc)
        Zref = reshape((ℒ.I - ℒ.kron(B, A')) \ vec(G), n, nc)
        ∂C, ok2 = MMschur.second_order_schur_adjoint(Ā, s, G, i₊, n₋, nₑ)
        @test ok2
        @test isapprox(∂C, Zref, rtol = 1e-10)
    end
end

@testset "Dense per-equation Hessian forcing" begin
    Random.seed!(8)
    N, q, n = 7, 5, 4
    np = N * (N + 1) ÷ 2
    ∇₂ = sparse([1, 1, 2, 3, 4, 4], [1, 5, 9, 12, 20, 28], randn(6), n, np)
    M = randn(N, q)
    @test isapprox(MMschur.second_order_hessian_forcing(∇₂, M), Matrix(∇₂ * MMschur.compressed_kron²(M)), rtol = 1e-12)
end

@testset "Schur and doubling give the same second-order solution" begin
    include("../models/RBC_baseline.jl")
    MMschur.clear_solution_caches!(RBC_baseline, :second_order)
    a = get_solution(RBC_baseline, algorithm = :second_order)
    MMschur.clear_solution_caches!(RBC_baseline, :second_order)
    b = get_solution(RBC_baseline, algorithm = :second_order, sylvester_algorithm = :doubling)
    @test isapprox(collect(a), collect(b), rtol = 1e-10)
end

@testset "State-block Schur third-order solver" begin
    Random.seed!(9)
    for (n, i₊, n₋, nₑ) in [(7, [2, 4, 5], 2, 2), (9, [1, 3, 6, 8], 3, 2), (6, [2, 3], 1, 1)]
        nₑ₋ = n₋ + 1 + nₑ
        Ā, A, s, _ = schur_reference_problem(n, i₊, n₋, nₑ)
        redu = sparsevec(nₑ₋ - nₑ + 1:nₑ₋, 1)
        redu_idxs = findnz(ℒ.kron(redu, redu))[1]
        𝛔 = sparse(redu_idxs[Int.(range(1, nₑ^2, nₑ))], fill(n₋ * (nₑ₋ + 1) + 1, nₑ), 1.0, nₑ₋^2, nₑ₋^2)
        B = Matrix(MMschur.compressed_permuted_mixed_kron(sparse(s), 𝛔) + MMschur.compressed_kron³(sparse(s)))
        nc = size(B, 1)
        C = randn(n, nc)
        Xref = reshape((ℒ.I - ℒ.kron(B', A)) \ vec(C), n, nc)
        X, ok, Z = MMschur.third_order_schur_solve(Ā, s, C, i₊, n₋, nₑ)
        @test ok
        @test isapprox(X, Xref, rtol = 1e-10)
        @test isapprox(Z, X[i₊, :] * B, rtol = 1e-10)

        G = randn(n, nc)
        Zref = reshape((ℒ.I - ℒ.kron(B, A')) \ vec(G), n, nc)
        ∂C, ok2 = MMschur.third_order_schur_adjoint(Ā, s, G, i₊, n₋, nₑ)
        @test ok2
        @test isapprox(∂C, Zref, rtol = 1e-10)
    end
end

@testset "Inner Stein solvers (sylvester_algorithm) on the structured path" begin
    Random.seed!(10)
    p, m = 4, 3
    M = randn(p, p); M .*= 0.7 / maximum(abs.(ℒ.eigvals(M)))
    H = randn(m, m); H .*= 0.8 / maximum(abs.(ℒ.eigvals(H)))
    for k in 1:3
        K = k == 1 ? H : k == 2 ? ℒ.kron(H, H) : ℒ.kron(H, ℒ.kron(H, H))
        R = randn(p, m^k)
        Bk = similar(R); Ak = similar(R)
        @test MMschur.kron_power_right!(Bk, R, H, k, Ak) ≈ R * K
        Yref = reshape((ℒ.I - ℒ.kron(K', M)) \ vec(R), p, m^k)
        for alg in MMschur.STRUCTURED_STEIN_ALGORITHMS
            Y, res = MMschur.solve_stein_structured(M, H, R, k, algorithm = alg)
            @test res < 1e-10
            @test isapprox(Y, Yref, rtol = 1e-9)
        end
    end

    # rank-deficient M and H (the Rust rank reductions)
    p2, m2 = 6, 5
    M2 = randn(p2, 3) * randn(3, p2); M2 .*= 0.7 / maximum(abs.(ℒ.eigvals(M2)))
    H2 = randn(m2, 2) * randn(2, m2); H2 .*= 0.8 / maximum(abs.(ℒ.eigvals(H2)))
    red = MMschur.stein_reduction(M2, H2, :schur)
    @test red.reduce_M && size(red.F) == (3, 3)
    @test red.reduce_H && size(red.K) == (2, 2)
    for k in 1:3
        K = k == 1 ? H2 : k == 2 ? ℒ.kron(H2, H2) : ℒ.kron(H2, ℒ.kron(H2, H2))
        R = randn(p2, m2^k)
        Yref = reshape((ℒ.I - ℒ.kron(K', M2)) \ vec(R), p2, m2^k)
        for alg in MMschur.STRUCTURED_STEIN_ALGORITHMS
            Y, res = MMschur.solve_stein_structured(M2, H2, R, k, algorithm = alg)
            @test res < 1e-10
            @test isapprox(Y, Yref, rtol = 1e-9)
        end
        # only one of the two reduced
        for (Mx, Hx) in ((M2, H), (M, H2))
            Kx = k == 1 ? Hx : k == 2 ? ℒ.kron(Hx, Hx) : ℒ.kron(Hx, ℒ.kron(Hx, Hx))
            Rx = randn(size(Mx, 1), size(Hx, 1)^k)
            Yx, resx = MMschur.solve_stein_structured(Mx, Hx, Rx, k)
            @test resx < 1e-10
            @test isapprox(Yx, reshape((ℒ.I - ℒ.kron(Kx', Mx)) \ vec(Rx), size(Rx)), rtol = 1e-9)
        end
    end

    for (n, i₊, n₋, nₑ) in [(8, [2, 4, 5, 7], 3, 2), (7, [2, 4, 5], 2, 2)]
        nₑ₋ = n₋ + 1 + nₑ
        Ā, A, s, B = schur_reference_problem(n, i₊, n₋, nₑ)
        C = randn(n, size(B, 1))
        G = randn(n, size(B, 1))
        Xref, ok, _ = MMschur.second_order_schur_solve(Ā, s, C, i₊, n₋, nₑ)
        ∂Cref, _ = MMschur.second_order_schur_adjoint(Ā, s, G, i₊, n₋, nₑ)
        redu = sparsevec(nₑ₋ - nₑ + 1:nₑ₋, 1)
        redu_idxs = findnz(ℒ.kron(redu, redu))[1]
        𝛔 = sparse(redu_idxs[Int.(range(1, nₑ^2, nₑ))], fill(n₋ * (nₑ₋ + 1) + 1, nₑ), 1.0, nₑ₋^2, nₑ₋^2)
        B₃ = Matrix(MMschur.compressed_permuted_mixed_kron(sparse(s), 𝛔) + MMschur.compressed_kron³(sparse(s)))
        C₃ = randn(n, size(B₃, 1))
        G₃ = randn(n, size(B₃, 1))
        X₃ref, _, _ = MMschur.third_order_schur_solve(Ā, s, C₃, i₊, n₋, nₑ)
        ∂C₃ref, _ = MMschur.third_order_schur_adjoint(Ā, s, G₃, i₊, n₋, nₑ)
        for alg in MMschur.STRUCTURED_STEIN_ALGORITHMS
            X, ok, _ = MMschur.second_order_schur_solve_inner(Ā, s, C, i₊, n₋, nₑ, stein_algorithm = alg)
            @test ok
            @test isapprox(X, Xref, rtol = 1e-9)
            ∂C, ok = MMschur.second_order_schur_adjoint_inner(Ā, s, G, i₊, n₋, nₑ, stein_algorithm = alg)
            @test ok
            @test isapprox(∂C, ∂Cref, rtol = 1e-9)
            X₃, ok, _ = MMschur.third_order_schur_solve_inner(Ā, s, C₃, i₊, n₋, nₑ, stein_algorithm = alg)
            @test ok
            @test isapprox(X₃, X₃ref, rtol = 1e-9)
            ∂C₃, ok = MMschur.third_order_schur_adjoint_inner(Ā, s, G₃, i₊, n₋, nₑ, stein_algorithm = alg)
            @test ok
            @test isapprox(∂C₃, ∂C₃ref, rtol = 1e-9)
        end
    end
end

@testset "Third-order auxiliary matrices and tall sparse builder" begin
    for m in (2, 3, 5)
        N = m^3
        old = Int[]
        for k in 1:m, j in 1:m, i in 1:m
            s = sort([k,j,i]); push!(old, (s[3]-1)*m^2 + (s[2]-1)*m + s[1])
        end
        @test MMschur.sorted_triple_indices(m) == old
        colls3 = [m^2 * (i-1) + m * (k-1) + l for i in 1:m for k in 1:i for l in 1:k]
        C∇₃ = sparse(colls3, 1:length(colls3), 1.0)
        @test MMschur.compressed_triple_selector(m) == C∇₃' * sparse(old, 1:N, 1)
        M = reshape(1:N,1,m,m,m)
        P = spzeros(N,N)
        for pd in ((1,4,2,3),(1,2,4,3),(1,2,3,4)); for (j, i) in enumerate(PermutedDimsArray(M,pd)); P[i,j] += 1.0; end; end
        @test MMschur.sum_of_permutation_matrices(N, (vec(PermutedDimsArray(M,pd)) for pd in ((1,4,2,3),(1,2,4,3),(1,2,3,4)))...) == P
        perm = vec(permutedims(reshape(1:N,m,m,m),(3,1,2)))
        @test MMschur.row_permutation_matrix(perm) == sparse(spdiagm(ones(N))[perm,:])
        @test MMschur.col_permutation_matrix(perm) == sparse(spdiagm(ones(N))[:,perm])
    end
    I = [3, 1, 3, 2]; J = [1, 2, 1, 2]; V = [1.0, 2.0, 3.0, 4.0]
    @test MMschur.tall_sparse_from_triplets(I, J, V, 5, 2) == sparse(I, J, V, 5, 2)
end

@testset "Schur pullback and tangent of X₊ B(s) match the dense B" begin
    Random.seed!(11)
    for (n, i₊, n₋, nₑ) in [(7, [2, 4, 5], 2, 2), (9, [1, 3, 6, 8], 3, 2), (6, [2, 3], 1, 1)]
        nₑ₋ = n₋ + 1 + nₑ
        SE = [collect(1:n₋); collect(n₋ + 2:nₑ₋)]
        _, _, s, _ = schur_reference_problem(n, i₊, n₋, nₑ)
        redu = sparsevec(nₑ₋ - nₑ + 1:nₑ₋, 1)
        redu_idxs = findnz(ℒ.kron(redu, redu))[1]
        𝛔 = sparse(redu_idxs[Int.(range(1, nₑ^2, nₑ))], fill(n₋ * (nₑ₋ + 1) + 1, nₑ), 1.0, nₑ₋^2, nₑ₋^2)
        colls2 = [nₑ₋ * (i-1) + k for i in 1:nₑ₋ for k in 1:i]
        𝐂₂ = sparse(colls2, 1:length(colls2), 1.0)
        𝐔₂ = 𝐂₂' * sparse([i <= k ? (k - 1) * nₑ₋ + i : (i - 1) * nₑ₋ + k for k in 1:nₑ₋ for i in 1:nₑ₋], 1:nₑ₋^2, 1.0)
        B₂(x) = Matrix(𝐔₂ * (ℒ.kron(x, x) + 𝛔) * 𝐂₂)
        B₃(x) = Matrix(MMschur.compressed_permuted_mixed_kron(sparse(x), 𝛔) + MMschur.compressed_kron³(sparse(x)))
        p = length(i₊)
        dG = randn(n₋, length(SE))
        E = zeros(nₑ₋, nₑ₋); E[1:n₋, SE] = dG
        h = 1e-5
        G = s[1:n₋, SE]

        X₂ = randn(p, size(B₂(s), 1))
        dZ₂ = (X₂ * B₂(s + h * E) - X₂ * B₂(s - h * E)) / (2h)
        @test isapprox(MMschur.second_order_schur_dZ(X₂, G, dG, n₋, nₑ), dZ₂, rtol = 1e-7)

        X₃ = randn(p, size(B₃(s), 1))
        dZ₃ = (X₃ * B₃(s + h * E) - X₃ * B₃(s - h * E)) / (2h)
        @test isapprox(MMschur.third_order_schur_dZ(X₃, G, dG, n₋, nₑ), dZ₃, rtol = 1e-7)

        L = randn(p, size(X₃, 2))
        ∂s = zeros(nₑ₋, nₑ₋)
        MMschur.third_order_schur_s_pullback!(∂s, L, X₃, s, n₋, nₑ)
        @test isapprox(sum(∂s .* E), sum(L .* dZ₃), rtol = 1e-7)
    end
end

@testset "Schur and doubling give the same third-order solution" begin
    include("../models/FS2000.jl")
    get_solution(FS2000)
    MMschur.clear_solution_caches!(FS2000, :third_order)
    a = get_solution(FS2000, algorithm = :third_order)
    MMschur.clear_solution_caches!(FS2000, :third_order)
    b = get_solution(FS2000, algorithm = :third_order, sylvester_algorithm = [:doubling, :doubling])
    @test isapprox(collect(a), collect(b), rtol = 1e-10)
end

@testset "All sylvester_algorithm values give the same higher-order solution" begin
    include("../models/FS2000.jl")
    get_solution(FS2000)
    MMschur.clear_solution_caches!(FS2000, :third_order)
    ref = get_solution(FS2000, algorithm = :third_order)
    for alg in (:bartels_stewart, :doubling, :bicgstab, :gmres, :dqgmres)
        MMschur.clear_solution_caches!(FS2000, :third_order)
        x = get_solution(FS2000, algorithm = :third_order, sylvester_algorithm = (alg, alg))
        @test isapprox(collect(x), collect(ref), rtol = 1e-9)
    end
end

@testset "Rank-reduced and full Stein solves give the same solution" begin
    include("../models/Smets_Wouters_2007.jl")
    get_solution(Smets_Wouters_2007)
    MMschur.clear_solution_caches!(Smets_Wouters_2007, :third_order)
    a = get_solution(Smets_Wouters_2007, algorithm = :third_order)
    MMschur.STEIN_RANK_REDUCTION[] = false
    try
        MMschur.clear_solution_caches!(Smets_Wouters_2007, :third_order)
        b = get_solution(Smets_Wouters_2007, algorithm = :third_order)
        @test isapprox(collect(a), collect(b), rtol = 1e-9)
    finally
        MMschur.STEIN_RANK_REDUCTION[] = true
    end
end

@testset "Rank-reduced first-order Lyapunov solve (covariance)" begin
    Random.seed!(7)
    n = 12
    # rank 7, with a nested rank loss (D C is rank-deficient again)
    L = randn(n, 5); R = randn(5, n)
    B = L * R + randn(n, 2) * randn(2, n)
    B .*= 0.9 / maximum(abs.(ℒ.eigvals(B)))
    B[:, 1] .= 0
    Q0 = randn(n, 3); Q = Q0 * Q0'
    red = MMschur.lyapunov_reduction(B)
    @test MMschur.is_reduced(red)
    @test size(red.core, 1) < n
    core = (K, Qc) -> (MMschur.solve_lyapunov_equation(K, Qc, MMschur.Lyapunov_workspace(size(K, 1)))[1], true)
    Y, ok = MMschur.reduced_lyapunov_solve(red, Q, core)
    @test ok
    @test ℒ.norm(Y - B * Y * B' - Q) / ℒ.norm(Q) < 1e-10
    Ȳ = randn(n, n)
    X, _ = MMschur.reduced_lyapunov_solve(red, Ȳ, core; adjoint = true)
    @test ℒ.norm(X - B' * X * B - Ȳ) / ℒ.norm(Ȳ) < 1e-10

    include("../models/Smets_Wouters_2007.jl")
    get_solution(Smets_Wouters_2007)
    p0 = copy(Smets_Wouters_2007.parameter_values)
    clear_cov() = (Smets_Wouters_2007.caches.valid_for.covariance_first_order = Float64[])
    f(p) = (clear_cov(); sum(abs2, MMschur.calculate_covariance(p, Smets_Wouters_2007)[1]))
    old_min = MMschur.LYAPUNOV_RANK_REDUCTION_MIN_STATES[]
    MMschur.LYAPUNOV_RANK_REDUCTION_MIN_STATES[] = 0
    vals = []; grads = []
    for on in (false, true)
        MMschur.LYAPUNOV_RANK_REDUCTION[] = on
        try
            clear_cov()
            push!(vals, copy(MMschur.calculate_covariance(p0, Smets_Wouters_2007)[1]))
            push!(grads, Zygote.gradient(f, p0)[1])
        finally
            MMschur.LYAPUNOV_RANK_REDUCTION[] = true
        end
    end
    MMschur.LYAPUNOV_RANK_REDUCTION_MIN_STATES[] = old_min
    @test isapprox(vals[1], vals[2], rtol = 1e-10)
    @test isapprox(grads[1], grads[2], rtol = 1e-9)
end

@testset "Cold steady state and second order after a cache reset (GNSS_2010)" begin
    include("../models/GNSS_2010.jl")
    ss0 = collect(get_SS(GNSS_2010, derivatives = false))
    MMschur.clear_solution_caches!(GNSS_2010, :second_order)
    s2 = get_solution(GNSS_2010, algorithm = :second_order)
    @test size(s2, 2) == GNSS_2010.constants.post_model_macro.nVars
    @test isapprox(collect(get_SS(GNSS_2010, derivatives = false)), ss0, atol = 1e-10)
end

@testset "Standard Schur QME path matches the generalized Schur path" begin
    include("../models/Smets_Wouters_2007.jl")
    for m in (FS2000, Smets_Wouters_2007)
        SS, _ = MMschur.get_NSSS_and_parameters(m, m.parameter_values)
        ∇₁ = MMschur.calculate_jacobian(m.parameter_values, SS, m.caches, m.functions.jacobian, m.workspaces)
        sols = map((false, true)) do flag
            MMschur.QME_STANDARD_SCHUR[] = flag
            r = MMschur.calculate_first_order_solution(∇₁, m.constants, m.workspaces, m.caches;
                                                        opts = MMschur.merge_calculation_options(),
                                                        initial_guess = zeros(0, 0))
            @test r[3]
            copy(r[1])
        end
        MMschur.QME_STANDARD_SCHUR[] = true
        @test isapprox(sols[1], sols[2], rtol = 1e-10)
    end
end

@testset "Third-order moment dependencies keep states that enter with shocks" begin
    # z loads on σ₋ only through σ₋ ⊗ ε (second order) and σ₋ ⊗ σ₋ ⊗ ε (third order).
    @model sv_dependency_test begin
        z[0] = λ * z[-1] + σ[0] * ϵᶻ[x]
        log(σ[0]) = (1 - ρ) * log(σ̄) + ρ * log(σ[-1]) + η * ω[x]
    end
    @parameters sv_dependency_test silent = true begin
        λ = 0.95; ρ = 0.9; σ̄ = 0.1; η = 0.3
    end
    m = sv_dependency_test
    sd = get_std(m, algorithm = :pruned_third_order, derivatives = false)
    MMschur.invalidate_cache_validity!(m)
    Σ_full, = MMschur.calculate_third_order_moments(m.parameter_values, :full_covar, m)
    iz = findfirst(==(:z), m.constants.post_model_macro.var)
    @test isapprox(sd(:z), sqrt(Σ_full[iz, iz]), rtol = 1e-10)
    # a 2-million-period pruned simulation gives Var(z) ≈ 0.2161
    @test isapprox(sd(:z)^2, 0.2161, rtol = 0.02)
end

@testset "Structured pruned third-order covariance matches the generic Lyapunov solve" begin
    # Gaussian blocks in closed form, Lyapunov only on the other states
    include("../models/Backus_Kehoe_Kydland_1992.jl")
    for m in (FS2000, sv_dependency_test, Backus_Kehoe_Kydland_1992)
        get_std(m, algorithm = :pruned_third_order, derivatives = false)
        Σs = map((false, true)) do flag
            MMschur.PRUNED_THIRD_ORDER_STRUCTURED_COVARIANCE[] = flag
            MMschur.invalidate_cache_validity!(m)
            r = MMschur.calculate_third_order_moments(copy(m.parameter_values), Symbol.(get_variables(m)), m)
            @test r[4]
            copy(r[1])
        end
        MMschur.PRUNED_THIRD_ORDER_STRUCTURED_COVARIANCE[] = true
        MMschur.invalidate_cache_validity!(m)
        @test isapprox(Σs[1], Σs[2], rtol = 1e-9)
    end
end

@testset "Structured third-order covariance in the Zygote rrule" begin
    m = FS2000
    vars = Symbol.(get_variables(m))
    p0 = copy(m.parameter_values)
    w = collect(range(0.5, 1.5, length = length(vars)))
    f(p) = (r = MMschur.calculate_third_order_moments(p, vars, m); sum(w .* [r[1][i, i] for i in eachindex(vars)]) + sum(r[1]) / 10)
    gs = map((true, false)) do flag
        MMschur.PRUNED_THIRD_ORDER_STRUCTURED_COVARIANCE[] = flag
        MMschur.invalidate_cache_validity!(m)
        Zygote.gradient(f, p0)[1]
    end
    MMschur.PRUNED_THIRD_ORDER_STRUCTURED_COVARIANCE[] = true
    @test isapprox(gs[1], gs[2], rtol = 1e-9)
end

@testset "Standard Schur QME path skips non-finite input" begin
    n = 3
    D = fill(NaN, 2n, 2n); E = Matrix{Float64}(ℒ.I, 2n, 2n)
    A = zeros(n, n); B = zeros(n, n); C = zeros(n, n)
    r = MMschur.qme_standard_schur_solve(A, B, C, D, E, nothing, nothing, n, n)
    @test r[3] == false
end

@testset "Packed symmetric-cube kernels match the full ones" begin
    Random.seed!(7)
    unpack(Yp, m) = begin
        Yf = zeros(eltype(Yp), size(Yp, 1), m^3)
        for a in 1:m, b in 1:m, c in 1:m
            x = sort([a, b, c], rev = true)
            Yf[:, ((a - 1) * m + (b - 1)) * m + c] = Yp[:, MMschur.packed3(x...)]
        end
        Yf
    end
    p, m, s = 3, 5, 4
    Yp = randn(p, MMschur.packed3_length(m)); A = randn(m, s)
    @test unpack(MMschur.packed_kron3_right(Yp, A), s) ≈ MMschur.kron_right3(unpack(Yp, m), A, A, A)
    Yc = complex.(Yp, randn(size(Yp))); Ac = complex.(A, randn(m, s))
    @test unpack(MMschur.packed_kron3_right(Yc, Ac), s) ≈ MMschur.kron_right3(unpack(Yc, m), Ac, Ac, Ac)
    Tm = ℒ.triu(randn(ComplexF64, p, p)) / 2; Th = ℒ.triu(randn(ComplexF64, m, m)) / 2
    Rp = randn(ComplexF64, p, MMschur.packed3_length(m))
    Yf = zeros(ComplexF64, p, m^3)
    MMschur.kron3_triangular!(Yf, Tm, Th, unpack(Rp, m), one(ComplexF64))
    @test unpack(MMschur.packed_kron3_triangular(Tm, Th, Rp), m) ≈ Yf
    # Stein Y = M Y H^{⊗3} + R with rank-deficient M, H and complex eigenvalues
    M = randn(4, 3) * randn(3, 4) / 4
    H = [0.5 -0.4 0.1 0.0 0.2; 0.4 0.5 0.0 0.1 0.0; 0.0 0.0 0.3 0.2 0.1; 0.0 0.0 0.0 0.0 0.0; 0.1 0.0 0.2 0.0 0.0]
    R = randn(4, MMschur.packed3_length(5))
    Yref, _ = MMschur.solve_kron3_stein(M, H, unpack(R, 5), algorithm = :schur)
    for alg in (:schur, :doubling, :gmres, :bicgstab)
        Ypk, res = MMschur.solve_kron3_stein_packed(M, H, R, algorithm = alg)
        @test res < 1e-10
        @test isapprox(unpack(Ypk, 5), Yref, rtol = 1e-9)
    end
end

@testset "ForwardDiff uses the Schur and structured paths" begin
    include("../models/FS2000.jl")
    m = FS2000
    Random.seed!(1)
    data = simulate(m, periods = 40, algorithm = :first_order)([:log_gy_obs, :log_gp_obs], :, :simulate)
    p0 = copy(m.parameter_values)
    for alg in (:second_order, :pruned_third_order)
        f(x) = get_loglikelihood(m, data, x, algorithm = alg)
        fd(x) = get_loglikelihood(m, data, x, algorithm = alg, sylvester_algorithm = [:doubling, :doubling])
        g = ForwardDiff.gradient(f, p0)
        @test isapprox(g, ForwardDiff.gradient(fd, p0), rtol = 1e-10)
        @test isapprox(g, Zygote.gradient(f, p0)[1], rtol = 1e-8)
    end
    vars = Symbol.(get_variables(m))
    w = collect(range(0.5, 1.5, length = length(vars)))
    fm(p) = (r = MMschur.calculate_third_order_moments(p, vars, m); sum(w .* [r[1][i, i] for i in eachindex(vars)]) + sum(r[1]) / 10)
    gs = map((true, false)) do flag
        MMschur.PRUNED_THIRD_ORDER_STRUCTURED_COVARIANCE[] = flag
        MMschur.invalidate_cache_validity!(m)
        ForwardDiff.gradient(fm, p0)
    end
    MMschur.PRUNED_THIRD_ORDER_STRUCTURED_COVARIANCE[] = true
    @test isapprox(gs[1], gs[2], rtol = 1e-10)
end

@testset "Closed-form pruned second-order covariance matches the augmented Lyapunov solve" begin
    include("../models/Smets_Wouters_2007.jl")
    for m in (FS2000, Smets_Wouters_2007)
        p0 = copy(m.parameter_values)
        get_solution(m, algorithm = :pruned_second_order)
        old = MMschur.calculate_second_order_moments_with_covariance(p0, m)
        new = MMschur.calculate_second_order_covariance(p0, m)
        @test new[4]
        @test isapprox(new[1], old[1], rtol = 1e-9)
        @test isapprox(new[2], old[3], rtol = 1e-9)

        w = collect(range(0.5, 1.5, length = size(old[1], 1)))
        f(p) = (s = get_statistics(m, p, algorithm = :pruned_second_order, mean = :all, variance = :all, covariance = :all);
                sum(w .* s[:variance]) + sum(s[:mean]) + sum(s[:covariance]) / 10)
        gs = map((true, false)) do flag
            MMschur.PRUNED_SECOND_ORDER_CLOSED_FORM[] = flag
            MMschur.invalidate_cache_validity!(m)
            (f(p0), Zygote.gradient(f, p0)[1])
        end
        MMschur.PRUNED_SECOND_ORDER_CLOSED_FORM[] = true
        @test isapprox(gs[1][1], gs[2][1], rtol = 1e-9)
        @test isapprox(gs[1][2], gs[2][2], rtol = 1e-8)
    end
end

@testset "Low-rank kron adjoint kernels match the loop kernels" begin
    Random.seed!(3)
    P3(n) = n * (n + 1) * (n + 2) ÷ 6
    nr, nc, q = 7, 5, 4
    X = randn(nr, nc)
    M1 = MMschur.sparse(randn(P3(nr), q) .* (rand(P3(nr), q) .< 0.05))
    M2 = randn(q, P3(nc))
    d1 = zeros(nr, nc); MMschur.mul_compressed_kron³_pullback!(d1, M1, M2, X)
    d2 = zeros(nr, nc); MMschur.mul_compressed_kron³_pullback_lowrank!(d2, M1, M2, X)
    @test isapprox(d1, d2, rtol = 1e-12)
    for p in 1:P3(9)
        i, j, k = MMschur.packed3_unpack(p)
        @test MMschur.packed3_index(i, j, k) == p && i >= j >= k
    end
    n1, m1, n2, m2 = 6, 9, 5, 4
    A = randn(n2, m2); B = randn(n1, m1)
    for M1 in (randn(n1 * n2, q), MMschur.sparse(randn(n1 * n2, q) .* (rand(n1 * n2, q) .< 0.2)))
        M2 = randn(q, m1 * m2)
        a1 = zeros(n2, m2); b1 = zeros(n1, m1); MMschur.mul_fill_kron_adjoint!(a1, b1, M1, M2, A, B)
        a2 = zeros(n2, m2); b2 = zeros(n1, m1); MMschur.mul_fill_kron_adjoint_lowrank!(a2, b2, M1, M2, A, B)
        @test isapprox(a1, a2, rtol = 1e-12)
        @test isapprox(b1, b2, rtol = 1e-12)
    end
end

@testset "Closed-form pruned third-order covariance matches the augmented Lyapunov solve" begin
    include("../models/Smets_Wouters_2007.jl")
    for m in (FS2000, Smets_Wouters_2007)
        p0 = copy(m.parameter_values)
        get_solution(m, algorithm = :pruned_third_order)
        old = MMschur.calculate_third_order_moments(p0, :full_covar, m)
        new = MMschur.calculate_third_order_covariance(p0, m)
        @test new[4]
        @test isapprox(new[1], old[1], rtol = 1e-9)
        @test isapprox(new[2], old[2], rtol = 1e-9)

        w = collect(range(0.5, 1.5, length = size(old[1], 1)))
        f(p) = (s = get_statistics(m, p, algorithm = :pruned_third_order, variance = :all, covariance = :all);
                sum(w .* s[:variance]) + sum(s[:covariance]) / 10)
        g = Zygote.gradient(f, p0)[1]
        if m === FS2000
            MMschur.PRUNED_THIRD_ORDER_CLOSED_FORM[] = false
            MMschur.invalidate_cache_validity!(m)
            g_old = Zygote.gradient(f, p0)[1]
            MMschur.PRUNED_THIRD_ORDER_CLOSED_FORM[] = true
            MMschur.invalidate_cache_validity!(m)
            @test isapprox(g, g_old, rtol = 1e-8)
        end
        # directional finite difference
        Random.seed!(4)
        d = randn(length(p0)) .* abs.(p0) .* 1e-6
        fd = (f(p0 + d) - f(p0 - d)) / 2
        @test isapprox(fd, ℒ.dot(g, d), rtol = 1e-5)
    end
end

# DispatchDoctor runs in error mode in this test set, so that the gradients also check that the
# derivative rules of the filters are type stable.
@testset "Likelihood pullbacks give the same gradient at each call" begin
    Random.seed!(5)
    observables = [:log_gp_obs, :log_gy_obs]
    data = simulate(FS2000, periods = 20)(observables, :, :simulate)
    p0 = copy(FS2000.parameter_values)

    for (algorithm, filter) in ((:first_order, :kalman),
                                (:first_order, :inversion),
                                (:pruned_second_order, :inversion),
                                (:second_order, :inversion),
                                (:pruned_third_order, :inversion),
                                (:third_order, :inversion),
                                (:pruned_second_order, :quadratic_kalman),
                                (:pruned_third_order, :cubic_kalman))
        f(p) = get_loglikelihood(FS2000, data, p, algorithm = algorithm, filter = filter)
        value, pullback = Zygote.pullback(f, p0)
        @test isfinite(value)
        first_gradient = copy(pullback(1.0)[1])
        @test isapprox(pullback(1.0)[1], first_gradient, rtol = 1e-12)
        @test isapprox(pullback(2.0)[1], 2 * first_gradient, rtol = 1e-12)

        d = randn(length(p0)) .* abs.(p0) .* 1e-5
        @test isapprox((f(p0 + d) - f(p0 - d)) / 2, ℒ.dot(first_gradient, d), rtol = 1e-5)
    end
end
