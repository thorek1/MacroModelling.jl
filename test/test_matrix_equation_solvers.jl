using Test
using MacroModelling
import LinearAlgebra as ℒ
import SparseArrays
import Zygote, ForwardDiff, FiniteDifferences
using Random

include("../models/FS2000.jl")

scale_radius(M, r) = M * r / maximum(abs, ℒ.eigvals(Matrix(M)))

const SOLVER_ALGORITHMS = (:doubling, :bartels_stewart, :bicgstab, :gmres, :dqgmres)

@testset verbose = true "Matrix equation solvers" begin
    Random.seed!(1)

    dense_factor(n) = scale_radius(randn(n, n), .8)
    sparse_factor(n) = scale_radius(SparseArrays.sprandn(n, n, .03) + 0.1 * ℒ.I, .8)

    n, m = 40, 60

    # Every solution is compared with the solution of the vectorised equation. The second solve
    # on the same workspace must not change the first solution.
    @testset "Sylvester, all formats and algorithms" begin
        sparse_C = SparseArrays.sprandn(n, m, .01)
        sparse_C[1, 1] = 1.0

        for A in (dense_factor(n), sparse_factor(n)), B in (dense_factor(m), sparse_factor(m)), C in (randn(n, m), sparse_C, zeros(n, m)), algorithm in SOLVER_ALGORITHMS
            workspace = MacroModelling.Sylvester_workspace()
            exact = reshape((ℒ.I - kron(Matrix(B)', Matrix(A))) \ vec(Matrix(C)), n, m)

            X, solved = MacroModelling.solve_sylvester_equation(A, B, C, workspace, sylvester_algorithm = algorithm)
            MacroModelling.solve_sylvester_equation(A, B, 2 * C, workspace, sylvester_algorithm = algorithm)

            @test solved
            @test isapprox(Matrix(X), exact, rtol = 1e-9, atol = 1e-12)
        end
    end

    @testset "Lyapunov, all formats and algorithms" begin
        root = randn(n, n)
        sparse_C = SparseArrays.sprandn(n, n, .01)
        sparse_C[1, 1] = 1.0

        for A in (dense_factor(n), sparse_factor(n)), C in (root * root', randn(n, n), sparse_C, zeros(n, n)), algorithm in SOLVER_ALGORITHMS
            workspace = MacroModelling.Lyapunov_workspace(n)
            exact = reshape((ℒ.I - kron(Matrix(A), Matrix(A))) \ vec(Matrix(C)), n, n)

            X, solved = MacroModelling.solve_lyapunov_equation(A, C, workspace, lyapunov_algorithm = algorithm)
            MacroModelling.solve_lyapunov_equation(A, 2 * C, workspace, lyapunov_algorithm = algorithm)

            @test solved
            @test isapprox(Matrix(X), exact, rtol = 1e-9, atol = 1e-12)
        end
    end

    # A pullback must use the solution and the powers of its own forward pass, also when the
    # workspace was used for another equation in between.
    @testset "Pullback after another solve on the workspace ($algorithm)" for algorithm in (:doubling, :bicgstab)
        k, l = 6, 7
        A₁, B₁, C₁ = dense_factor(k), dense_factor(l), randn(k, l)
        A₂, B₂, C₂ = dense_factor(k), dense_factor(l), randn(k, l)
        D₁, D₂ = randn(k, k), randn(k, k)
        W, V = randn(k, l), randn(k, k)
        fdm = FiniteDifferences.central_fdm(5, 1)

        sylvester(workspace) = (A, B, C) -> sum(W .* MacroModelling.solve_sylvester_equation(A, B, C, workspace, sylvester_algorithm = algorithm)[1])
        lyapunov(workspace) = (A, C) -> sum(V .* MacroModelling.solve_lyapunov_equation(A, C, workspace, lyapunov_algorithm = algorithm)[1])

        for (f, first_input, second_input) in ((sylvester(MacroModelling.Sylvester_workspace()), (A₁, B₁, C₁), (A₂, B₂, C₂)),
                                                (lyapunov(MacroModelling.Lyapunov_workspace(k)), (A₁, D₁), (A₂, D₂)))
            _, pullback = Zygote.pullback(f, first_input...)
            Zygote.pullback(f, second_input...)
            gradient = pullback(1.0)

            @test all(isapprox.(gradient, FiniteDifferences.grad(fdm, f, first_input...), rtol = 1e-6))
        end
    end

    # FS2000 has 4 states, for which two blocks of the third-order system have the same size
    @testset "Block method for the pruned third-order covariance" begin
        get_std(FS2000, algorithm = :pruned_third_order)
        vars = FS2000.constants.post_model_macro.var

        # The cached covariance would be returned otherwise
        covariance(block) = (MacroModelling.clear_solution_caches!(FS2000, :pruned_third_order); MacroModelling.calculate_third_order_moments(FS2000.parameter_values, vars, FS2000,
                                                                        covariance = vars,
                                                                        third_order_block_lyapunov_method = block)[1])

        structured = MacroModelling.PRUNED_THIRD_ORDER_STRUCTURED_COVARIANCE[]
        closed_form = MacroModelling.PRUNED_THIRD_ORDER_CLOSED_FORM[]
        MacroModelling.PRUNED_THIRD_ORDER_STRUCTURED_COVARIANCE[] = false
        MacroModelling.PRUNED_THIRD_ORDER_CLOSED_FORM[] = false

        full_solve, block_solve = covariance(false), covariance(true)

        MacroModelling.PRUNED_THIRD_ORDER_STRUCTURED_COVARIANCE[] = structured
        MacroModelling.PRUNED_THIRD_ORDER_CLOSED_FORM[] = closed_form

        @test isapprox(full_solve, block_solve, rtol = 1e-10)
    end
end

@testset "Kalman filter gradient with missing data (ForwardDiff)" begin
    observables = [:log_gp_obs, :log_gy_obs]

    Random.seed!(1)
    data = simulate(FS2000, periods = 20)(observables, :, :simulate)
    data[1, 3] = NaN
    data[:, 7] .= NaN

    llh(p) = get_loglikelihood(FS2000, data, p, filter = :kalman, presample_periods = 2)

    @test isapprox(ForwardDiff.gradient(llh, FS2000.parameter_values), Zygote.gradient(llh, FS2000.parameter_values)[1], rtol = 1e-7)
end
