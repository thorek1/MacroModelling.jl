using Test
using MacroModelling
import LinearAlgebra as ℒ

function nonlinear_problem(func!, jac!, n::Int)
    jac_buffer = zeros(n, n)
    workspace = MacroModelling.Nonlinear_solver_workspace(zeros(n), 
                                                            jac_buffer, 
                                                            MacroModelling.cholesky_cache(Matrix(1.0 * ℒ.I(n)), zeros(n)), 
                                                            MacroModelling.lu_cache(jac_buffer, zeros(n)))

    return MacroModelling.function_and_jacobian(func!, jac!, workspace)
end

@testset "Trust region solver" begin
    solver_params = MacroModelling.DEFAULT_SOLVER_PARAMETERS[1]
    no_pars = Float64[]

    @testset "badly scaled system with a restricted domain" begin
        # solution: capital = 5000, labour = 0.3, price = 1e-3; log and powers are not defined for negative values
        capital, labour, price = 5000.0, 0.3, 1e-3

        func!(out, x, p) = begin
            out[1] = log(x[1]) + 3 * log(x[2]) - log(capital) - 3 * log(labour)
            out[2] = 1e6 * (x[1]^0.3 * x[2]^0.7 * x[3] - capital^0.3 * labour^0.7 * price)
            out[3] = x[2] / x[3] - labour / price
            return nothing
        end

        jac!(J, x, p) = begin
            J .= [1 / x[1]  3 / x[2]  0
                  3e5 * x[1]^-0.7 * x[2]^0.7 * x[3]  7e5 * x[1]^0.3 * x[2]^-0.3 * x[3]  1e6 * x[1]^0.3 * x[2]^0.7
                  0  1 / x[3]  -x[2] / x[3]^2]
            return nothing
        end

        problem = nonlinear_problem(func!, jac!, 3)

        for solver in (MacroModelling.trust_region, MacroModelling.trust_region_scaled), start in (0.7688, 1.0, 1.5)
            solution, info = solver(problem, fill(start, 3), no_pars, fill(eps(), 3), fill(1e12, 3), solver_params, tol = MacroModelling.Tolerances(nsss = (acceptance_tol = 1e-9,)))
            
            @test info[4] < 1e-9
            @test isapprox(solution, [capital, labour, price], rtol = 1e-8)
        end
    end

    @testset "solution at the side of an active bound" begin
        # roots at (1, 1) and (-1, 1); the bounds only allow the first one and the start is at the lower bound
        func!(out, x, p) = (out[1] = x[1]^2 - x[2]; out[2] = x[2] - 1; nothing)
        jac!(J, x, p) = (J .= [2 * x[1] -1; 0 1]; nothing)

        problem = nonlinear_problem(func!, jac!, 2)

        solution, info = MacroModelling.trust_region(problem, [0.5, 3.0], no_pars, [0.5, -5.0], [10.0, 5.0], solver_params)

        @test info[4] < 1e-12
        @test isapprox(solution, [1.0, 1.0], rtol = 1e-12)
    end

    @testset "reports failure if there is no root" begin
        func!(out, x, p) = (out[1] = x[1]^2 + 1; nothing)
        jac!(J, x, p) = (J[1,1] = 2 * x[1]; nothing)

        solution, info = MacroModelling.trust_region(nonlinear_problem(func!, jac!, 1), [2.0], no_pars, [-10.0], [10.0], solver_params)

        @test info[4] >= 1
    end
end


@testset "Variables without a steady state equation" begin
    @testset "variable cancels from the steady state" begin
        @model NSSS_CANCELLED begin
            y[0] = ρ * y[-1] + (1 - ρ) * 2 + σ * e[x]
            m[0] = m[-1] + y[0] - 2
            one[0] = one[-1]
        end

        @parameters NSSS_CANCELLED silent = true begin
            ρ = 0.5
            σ = 0.1
        end

        SS = get_steady_state(NSSS_CANCELLED, derivatives = false)

        @test SS(:y) ≈ 2
        # indeterminate variables take the default value
        @test SS(:m) == 0
        @test SS(:one) == 0

        # the redundant equation must hold: m[0] = m[-1] + y[0] - 2 has no steady state for a different mean of y
        irf = get_irf(NSSS_CANCELLED, shocks = :e)
        @test irf(:m, 1, :e) ≈ 0.1
        @test irf(:m, 2, :e) ≈ 0.15
    end

    @testset "calibrated drift" begin
        @model NSSS_DRIFT begin
            y[0] = ρ * y[-1] + (1 - ρ) * 2 + σ * e[x]
            m[0] = m[-1] + y[0] - 1.5 + drift
        end

        @parameters NSSS_DRIFT silent = true begin
            ρ = 0.5
            σ = 0.1
            m[ss] = 3 | drift
        end

        SS = get_steady_state(NSSS_DRIFT, derivatives = false)

        @test SS(:y) ≈ 2
        @test SS(:m) ≈ 3
        @test SS(:drift) ≈ -0.5
    end
end


@testset "Variable which is zero in a block of equations" begin
    # dw = 0 at the steady state reduces the first equation of rw to rw = 0; this equation must stay in the block
    # when rw is replaced by πw - π
    @model NSSS_ZERO begin
        dw[0] = w[0] - w[-1]
        rw[0] = dw[0] / (w[0] - dw[0])
        rw[0] = πw[0] - π[0]
        w[0] = 4 * exp(10 * (πw[0] - πbar)) * exp(σ * e[x])
        w[0]^0.5 = 2 * exp(π[0] - πbar)
    end

    @parameters NSSS_ZERO silent = true begin
        πbar = 0.02
        σ = 0.01
    end

    SS = get_steady_state(NSSS_ZERO, derivatives = false)

    @test isapprox(SS(:rw), 0, atol = 1e-10)
    @test SS(:πw) ≈ 0.02
    @test SS(:π) ≈ 0.02
    @test SS(:w) ≈ 4
end


@testset "Steady state check with auxiliary variables" begin
    # the lags of `a` and the lagged shock add auxiliary variables which sort before `b`
    @model NSSS_LAGS begin
        a[0] = 0.4 * a[-3] + 0.6 + σ * e[x-1]
        b[0] = 0.5 * b[-1] + 1 + a[0]
    end

    @parameters NSSS_LAGS silent = true begin
        σ = 0.1
    end

    SS = get_steady_state(NSSS_LAGS, derivatives = false)

    @test SS(:a) ≈ 1
    @test SS(:b) ≈ 4
end


@testset "Steady state check with an occasionally binding constraint" begin
    # the lagged shocks of the constraint stay unknowns and sort between the variables and the calibrated parameter
    @model NSSS_OBC begin
        Y[0] = 0.9 * Y[-1] + 0.1 * ybar + 0.05 * ε[x]
        C[0] = κ * Y[0]^2 - 0.02 * B[-1]
        0 = max(B[0] - m * Y[0], -λ[0])
        λ[0] = 0.1 * C[0] - 0.05 * C[1]
    end

    @parameters NSSS_OBC silent = true begin
        ybar = 1.2
        m = 0.5
        C[ss] = 1 | κ
    end

    SS = get_steady_state(NSSS_OBC)

    # C = 1, B = m * ybar and κ = (1 + 0.02 * m * ybar) / ybar^2
    @test SS(:κ, :Steady_state) ≈ (1 + 0.02 * 0.5 * 1.2) / 1.2^2
    @test SS(:κ, :m) ≈ 0.02 / 1.2
    @test SS(:κ, :ybar) ≈ -2 / 1.2^3 - 0.02 * 0.5 / 1.2^2
end


@testset "Exponential of a negative expression" begin
    # the auxiliary variables for the arguments of exp are negative at the steady state
    @model NSSS_EXP begin
        z[0] = 0.5 * z[-1] - 1 + σ * e[x]
        y[0] = 3 * exp(2 * z[0] + 1) + 0.2 * y[-1]
        k[0] = exp(z[0] - 0.3 * k[-1])^0.5 - 0.1
    end

    @parameters NSSS_EXP silent = true begin
        σ = 0.1
    end

    SS = get_steady_state(NSSS_EXP, derivatives = false)

    @test SS(:z) ≈ -2
    @test SS(:y) ≈ 3 * exp(-3) / 0.8
    @test SS(:k) ≈ exp(-2 - 0.3 * SS(:k))^0.5 - 0.1
end


@testset "Equation without a solution at the parameters" begin
    # p1 and p2 are negative if g1 and g2 are negative; the powers and the logarithm are then not defined
    @model NSSS_DOMAIN begin
        p1[0] = 0.5 * p1[-1] + g1
        p2[0] = 0.5 * p2[-1] + g2
        w[0] = log(p1[0]^0.1 * p2[0]^0.9) + σ * e[x]
    end

    @parameters NSSS_DOMAIN silent = true begin
        g1 = 0.5
        g2 = 1.0
        σ = 0.1
    end

    SS_and_pars, (solution_error, _) = MacroModelling.get_NSSS_and_parameters(NSSS_DOMAIN, [0.5, 1.0, 0.1])
    @test solution_error < 1e-12
    @test SS_and_pars ≈ [1, 2, 0.9 * log(2)]

    _, (solution_error, _) = MacroModelling.get_NSSS_and_parameters(NSSS_DOMAIN, [-0.01, -0.01, 0.1])
    @test solution_error > 1e-6
end


@testset "Selection of the solution" begin
    # k = 0 also satisfies the equations; log(k) rules it out
    @model NSSS_TWO_ROOTS begin
        k[0] = s * k[-1]^α * n[0]^(1 - α) + (1 - δ) * k[-1] + σ * e[x]
        n[0] = n[-1]^0.5 * (k[-1] / 4)^0.1 
        lk[0] = log(k[0])
    end

    @testset "guess $guess" for guess in (Dict{Symbol, Float64}(), Dict(:k => 1e-6), Dict(:k => 1e-6, :n => 1e-6), Dict(:n => 1.0))
        @eval @parameters NSSS_TWO_ROOTS silent = true guess = $guess begin
            α = 0.3
            s = 0.2
            δ = 0.1
            σ = 0.01
        end

        SS = get_steady_state(NSSS_TWO_ROOTS, derivatives = false)

        # n = (k / 4)^0.2 and δ * k = s * k^α * n^(1 - α)
        k = (0.2 / 0.1 * 4^(-0.2 * 0.7))^(1 / (1 - 0.3 - 0.2 * 0.7))
        @test SS(:k) ≈ k
        @test SS(:n) ≈ (k / 4)^0.2
    end

    @testset "zero steady state of a linear model" begin
        @model NSSS_LINEAR begin
            y[0] = y[1] - (r[0] - p[1]) + 0.3 * g[0]
            p[0] = 0.99 * p[1] + 0.1 * y[0]
            r[0] = 1.5 * p[0] + 0.1 * y[0]
            g[0] = 0.8 * g[-1] + σ * e[x]
        end

        @parameters NSSS_LINEAR silent = true begin
            σ = 0.1
        end

        @test all(iszero, get_steady_state(NSSS_LINEAR, derivatives = false))
    end
end


@testset "Calibration path" begin
    # only the calibration equation determines the level of the random walk `a`
    @model NSSS_LEVEL begin
        a[0] = a[-1] + drift + σ * e[x]
        y[0] = exp(a[0]) * k[-1]^α * n^(1 - α)
        1 / c[0] = β / c[1] * (α * exp(a[1]) * (k[0] / n)^(α - 1) + 1 - δ)
        y[0] = c[0] + k[0] - (1 - δ) * k[-1]
    end

    @parameters NSSS_LEVEL silent = true begin
        σ = 0.01
        β = 0.99
        α = 0.3
        δ = 0.025
        n = 1 / 3
        ȳ = 5
        y[ss] = ȳ | drift
    end

    @testset "target $ȳ" for ȳ in (0.5, 5.0, 50.0)
        parameters = [0.01, 0.99, 0.3, 0.025, ȳ, 1 / 3] # ȳ is before n, which has an expression as its value
        guess = MacroModelling.solve_nsss_by_calibration_path(parameters, NSSS_LEVEL, false)
        @test guess[end] == parameters

        # with this guess, the steps of the steady state solver only have to confirm the solution
        SS_and_pars, (solution_error, iterations), _ = MacroModelling.solve_nsss_steps(
            parameters, NSSS_LEVEL, MacroModelling.Tolerances(), false, true, guess, MacroModelling.DEFAULT_SOLVER_PARAMETERS, 1)
        @test solution_error < 1e-12
        @test iterations <= 5

        k = 0.3 * ȳ / (1 / 0.99 - 1 + 0.025)
        @test SS_and_pars ≈ [log(ȳ / (k^0.3 * (1 / 3)^0.7)), ȳ - 0.025 * k, k, ȳ, 0]
    end

    # every equation of this model contains information about the levels of the variables
    @model NSSS_NO_LEVEL begin
        y[0] = ρ * y[-1] + (1 - ρ) * ȳ + σ * e[x]
    end

    @parameters NSSS_NO_LEVEL silent = true begin
        ρ = 0.5
        σ = 0.1
        y[ss] = 2 | ȳ
    end

    @test isempty(MacroModelling.solve_nsss_by_calibration_path(NSSS_NO_LEVEL.parameter_values, NSSS_NO_LEVEL, false))
end
