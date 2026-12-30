using Test
using MacroModelling
using LinearAlgebra
using Random

# A nonlinear economy with a floor on the interest rate and a ceiling on a tax.
# The tax enters its equation through a product, so that the constraint is not
# linear in it. All distances (the shocks, the way to the bounds) are
# proportional to `scale`.
@model piecewise_obc_economy begin
    exp(-y[0]) = β * exp(d[0] - y[1] - p[1]) * (1 + i[0])

    exp(p[0]) - 1 = β * (exp(p[1]) - 1) + 0.1 * (exp(2 * y[0] + tax[0]) - 1)

    i[0] = max(1 / β - 1 - 0.02 * scale, 1 / β - 1 + 1.5 * (p[0] - target) + 0.3 * y[0])

    exp(tax[0]) = exp(0.5 * tax[-1]) * (1 + min(0.004 * scale, 0.4 * y[0]))

    d[0] = 0.5 * d[-1] + 0.002 * scale * e[x]
end

@parameters piecewise_obc_economy silent = true begin
    β = 0.99
    scale = 1.0
    p[ss] = 0 | target
end

include(joinpath(@__DIR__, "..", "models", "Gali_2015_chapter_3_obc.jl"))

const PIECEWISE_OBC_ALGORITHMS = [:first_order, :second_order, :pruned_second_order, :third_order, :pruned_third_order]


function piecewise_obc_test_solution(𝓂, algorithm)
    MacroModelling.solve!(𝓂, algorithm = algorithm, dynamics = true, silent = true)

    return MacroModelling.get_piecewise_obc_solution!(𝓂, algorithm)
end


# Largest residual of the equations in a period in which a constraint binds, with
# the expectation over next period's shock (three Gauss-Hermite nodes).
function piecewise_obc_residual(𝓂, algorithm, scale, start, regime)
    β = 0.99
    MacroModelling.write_parameters_input!(𝓂, :scale => scale, verbose = false)
    sol = piecewise_obc_test_solution(𝓂, algorithm)

    T = 𝓂.constants.post_model_macro
    nsss = 𝓂.caches.non_stochastic_steady_state[1:T.nVars]
    y, p, i, tax, d = [findfirst(==(v), T.var) for v in (:y, :p, :i, :tax, :d)]

    before = zeros(T.nVars)
    before[d] = start * scale
    before[tax] = 0.002 * scale

    shock = innovation -> innovation * (T.exo .== :e)

    today, regimes, misfit = MacroModelling.piecewise_obc_step(sol, [before], shock(0.3), nothing)

    @test length(regimes) >= 2 && regimes[1] == regime
    @test misfit < 1e-3

    x = vec(today)

    euler, inflation = 0.0, 0.0
    for (node, weight) in ((0.0, 2 / 3), (sqrt(3), 1 / 6), (-sqrt(3), 1 / 6))
        next, next_regimes, _ = MacroModelling.piecewise_obc_step(sol, [x], shock(node), nothing)
        @test next_regimes == regimes[2:end]
        x′ = vec(next) + nsss
        euler += weight * exp(-x′[y] - x′[p])
        inflation += weight * (exp(x′[p]) - 1)
    end

    x += nsss
    before += nsss

    return maximum(abs, [β * exp(x[d]) * (1 + x[i]) * euler - exp(-x[y]),
                        β * inflation + 0.1 * (exp(2 * x[y] + x[tax]) - 1) - (exp(x[p]) - 1),
                        x[i] - max(1 / β - 1 - 0.02 * scale, 1 / β - 1 + 1.5 * x[p] + 0.3 * x[y]),
                        exp(x[tax]) - exp(0.5 * before[tax]) * (1 + min(0.004 * scale, 0.4 * x[y]))])
end


@testset verbose = true "Piecewise solution for occasionally binding constraints" begin
    # The policy before the policy of the model, with no constraint binding, is
    # the policy of the model.
    @testset "Backward step reproduces the solution, order $order" for (order, algorithm) in enumerate([:first_order, :second_order, :third_order])
        for 𝓂 in (piecewise_obc_economy, Gali_2015_chapter_3_obc)
            sol = piecewise_obc_test_solution(𝓂, algorithm)
            root = sol.root[].𝐒
            before = MacroModelling.policy_before_coefficients(sol, root, UInt64(0))

            for k in 1:order
                @test isapprox(before[k], root[k], rtol = 1e-10)
            end
        end
    end

    # With all distances halved, the residual falls by 2^(order + 1).
    @testset "Residuals fall with the order, $algorithm" for (order, algorithm) in enumerate([:first_order, :second_order, :third_order])
        for (start, regime) in ((0.125, 1), (-0.085, 2))
            residuals = [piecewise_obc_residual(piecewise_obc_economy, algorithm, scale, start, regime) for scale in (1.0, 0.5, 0.25)]

            @test residuals[1] > 0.75 * 2^(order + 1) * residuals[2]
            @test residuals[2] > 0.75 * 2^(order + 1) * residuals[3]
        end
    end
    # The interest rate of the Gali model hits its floor. The reference values are
    # those of the Rust version: Y, Pi, S and R in periods 1 to 3 (deviations from
    # the non-stochastic steady state).
    @testset "Path at the bound" begin
        𝓂 = Gali_2015_chapter_3_obc
        𝓂_parameters = [:R̄ => 1.006, :std_a => 0.0015, :std_z => 0.005, :std_nu => 0.0005]

        references = Dict(
            :first_order => [-1.22464511534961136e-2 -4.92562098265972911e-3 -4.34979434884199840e-3
                            -3.95542751888247959e-3 -1.76143651132942055e-3 -1.98859785224298705e-3
                            0 0 0
                            -4.10101010101016072e-3 -3.32309844922037967e-3 -3.59079699911856245e-3],
            :second_order => [-1.25833607008355511e-2 -5.46873566911624219e-3 -4.87998099961005349e-3
                            -3.85585208881380256e-3 -1.58380218875353411e-3 -1.82550033611863214e-3
                            1.12646929371356514e-3 1.01140280025215686e-3 9.87785254033067724e-4
                            -4.10101010101016072e-3 -3.12512564572112834e-3 -3.41240637773218905e-3],
            :pruned_second_order => [-1.25833607008355511e-2 -5.48734458391009726e-3 -4.91432573482175790e-3
                            -3.85585208881380342e-3 -1.57888704578107138e-3 -1.81211080640819176e-3
                            1.12646929371356492e-3 1.06824338829317645e-3 1.08590808331195695e-3
                            -4.10101010101016072e-3 -3.11969968688857995e-3 -3.39631269764775279e-3],
            :third_order => [-1.25449318704505524e-2 -5.44320263958248448e-3 -4.85128146087520588e-3
                            -3.85397188034019905e-3 -1.59602964773440724e-3 -1.83564585062334618e-3
                            1.02668151075916043e-3 9.36097951550743791e-4 9.24776128810059933e-4
                            -4.10101010101016072e-3 -3.14034059837913371e-3 -3.42404857949096548e-3],
            :pruned_third_order => [-1.25449318704505524e-2 -5.43633222909547294e-3 -4.84065308737648657e-3
                            -3.85397188034019992e-3 -1.59790536886638031e-3 -1.83924716477299496e-3
                            1.02668151075916043e-3 9.25437880759885688e-4 9.03673389463034000e-4
                            -4.10101010101016072e-3 -3.14230471528689813e-3 -3.42813829348460235e-3])

        shocks = zeros(𝓂.constants.post_model_macro.nExo, 3)
        exo = 𝓂.constants.post_model_macro.exo
        shocks[findfirst(==(:eps_z), exo), :] = [4, 0, 1]
        shocks[findfirst(==(:eps_a), exo), 3] = 0.5

        path = (algorithm; kwargs...) -> Matrix(get_irf(𝓂;
                                                        parameters = 𝓂_parameters,
                                                        algorithm = algorithm,
                                                        shocks = shocks,
                                                        variables = [:Pi, :R, :S, :Y],
                                                        levels = true,
                                                        kwargs...)[:, 1:3, 1])

        for algorithm in PIECEWISE_OBC_ALGORITHMS
            levels = path(algorithm)
            nsss = 𝓂.caches.non_stochastic_steady_state[indexin([:Pi, :R, :S, :Y], 𝓂.constants.post_model_macro.var)]

            @test isapprox((levels .- nsss)[[4, 1, 3, 2], :], references[algorithm], rtol = 1e-7)

            # The interest rate is on its floor, without truncation error.
            @test isapprox(levels[2, 1], 1.006, atol = 1e-12)

            @test path(algorithm, ignore_obc = true)[2, 1] < 1.006
        end

        # Where no constraint binds, the solution is that of the model.
        shocks ./= 100
        for algorithm in PIECEWISE_OBC_ALGORITHMS
            @test isapprox(path(algorithm), path(algorithm, ignore_obc = true), rtol = 1e-10)
        end
    end
    # The path is checked beyond the last period in which the constraint binds,
    # however late that is.
    @testset "Long spell at the bound" begin
        𝓂 = piecewise_obc_economy
        MacroModelling.write_parameters_input!(𝓂, :scale => 1.0, verbose = false)
        sol = piecewise_obc_test_solution(𝓂, :first_order)

        before = zeros(𝓂.constants.post_model_macro.nVars)
        before[findfirst(==(:d), 𝓂.constants.post_model_macro.var)] = -0.002 * 2.0^45

        today, regimes, _ = MacroModelling.piecewise_obc_step(sol, [before], [0.0], nothing)
        @test length(regimes) > 40

        _, next_regimes, _ = MacroModelling.piecewise_obc_step(sol, [vec(today)], [0.0], nothing)
        @test next_regimes == regimes[2:end]
    end
    @testset "Impulse responses" begin
        𝓂 = Gali_2015_chapter_3_obc

        # Where no constraint binds, the generalised response is that of the model.
        response = ignore_obc -> begin
            Random.seed!(1)
            get_irf(𝓂, parameters = :R̄ => 0.5, algorithm = :pruned_second_order, ignore_obc = ignore_obc,
                    generalised_irf = true, generalised_irf_warmup_iterations = 10, generalised_irf_draws = 3)
        end
        @test isapprox(response(false), response(true), rtol = 1e-10)

        # A response without a solution does not stop those to the other shocks.
        constants = 𝓂.constants
        n = constants.post_model_macro.nVars
        responses = @test_logs (:warn, "No solution in period: 1") MacroModelling.irf((states, shocks) -> (states .+ 1, shocks[1] == 0), 
                                                                                        zeros(n), zeros(n), constants, periods = 3)
        @test all(iszero, responses[:, :, 1])
        @test all(responses[:, 3, 2:end] .== 3)
    end
    # The constraints of an existing model are not parsed a second time.
    @testset "Update equations" begin
        𝓂 = Gali_2015_chapter_3_obc
        path = () -> get_irf(𝓂, parameters = :R̄ => 1.006, shocks = :eps_z, shock_size = 4, variables = [:R, :Y], levels = true)

        before = path()
        update_equations!(𝓂, "C[0] = Y[0]", "C[0] = Y[0] + 0 * A[0]")
        @test isapprox(path(), before, rtol = 1e-10)

        # A second constraint, which does not bind
        update_equations!(𝓂, "M_real[0] = Y[0] / R[0] ^ η", "M_real[0] = max(0.5, Y[0] / R[0] ^ η)")
        @test length(𝓂.equations.obc_constraints) == 2
        @test isapprox(path(), before, rtol = 1e-10)
    end
end
