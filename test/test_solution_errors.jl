using Test
using MacroModelling
import MacroModelling: solution_errors, normal_quadrature, get_relevant_steady_states
import LinearAlgebra as ℒ
import MacroModelling: parse_algorithm_to_state_update
import Random

@testset verbose = true "Solution errors" begin
    @testset "Quadrature" begin
        for (n, nodes_per_shock) in ((1, 5), (2, 4), (3, :auto), (6, :auto), (7, :auto), (12, :auto))
            nodes, weights = normal_quadrature(n, nodes_per_shock)

            @test size(nodes) == (n, length(weights))
            @test sum(weights) ≈ 1
            @test isapprox(nodes * weights, zeros(n), atol = 1e-12)
            @test nodes * ℒ.Diagonal(weights) * nodes' ≈ ℒ.I(n)
            @test (nodes .^ 4) * weights ≈ fill(3, n)

            if n > 1
                @test sum(weights .* nodes[1,:] .^ 2 .* nodes[2,:] .^ 2) ≈ 1
            end
        end

        @test normal_quadrature(0, :auto) == (zeros(0, 1), [1.0])
        @test_throws AssertionError normal_quadrature(1, 0)
        @test_throws AssertionError normal_quadrature(1, :all)
    end

    @model RBC_errors begin
        1 / c[0] = (β / c[1]) * (α * exp(z[1]) * k[0]^(α - 1) + (1 - δ))
        c[0] + k[0] = (1 - δ) * k[-1] + q[0]
        q[0] = exp(z[0]) * k[-1]^α
        z[0] = ρ * z[-1] + std_z * eps_z[x]
    end

    @parameters RBC_errors silent = true begin
        std_z = 0.01
        ρ = 0.2
        δ = 0.02
        α = 0.5
        β = 0.95
    end

    # Past states with capital `x` away from the relevant steady state
    function past_states(algorithm, xs)
        _, _, SSS_delta = get_relevant_steady_states(RBC_errors, algorithm)
        capital = get_variables(RBC_errors) .== "k"
        if algorithm == :pruned_second_order
            [[capital * x, -SSS_delta] for x in xs]
        elseif algorithm == :pruned_third_order
            [[capital * x, -SSS_delta, zero(SSS_delta)] for x in xs]
        else
            [capital * x - SSS_delta for x in xs]
        end
    end

    @testset "Against the equations written by hand: $algorithm" for algorithm in (:first_order, :second_order, :pruned_second_order, :third_order, :pruned_third_order)
        solve!(RBC_errors, algorithm = algorithm, dynamics = true)

        std_z, ρ, δ, α, β = RBC_errors.parameter_values
        SS = get_steady_state(RBC_errors, derivatives = false)
        cˢ, kˢ, qˢ = SS(:c), SS(:k), SS(:q)

        states = past_states(algorithm, [-0.8, 0.5])
        errors = solution_errors(RBC_errors, algorithm, states, euler_errors = false)

        residuals = solution_errors(RBC_errors, algorithm, states, euler_errors = false, dimensionless = false)

        nodes, weights = normal_quadrature(1, 11)

        for (i, past) in enumerate(states)
            # Two periods from `get_irf`: no shock, then the shock of the node
            initial_state = past isa Vector{Float64} ? past + collect(SS) : past
            paths = [get_irf(RBC_errors, algorithm = algorithm, initial_state = initial_state, levels = true, periods = 2, shocks = [0.0 ε])[:,:,1] for ε in nodes[1,:]]

            k₋₁ = (past isa Vector{Float64} ? past : sum(past))[2] + kˢ
            c, k, q, z = [only(paths[1](v, 1)) for v in (:c, :k, :q, :z)]

            marginal_utility = sum(w * β / p(:c, 2) * (α * exp(p(:z, 2)) * k^(α - 1) + 1 - δ) for (w, p) in zip(weights, paths))

            @test isapprox(residuals[:, i],
                            [1 / c - marginal_utility,
                                c + k - (1 - δ) * k₋₁ - q,
                                q - exp(z) * k₋₁^α,
                                z], rtol = 1e-6, atol = 1e-13)

            # Consumption with which the Euler equation holds, capital with which the resource
            # constraint holds, and output with which the production function holds
            @test isapprox(errors[:, i],
                            [1 - 1 / marginal_utility / c,
                                1 - ((1 - δ) * k₋₁ + q - c) / k,
                                1 - exp(z) * k₋₁^α / q,
                                z], rtol = 1e-6, atol = 1e-13)
            @test abs(errors[1, i]) > 1e-11
        end
    end

    @testset "Order of the error" begin
        # Without risk the error is of one order more than the solution.
        for (algorithm, order) in ((:first_order, 1), (:second_order, 2), (:third_order, 3))
            solve!(RBC_errors, algorithm = algorithm, dynamics = true, parameters = :std_z => 1e-8)
            errors = maximum(abs, solution_errors(RBC_errors, algorithm, past_states(algorithm, [0.2, 0.4]), euler_errors = false), dims = 1)
            @test isapprox(log2(errors[2] / errors[1]), order + 1, atol = 0.15)
        end
        solve!(RBC_errors, parameters = :std_z => 0.01)
    end

    @testset "Approximation error and risk" begin
        solve!(RBC_errors, algorithm = :first_order, dynamics = true)

        std_z, ρ, δ, α, β = RBC_errors.parameter_values
        SS = get_steady_state(RBC_errors, derivatives = false)
        cˢ, kˢ, qˢ = SS(:c), SS(:k), SS(:q)

        # Without risk there are no shocks in the next period. At first order the solution
        # has no risk terms.
        state = (get_variables(RBC_errors) .== "k") * 0.3
        path = get_irf(RBC_errors, initial_state = state + collect(SS), levels = true, periods = 2, shocks = :none)[:,:,1]
        k₋₁ = kˢ + 0.3
        c, c₁, k, q, z₁ = path(:c, 1), path(:c, 2), path(:k, 1), path(:q, 1), path(:z, 2)
        c_implied = c₁ / (β * (α * exp(z₁) * k^(α - 1) + 1 - δ))

        approximation = solution_errors(RBC_errors, :first_order, [state], euler_errors = false, risk = false)

        @test isapprox(approximation[:, 1], [1 - c_implied / c, 1 - ((1 - δ) * k₋₁ + q - c) / k, 1 - k₋₁^α / q, 0], rtol = 1e-6, atol = 1e-13)
        @test abs(solution_errors(RBC_errors, :first_order, [zero(state)], euler_errors = false)[1]) > 1e-8

        # The approximation error is zero at the non-stochastic steady state and of one order
        # more than the solution away from it.
        for (algorithm, order) in ((:first_order, 1), (:second_order, 2), (:pruned_second_order, 2), (:third_order, 3), (:pruned_third_order, 3))
            solve!(RBC_errors, algorithm = algorithm, dynamics = true)

            capital = get_variables(RBC_errors) .== "k"
            states = map([0.0, 0.2, 0.4]) do x
                algorithm == :pruned_second_order ? [capital * x, zero(capital) * 0.0] :
                algorithm == :pruned_third_order ? [capital * x, zero(capital) * 0.0, zero(capital) * 0.0] :
                capital * x
            end

            approximation = solution_errors(RBC_errors, algorithm, states, euler_errors = false, risk = false)

            @test maximum(abs, approximation[:, 1]) < 1e-12
            @test isapprox(log2(maximum(abs, approximation[:, 3]) / maximum(abs, approximation[:, 2])), order + 1, atol = 0.15)
        end
    end

    # Textbook Euler equation errors: consumption from the policy function, output and
    # capital from the production function and the resource constraint
    @testset "Euler errors: $algorithm" for algorithm in (:first_order, :third_order, :pruned_third_order)
        solve!(RBC_errors, algorithm = algorithm, dynamics = true)

        std_z, ρ, δ, α, β = RBC_errors.parameter_values
        SS = get_steady_state(RBC_errors, derivatives = false)
        cˢ, kˢ = SS(:c), SS(:k)

        capital = get_variables(RBC_errors) .== "k"
        _, NSSS, SSS_delta = get_relevant_steady_states(RBC_errors, algorithm)

        k₋₁ = kˢ + 0.4
        past = algorithm == :pruned_third_order ? [capital * 0.4, zero(NSSS), zero(NSSS)] : capital * 0.4

        errors = solution_errors(RBC_errors, algorithm, [past])

        state_update = first(parse_algorithm_to_state_update(algorithm, RBC_errors))
        c_index, k_index, z_index = indexin(["c", "k", "z"], get_variables(RBC_errors))

        today = state_update(past, [0.0])
        c = cˢ + (today isa Vector{Float64} ? today : sum(today))[c_index]
        k = (1 - δ) * k₋₁ + k₋₁^α - c

        # The next period starts from the exact capital stock
        change = capital * (k - kˢ - (today isa Vector{Float64} ? today : sum(today))[k_index])
        state = today isa Vector{Float64} ? today + change : [today[1], today[2], today[3] + change]

        nodes, weights = normal_quadrature(1, 11)

        marginal_utility = sum(zip(nodes[1,:], weights)) do (ε, w)
            next = state_update(state, [ε])
            next_levels = NSSS + (next isa Vector{Float64} ? next : sum(next))
            w * β / next_levels[c_index] * (α * exp(std_z * ε) * k^(α - 1) + 1 - δ)
        end

        @test isapprox(errors[1, 1], 1 - 1 / marginal_utility / c, rtol = 1e-6, atol = 1e-13)
        # The other equations are solved exactly
        @test all(iszero, errors[2:end, 1])
    end

    @testset "Errors over simulated states" begin
        solve!(RBC_errors, algorithm = :first_order, dynamics = true)

        errors = get_solution_error(RBC_errors, periods = 200, rng = Random.Xoshiro(1))

        @test size(errors) == (2, 3)
        @test errors("All", :Mean) == errors[1, 1]
        @test 0 < errors("All", :Median) <= errors("All", :Max) < 1e-2
        @test errors == get_solution_error(RBC_errors, periods = 200, rng = Random.Xoshiro(1))

        all_variables = get_solution_error(RBC_errors, periods = 200, euler_errors = false, rng = Random.Xoshiro(1))

        # The law of motion of z is solved exactly
        @test size(all_variables, 1) == 3
        @test all_variables("All", :Max) == maximum(all_variables[1:2, 3])

        # A higher order is more accurate
        second = get_solution_error(RBC_errors, algorithm = :pruned_second_order, periods = 200, rng = Random.Xoshiro(1))

        @test second("All", :Mean) < errors("All", :Mean)

        @test_throws AssertionError get_solution_error(RBC_errors, error_type = :both)
    end

    @testset "Occasionally binding constraint" begin
        include("../models/Gali_2015_chapter_3_obc.jl")
        m = Gali_2015_chapter_3_obc
        T = m.constants.post_model_macro
        solve!(m, algorithm = :first_order, dynamics = true)

        _, NSSS, _ = get_relevant_steady_states(m, :first_order)
        # A high past natural rate of technology puts the interest rate at its bound
        states = [(T.var .== :A) * x for x in (0.0, 0.08)]
        constraint = findfirst(eq -> occursin("max", string(eq)), get_dynamic_equations(m))

        enforced = solution_errors(m, :first_order, states, quadrature_nodes = 3, euler_errors = false)
        ignored = solution_errors(m, :first_order, states, quadrature_nodes = 3, euler_errors = false, ignore_obc = true)

        @test all(e -> abs(e) < 1e-10, enforced[constraint, :])
        @test abs(ignored[constraint, 1]) < 1e-10
        @test abs(ignored[constraint, 2]) > 1e-4
        # No risk terms at first order, hence the split works. Not at higher order.
        @test abs(solution_errors(m, :first_order, states, euler_errors = false, risk = false)[constraint, 2]) < 1e-10
        solve!(m, algorithm = :second_order, dynamics = true)
        @test_throws AssertionError solution_errors(m, :second_order, states, euler_errors = false, risk = false)
    end
end
