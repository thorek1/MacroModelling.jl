using Test
using MacroModelling
using AxisKeys
import StatsPlots
import Random

@testset verbose = true "Break points" begin
    @model RBC_break_points begin
        1 / c[0] = (β / c[1]) * (α * exp(z[1]) * k[0]^(α - 1) + (1 - δ))
        c[0] + k[0] = (1 - δ) * k[-1] + q[0]
        q[0] = exp(z[0]) * k[-1]^α
        z[0] = ρ * z[-1] + std_z * eps_z[x]
    end

    @parameters RBC_break_points begin
        std_z = 0.01
        ρ = 0.2
        δ = 0.02
        α = 0.5
        β = 0.95
        0 < α < 0.9
    end

    𝓂 = RBC_break_points
    original_parameters = copy(𝓂.parameter_values)
    algorithms = [:first_order, :second_order, :pruned_second_order, :third_order, :pruned_third_order]

    @testset "Unchanged parameters leave the output unchanged: $algorithm" for algorithm in algorithms
        no_change = Dict(5 => :α => 0.5, 12 => :β => 0.95)

        for shocks in (:eps_z, [1.0 -2.0 0.5], KeyedArray([1.0 -2.0 0.5], Shocks = [:eps_z], Periods = 1:3))
            standard = get_irf(𝓂, shocks = shocks, algorithm = algorithm, periods = 40, levels = true)
            broken = get_irf(𝓂, shocks = shocks, algorithm = algorithm, periods = 28, levels = true, parameters = no_change)

            @test size(broken, 2) == 40
            @test isapprox(collect(broken), collect(standard)[:, 1:40, :], rtol = 1e-10)
            @test axiskeys(broken, 1) == axiskeys(standard, 1)
            @test axiskeys(broken, 3) == axiskeys(standard, 3)
        end

        Random.seed!(3)
        standard = simulate(𝓂, algorithm = algorithm, periods = 40)
        Random.seed!(3)
        broken = simulate(𝓂, algorithm = algorithm, periods = 28, parameters = no_change)

        @test isapprox(collect(broken), collect(standard), rtol = 1e-10)
    end

    @testset "A break point continues from the previous level: $algorithm" for algorithm in [:first_order, :second_order, :third_order]
        path = get_irf(𝓂, algorithm = algorithm, periods = 20, levels = true, parameters = Dict(5 => :α => 0.45, 10 => [:α => 0.48, :β => 0.955]))

        before = get_irf(𝓂, algorithm = algorithm, periods = 4, levels = true)
        during = get_irf(𝓂, algorithm = algorithm, periods = 5, levels = true, shocks = :none, parameters = :α => 0.45, initial_state = collect(before[:, 4, 1]))
        after = get_irf(𝓂, algorithm = algorithm, periods = 21, levels = true, shocks = :none, parameters = (:α => 0.48, :β => 0.955), initial_state = collect(during[:, 5, 1]))

        get_irf(𝓂, parameters = original_parameters)

        @test size(path, 2) == 30
        @test isapprox(collect(path[:, :, 1]), hcat(collect(before[:, :, 1]), collect(during[:, :, 1]), collect(after[:, :, 1])), rtol = 1e-8)
    end

    @testset "Pruning: only the first order component shifts: $algorithm" for algorithm in [:pruned_second_order, :pruned_third_order]
        nsss_before = collect(get_steady_state(𝓂, derivatives = false, return_variables_only = true))
        sss_before = collect(get_steady_state(𝓂, derivatives = false, return_variables_only = true, stochastic = true, algorithm = algorithm))
        nsss_after = collect(get_steady_state(𝓂, derivatives = false, return_variables_only = true, parameters = :α => 0.45))

        states = [nsss_before - nsss_after, sss_before - nsss_before]
        algorithm == :pruned_third_order && push!(states, zeros(4))

        expected = get_irf(𝓂, algorithm = algorithm, periods = 30, levels = true, shocks = :none, initial_state = states)

        get_irf(𝓂, parameters = original_parameters)

        path = get_irf(𝓂, algorithm = algorithm, periods = 29, levels = true, shocks = :none, parameters = Dict(1 => :α => 0.45))

        @test isapprox(collect(path), collect(expected), rtol = 1e-8)
    end

    @testset "Transition from the old to the new steady state: $algorithm" for algorithm in algorithms
        stochastic = algorithm != :first_order
        old = collect(get_steady_state(𝓂, derivatives = false, return_variables_only = true, stochastic = stochastic, algorithm = algorithm))
        new = collect(get_steady_state(𝓂, derivatives = false, return_variables_only = true, stochastic = stochastic, algorithm = algorithm, parameters = :α => 0.49))
        get_irf(𝓂, parameters = original_parameters)

        break_points = Dict(4 => :α => 0.49)
        path = get_irf(𝓂, algorithm = algorithm, periods = 1000, levels = true, shocks = :none, parameters = break_points)
        deviations = get_irf(𝓂, algorithm = algorithm, periods = 1000, shocks = :none, parameters = break_points)

        @test isapprox(collect(path[:, 3, 1]), old, rtol = 1e-6)
        @test isapprox(collect(path[:, end, 1]), new, rtol = 1e-6)
        @test maximum(abs, deviations[:, 1:3, 1]) < 1e-6
        @test maximum(abs, deviations[:, end, 1]) < 1e-5
        @test isapprox(collect(path[:, 4, 1] - deviations[:, 4, 1]), new, rtol = 1e-6)
    end

    @testset "Input formats" begin
        reference = get_irf(𝓂, parameters = Dict(5 => (:α => 0.45, :β => 0.96), 9 => (:α => 0.48,)))

        for break_points in (Dict(5 => ["α" => 0.45, "β" => 0.96], 9 => ["α" => 0.48]),
                             Dict(5 => Dict(:α => 0.45, :β => 0.96), 9 => Dict(:α => 0.48)),
                             KeyedArray([0.45 0.48; 0.96 NaN], Variable = [:α, :β], Time = [5, 9]),
                             KeyedArray([0.45 0.48; 0.96 nothing], Variable = ["α", "β"], Time = [5, 9]),
                             KeyedArray([0.48 0.45; missing 0.96], Variable = [:α, :β], Time = [9, 5]))
            @test get_irf(𝓂, parameters = break_points) == reference
        end

        # one parameter as in KeyedArray([.4,.3]', ...)
        @test get_irf(𝓂, parameters = KeyedArray([0.45, 0.48]', Variable = [:α], Time = [5, 9])) == get_irf(𝓂, parameters = Dict(5 => :α => 0.45, 9 => :α => 0.48))

        # integer values
        @test size(get_irf(𝓂, parameters = Dict(5 => :std_z => 1), periods = 10), 2) == 15
    end

    @testset "Period 0 changes the parameters before the first period" begin
        from_break_points = get_irf(𝓂, parameters = Dict(0 => :α => 0.45), levels = true)
        standard = get_irf(𝓂, parameters = :α => 0.45, levels = true)
        get_irf(𝓂, parameters = original_parameters)

        @test isapprox(collect(from_break_points), collect(standard), rtol = 1e-10)
    end

    @testset "Shock size, sign, and timing" begin
        base = get_irf(𝓂, parameters = Dict(5 => :α => 0.45), shocks = :none, periods = 10)
        small = get_irf(𝓂, parameters = Dict(5 => :α => 0.45), periods = 10)
        large = get_irf(𝓂, parameters = Dict(5 => :α => 0.45), periods = 10, shock_size = 3, negative_shock = true)

        @test isapprox(collect(large) - collect(base), -3 * (collect(small) - collect(base)), rtol = 1e-8)

        # `periods` count from the last break point or provided shock
        @test size(get_irf(𝓂, parameters = Dict(5 => :α => 0.45), shocks = zeros(1, 8), periods = 10), 2) == 18
        @test size(get_irf(𝓂, parameters = Dict(9 => :α => 0.45), shocks = zeros(1, 8), periods = 10), 2) == 19
    end

    @testset "Invalid input fails and leaves the parameters unchanged" begin
        @test_throws AssertionError get_irf(𝓂, parameters = Dict(5 => :gamma => 0.45))
        @test_throws AssertionError get_irf(𝓂, parameters = Dict(-1 => :α => 0.45))
        @test_throws AssertionError get_irf(𝓂, parameters = Dict(3 => :β => 0.96, 5 => :α => 0.95)) # out of bounds
        @test_throws AssertionError get_irf(𝓂, parameters = KeyedArray([0.45 0.48], Time = [5], Variable = [:α, :β]))
        @test_throws AssertionError get_irf(𝓂, parameters = Dict(5 => :α => 0.45), algorithm = :pruned_second_order, generalised_irf = true)

        @test 𝓂.parameter_values == original_parameters
    end

    @testset "Parameters and solution are the same after the call: $algorithm" for algorithm in algorithms
        before = get_irf(𝓂, algorithm = algorithm)
        get_irf(𝓂, algorithm = algorithm, parameters = Dict(5 => :α => 0.45))

        @test 𝓂.parameter_values == original_parameters
        @test isapprox(collect(get_irf(𝓂, algorithm = algorithm)), collect(before), rtol = 1e-8)
    end

    @testset "Plots" begin
        break_points = Dict(5 => :α => 0.48, 15 => [:α => 0.5, :β => 0.955])

        for algorithm in algorithms
            @test length(plot_irf(𝓂, parameters = break_points, shocks = :none, algorithm = algorithm, show_plots = false)) == 1
        end

        plot_irf(𝓂, show_plots = false)
        @test length(plot_irf!(𝓂, parameters = break_points, show_plots = false)) == 1
        @test length(plot_irf!(𝓂, parameters = Dict(0 => :α => 0.48, 5 => :α => 0.5), show_plots = false)) == 1
        @test length(plot_irf!(𝓂, parameters = break_points, shock_size = 2, plot_type = :stack, show_plots = false)) == 1
        @test length(plot_simulation(𝓂, parameters = break_points, show_plots = false)) == 1
    end
end

@testset verbose = true "Break points with occasionally binding constraints" begin
    include("../models/Gali_2015_chapter_3_obc.jl")

    𝓂 = Gali_2015_chapter_3_obc
    original_parameters = copy(𝓂.parameter_values)
    shocks = KeyedArray([3.0 0.0 0.0 0.0 0.0 0.0 2.0], Shocks = [:eps_z], Periods = 1:7)

    for algorithm in [:first_order, :pruned_second_order]
        standard = get_irf(𝓂, shocks = shocks, periods = 5, levels = true, algorithm = algorithm)
        no_change = get_irf(𝓂, shocks = shocks, periods = 5, levels = true, algorithm = algorithm, parameters = Dict(6 => :R̄ => 1.0))

        @test minimum(standard(:R, :, :)) < 1 + 1e-6 # the constraint binds
        @test isapprox(collect(no_change), collect(standard), rtol = 1e-6)

        lower_bound = get_irf(𝓂, shocks = shocks, periods = 5, levels = true, algorithm = algorithm, parameters = Dict(6 => :R̄ => 0.99))

        @test isapprox(collect(lower_bound[:, 1:5, :]), collect(standard[:, 1:5, :]), rtol = 1e-6)
        @test 0.99 - 1e-6 < minimum(lower_bound(:R, 7, :)) < 1 - 1e-4
        @test 𝓂.parameter_values == original_parameters
    end

    unconstrained = get_irf(𝓂, shocks = shocks, periods = 5, levels = true, ignore_obc = true, parameters = Dict(6 => :R̄ => 0.99))
    @test minimum(unconstrained(:R, :, :)) < 0.99
end
