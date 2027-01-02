using Test
using MacroModelling
using AxisKeys
import StatsPlots
import Dates
import Random
import FiniteDifferences
import ForwardDiff
import Zygote
using DelimitedFiles: readdlm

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
                             KeyedArray([0.45 0.48; 0.96 NaN], Parameters = [:α, :β], Periods = [5, 9]),
                             KeyedArray([0.45 0.48; 0.96 nothing], Parameters = ["α", "β"], Periods = [5, 9]),
                             KeyedArray([0.48 0.45; missing 0.96], Parameters = [:α, :β], Periods = [9, 5]))
            @test get_irf(𝓂, parameters = break_points) == reference
        end

        # one parameter as in KeyedArray([.4,.3]', ...)
        @test get_irf(𝓂, parameters = KeyedArray([0.45, 0.48]', Parameters = [:α], Periods = [5, 9])) == get_irf(𝓂, parameters = Dict(5 => :α => 0.45, 9 => :α => 0.48))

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
        @test_throws AssertionError get_irf(𝓂, parameters = KeyedArray([0.45 0.48], Periods = [5], Parameters = [:α, :β]))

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
        comparison = plot_irf!(𝓂, parameters = break_points, show_plots = false)
        @test length(comparison) == 1
        # break points with several values are in a table, so that the legend stays small
        @test !any(series -> contains(string(series[:label]), '\n'), comparison[1].series_list)
        @test any(subplot -> subplot[:title] == "Relevant Input Differences", comparison[1].subplots)
        # the run without break points has a flat steady state, so each run has its line
        labels = [string(series[:label]) for series in comparison[1].series_list]
        @test "Steady state 1" in labels && "Steady state 2" in labels
        @test !("Steady state" in labels)
        # break points which leave the steady state as it is: one line for both runs
        plot_irf(𝓂, show_plots = false)
        same_steady_state = plot_irf!(𝓂, parameters = Dict(5 => :std_z => 0.02), show_plots = false)
        @test count(==("Steady state"), [string(series[:label]) for series in same_steady_state[1].series_list]) == 1
        # runs with different steady state lines each have one in their colour
        plot_irf(𝓂, parameters = break_points, show_plots = false)
        two_breaks = plot_irf!(𝓂, parameters = Dict(10 => :α => 0.48), show_plots = false)
        labels = [string(series[:label]) for series in two_breaks[1].series_list]
        @test "Steady state 1" in labels && "Steady state 2" in labels
        @test !("Steady state" in labels)
        @test length(plot_irf!(𝓂, parameters = Dict(0 => :α => 0.48, 5 => :α => 0.5), show_plots = false)) == 1
        plot_irf(𝓂, show_plots = false)
        stacked = plot_irf!(𝓂, parameters = break_points, plot_type = :stack, show_plots = false)
        @test "Steady state 2" in [string(series[:label]) for series in stacked[1].series_list]
        # a line which steps has two points per period after the first
        periods = 40 + 15 # horizon and last break point
        @test any(series -> length(series[:y]) == 2 * periods - 1, stacked[1].subplots[1].series_list)
        @test length(plot_simulation(𝓂, parameters = break_points, show_plots = false)) == 1
    end
end

@testset verbose = true "Break points: estimation, shock decomposition, and conditional forecasts" begin
    @model RBC_break_points_two_shocks begin
        1 / c[0] = (β / c[1]) * (α * exp(z[1]) * k[0]^(α - 1) + (1 - δ))
        c[0] + k[0] = (1 - δ) * k[-1] + q[0] + g[0]
        q[0] = exp(z[0]) * k[-1]^α
        z[0] = ρ * z[-1] + std_z * eps_z[x]
        g[0] = ρg * g[-1] + std_g * eps_g[x]
    end

    @parameters RBC_break_points_two_shocks begin
        std_z = 0.01
        ρ = 0.4
        δ = 0.02
        α = 0.5
        β = 0.95
        ρg = 0.6
        std_g = 0.02
    end

    𝓂 = RBC_break_points_two_shocks
    original_parameters = copy(𝓂.parameter_values)
    parameter_names = get_parameters(𝓂)
    algorithms = [:first_order, :second_order, :pruned_second_order, :third_order, :pruned_third_order]

    break_points = Dict(12 => [:α => 0.48, :std_z => 0.015], 25 => [:α => 0.5, :std_z => 0.01])
    no_change = Dict(12 => :α => 0.5, 25 => :std_z => 0.01)

    during_break = copy(original_parameters)
    during_break[parameter_names .== "α"] .= 0.48
    during_break[parameter_names .== "std_z"] .= 0.015
    parameters_by_regime = hcat(original_parameters, during_break, original_parameters)

    Random.seed!(3)
    shocks = randn(2, 35)

    maximum_gap(a, b) = maximum(abs, collect(a) - collect(b))

    function simulated_data(algorithm)
        simulation = get_irf(𝓂, parameters = break_points, shocks = shocks, algorithm = algorithm, levels = true, periods = 0)[:, :, 1]
        return simulation, KeyedArray(collect(simulation([:c, :q], :)), Variables = [:c, :q], Periods = 1:35)
    end

    NSSS = collect(get_steady_state(𝓂, stochastic = false, derivatives = false)(𝓂.constants.post_model_macro.var))

    # in levels, and in deviations from the steady state for each component of the state
    initial_states(algorithm) = (1.02 .* NSSS,
                                    algorithm == :pruned_second_order ? [0.02 .* NSSS, 0.001 .* NSSS] :
                                    algorithm == :pruned_third_order ? [0.02 .* NSSS, 0.001 .* NSSS, 0.0001 .* NSSS] :
                                    [0.02 .* NSSS])

    # `likelihood` and `standard` (without break points) are functions of the parameter values and further arguments, the last one is `initial_state`
    function check_initial_state(likelihood, standard, arguments...)
        unchanged = hcat(original_parameters, original_parameters, original_parameters)

        @test isapprox(likelihood(unchanged, arguments...), standard(original_parameters, arguments...), rtol = 1e-8)
        @test !isapprox(likelihood(unchanged, arguments...), likelihood(unchanged, arguments[1:end - 1]..., [0.0]), rtol = 1e-4)

        gradients = Zygote.gradient(likelihood, parameters_by_regime, arguments...)
        finite_difference_gradients = FiniteDifferences.grad(FiniteDifferences.central_fdm(4, 1, max_range = 1e-4), likelihood, parameters_by_regime, arguments...)

        for (gradient, finite_difference_gradient) in zip(gradients, finite_difference_gradients)
            @test isapprox(gradient, finite_difference_gradient, rtol = 1e-5)
        end
    end

    @testset "Likelihood: $algorithm, $filter" for (algorithm, filter) in [(:first_order, :kalman), (:first_order, :inversion), (:pruned_second_order, :inversion), (:second_order, :inversion), (:pruned_third_order, :inversion), (:third_order, :inversion)]
        _, data = simulated_data(algorithm)

        with_gaps = KeyedArray(Matrix{Union{Missing, Float64}}(collect(data)), Variables = [:c, :q], Periods = 1:35)
        with_gaps[1, 5] = missing
        with_gaps[:, 12] .= missing

        for observations in (data, with_gaps)
            likelihood(parameter_values) = get_loglikelihood(𝓂, observations, parameter_values, break_points = [12, 25], algorithm = algorithm, filter = filter)

            @test isapprox(likelihood(hcat(original_parameters, original_parameters, original_parameters)),
                            get_loglikelihood(𝓂, observations, original_parameters, algorithm = algorithm, filter = filter), rtol = 1e-8)

            # the data was simulated with break points
            @test likelihood(parameters_by_regime) > get_loglikelihood(𝓂, observations, original_parameters, algorithm = algorithm, filter = filter)

            finite_difference_gradient = FiniteDifferences.grad(FiniteDifferences.central_fdm(4, 1, max_range = 1e-4), likelihood, parameters_by_regime)[1]

            @test isapprox(Zygote.gradient(likelihood, parameters_by_regime)[1], finite_difference_gradient, rtol = 1e-5)
            algorithm == :first_order && @test isapprox(ForwardDiff.gradient(likelihood, parameters_by_regime), finite_difference_gradient, rtol = 1e-5)
        end

        for initial_state in initial_states(algorithm)
            likelihood(parameter_values, initial_state) = get_loglikelihood(𝓂, with_gaps, parameter_values, initial_state, break_points = [12, 25], algorithm = algorithm, filter = filter)
            standard(parameter_values, initial_state) = get_loglikelihood(𝓂, with_gaps, parameter_values, initial_state, algorithm = algorithm, filter = filter)

            check_initial_state(likelihood, standard, initial_state)

            if algorithm == :first_order && initial_state isa Vector{Float64}
                @test isapprox(ForwardDiff.gradient(x -> likelihood(parameters_by_regime, x), initial_state), Zygote.gradient(likelihood, parameters_by_regime, initial_state)[2], rtol = 1e-8)
            end
        end

        @test 𝓂.parameter_values == original_parameters
    end

    @testset "Likelihood: invalid input" begin
        _, data = simulated_data(:first_order)

        @test_throws AssertionError get_loglikelihood(𝓂, data, parameters_by_regime, break_points = [12])
        @test_throws AssertionError get_loglikelihood(𝓂, data, parameters_by_regime, break_points = [25, 12])
        @test_throws AssertionError get_loglikelihood(𝓂, data, parameters_by_regime[2:end, :], break_points = [12, 25])
        @test_throws AssertionError get_loglikelihood(𝓂, data, permutedims(parameters_by_regime), break_points = [12, 25])
        @test_throws AssertionError get_loglikelihood(𝓂, data, parameters_by_regime, break_points = [12, 12])
        @test_throws AssertionError get_loglikelihood(𝓂, data, parameters_by_regime, break_points = [1, 25])
        @test_throws AssertionError get_loglikelihood(𝓂, data, parameters_by_regime, break_points = [12, 36])
        @test_throws AssertionError get_loglikelihood(𝓂, data, parameters_by_regime, break_points = [12.5, 25])
        @test_throws AssertionError get_loglikelihood(𝓂, data, parameters_by_regime, break_points = [Dates.Date(2000, 1, 1), 25])
        @test_throws AssertionError get_loglikelihood(𝓂, data, parameters_by_regime, zeros(1, 5), 0.01, break_points = [12, 25])

        for initial_state in (NSSS[2:end], [NSSS[2:end]], Vector{Float64}[])
            @test_throws AssertionError get_loglikelihood(𝓂, data, parameters_by_regime, initial_state, break_points = [12, 25])
            @test_throws AssertionError get_loglikelihood(𝓂, data, parameters_by_regime, shocks, 0.01, initial_state, break_points = [12, 25])
        end

        out_of_bounds = copy(parameters_by_regime)
        out_of_bounds[get_parameters(𝓂) .== "α", 2] .= 0.95
        @test get_loglikelihood(𝓂, data, out_of_bounds, break_points = [12, 25]) == -Inf
        @test 𝓂.parameter_values == original_parameters
    end

    @testset "Estimates: $algorithm, $filter" for (algorithm, filter) in [(:first_order, :kalman), (:first_order, :inversion), (:pruned_second_order, :inversion), (:second_order, :inversion), (:pruned_third_order, :inversion), (:third_order, :inversion)]
        simulation, data = simulated_data(algorithm)
        options = (algorithm = algorithm, filter = filter)

        @test maximum_gap(get_estimated_variables(𝓂, data; options...), get_estimated_variables(𝓂, data; parameters = no_change, options...)) < 1e-8
        @test maximum_gap(get_estimated_shocks(𝓂, data; options...), get_estimated_shocks(𝓂, data; parameters = no_change, options...)) < 1e-6

        variables = get_estimated_variables(𝓂, data; parameters = break_points, options...)
        estimated_shocks = get_estimated_shocks(𝓂, data; parameters = break_points, options...)

        @test maximum_gap(variables([:c, :q], :), data) < 1e-8

        if filter == :inversion
            @test maximum_gap(variables, simulation) < 1e-8
            @test maximum_gap(estimated_shocks, shocks) < 1e-6
        else
            @test maximum_gap(get_estimated_variable_standard_deviations(𝓂, data), get_estimated_variable_standard_deviations(𝓂, data, parameters = no_change)) < 1e-6
        end

        # data in deviations from the steady state of the respective period
        deviations = get_estimated_variables(𝓂, data; parameters = break_points, levels = false, options...)
        @test maximum_gap(get_estimated_shocks(𝓂, KeyedArray(collect(deviations([:c, :q], :)), Variables = [:c, :q], Periods = 1:35); parameters = break_points, data_in_levels = false, options...), estimated_shocks) < 1e-6

        if algorithm ∈ [:first_order, :pruned_second_order, :pruned_third_order]
            standard = get_shock_decomposition(𝓂, data; options...)
            unchanged = get_shock_decomposition(𝓂, data; parameters = no_change, options...)

            @test maximum_gap(standard, unchanged(:, [name for name in axiskeys(unchanged, 2) if name != :Break_points], :)) < 1e-8
            @test maximum(abs, unchanged(:, :Break_points, :)) < 1e-10

            decomposition = get_shock_decomposition(𝓂, data; parameters = break_points, options...)
            initial_steady_state = collect(get_irf(𝓂, shocks = :none, algorithm = algorithm, levels = true)[:, 1, 1])
            path_without_shocks = get_irf(𝓂, parameters = break_points, shocks = :none, algorithm = algorithm, levels = true, periods = 10)[:, :, 1]

            @test maximum_gap(sum(decomposition, dims = 2)[:, 1, :], collect(variables) .- initial_steady_state) < 1e-8
            @test maximum_gap(decomposition(:, :Break_points, :), collect(path_without_shocks) .- initial_steady_state) < 1e-8
        end

        @test 𝓂.parameter_values == original_parameters
    end

    @testset "Likelihood for given shocks: $algorithm" for algorithm in algorithms
        _, data = simulated_data(algorithm)

        with_gaps = KeyedArray(Matrix{Union{Missing, Float64}}(collect(data)), Variables = [:c, :q], Periods = 1:35)
        with_gaps[1, 5] = missing
        with_gaps[:, 12] .= missing

        for (observations, warmup_iterations, measurement_error_std) in [(data, 0, 0.02), (with_gaps, 3, [0.02, 0.03]), (with_gaps, 0, fill(0.02, 1, 35))]
            given_shocks = 0.9 * hcat(shocks[:, 1:max(warmup_iterations - 1, 0)], shocks)
            options = (algorithm = algorithm, warmup_iterations = warmup_iterations)

            likelihood(parameter_values, shocks, measurement_error_std) = get_loglikelihood(𝓂, observations, parameter_values, shocks, measurement_error_std; break_points = [12, 25], options...)

            @test isapprox(likelihood(hcat(original_parameters, original_parameters, original_parameters), given_shocks, measurement_error_std),
                            get_loglikelihood(𝓂, observations, original_parameters, given_shocks, measurement_error_std; options...), rtol = 1e-8)

            arguments = (parameters_by_regime, given_shocks, measurement_error_std)
            finite_difference_gradients = FiniteDifferences.grad(FiniteDifferences.central_fdm(4, 1, max_range = 1e-4), likelihood, arguments...)

            for (gradient, finite_difference_gradient) in zip(Zygote.gradient(likelihood, arguments...), finite_difference_gradients)
                @test isapprox(gradient, finite_difference_gradient, rtol = 1e-5)
            end
        end

        for initial_state in initial_states(algorithm)
            likelihood(parameter_values, shocks, measurement_error_std, initial_state) = get_loglikelihood(𝓂, with_gaps, parameter_values, shocks, measurement_error_std, initial_state; break_points = [12, 25], algorithm = algorithm, warmup_iterations = 3)
            standard(parameter_values, shocks, measurement_error_std, initial_state) = get_loglikelihood(𝓂, with_gaps, parameter_values, shocks, measurement_error_std, initial_state; algorithm = algorithm, warmup_iterations = 3)

            check_initial_state(likelihood, standard, 0.9 * hcat(shocks[:, 1:2], shocks), 0.02, initial_state)
        end

        # with the shocks of the simulation the data is matched exactly
        σ = 0.02
        @test isapprox(get_loglikelihood(𝓂, data, parameters_by_regime, shocks, σ, break_points = [12, 25], algorithm = algorithm), -length(data) * (log(2π) / 2 + log(σ)), rtol = 1e-8)
        @test 𝓂.parameter_values == original_parameters
    end

    @testset "Estimates for given shocks: $algorithm" for algorithm in algorithms
        simulation, data = simulated_data(algorithm)

        # the shocks of the simulation give the simulated path
        @test maximum_gap(get_estimated_variables(𝓂, data, shocks; parameters = break_points, algorithm = algorithm), simulation) < 1e-8
        @test maximum_gap(get_estimated_shocks(𝓂, data, shocks; parameters = break_points, algorithm = algorithm), shocks) == 0
        @test size(get_model_estimates(𝓂, data, shocks; parameters = break_points, algorithm = algorithm)) == (length(NSSS) + 2, 35)

        # two warmup periods before the data
        given_shocks = 0.9 * hcat(shocks[:, 1:2], shocks)

        for initial_state in ([0.0], initial_states(algorithm)...)
            options = (algorithm = algorithm, warmup_iterations = 3, initial_state = initial_state)

            for estimate in (get_estimated_variables, get_estimated_shocks)
                @test maximum_gap(estimate(𝓂, data, given_shocks; parameters = no_change, options...), estimate(𝓂, data, given_shocks; options...)) < 1e-8
            end

            variables = get_estimated_variables(𝓂, data, given_shocks; parameters = break_points, options...)

            # the likelihood for given shocks is based on this path
            σ = 0.02
            residuals = collect(data) .- collect(variables([:c, :q], :))

            @test isapprox(get_loglikelihood(𝓂, data, parameters_by_regime, given_shocks, σ, initial_state, break_points = [12, 25], algorithm = algorithm, warmup_iterations = 3),
                            sum(@. -log(2π) / 2 - log(σ) - abs2(residuals / σ) / 2), rtol = 1e-8)

            algorithm ∈ [:second_order, :third_order] && continue

            initial_steady_state = collect(get_irf(𝓂, shocks = :none, algorithm = algorithm, levels = true)[:, 1, 1])

            for marginal_contribution in (algorithm == :first_order ? [false] : [false, true])
                standard = get_shock_decomposition(𝓂, data, given_shocks; marginal_contribution = marginal_contribution, options...)
                unchanged = get_shock_decomposition(𝓂, data, given_shocks; parameters = no_change, marginal_contribution = marginal_contribution, options...)

                @test maximum_gap(standard, unchanged(:, [name for name in axiskeys(unchanged, 2) if name != :Break_points], :)) < 1e-8
                @test maximum(abs, unchanged(:, :Break_points, :)) < 1e-10

                decomposition = get_shock_decomposition(𝓂, data, given_shocks; parameters = break_points, marginal_contribution = marginal_contribution, options...)

                @test maximum_gap(sum(decomposition, dims = 2)[:, 1, :], collect(variables) .- initial_steady_state) < 1e-8
            end
        end

        @test_throws AssertionError get_estimated_variables(𝓂, data, shocks[:, 1:5]; parameters = break_points, algorithm = algorithm)
        @test_throws AssertionError get_estimated_variables(𝓂, data, shocks[1:1, :]; parameters = break_points, algorithm = algorithm)
        @test 𝓂.parameter_values == original_parameters
    end

    @testset "Estimates: filtered instead of smoothed" begin
        _, data = simulated_data(:first_order)

        for f in (get_estimated_variables, get_estimated_shocks, get_estimated_variable_standard_deviations, get_shock_decomposition)
            standard = f(𝓂, data, smooth = false)
            unchanged = f(𝓂, data, parameters = no_change, smooth = false)

            if f == get_shock_decomposition
                unchanged = unchanged(:, [name for name in axiskeys(unchanged, 2) if name != :Break_points], :)
            end

            @test maximum_gap(standard, unchanged) < 1e-6
        end

        # without measurement error the estimates match the data
        @test maximum_gap(get_estimated_variables(𝓂, data, smooth = false)([:c, :q], :), data) < 1e-8
        @test maximum_gap(get_estimated_variables(𝓂, data, parameters = break_points, smooth = false)([:c, :q], :), data) < 1e-8

        # the filtered estimate of a period uses the data up to this period, so it equals the smoothed estimate of a sample which ends there
        filtered = get_estimated_variables(𝓂, data, parameters = break_points, smooth = false)
        smoothed = get_estimated_variables(𝓂, data[:, 1:27], parameters = break_points)

        @test maximum_gap(filtered[:, 27], smoothed[:, 27]) < 1e-8
    end

    @testset "Estimates: warmup iterations: $algorithm" for algorithm in algorithms
        simulation, data = simulated_data(algorithm)
        options = (algorithm = algorithm, filter = :inversion, warmup_iterations = 3)

        @test maximum_gap(get_estimated_variables(𝓂, data; options...), get_estimated_variables(𝓂, data; parameters = no_change, options...)) < 1e-8
        @test maximum_gap(get_estimated_shocks(𝓂, data; options...), get_estimated_shocks(𝓂, data; parameters = no_change, options...)) < 1e-6

        estimates = get_estimated_variables(𝓂, data; parameters = break_points, options...)
        @test maximum_gap(estimates([:c, :q], :), data) < 1e-8

        if algorithm ∈ [:first_order, :pruned_second_order, :pruned_third_order]
            standard = get_shock_decomposition(𝓂, data; options...)
            unchanged = get_shock_decomposition(𝓂, data; parameters = no_change, options...)

            @test maximum_gap(standard, unchanged(:, [name for name in axiskeys(unchanged, 2) if name != :Break_points], :)) < 1e-8
        end
    end

    @testset "Marginal contributions: $algorithm" for algorithm in [:pruned_second_order, :pruned_third_order]
        _, data = simulated_data(algorithm)
        options = (algorithm = algorithm, marginal_contribution = true)

        standard = get_shock_decomposition(𝓂, data; options...)
        unchanged = get_shock_decomposition(𝓂, data; parameters = no_change, options...)

        @test maximum_gap(standard, unchanged(:, [name for name in axiskeys(unchanged, 2) if name != :Break_points], :)) < 1e-8

        marginal = get_shock_decomposition(𝓂, data; parameters = break_points, options...)
        sequential = get_shock_decomposition(𝓂, data; parameters = break_points, algorithm = algorithm)

        @test :Nonlinearities ∉ axiskeys(marginal, 2)
        @test maximum_gap(sum(marginal, dims = 2), sum(sequential, dims = 2)) < 1e-8
        @test maximum_gap(marginal(:, :Break_points, :), sequential(:, :Break_points, :)) < 1e-8
        @test maximum(abs, marginal(:, :Initial_values, :)) < 1e-6
    end

    @testset "Dates and other labels of the data as break points" begin
        _, data = simulated_data(:first_order)

        quarters = Dates.Date(2000, 1, 1) .+ Dates.Month.(3 .* (0:34))
        dated_data = KeyedArray(collect(data), Variables = [:c, :q], Periods = quarters)
        dated_break_points = Dict(quarters[12] => break_points[12], quarters[25] - Dates.Day(20) => break_points[25])

        labelled_data = KeyedArray(collect(data), Variables = [:c, :q], Periods = ["period $t" for t in 1:35])
        labelled_break_points = KeyedArray([0.48 0.5; 0.015 0.01], Parameters = [:α, :std_z], Periods = ["period 12", "period 25"])

        for f in (get_estimated_variables, get_estimated_shocks, get_shock_decomposition)
            expected = f(𝓂, data, parameters = break_points)

            @test collect(f(𝓂, dated_data, parameters = break_points)) == collect(expected)
            @test collect(f(𝓂, dated_data, parameters = dated_break_points)) == collect(expected)
            @test collect(f(𝓂, labelled_data, parameters = labelled_break_points)) == collect(expected)
        end

        likelihood = get_loglikelihood(𝓂, data, parameters_by_regime, break_points = [12, 25])

        @test get_loglikelihood(𝓂, dated_data, parameters_by_regime, break_points = quarters[[12, 25]]) == likelihood
        @test get_loglikelihood(𝓂, labelled_data, parameters_by_regime, break_points = ["period 12", "period 25"]) == likelihood

        @test !isempty(plot_model_estimates(𝓂, dated_data, parameters = dated_break_points, show_plots = false))

        @test_throws AssertionError get_estimated_variables(𝓂, dated_data, parameters = Dict(Dates.Date(2020, 1, 1) => :α => 0.48))
        @test_throws AssertionError get_estimated_variables(𝓂, data, parameters = Dict(Dates.Date(2002, 1, 1) => :α => 0.48))
        @test_throws AssertionError get_loglikelihood(𝓂, labelled_data, parameters_by_regime, break_points = ["period 12", "period 36"])
        @test_throws AssertionError get_irf(𝓂, parameters = Dict(Dates.Date(2002, 1, 1) => :α => 0.48))
        @test 𝓂.parameter_values == original_parameters
    end

    @testset "Estimates: limits" begin
        _, data = simulated_data(:first_order)

        # break points up to the first period apply to the whole sample
        whole_sample = get_estimated_variables(𝓂, data, parameters = Dict(1 => :α => 0.48))
        standard = get_estimated_variables(𝓂, data, parameters = :α => 0.48)
        get_irf(𝓂, parameters = original_parameters)

        @test maximum_gap(whole_sample, standard) < 1e-8

        @test_throws AssertionError get_estimated_variables(𝓂, data, parameters = Dict(36 => :α => 0.48))
        @test 𝓂.parameter_values == original_parameters
    end

    conditions = KeyedArray(Matrix{Union{Nothing, Float64}}(nothing, 2, 30), Variables = [:c, :q], Periods = 1:30)
    conditions[1, 3] = 0.02
    conditions[2, 12] = -0.01
    conditions[1, 14] = 0.01
    conditions[1, 26] = 0.0
    conditions[2, 26] = 0.01

    @testset "Conditional forecast: $algorithm" for algorithm in [:first_order, :pruned_second_order, :second_order, :pruned_third_order, :third_order]
        options = (algorithm = algorithm, conditions_in_levels = false)

        @test maximum_gap(get_conditional_forecast(𝓂, conditions; options...), get_conditional_forecast(𝓂, conditions; parameters = no_change, options...)) < 1e-8

        deviations = get_conditional_forecast(𝓂, conditions; parameters = break_points, options...)
        levels = get_conditional_forecast(𝓂, conditions; parameters = break_points, levels = true, options...)

        @test all(isapprox(deviations(name, t), conditions(name, t), atol = 1e-8) for name in [:c, :q], t in 1:30 if !isnothing(conditions(name, t)))

        # the implied shocks give the same path
        path = get_irf(𝓂, parameters = break_points, shocks = collect(levels[end-1:end, :]), algorithm = algorithm, levels = true, periods = 0)

        @test maximum_gap(levels[1:end-2, :], path[:, :, 1]) < 1e-8
        @test 𝓂.parameter_values == original_parameters
    end

    @testset "Generalised IRF: $algorithm" for algorithm in [:pruned_second_order, :second_order]
        options = (algorithm = algorithm, generalised_irf = true, generalised_irf_draws = 200)

        standard = get_irf(𝓂; periods = 10, options...)
        unchanged = get_irf(𝓂; periods = 5, parameters = Dict(5 => :α => 0.5), options...)
        broken = get_irf(𝓂; periods = 5, parameters = Dict(5 => :α => 0.48), options...)
        deterministic = get_irf(𝓂, algorithm = algorithm, periods = 5, parameters = Dict(5 => :α => 0.48))

        @test maximum_gap(standard, unchanged) < 0.1 * maximum(abs, standard)
        @test maximum_gap(broken, deterministic) < 0.05 * maximum(abs, deterministic)
    end

    @testset "Plots: $algorithm" for algorithm in [:first_order, :pruned_second_order]
        _, data = simulated_data(algorithm)
        options = (algorithm = algorithm, show_plots = false)

        decomposition = plot_model_estimates(𝓂, data; parameters = break_points, shock_decomposition = true, forecast_periods = 5, options...)
        # the bars start at the steady state before the breaks, and the steady state steps
        labels = [string(series[:label]) for series in decomposition[1].series_list]
        @test "Steady state before breaks" in labels && "Steady state" in labels
        consumption = first(subplot for subplot in decomposition[1].subplots if subplot[:title] == "c")
        periods = size(data, 2) + 5
        @test any(series -> length(series[:y]) == 2 * periods - 1, consumption.series_list)
        @test !isempty(plot_model_estimates(𝓂, data; parameters = break_points, shocks = :eps_z, shock_decomposition = true, options...))
        @test !isempty(plot_model_estimates(𝓂, data; parameters = break_points, shock_decomposition = false, presample_periods = 3, options...))
        comparison = plot_model_estimates!(𝓂, data; forecast_periods = 5, options...)
        @test "Steady state 2" in [string(series[:label]) for series in comparison[1].series_list]

        # given shocks instead of a filter, and the band of the measurement error around the data
        @test !isempty(plot_model_estimates(𝓂, data, shocks, 0.01; parameters = break_points, shock_decomposition = true, forecast_periods = 5, options...))
        @test !isempty(plot_model_estimates(𝓂, data; parameters = break_points, options...))
        @test !isempty(plot_model_estimates!(𝓂, data, shocks; parameters = break_points, options...))
        @test !isempty(plot_shock_decomposition(𝓂, data; filter_free_shocks = shocks, parameters = break_points, options...))

        @test !isempty(plot_conditional_forecast(𝓂, conditions; parameters = break_points, conditions_in_levels = false, options...))
        @test !isempty(plot_conditional_forecast!(𝓂, conditions; conditions_in_levels = false, options...))
        @test !isempty(plot_conditional_forecast!(𝓂, conditions; parameters = Dict(12 => :α => 0.49), conditions_in_levels = false, plot_type = :stack, options...))

        if algorithm != :first_order
            @test !isempty(plot_model_estimates(𝓂, data; parameters = break_points, shock_decomposition = true, marginal_contribution = true, options...))
            @test !isempty(plot_irf(𝓂; parameters = break_points, generalised_irf = true, generalised_irf_draws = 10, options...))
            @test !isempty(plot_irf!(𝓂; parameters = Dict(5 => :α => 0.48), generalised_irf = true, generalised_irf_draws = 10, options...))
        end

        @test 𝓂.parameter_values == original_parameters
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


# The Kalman filter has to stay stable over a long sample in a large model
@testset verbose = true "Break points with Smets and Wouters (2007)" begin
    include("../models/Smets_Wouters_2007.jl")

    𝓂 = Smets_Wouters_2007
    original_parameters = copy(𝓂.parameter_values)

    raw_data, header = readdlm("data/usmodel.csv", ',', header = true)
    columns = indexin(["dy", "dc", "dinve", "labobs", "pinfobs", "dw", "robs"], strip.(vec(header)))
    data = KeyedArray(Float64.(raw_data[47:230, columns])', Variables = [:dy, :dc, :dinve, :labobs, :pinfobs, :dwobs, :robs], Periods = 1:184) # 1960Q1-2004Q4

    standard(x) = get_loglikelihood(𝓂, data, x)
    unchanged(x) = get_loglikelihood(𝓂, data, hcat(x, x), break_points = [80])

    @test isapprox(unchanged(original_parameters), standard(original_parameters), rtol = 1e-8)
    @test isapprox(Zygote.gradient(unchanged, original_parameters)[1], Zygote.gradient(standard, original_parameters)[1], rtol = 1e-6)

    no_change = Dict(80 => :crpi => original_parameters[get_parameters(𝓂) .== "crpi"][1])

    for f in (get_estimated_variables, get_estimated_shocks)
        @test isapprox(collect(f(𝓂, data, parameters = no_change)), collect(f(𝓂, data)), rtol = 1e-6)
    end

    # stronger response of monetary policy to inflation after 1979Q3
    @test all(isfinite, get_estimated_shocks(𝓂, data, parameters = Dict(80 => :crpi => 2.0)))
    @test 𝓂.parameter_values == original_parameters
end
