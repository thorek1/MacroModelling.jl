using Test
using MacroModelling
using AxisKeys
import Random
import FiniteDifferences
import ForwardDiff
import Zygote
import LinearAlgebra: dot

@testset verbose = true "Break points: quadratic, cubic, Ivashchenko, and particle filters" begin
    @model RBC_break_points_filters begin
        1 / c[0] = (β / c[1]) * (α * exp(z[1]) * k[0]^(α - 1) + (1 - δ))
        c[0] + k[0] = (1 - δ) * k[-1] + q[0] + g[0]
        q[0] = exp(z[0]) * k[-1]^α
        z[0] = ρ * z[-1] + std_z * eps_z[x]
        g[0] = ρg * g[-1] + std_g * eps_g[x]
    end

    @parameters RBC_break_points_filters begin
        std_z = 0.01
        ρ = 0.4
        δ = 0.02
        α = 0.5
        β = 0.95
        ρg = 0.6
        std_g = 0.02
    end

    𝓂 = RBC_break_points_filters
    original_parameters = copy(𝓂.parameter_values)
    parameter_names = get_parameters(𝓂)

    break_points = Dict(12 => [:α => 0.48, :std_z => 0.015], 25 => [:α => 0.5, :std_z => 0.01])
    no_change = Dict(12 => :α => 0.5, 25 => :std_z => 0.01)

    during_break = copy(original_parameters)
    during_break[parameter_names .== "α"] .= 0.48
    during_break[parameter_names .== "std_z"] .= 0.015
    parameters_by_regime = hcat(original_parameters, during_break, original_parameters)

    Random.seed!(3)
    shocks = randn(2, 35)

    maximum_gap(a, b) = maximum(abs, collect(a) - collect(b))
    without_break_points(decomposition) = decomposition(:, [name for name in axiskeys(decomposition, 2) if name != :Break_points], :)

    function simulated_data(algorithm)
        simulation = get_irf(𝓂, parameters = break_points, shocks = shocks, algorithm = algorithm, levels = true, periods = 0)[:, :, 1]
        return simulation, KeyedArray(collect(simulation([:c, :q], :)), Variables = [:c, :q], Periods = 1:35)
    end

    NSSS = collect(get_steady_state(𝓂, stochastic = false, derivatives = false)(𝓂.constants.post_model_macro.var))

    kalman_filters = [(:pruned_second_order, :quadratic_kalman), (:pruned_third_order, :cubic_kalman), (:second_order, :ivashchenko_kalman),
                        (:pruned_second_order, :ivashchenko_kalman), (:third_order, :ivashchenko_kalman), (:pruned_third_order, :ivashchenko_kalman)]

    # The state of the filter contains products of the states. The shifted state has to be the state built from the shifted states.
    @testset "Shift of the state: $algorithm" for (algorithm, filter) in kalman_filters[1:2]
        simulated_data(algorithm) # sets the model up for this solution algorithm
        solution, _ = MacroModelling.solve_regime(algorithm, original_parameters, 𝓂, MacroModelling.merge_calculation_options())
        system = MacroModelling.higher_order_kalman_system(Val(filter), algorithm, solution.𝐒, [1], 𝓂.constants, keep_all_rows = true)
        products = MacroModelling.state_products(Val(filter), system)

        n_states = system.nPast * length(solution.state)
        x, δ = randn(n_states), randn(n_states)

        # the states x₁, x₂, and x₃ and their products at the positions in the state of the filter
        function lifted_state(x)
            state = zeros(system.nz)

            for (factors, position) in products
                state[position] = prod(x[factors])
            end

            return state
        end

        𝒯, 𝒹 = MacroModelling.state_shift_map(products, δ, system.nz)

        @test isapprox(𝒯 * lifted_state(x) + 𝒹, lifted_state(x + δ), rtol = 1e-12)
    end

    @testset "Likelihood: $algorithm, $filter" for (algorithm, filter) in kalman_filters
        _, data = simulated_data(algorithm)

        samples = Any[(data([:c], :), :auto, 0), (data, 1e-4, 14)]

        if filter == :ivashchenko_kalman
            with_gaps = KeyedArray(Matrix{Union{Missing, Float64}}(collect(data)), Variables = [:c, :q], Periods = 1:35)
            with_gaps[1, 5] = missing
            with_gaps[:, 12] .= missing

            push!(samples, (with_gaps, 1e-4, 0))
        end

        for (observations, measurement_error, presample_periods) in samples
            options = (algorithm = algorithm, filter = filter, measurement_error = measurement_error, presample_periods = presample_periods)

            likelihood(parameter_values) = get_loglikelihood(𝓂, observations, parameter_values; break_points = [12, 25], options...)
            standard = get_loglikelihood(𝓂, observations, original_parameters; options...)

            @test isapprox(likelihood(hcat(original_parameters, original_parameters, original_parameters)), standard, rtol = 1e-8)

            # the data was simulated with break points
            @test likelihood(parameters_by_regime) > standard

            finite_difference_gradient = FiniteDifferences.grad(FiniteDifferences.central_fdm(4, 1, max_range = 1e-4), likelihood, parameters_by_regime)[1]

            @test isapprox(Zygote.gradient(likelihood, parameters_by_regime)[1], finite_difference_gradient, rtol = 1e-5)
            @test isapprox(ForwardDiff.gradient(likelihood, parameters_by_regime), finite_difference_gradient, rtol = 1e-5)
        end

        @test 𝓂.parameter_values == original_parameters
    end

    # The sample starts far from the steady state.
    far_state = 1.1 .* NSSS

    function simulated_from_far_state(algorithm; shocks = shocks)
        simulation = get_irf(𝓂, shocks = shocks, algorithm = algorithm, levels = true, periods = 0, initial_state = far_state)[:, :, 1]
        return simulation, KeyedArray(collect(simulation([:c, :q], :)), Variables = [:c, :q], Periods = 1:35)
    end

    @testset "Likelihood with an initial state: $algorithm, $filter" for (algorithm, filter) in kalman_filters
        _, data = simulated_from_far_state(algorithm)
        pruning = algorithm ∈ (:pruned_second_order, :pruned_third_order)
        options = (algorithm = algorithm, filter = filter, measurement_error = 1e-4)

        standard(parameter_values, initial_state) = get_loglikelihood(𝓂, data, parameter_values, initial_state; options...)
        likelihood(parameter_values, initial_state) = get_loglikelihood(𝓂, data, parameter_values, initial_state; break_points = [12, 25], options...)

        for initial_state in (pruning ? (far_state, [0.1 .* NSSS], [0.1 .* NSSS, 0.001 .* NSSS]) : (far_state,))
            @test standard(original_parameters, initial_state) > standard(original_parameters, [0.0]) + 50
            @test isapprox(likelihood(hcat(original_parameters, original_parameters, original_parameters), initial_state), standard(original_parameters, initial_state), rtol = 1e-8)

            # derivative in a random direction
            for (llh, parameter_values) in ((standard, original_parameters), (likelihood, parameters_by_regime))
                ∂parameter_values, ∂initial_state = Zygote.gradient(llh, parameter_values, initial_state)

                parameter_direction = randn(size(parameter_values))
                state_direction = initial_state isa Vector{Float64} ? randn(length(NSSS)) : [randn(length(NSSS)) for _ in initial_state]

                derivative = FiniteDifferences.central_fdm(4, 1, max_range = 1e-4)(x -> llh(parameter_values + x * parameter_direction, initial_state + x * state_direction), 0.0)

                @test isapprox(dot(∂parameter_values, parameter_direction) + dot(∂initial_state, state_direction), derivative, rtol = 1e-5)
            end
        end

        @test isapprox(ForwardDiff.gradient(x -> standard(original_parameters, x), far_state), Zygote.gradient(standard, original_parameters, far_state)[2], rtol = 1e-7)

        # the mean of the first order component is zero in the ergodic distribution of the pruned solution
        if pruning
            @test isapprox(standard(original_parameters, NSSS), standard(original_parameters, [0.0]), rtol = 1e-8)
        end

        # without the ergodic distribution
        if filter == :ivashchenko_kalman
            diagonal(parameter_values; kwargs...) = get_loglikelihood(𝓂, data, parameter_values, far_state; initial_covariance = :diagonal, options..., kwargs...)

            @test isapprox(diagonal(hcat(original_parameters, original_parameters), break_points = [12]), diagonal(original_parameters), rtol = 1e-8)
            @test !isapprox(diagonal(original_parameters), standard(original_parameters, far_state), rtol = 1e-3)
        end
    end

    @testset "Particle filters: likelihood: $algorithm" for (algorithm, filter) in [(:first_order, :kalman), (:pruned_second_order, :quadratic_kalman), (:third_order, :ivashchenko_kalman)]
        _, data = simulated_data(algorithm)
        options = (algorithm = algorithm, measurement_error = 1e-4)

        reference = get_loglikelihood(𝓂, data, parameters_by_regime; break_points = [12, 25], filter = filter, options...)

        for particle_filter in [:bootstrap_particle, :auxiliary_particle, :tempered_particle, :guided_particle]
            particle_options = (; options..., filter = particle_filter, n_particles = 500)

            @test isapprox(get_loglikelihood(𝓂, data, hcat(original_parameters, original_parameters, original_parameters); break_points = [12, 25], particle_rng = Random.Xoshiro(1), particle_options...),
                            get_loglikelihood(𝓂, data, original_parameters; particle_rng = Random.Xoshiro(1), particle_options...), rtol = 1e-8)

            @test isapprox(get_loglikelihood(𝓂, data, parameters_by_regime; break_points = [12, 25], particle_rng = Random.Xoshiro(1), particle_options..., n_particles = 5000), reference, atol = 2)

            @test isapprox(get_loglikelihood(𝓂, data, hcat(original_parameters, original_parameters, original_parameters), 1.02 .* NSSS; break_points = [12, 25], particle_rng = Random.Xoshiro(1), particle_options...),
                            get_loglikelihood(𝓂, data, original_parameters, 1.02 .* NSSS; particle_rng = Random.Xoshiro(1), particle_options...), rtol = 1e-8)
        end

        @test_throws ErrorException Zygote.gradient(x -> get_loglikelihood(𝓂, data, x; break_points = [12, 25], filter = :guided_particle, options...), parameters_by_regime)
    end

    @testset "Estimates: $algorithm, $filter" for (algorithm, filter) in vcat(kalman_filters, [(:first_order, :guided_particle), (:pruned_second_order, :tempered_particle), (:third_order, :bootstrap_particle), (:pruned_third_order, :auxiliary_particle)])
        simulation, data = simulated_data(algorithm)
        is_particle_filter = filter ∈ MacroModelling.PARTICLE_FILTERS

        for smooth in (filter == :cubic_kalman ? (false,) : (true, false))
            options() = merge((algorithm = algorithm, filter = filter, smooth = smooth, measurement_error = is_particle_filter ? 1e-4 : 1e-6),
                                is_particle_filter ? (n_particles = 500, particle_rng = Random.Xoshiro(1)) : NamedTuple())

            @test maximum_gap(get_estimated_variables(𝓂, data; options()...), get_estimated_variables(𝓂, data; parameters = no_change, options()...)) < 1e-8
            @test maximum_gap(get_estimated_shocks(𝓂, data; options()...), get_estimated_shocks(𝓂, data; parameters = no_change, options()...)) < 1e-6

            if filter ∉ (:quadratic_kalman, :cubic_kalman)
                @test maximum_gap(get_estimated_variable_standard_deviations(𝓂, data; options()...), get_estimated_variable_standard_deviations(𝓂, data; parameters = no_change, options()...)) < 1e-6
            end

            variables = get_estimated_variables(𝓂, data; parameters = break_points, options()...)

            # the break points explain the data
            @test maximum_gap(variables([:c, :q], :), data) < 0.05
            @test maximum_gap(variables, simulation) < 0.1

            if algorithm ∈ [:first_order, :pruned_second_order, :pruned_third_order]
                initial_steady_state = collect(get_irf(𝓂, shocks = :none, algorithm = algorithm, levels = true)[:, 1, 1])

                for marginal_contribution in (algorithm == :first_order ? (false,) : (false, true))
                    standard = get_shock_decomposition(𝓂, data; marginal_contribution = marginal_contribution, options()...)
                    unchanged = get_shock_decomposition(𝓂, data; parameters = no_change, marginal_contribution = marginal_contribution, options()...)

                    @test maximum_gap(standard, without_break_points(unchanged)) < 1e-8
                    @test maximum(abs, unchanged(:, :Break_points, :)) < 1e-10
                end

                decomposition = get_shock_decomposition(𝓂, data; parameters = break_points, options()...)

                @test maximum_gap(sum(decomposition, dims = 2)[:, 1, :], collect(variables) .- initial_steady_state) < 1e-8
            end
        end

        @test 𝓂.parameter_values == original_parameters
    end

    @testset "Estimates with an initial state: $algorithm, $filter" for (algorithm, filter) in vcat(kalman_filters, [(:first_order, :kalman)], [(algorithm, :inversion) for algorithm in (:first_order, :second_order, :pruned_second_order, :third_order, :pruned_third_order)],
                                                                                                    [(:first_order, :guided_particle), (:pruned_second_order, :tempered_particle), (:third_order, :bootstrap_particle), (:pruned_third_order, :auxiliary_particle)])
        simulation, data = simulated_from_far_state(algorithm)

        for smooth in (filter ∈ (:cubic_kalman, :inversion) ? (false,) : (true, false))
            options() = merge((algorithm = algorithm, filter = filter, smooth = smooth),
                                filter ∈ MacroModelling.PARTICLE_FILTERS ? (measurement_error = 1e-4, n_particles = 2000, particle_rng = Random.Xoshiro(1)) :
                                filter ∈ (:kalman, :inversion) ? NamedTuple() : (measurement_error = 1e-8,))

            default = get_estimated_variables(𝓂, data; options()...)
            variables = get_estimated_variables(𝓂, data; initial_state = far_state, options()...)

            @test maximum_gap(variables, simulation) < 0.5 * maximum_gap(default, simulation)

            # the same with break points which change nothing
            @test maximum_gap(variables, get_estimated_variables(𝓂, data; initial_state = far_state, parameters = no_change, options()...)) < 1e-8
            @test maximum_gap(get_estimated_shocks(𝓂, data; initial_state = far_state, options()...), get_estimated_shocks(𝓂, data; initial_state = far_state, parameters = no_change, options()...)) < 1e-6

            if filter ∉ (:quadratic_kalman, :cubic_kalman, :inversion)
                @test maximum_gap(get_estimated_variable_standard_deviations(𝓂, data; initial_state = far_state, options()...),
                                    get_estimated_variable_standard_deviations(𝓂, data; initial_state = far_state, parameters = no_change, options()...)) < 1e-6
            end

            if algorithm ∈ [:first_order, :pruned_second_order, :pruned_third_order]
                steady_state = collect(get_irf(𝓂, shocks = :none, algorithm = algorithm, levels = true)[:, 1, 1])

                # the effect of the initial state belongs to the initial values
                for marginal_contribution in (algorithm == :first_order ? (false,) : (false, true))
                    decomposition = get_shock_decomposition(𝓂, data; initial_state = far_state, marginal_contribution = marginal_contribution, options()...)

                    @test axiskeys(decomposition, 2) == axiskeys(get_shock_decomposition(𝓂, data; marginal_contribution = marginal_contribution, options()...), 2)
                    @test maximum_gap(sum(decomposition, dims = 2)[:, 1, :], collect(variables) .- steady_state) < 1e-8
                    @test maximum(abs, decomposition(:, :Initial_values, 1)) > 0.05 * maximum(NSSS)
                end
            end
        end

        @test 𝓂.parameter_values == original_parameters
    end

    # `initial_state` is the state before the first period, for all filters
    @testset "Start of the sample" begin
        _, data = simulated_from_far_state(:first_order, shocks = zeros(2, 35))

        for filter in (:kalman, :inversion)
            @test maximum(abs, get_estimated_shocks(𝓂, data, filter = filter, initial_state = far_state)) < 1e-6

            # the likelihood has its maximum at the initial state which implies the data without shocks
            @test maximum(abs, ForwardDiff.gradient(x -> get_loglikelihood(𝓂, data, original_parameters, x, filter = filter), far_state)) < 1e-5
        end
    end

    @testset "Limits" begin
        _, data = simulated_data(:first_order)

        with_gaps = KeyedArray(Matrix{Union{Missing, Float64}}(collect(data)), Variables = [:c, :q], Periods = 1:35)
        with_gaps[1, 5] = missing

        @test_throws AssertionError get_loglikelihood(𝓂, with_gaps, parameters_by_regime, break_points = [12, 25], algorithm = :pruned_second_order, filter = :quadratic_kalman)
        @test_throws AssertionError get_loglikelihood(𝓂, data, parameters_by_regime, break_points = [12, 25], algorithm = :first_order, filter = :inversion, measurement_error = 0.1)
        @test_throws AssertionError get_loglikelihood(𝓂, data, parameters_by_regime, break_points = [12, 25], algorithm = :first_order, filter = :guided_particle, measurement_error = 0.0)

        # the initial state contains all variables
        for (algorithm, filter) in kalman_filters[1:3]
            @test_throws AssertionError get_loglikelihood(𝓂, data, original_parameters, [1.0, 2.0], algorithm = algorithm, filter = filter)
            @test_throws AssertionError get_estimated_variables(𝓂, data, initial_state = [1.0, 2.0], algorithm = algorithm, filter = filter)
        end
    end
end
