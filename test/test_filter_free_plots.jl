using Test
using MacroModelling
using Random
using AxisKeys
import StatsPlots

@model RBC_filter_free_plots begin
    1 / c[0] = (β / c[1]) * (α * exp(z[1]) * k[0]^(α - 1) + (1 - δ))
    c[0] + k[0] = (1 - δ) * k[-1] + q[0]
    q[0] = exp(z[0]) * k[-1]^α * exp(g[0])
    z[0] = ρ * z[-1] + std_z * eps_z[x]
    g[0] = ρg * g[-1] + std_g * eps_g[x]
end

@parameters RBC_filter_free_plots begin
    std_z = 0.05
    std_g = 0.03
    ρ = 0.5
    ρg = 0.8
    δ = 0.02
    α = 0.5
    β = 0.95
end

@testset verbose = true "Filter-free estimates and plots" begin
    𝓂 = RBC_filter_free_plots
    T = 𝓂.constants.post_model_macro
    observables = [:c, :q]
    obs_idx = indexin(observables, T.var)
    n_periods = 12

    NSSS = collect(get_steady_state(𝓂, stochastic = false, derivatives = false)(T.var))

    Random.seed!(3)
    data = KeyedArray(NSSS[obs_idx] .* (1 .+ 0.02 .* randn(2, n_periods)); Variable = observables, Time = 1:n_periods)

    ext = Base.get_extension(MacroModelling, :StatsPlotsExt)
    active_plots = ext.model_estimates_active_plot_container

    gaussian_llh(residual, σ) = sum(@. -log(2π) / 2 - log(σ) - abs2(residual / σ) / 2)

    # measurement error std: rising over time and different across observables
    data_std = [0.05, 0.1] .* (1 .+ (1:n_periods)' ./ 10)

    @testset "$algorithm" for algorithm in [:first_order, :second_order, :pruned_second_order, :third_order, :pruned_third_order]
        pruning = algorithm in [:pruned_second_order, :pruned_third_order]
        warmup_iterations = 3
        shocks = randn(T.nExo, n_periods + warmup_iterations - 1) ./ 2

        states = (; default = [0.0],
                    levels = NSSS .* 1.02,
                    deviations = algorithm == :pruned_second_order ? [0.02 .* NSSS, zero(NSSS)] :
                                 algorithm == :pruned_third_order ? [0.02 .* NSSS, zero(NSSS), zero(NSSS)] :
                                 [0.02 .* NSSS])

        # The plotted estimates are the path behind the filter-free likelihood
        @testset "likelihood: initial state $name" for (name, initial_state) in pairs(states)
            plot_model_estimates(𝓂, data, shocks, data_std; algorithm, warmup_iterations, initial_state, show_plots = false)

            run = active_plots[end]
            path = run[:variables_to_plot][indexin(string.(observables), string.(run[:variable_names])), :]
            residual = run[:data_in_deviations] .- path

            @test gaussian_llh(collect(residual), run[:measurement_error_std]) ≈
                    get_loglikelihood(𝓂, data, 𝓂.parameter_values, shocks, data_std, initial_state; algorithm, warmup_iterations)

            @test run[:filter] == :filter_free

            # contributions add up to the estimates
            if algorithm ∉ [:second_order, :third_order]
                decomposition = run[:decomposition]
                @test dropdims(sum(decomposition[:, 1:end-1, :], dims = 2), dims = 2) ≈ decomposition[:, end, :]
            end
        end

        # The shocks of the inversion filter reproduce the data and its decomposition
        @testset "inversion filter shocks" begin
            for marginal_contribution in (pruning ? [false, true] : [false]), initial_state in values(states)
                plot_model_estimates(𝓂, data; algorithm, marginal_contribution, initial_state, filter = :inversion, show_plots = false)
                inversion = active_plots[end]

                plot_model_estimates(𝓂, data, get_estimated_shocks(𝓂, data; algorithm, initial_state, filter = :inversion, smooth = false); algorithm, marginal_contribution, initial_state, show_plots = false)
                filter_free = active_plots[end]

                @test isapprox(filter_free[:variables_to_plot], inversion[:variables_to_plot], rtol = 1e-6)

                if algorithm ∉ [:second_order, :third_order]
                    @test isapprox(filter_free[:decomposition], inversion[:decomposition], rtol = 1e-6)
                end
            end
        end
    end

    # The numbers behind the plots
    @testset "get functions: $algorithm" for algorithm in [:first_order, :second_order, :pruned_second_order, :third_order, :pruned_third_order]
        warmup_iterations = 3
        shocks = randn(T.nExo, n_periods + warmup_iterations - 1) ./ 2
        initial_state = NSSS .* 1.02
        parameters = 𝓂.parameter_values .* 1.01
        old_parameters = copy(𝓂.parameter_values)

        for data_in_levels in [true, false]
            input = data_in_levels ? data : data .- collect(get_steady_state(𝓂, parameters = parameters, stochastic = false, derivatives = false)(observables))
            kwargs = (; algorithm, warmup_iterations, initial_state, data_in_levels, parameters)

            variables = get_estimated_variables(𝓂, input, shocks; kwargs...)

            @test gaussian_llh(collect(data) .- collect(variables(observables, :)), data_std) ≈
                    get_loglikelihood(𝓂, data, parameters, shocks, data_std, initial_state; algorithm, warmup_iterations)

            # keyword instead of positional argument
            @test get_estimated_variables(𝓂, input; filter_free_shocks = shocks, kwargs...) == variables

            new_NSSS = collect(get_steady_state(𝓂, stochastic = false, derivatives = false)(T.var))
            @test get_estimated_variables(𝓂, input, shocks; levels = false, kwargs...) ≈ variables .- new_NSSS

            # without the warmup shocks
            estimated_shocks = get_estimated_shocks(𝓂, input, shocks; kwargs...)
            @test collect(estimated_shocks) == shocks[:, warmup_iterations:end]
            @test get_model_estimates(𝓂, input, shocks; kwargs...) == vcat(collect(variables), collect(estimated_shocks))

            if algorithm in [:second_order, :third_order]
                @test_throws AssertionError get_shock_decomposition(𝓂, input, shocks; kwargs...)
            else
                SSS = collect(get_steady_state(𝓂, stochastic = algorithm != :first_order, algorithm = algorithm, derivatives = false)(T.var))

                for marginal_contribution in (algorithm == :first_order ? [false] : [false, true])
                    decomposition = get_shock_decomposition(𝓂, input, shocks; marginal_contribution, kwargs...)
                    @test isapprox(dropdims(sum(decomposition, dims = 2), dims = 2), collect(variables) .- SSS, atol = 1e-8)
                end
            end
        end

        # The shocks of the inversion filter reproduce its estimates
        kwargs = (; algorithm, parameters = old_parameters)
        inversion_shocks = get_estimated_shocks(𝓂, data; filter = :inversion, smooth = false, kwargs...)
        @test isapprox(get_estimated_variables(𝓂, data, inversion_shocks; kwargs...),
                        get_estimated_variables(𝓂, data; filter = :inversion, smooth = false, kwargs...), rtol = 1e-6)

        if algorithm ∉ [:second_order, :third_order]
            @test isapprox(get_shock_decomposition(𝓂, data, inversion_shocks; kwargs...),
                            get_shock_decomposition(𝓂, data; filter = :inversion, smooth = false, kwargs...), rtol = 1e-6)
        end
    end

    @testset "unobserved periods" begin
        shocks = randn(T.nExo, n_periods + 1)
        data_missing = KeyedArray(Matrix{Union{Missing,Float64}}(collect(data)); Variable = observables, Time = 1:n_periods)
        data_missing[:, [1, 2, n_periods]] .= missing
        data_missing[1, 5] = missing

        plot_model_estimates(𝓂, data_missing, shocks, data_std; warmup_iterations = 2, show_plots = false)

        run = active_plots[end]
        path = run[:variables_to_plot][indexin(string.(observables), string.(run[:variable_names])), :]
        residual = collect(run[:data_in_deviations] .- path)
        observed = .!isnan.(residual)

        @test size(residual, 2) == n_periods - 3
        @test gaussian_llh(residual[observed], run[:measurement_error_std][observed]) ≈
                get_loglikelihood(𝓂, data_missing, 𝓂.parameter_values, shocks, data_std; algorithm = :first_order, warmup_iterations = 2)

        # the numbers cover the same periods as the plot
        @test get_estimated_variables(𝓂, data_missing, shocks; warmup_iterations = 2, levels = false)(observables, :) ≈ path
        @test get_estimated_shocks(𝓂, data_missing, shocks; warmup_iterations = 2) == shocks[:, 4:n_periods]

        # comparison with a run on other data
        plot_model_estimates!(𝓂, data, shocks, data_std; warmup_iterations = 2, show_plots = false)
        @test length(active_plots) == 2

        # comparison with a run on the same data
        plot_model_estimates(𝓂, data_missing, shocks, data_std; warmup_iterations = 2, show_plots = false)
        plot_model_estimates!(𝓂, data_missing, show_plots = false)
        @test length(active_plots) == 2
    end

    # The total includes the shift to the stochastic steady state. The bar for the
    # shocks which are not shown is computed from it.
    @testset "decomposition total: marginal_contribution = $marginal_contribution" for marginal_contribution in [false, true]
        shocks = randn(T.nExo, n_periods)
        plot_model_estimates(𝓂, data, shocks; algorithm = :pruned_second_order, marginal_contribution, shocks = :eps_z, show_plots = false)

        run = active_plots[end]
        @test run[:decomposition][indexin(string.(run[:variable_names]), string.(T.var)), end, :] ≈ run[:variables_to_plot]
    end

    @testset "comparison" begin
        shocks = randn(T.nExo, n_periods)

        plot_model_estimates(𝓂, data, show_plots = false)
        plot_model_estimates!(𝓂, data, shocks, show_plots = false)
        plot_model_estimates!(𝓂, data, shocks, 0.01, show_plots = false)
        plot_model_estimates!(𝓂, data, shocks, data_std, show_plots = false)
        plot_model_estimates!(𝓂, data, 2 .* shocks, data_std, show_plots = false)
        plot_model_estimates!(𝓂, data, shocks, data_std, initial_state = NSSS .* 1.01, show_plots = false)
        @test length(active_plots) == 6

        # different data
        @test !isempty(plot_model_estimates!(𝓂, data[:, 1:8], shocks[:, 1:8], 0.01, show_plots = false))
        @test length(active_plots) == 7

        # same inputs are not added twice
        plot_model_estimates!(𝓂, data[:, 1:8], shocks[:, 1:8], 0.01, show_plots = false)
        @test length(active_plots) == 7

        # the band does not need a shock path
        plot_model_estimates(𝓂, data, show_plots = false)
        plot_model_estimates!(𝓂, data, measurement_error_std = 0.01, show_plots = false)
        @test length(active_plots) == 2
    end

    @testset "labelled inputs" begin
        exo = T.exo
        shocks = randn(T.nExo, n_periods)
        labels = [exo, string.(exo), Symbol.(string.(exo) .* "₍ₓ₎")]

        # rows are matched by name
        for label in labels
            permuted = KeyedArray(shocks[[2, 1], :]; Shock = label[[2, 1]], Time = 1:n_periods)
            @test get_estimated_variables(𝓂, data, permuted) == get_estimated_variables(𝓂, data, shocks)
            @test get_estimated_shocks(𝓂, data, permuted) == shocks
        end

        # other labels keep the order of the rows
        @test get_estimated_shocks(𝓂, data, KeyedArray(shocks; Shock = [:a, :b], Time = 1:n_periods)) == shocks

        for std in (KeyedArray([0.2, 0.1]; Variable = [:q, :c]), KeyedArray(data_std[[2, 1], :]; Variable = ["q", "c"], Time = 1:n_periods))
            plot_model_estimates(𝓂, data, shocks, std, show_plots = false)
            @test active_plots[end][:measurement_error_std] == (std isa AbstractMatrix ? data_std : repeat([0.1, 0.2], 1, n_periods))
        end
    end

    panel(plots, title) = [sp for p in plots for sp in p.subplots if sp.attr[:title] == title]
    lines(subplot) = [collect(series[:y]) for series in subplot.series_list]

    @testset "panels" begin
        shocks = randn(T.nExo, n_periods)

        # data is shown if the estimates stay at the steady state
        for shock_decomposition in [true, false]
            plots = plot_model_estimates(𝓂, data, zeros(T.nExo, n_periods), 0.01; shock_decomposition, show_plots = false)
            @test length.(panel.(Ref(plots), ["c", "k", "q"])) == [1, 0, 1]
        end
        plots = plot_model_estimates!(𝓂, data, zeros(T.nExo, n_periods), 0.02, show_plots = false)
        @test length.(panel.(Ref(plots), ["c", "k", "q"])) == [1, 0, 1]

        # a subset of the shocks shows the selected shock
        plot_model_estimates(𝓂, data, shocks, shocks = :eps_z, show_plots = false)
        plots = plot_model_estimates!(𝓂, data, 2 .* shocks, shocks = :eps_z, show_plots = false)
        shock_lines = lines(only(panel(plots, "eps_z₍ₓ₎")))
        shock_row = findfirst(==(:eps_z), T.exo)
        @test shock_lines[1] ≈ shocks[shock_row, :]
        @test shock_lines[2] ≈ 2 .* shocks[shock_row, :]

        # shared data and bands are drawn once
        plot_model_estimates(𝓂, data, shocks, 0.01, show_plots = false)
        plots = plot_model_estimates!(𝓂, data, 2 .* shocks, 0.01, show_plots = false)
        data_c = collect(data(:c, :))
        c_lines = [line[1:n_periods] for line in lines(only(panel(plots, "c"))) if length(line) >= n_periods]
        @test count(line -> isapprox(line, data_c), c_lines) == 2 # line and center of the band
        @test count(line -> isapprox(line, data_c .+ 0.01), c_lines) == 1
    end

    @testset "plot_shock_decomposition" begin
        shocks = randn(T.nExo, n_periods)
        for algorithm in [:first_order, :pruned_second_order, :pruned_third_order]
            @test !isempty(plot_shock_decomposition(𝓂, data, shocks, [0.01, 0.02]; algorithm, show_plots = false))
        end
    end

    @testset "initial state of the Kalman filter" begin
        initial_state = NSSS .* 1.02

        # the decomposition has the same components with and without the initial state
        plot_model_estimates(𝓂, data, initial_state = initial_state, show_plots = false)
        decomposition = only(active_plots)[:decomposition]

        plot_model_estimates(𝓂, data, show_plots = false)
        plot_model_estimates!(𝓂, data, initial_state = initial_state, show_plots = false)

        default, given = active_plots

        @test given[:initial_state] == initial_state
        @test given[:break_points] == "none"
        @test isnothing(given[:steady_state_path])
        @test size(decomposition) == size(default[:decomposition])
        @test given[:variables_to_plot] .+ NSSS ≈ collect(get_estimated_variables(𝓂, data, initial_state = initial_state))
        @test !isapprox(given[:variables_to_plot], default[:variables_to_plot], rtol = 1e-3)
        @test length(given[:forecast_data][1, :]) == length(default[:forecast_data][1, :])
    end

    @testset "invalid inputs" begin
        shocks = randn(T.nExo, n_periods)
        @test_throws AssertionError plot_model_estimates(𝓂, data, shocks[1:1, :], show_plots = false)
        @test_throws AssertionError plot_model_estimates(𝓂, data, shocks[:, 1:end-1], show_plots = false)
        @test_throws AssertionError plot_model_estimates(𝓂, data, shocks, warmup_iterations = 3, show_plots = false)
        @test_throws AssertionError get_estimated_variables(𝓂, data, shocks[:, 1:end-1])
        @test_throws AssertionError plot_model_estimates(𝓂, data, shocks, -0.1, show_plots = false)
        @test_throws AssertionError plot_model_estimates(𝓂, data, shocks, [0.1, 0.1, 0.1], show_plots = false)
        @test_throws AssertionError plot_model_estimates(𝓂, data, shocks, initial_state = [1.0, 2.0], show_plots = false)
    end
end
