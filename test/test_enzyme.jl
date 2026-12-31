using Test
using MacroModelling
using AxisKeys
using DelimitedFiles
import Enzyme
import ForwardDiff
using Random

include("../models/FS2000.jl")

dat, header = readdlm("data/FS2000_data.csv", ',', header = true)
dat = Float64.(dat)
names = vec(header)
data = KeyedArray(dat', Variable = Symbol.("log_".*names), Time = axes(dat, 1))
data = log.(data)
observables = sort(Symbol.("log_".*names))
data = data(observables, :)

parameters = copy(FS2000.parameter_values)

# gradient of the scalar function `f` at `x` with Enzyme reverse mode
function enzyme_gradient(f, x)
    gradient = zero(x)

    Enzyme.autodiff(Enzyme.set_runtime_activity(Enzyme.Reverse),
                    Enzyme.Const(f),
                    Enzyme.Active,
                    Enzyme.Duplicated(copy(x), gradient))

    return gradient
end

@testset "Enzyme reverse mode" begin
    @test Base.get_extension(MacroModelling, :EnzymeExt) !== nothing

    @testset "get_loglikelihood $algorithm" for algorithm in (:first_order, :pruned_second_order)
        loglikelihood(p) = get_loglikelihood(FS2000, data, p, algorithm = algorithm)

        @test isapprox(enzyme_gradient(loglikelihood, parameters), ForwardDiff.gradient(loglikelihood, parameters), rtol = 1e-6)
    end

    @testset "get_loglikelihood with break points" begin
        loglikelihood(p) = get_loglikelihood(FS2000, data, p, break_points = [50])

        parameters_by_regime = hcat(parameters, 1.01 * parameters)

        @test isapprox(enzyme_gradient(loglikelihood, parameters_by_regime), ForwardDiff.gradient(loglikelihood, parameters_by_regime), rtol = 1e-6)

        # x = [parameters; initial_state], in levels and in deviations from the steady state
        n_parameters = length(parameters)
        steady_state = collect(get_irf(FS2000, shocks = :none, variables = :all, periods = 1, levels = true)[:, 1, 1])

        levels(x) = get_loglikelihood(FS2000, data, hcat(x[1:n_parameters], 1.01 * x[1:n_parameters]), x[n_parameters + 1:end], break_points = [50])
        deviations(x) = get_loglikelihood(FS2000, data, hcat(x[1:n_parameters], 1.01 * x[1:n_parameters]), [x[n_parameters + 1:end]], break_points = [50])

        for (loglikelihood, initial_state) in ((levels, 1.01 * steady_state), (deviations, 0.01 * steady_state))
            x = [parameters; initial_state]

            @test isapprox(enzyme_gradient(loglikelihood, x), ForwardDiff.gradient(loglikelihood, x), rtol = 1e-6)
        end
    end

    @testset "get_solution" begin
        function solution_summary(p)
            steady_state, solution_matrices, solved = get_solution(FS2000, p)
            return sum(steady_state) + sum(abs2, solution_matrices[1])
        end

        @test isapprox(enzyme_gradient(solution_summary, parameters), ForwardDiff.gradient(solution_summary, parameters), rtol = 1e-6)
    end

    @testset "get_irf" begin
        irf_summary(p) = sum(abs2, get_irf(FS2000, p, periods = 10, levels = true))

        @test isapprox(enzyme_gradient(irf_summary, parameters), ForwardDiff.gradient(irf_summary, parameters), rtol = 1e-6)
    end

    @testset "get_statistics" begin
        function statistics_summary(p)
            statistics = get_statistics(FS2000, p, standard_deviation = :all, mean = :all, non_stochastic_steady_state = :all)
            return sum(abs2, statistics[:standard_deviation]) + sum(statistics[:mean]) + sum(statistics[:non_stochastic_steady_state])
        end

        @test isapprox(enzyme_gradient(statistics_summary, parameters), ForwardDiff.gradient(statistics_summary, parameters), rtol = 1e-6)
    end

    @testset "Float32 parameters fail early" begin
        solution_f32(p) = sum(get_solution(FS2000, Float32.(p))[1])

        @test_throws ArgumentError enzyme_gradient(solution_f32, parameters)
    end

    @testset "get_loglikelihood with shocks (filter free)" begin
        Random.seed!(1)

        n_shocks = length(get_shocks(FS2000))
        shocks = 0.1 * randn(n_shocks, size(data, 2))

        n_parameters = length(parameters)
        n_shock_entries = length(shocks)

        # x = [parameters; vec(shocks); measurement_error_std]
        function filter_free_loglikelihood(x)
            return get_loglikelihood(FS2000,
                                     data,
                                     x[1:n_parameters],
                                     reshape(x[n_parameters + 1:n_parameters + n_shock_entries], n_shocks, size(data, 2)),
                                     x[end],
                                     algorithm = :first_order)
        end

        x = [parameters; vec(shocks); 0.05]

        @test isapprox(enzyme_gradient(filter_free_loglikelihood, x), ForwardDiff.gradient(filter_free_loglikelihood, x), rtol = 1e-6)
    end

    @testset "get_loglikelihood with shocks (filter free) and break points" begin
        Random.seed!(1)

        shocks = 0.1 * randn(length(get_shocks(FS2000)), size(data, 2))

        function filter_free_loglikelihood(x)
            return get_loglikelihood(FS2000, data, hcat(x[1:end - 1], 1.01 * x[1:end - 1]), x[end] * shocks, x[end], algorithm = :first_order, break_points = [50])
        end

        x = [parameters; 0.05]

        @test isapprox(enzyme_gradient(filter_free_loglikelihood, x), ForwardDiff.gradient(filter_free_loglikelihood, x), rtol = 1e-6)

        # the last entry also scales the initial state
        steady_state = collect(get_irf(FS2000, shocks = :none, variables = :all, periods = 1, levels = true)[:, 1, 1])

        function filter_free_loglikelihood_with_initial_state(x)
            return get_loglikelihood(FS2000, data, hcat(x[1:end - 1], 1.01 * x[1:end - 1]), x[end] * shocks, x[end], (1 + x[end]) * steady_state, algorithm = :first_order, break_points = [50])
        end

        @test isapprox(enzyme_gradient(filter_free_loglikelihood_with_initial_state, x), ForwardDiff.gradient(filter_free_loglikelihood_with_initial_state, x), rtol = 1e-6)
    end
end
