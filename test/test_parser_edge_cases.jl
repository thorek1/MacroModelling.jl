using MacroModelling
using Test

@testset verbose = true "Parser edge cases" begin
    @testset "Model with a single equation and no shock" begin
        @model single_equation_model begin
            I[0] = ((ρ + δ - Z) / (1 - δ)) - ((1 + ρ) / (1 - δ)) * I[-1]
        end

        @parameters single_equation_model begin
            ρ = 0.05
            δ = 0.10
            Z = 0.17
        end

        ss = get_steady_state(single_equation_model, derivatives = false)
        @test only(ss) ≈ (0.05 + 0.10 - 0.17) / (2 + 0.05 - 0.10) rtol = 1e-8

        sol = get_solution(single_equation_model)
        @test all(isfinite, sol)
    end

    @testset "Parameter definition with a function call and a constant" begin
        @model parameter_function_model begin
            z[0] = ρ * z[-1] + σ * ε[x]
        end

        @parameters parameter_function_model begin
            growth = 0.02
            ρ = exp(growth) - 0.5
            σ = log(growth + 1) + 0.01
        end

        sol = get_solution(parameter_function_model)
        @test vec(collect(sol)) ≈ [0, exp(0.02) - 0.5, log(1.02) + 0.01] rtol = 1e-12
    end
end
