using Test
using MacroModelling
using AxisKeys
using DelimitedFiles
import Enzyme
import ForwardDiff

include("../models/FS2000.jl")

dat, header = readdlm("data/FS2000_data.csv", ',', header = true)
dat = Float64.(dat)
names = vec(header)
data = KeyedArray(dat', Variable = Symbol.("log_".*names), Time = axes(dat, 1))
data = log.(data)
observables = sort(Symbol.("log_".*names))
data = data(observables, :)

parameters = copy(FS2000.parameter_values)

@testset "Enzyme reverse mode: get_loglikelihood" begin
    @test Base.get_extension(MacroModelling, :EnzymeExt) !== nothing

    for algorithm in (:first_order, :pruned_second_order)
        loglikelihood(p) = get_loglikelihood(FS2000, data, p, algorithm = algorithm)

        reference_gradient = ForwardDiff.gradient(loglikelihood, parameters)

        enzyme_gradient = zero(parameters)

        Enzyme.autodiff(Enzyme.set_runtime_activity(Enzyme.Reverse),
                        loglikelihood,
                        Enzyme.Active,
                        Enzyme.Duplicated(copy(parameters), enzyme_gradient))

        @test isapprox(enzyme_gradient, reference_gradient, rtol = 1e-6)
    end
end
