using Test
using MacroModelling

using JET

@testset verbose = true "Static checking (JET.jl)" begin
    if VERSION < v"1.11"
        JET.test_package(MacroModelling; target_defined_modules = true, toplevel_logger = nothing)
    elseif VERSION >= v"1.14-"
        # JET 0.13 reports hundreds of inference errors on the Julia 1.14 prerelease
        # (compiler internals changed); revisit once JET supports 1.14.
        @test_skip "JET not supported on Julia ≥ 1.14 yet"
    else
        JET.test_package(MacroModelling; target_modules = (MacroModelling,), toplevel_logger = nothing)
    end
end
