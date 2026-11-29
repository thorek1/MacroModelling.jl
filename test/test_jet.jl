using Test
using MacroModelling

using JET

@testset verbose = true "Static checking (JET.jl)" begin
    if VERSION < v"1.11"
        JET.test_package(MacroModelling; target_defined_modules = true, toplevel_logger = nothing)
    else
        JET.test_package(MacroModelling; target_modules = (MacroModelling,), toplevel_logger = nothing)
    end
end
