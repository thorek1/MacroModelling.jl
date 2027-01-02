
# using Revise
test_set = ENV["TEST_SET"]
using Preferences: set_preferences!
set_preferences!("MacroModelling", "dispatch_doctor_mode" => test_set in ["estimate_sw07", "estimate_sw07_nested_sampling", "estimate_sw07_nautilus", "estimation", "1st_order_inversion_estimation", "pruned_2nd_order_estimation", "2nd_order_estimation", "pruned_3rd_order_estimation", "3rd_order_estimation", "estimation_pigeons", "1st_order_inversion_estimation_pigeons", "2nd_order_estimation_pigeons", "pruned_2nd_order_estimation_pigeons", "3rd_order_estimation_pigeons", "pruned_3rd_order_estimation_pigeons", "system_prior_estimation", "gradient_checks", "missing_data", "jet", "jet_hot_paths", "particle_filter", "higher_order_filters"
] ? "disable" : "error")
set_preferences!("MacroModelling", "dispatch_doctor_union_limit" => 4)

println("Running test set: $test_set")
println("Threads used: ", Threads.nthreads())

if test_set == "jet"
    include("test_jet.jl")
elseif test_set == "estimate_sw07"
    include("test_sw07_estimation.jl")
elseif test_set == "estimate_sw07_nested_sampling"
    include("test_sw07_estimation_nested_sampling.jl")
elseif test_set == "estimate_sw07_nautilus"
    include("test_sw07_estimation_nested_sampling.jl")
elseif test_set == "estimation"
    include("test_estimation.jl")
elseif test_set == "1st_order_inversion_estimation"
    include("test_1st_order_inversion_filter_estimation.jl")
elseif test_set == "2nd_order_estimation"
    include("test_2nd_order_estimation.jl")
elseif test_set == "pruned_2nd_order_estimation"
    include("test_pruned_2nd_order_estimation.jl")
elseif test_set == "3rd_order_estimation"
    include("test_3rd_order_estimation.jl")
elseif test_set == "pruned_3rd_order_estimation"
    include("test_pruned_3rd_order_estimation.jl")
elseif test_set == "estimation_pigeons"
    include("test_estimation_pigeons.jl")
elseif test_set == "1st_order_inversion_estimation_pigeons"
    include("test_1st_order_inversion_filter_estimation_pigeons.jl")
elseif test_set == "2nd_order_estimation_pigeons"
    include("test_2nd_order_estimation_pigeons.jl")
elseif test_set == "pruned_2nd_order_estimation_pigeons"
    include("test_pruned_2nd_order_estimation_pigeons.jl")
elseif test_set == "3rd_order_estimation_pigeons"
    include("test_3rd_order_estimation_pigeons.jl")
elseif test_set == "pruned_3rd_order_estimation_pigeons"
    include("test_pruned_3rd_order_estimation_pigeons.jl")
elseif test_set == "plots_1"
    include("test_plots_1.jl")
elseif test_set == "plots_2"
    include("test_plots_2.jl")
elseif test_set == "plots_3"
    include("test_plots_3.jl")
elseif test_set == "plots_4"
    include("test_plots_4.jl")
elseif test_set == "plots_5"
    include("test_plots_5.jl")
    include("test_filter_free_plots.jl")
elseif test_set == "higher_order_1"
    include("test_higher_order_1.jl")
elseif test_set == "higher_order_2"
    include("test_higher_order_2.jl")
elseif test_set == "higher_order_3"
    include("test_higher_order_3.jl")
elseif test_set == "basic"
    include("test_matrix_equation_solvers.jl")
    include("test_compressed_kron.jl")
    include("test_second_order_schur.jl")
    include("test_symbolic_engine.jl")
    include("test_parser_edge_cases.jl")
    include("test_nsss_solver.jl")
    include("test_break_points.jl")
    include("test_piecewise_obc.jl")
    include("test_solution_errors.jl")
    include("test_basic.jl")
elseif test_set == "system_prior_estimation"
    include("test_system_prior_estimation.jl")
elseif test_set == "gradient_checks"
    include("test_missing_data.jl")
    include("test_rrule_robustness.jl")
    include("test_inversion_filter_gradients.jl")
    include("test_inversion_filter_likelihood.jl")
    include("test_filter_free_gradients.jl")
    include("test_initial_state.jl")
    include("test_enzyme.jl")
elseif test_set == "update_equations"
    include("test_update_equations.jl")
elseif test_set == "jet_hot_paths"
    include("test_jet_hot_paths.jl")
elseif test_set == "higher_order_filters"
    include("test_filter_convergence.jl")
    include("test_quadratic_kalman.jl")
    include("test_ivashchenko_kalman.jl")
    include("test_pruned_ivashchenko_kalman.jl")
    include("test_cubic_kalman.jl")
    include("test_particle_filter.jl")
    include("test_particle_filter_sw07.jl")
    include("test_break_points_filters.jl")
elseif test_set == "particle_filter"
    # Keep the focused local test-set name as a compatibility alias; CI runs
    # these tests together with the higher-order filters above.
    include("test_particle_filter.jl")
    include("test_particle_filter_sw07.jl")
elseif test_set == "dynare_comparison"
    # Dynare comparison runs as a standalone 3-phase pipeline (see CI workflow).
    # If output/ exists with results, run the comparison script directly.
    outdir = joinpath(@__DIR__, "dynare_comparison", "output")
    if isdir(outdir) && !isempty(readdir(outdir))
        include(joinpath(@__DIR__, "dynare_comparison", "compare_results.jl"))
    else
        @warn "No Dynare comparison output found. Run generate_julia_results.jl + Docker first."
    end
end
