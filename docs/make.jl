# To build loacally:
# using Pkg
# Pkg.activate("docs/")
# Pkg.develop(path=".")
# Pkg.instantiate()

using Documenter
using MacroModelling
import Enzyme, ForwardDiff, Mooncake, Optim, StatsPlots, Turing
using DocumenterCitations

bib = CitationBibliography(
    joinpath(@__DIR__, "src", "refs.bib");
    style=:authoryear
)

# doctest(MacroModelling, fix=true)

makedocs(
    sitename = "MacroModelling.jl",
    authors = "Thore Kockerols",
    doctest = true,
    # doctest = false,
    # draft = true,
    format = Documenter.HTML(size_threshold = 204800*10),
    modules = [
        MacroModelling,
        Base.get_extension(MacroModelling, :EnzymeExt),
        Base.get_extension(MacroModelling, :ForwardDiffExt),
        Base.get_extension(MacroModelling, :MooncakeExt),
        Base.get_extension(MacroModelling, :OptimExt),
        Base.get_extension(MacroModelling, :StatsPlotsExt),
        Base.get_extension(MacroModelling, :TuringExt),
    ],
    pages = [
        "Introduction" => "index.md",
        "Tutorials" => [
            "Installation" => "tutorials/install.md",
            "Write your first simple model - RBC" => "tutorials/rbc.md",
            "Work with a more complex model - Smets and Wouters (2003)" => "tutorials/sw03.md",
            "Solution Algorithms - First, Second, and Third Order Perturbation" => "tutorials/solution_algorithms.md",
            "Calibration / method of moments (for higher order perturbation solutions) - Gali (2015)" => "tutorials/calibration.md",
            "Estimate a model using gradient based samplers - Schorfheide (2000)" => "tutorials/estimation.md",
        ],
        "Plotting" => [
            "Overview" => "plotting.md",
            "Impulse Response Functions" => "plot_irf.md",
            "Policy Functions" => "plot_solution.md",
            "Conditional Forecasts" => "plot_conditional_forecast.md",
            "Variance Decomposition" => "plot_conditional_variance_decomposition.md",
            "Model Estimates" => "plot_model_estimates.md",
        ],
        "Filters" => "filters.md",
        "Steady State" => "steady_state.md",
        "Shapley decompositions (higher order)" => "shapley_decompositions.md",
        "Speed Benchmarks" => "speed.md",
        "How-to guides" => [
            "Programmatic model writing using for-loops" => "how-to/loops.md",
            "Occasionally binding constraints" => "how-to/obc.md",
            "Modifying a model after definition" => "how-to/modify_equations.md",
            # "how_to.md"
            ],
        # "Model syntax" => "dsl.md",
        "API" => "api.md",
        "Index" => "call_index.md",
    ],
    warnonly = true,
    plugins=[bib]
)

# Documenter can also automatically deploy documentation to gh-pages.
# See "Hosting Documentation" and deploydocs() in the Documenter manual
# for more information.
deploydocs(repo = "github.com/thorek1/MacroModelling.jl.git")
