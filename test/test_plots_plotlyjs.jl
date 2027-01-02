# The plot functions with the PlotlyJS backend: the figures are built, the Plotly layout
# has the right axis on top of the left one and a legend at the legend panel, bars are
# filled along their outline, and the figures can be saved.
import PlotlyJS

@testset verbose = true "PlotlyJS backend" begin
    include("../models/FS2000.jl")

    dat, header = readdlm("data/FS2000_data.csv", ',', header = true)
    names = Symbol.("log_" .* vec(header))
    data = log.(KeyedArray(Float64.(dat)', Variable = names, Time = axes(dat, 1)))(sort(names), :)
    data_dates = rekey(data, :Time => quarterly_dates(Date(1950, 1, 1), size(data, 2)))

    layout_of(p) = StatsPlots.Plots.plotly_layout(p)
    traces_of(p) = StatsPlots.Plots.plotly_series(p)

    function check_figures(figures; legend::Bool, bars::Bool = false)
        @test !isempty(figures)

        for p in figures
            @test StatsPlots.backend_name() == :plotlyjs

            layout = layout_of(p)

            # the legend is drawn from shapes and texts, the Plotly legend is not used
            @test !layout[:showlegend]
            @test !isempty(get(layout, :shapes, [])) == legend

            for twin in p.inset_subplots
                axis = layout[Symbol(:yaxis, twin[:subplot_index])]
                @test axis[:side] == "right"
                @test axis[:overlaying] == "y$(twin.parent[:subplot_index])"
                # the right axis is only drawn if it has data
                @test any(t -> get(t, :yaxis, "") == "y$(twin[:subplot_index])", traces_of(p))
            end

            # the legend box is below the plots above it
            if legend
                figure_width, figure_height = p[:size]
                top = layout[:shapes][1][:y0]

                for sp in p.subplots
                    sp[:framestyle] == :none && continue

                    bottom = StatsPlots.Plots.bbox_to_pcts(StatsPlots.Plots.plotarea(sp), figure_width * StatsPlots.Plots.px, figure_height * StatsPlots.Plots.px)[2]

                    # tables are below the legend
                    bottom > top - 0.2 && @test bottom > top
                end
            end

            if bars
                fills = [t[:fill] for t in traces_of(p) if haskey(t, :fill)]
                @test !isempty(fills) && all(==("toself"), fills)
            end
        end
    end

    conditions = KeyedArray(Matrix{Union{Nothing, Float64}}(undef, 1, 2), Variables = [:y], Periods = 1:2)
    conditions[1, 1] = 0.01

    plotlyjs_backend()

    try
        figures = plot_irf(FS2000, shocks = :e_a, show_plots = false)
        check_figures(figures, legend = false)
        @test !isempty(figures[1].inset_subplots)

        check_figures(plot_irf!(FS2000, shocks = :e_a, parameters = :alp => 0.4, show_plots = false), legend = true)
        check_figures(plot_irf!(FS2000, shocks = :e_m, plot_type = :stack, show_plots = false), legend = true, bars = true)
        check_figures(plot_irf(FS2000, shocks = :e_a, show_plots = false), legend = false)
        check_figures(plot_irf!(FS2000, shocks = :e_a, parameters = :alp => 0.4, plot_attributes = Dict(:size => (1200, 800)), show_plots = false), legend = true)
        check_figures(plot_simulation(FS2000, periods = 10, show_plots = false), legend = false)
        check_figures(plot_fevd(FS2000, show_plots = false), legend = true, bars = true)
        check_figures(plot_solution(FS2000, :k, show_plots = false), legend = true)
        check_figures(plot_conditional_forecast(FS2000, conditions, show_plots = false), legend = true)
        check_figures(plot_solution_error(FS2000, :k, show_plots = false), legend = true)
        check_figures(plot_solution_error!(FS2000, :k, algorithm = :second_order, show_plots = false), legend = true)
        check_figures(plot_model_estimates(FS2000, data_dates, show_plots = false), legend = true)
        check_figures(plot_model_estimates!(FS2000, data_dates, parameters = :alp => 0.3, show_plots = false), legend = true)
        check_figures(plot_shock_decomposition(FS2000, data, show_plots = false), legend = true, bars = true)

        # with break points
        break_points = Dict(3 => :alp => 0.4, 8 => [:alp => 0.356, :rho => 0.2])

        check_figures(plot_irf(FS2000, shocks = :e_a, parameters = break_points, show_plots = false), legend = false)
        figures = plot_irf!(FS2000, shocks = :e_a, show_plots = false)
        check_figures(figures, legend = true)
        # one text per value in the table below the legend
        @test ["alp = 0.4 (t = 3)", "alp = 0.356 (t = 8)", "rho = 0.2 (t = 8)"] ⊆ [annotation[:text] for annotation in layout_of(figures[1])[:annotations]]
        check_figures(plot_irf!(FS2000, shocks = :e_m, parameters = break_points, plot_type = :stack, show_plots = false), legend = true, bars = true)
        check_figures(plot_conditional_forecast(FS2000, conditions, parameters = break_points, show_plots = false), legend = true)
        check_figures(plot_conditional_forecast!(FS2000, conditions, show_plots = false), legend = true)
        check_figures(plot_model_estimates(FS2000, data_dates, parameters = Dict(Date(1970, 1, 1) => :alp => 0.36, Date(1980, 1, 1) => :alp => 0.356), shock_decomposition = true, show_plots = false), legend = true, bars = true)
        check_figures(plot_model_estimates!(FS2000, data_dates, show_plots = false), legend = true)

        path = mktempdir()

        for format in (:png, :pdf, :svg, :html)
            plot_irf(FS2000, shocks = :e_a, show_plots = false, save_plots = true, save_plots_format = format, save_plots_path = path)

            files = filter(f -> endswith(f, ".$format"), readdir(path, join = true))
            @test !isempty(files) && all(f -> filesize(f) > 0, files)
        end

        # the HTML names its encoding, so that subscripts are shown correctly
        html = filter(f -> endswith(f, ".html"), readdir(path, join = true))
        @test all(f -> startswith(read(f, String), "<meta charset=\"utf-8\">"), html)

        # the drawn legend has one text per label and one for the title
        figure = plot_irf!(FS2000, shocks = :e_a, parameters = :alp => 0.4, show_plots = false)[1]
        texts = [annotation[:text] for annotation in layout_of(figure)[:annotations]]
        @test "alp" in texts && "0.4" in texts
    finally
        gr_backend()
    end
end
