using MacroModelling
using Test
import Turing, Pigeons
import Turing: MvNormal
import LinearAlgebra as ℒ
using Random, DelimitedFiles, MCMCChains, AxisKeys
import StatsPlots

include("test_helpers.jl")

include("../models/FS2000.jl")

# load data
dat, header = readdlm("data/FS2000_data.csv", ',', header = true)
dat = Float64.(dat)
names = vec(header)
data = KeyedArray(dat', Variable = Symbol.("log_".*names), Time = axes(dat, 1))
data = log.(data)

# declare observables
observables = sort(Symbol.("log_".*names))

# subset observables in data
data = data(observables,:)


# Handling distributions with varying parameters using arraydist
dists = [
    Beta(0.356, 0.02, eps(Float64), 1 - eps(Float64), μσ = true),           # alp
    Beta(0.993, 0.002, eps(Float64), 1 - eps(Float64), μσ = true),          # bet
    Normal(0.0085, 0.003),                  # gam
    Normal(1.0002, 0.007),                  # mst
    Beta(0.129, 0.223, eps(Float64), 1 - eps(Float64), μσ = true),          # rho
    Beta(0.65, 0.05, eps(Float64), 1 - eps(Float64), μσ = true),            # psi
    Beta(0.01, 0.005, eps(Float64), 1 - eps(Float64), μσ = true),           # del
    InverseGamma(0.035449, Inf, eps(Float64), Inf, μσ = true),              # z_e_a
    InverseGamma(0.008862, Inf, eps(Float64), Inf, μσ = true)               # z_e_m
]

const PIGEONS_SEED = 30

# ---------------------------------------------------------------------------
# Filter-free estimation via Pigeons (gradient-free MCMC; joint sampling of
# parameters + latent shocks).  First order.
# ---------------------------------------------------------------------------
const T_ff_1st = size(data, 2)
const data_ff_1st = data
const nExo_ff_1st = length(get_shocks(FS2000))

# The default initial state is used on every filter-free likelihood evaluation
# in the Turing/Pigeons model below. Keep a small direct regression check here
# so a malformed or shared default is caught before a long sampling run.
@test MacroModelling.default_initial_state() !== MacroModelling.default_initial_state()
@test MacroModelling.is_default_initial_state(MacroModelling.default_initial_state())
@test isfinite(get_loglikelihood(FS2000,
                                 data_ff_1st,
                                 FS2000.parameter_values,
                                 zeros(nExo_ff_1st, T_ff_1st),
                                 0.05;
                                 algorithm = :first_order))

Turing.@model function FS2000_filter_free_function_1st(data, m, algorithm, nExo, nT, on_failure_loglikelihood)
    all_params  ~ Turing.product_distribution(dists)
    me_std      ~ InverseGamma(0.05, Inf, μσ = true)
    shocks_vec  ~ MvNormal(zeros(nExo * nT), ℒ.I)
    shocks  = reshape(shocks_vec, nExo, nT)
    Turing.@addlogprob! get_loglikelihood(m, data, all_params, shocks, me_std;
                                                      algorithm = algorithm,
                                                      on_failure_loglikelihood = on_failure_loglikelihood)
end

FS2000_ff_lp = Pigeons.TuringLogPotential(
    FS2000_filter_free_function_1st(data_ff_1st, FS2000, :first_order, nExo_ff_1st, T_ff_1st, -floatmax(Float64)+1e10))

pt_ff = @time Pigeons.pigeons(target = FS2000_ff_lp,
            record = [Pigeons.traces; Pigeons.round_trip; Pigeons.record_default()],
            n_chains = 1,
            n_rounds = 10,
            seed = PIGEONS_SEED,
            multithreaded = false)

samps_ff = MCMCChains.Chains(pt_ff)
println("Filter-free (Pigeons, first order) — mean: $(mean(samps_ff).nt.mean)")
@test size(samps_ff, 1) > 0


Turing.@model function FS2000_loglikelihood_function(data, m, on_failure_loglikelihood; verbose = false)
    all_params ~ Turing.product_distribution(dists)

    llh = get_loglikelihood(m,
                             data,
                             all_params,
                             on_failure_loglikelihood = on_failure_loglikelihood)
    maybe_print_loglikelihood(verbose, llh, dists, all_params)

    Turing.@addlogprob! llh
end

# generate a Pigeons log potential
FS2000_lp = Pigeons.TuringLogPotential(FS2000_loglikelihood_function(data, FS2000, -floatmax(Float64)+1e10))

#=
init_params = FS2000.parameter_values

const FS2000_LP = typeof(FS2000_lp)

function Pigeons.initialization(target::FS2000_LP, rng::AbstractRNG, _::Int64)
    result = DynamicPPL.VarInfo(rng, target.model, DynamicPPL.InitFromParams((; all_params = init_params)))
    result = DynamicPPL.link!!(result, target.model)

    # result = DynamicPPL.initialize_parameters(result, init_params, target.model)

    return result
end

pt = Pigeons.pigeons(target = FS2000_lp, n_rounds = 0, n_chains = 1, seed = PIGEONS_SEED)
=#

# ---------------------------------------------------------------------------
# Run the Pigeons estimation problem on data with missing observations FIRST
# so any failures surface early.
# ---------------------------------------------------------------------------
data_missing = inject_missing_observations(data)

FS2000_lp_missing = Pigeons.TuringLogPotential(FS2000_loglikelihood_function(data_missing, FS2000, -floatmax(Float64)+1e10))

#=
const FS2000_LP_MISSING = typeof(FS2000_lp_missing)

function Pigeons.initialization(target::FS2000_LP_MISSING, rng::AbstractRNG, _::Int64)
    result = DynamicPPL.VarInfo(rng, target.model, DynamicPPL.InitFromParams((; all_params = init_params)))
    result = DynamicPPL.link!!(result, target.model)

    # result = DynamicPPL.initialize_parameters(result, init_params, target.model)

    return result
end

pt_missing = Pigeons.pigeons(target = FS2000_lp_missing, n_rounds = 0, n_chains = 1, seed = PIGEONS_SEED)
=#

pt_missing = @time Pigeons.pigeons(target = FS2000_lp_missing,
            record = [Pigeons.traces; Pigeons.round_trip; Pigeons.record_default()],
            n_chains = 1,
            n_rounds = 10,
            seed = PIGEONS_SEED,
            multithreaded = false)

samps_missing = MCMCChains.Chains(pt_missing)

sample_pigeons_missing = mean(samps_missing).nt.mean
println("Mean variable values (Pigeons, missing data): $(sample_pigeons_missing)")

@testset "Pigeons Estimation results (missing data)" begin
    @test length(sample_pigeons_missing) >= 9
    @test all(isfinite, sample_pigeons_missing[1:9])
end

pt = Pigeons.pigeons(target = FS2000_lp, n_rounds = 0, n_chains = 1, seed = PIGEONS_SEED)

pt = @time Pigeons.pigeons(target = FS2000_lp,
            record = [Pigeons.traces; Pigeons.round_trip; Pigeons.record_default()],
            n_chains = 1,
            n_rounds = 10,
            seed = PIGEONS_SEED,
            multithreaded = false) # tests fail on multithreaded

samps = MCMCChains.Chains(pt)

println("Mean variable values (Pigeons): $(mean(samps).nt.mean)")

sample_pigeons = mean(samps).nt.mean

@testset "Pigeons Estimation results" begin
    @test isapprox(sample_pigeons[1:9], [0.40248024934137033, 0.9905235783816697, 0.004618184988033483, 1.014268215459915, 0.8459140293740781, 0.6851143053372912, 0.0025570276255960107, 0.01373547787288702, 0.003343985776134218], rtol = 1e-2)
end

# ---------------------------------------------------------------------------
# Estimate the standard deviations of the shocks before and after a break point.
# ---------------------------------------------------------------------------
changing_parameters = indexin(["z_e_a", "z_e_m"], get_parameters(FS2000))

Turing.@model function FS2000_break_point_function(data, m, break_points, changing_parameters, on_failure_loglikelihood)
    all_params ~ Turing.product_distribution(dists)
    params_after_break ~ Turing.product_distribution(dists[changing_parameters])

    all_params_after_break = copy(all_params)
    all_params_after_break[changing_parameters] = params_after_break

    Turing.@addlogprob! get_loglikelihood(m,
                                          data,
                                          hcat(all_params, all_params_after_break),
                                          break_points = break_points,
                                          on_failure_loglikelihood = on_failure_loglikelihood)
end

FS2000_lp_break_point = Pigeons.TuringLogPotential(FS2000_break_point_function(data, FS2000, [100], changing_parameters, -floatmax(Float64)+1e10))

pt_break_point = @time Pigeons.pigeons(target = FS2000_lp_break_point,
            record = [Pigeons.traces; Pigeons.round_trip; Pigeons.record_default()],
            n_chains = 1,
            n_rounds = 7,
            seed = PIGEONS_SEED,
            multithreaded = false)

sample_pigeons_break_point = mean(MCMCChains.Chains(pt_break_point)).nt.mean
println("Mean variable values (Pigeons, break point): $(sample_pigeons_break_point)")

@testset "Pigeons Estimation results (break point)" begin
    @test length(sample_pigeons_break_point) >= 11
    @test all(isfinite, sample_pigeons_break_point[1:11])
end

plot_model_estimates(FS2000, data, parameters = sample_pigeons)
