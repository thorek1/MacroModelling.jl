# Estimate a simple model - Schorfheide (2000)

This tutorial is intended to show the workflow to estimate a model using the No-U-Turn sampler (NUTS). The tutorial works with a benchmark model for estimation and can therefore be compared to results from other software packages (e.g. [dynare](https://archives.dynare.org/documentation/examples.html)).

## Define the model

The first step is always to name the model and write down the equations. For the [schorfheide2000](@citet) model this would go as follows:

```@setup tutorial_2
ENV["GKSwstype"] = "100"
using Random
Random.seed!(3)
```

```@repl tutorial_2
using MacroModelling

@model FS2000 begin
    dA[0] = exp(gam + z_e_a  *  e_a[x])

    log(m[0]) = (1 - rho) * log(mst)  +  rho * log(m[-1]) + z_e_m  *  e_m[x]

    - P[0] / (c[1] * P[1] * m[0]) + bet * P[1] * (alp * exp( - alp * (gam + log(e[1]))) * k[0] ^ (alp - 1) * n[1] ^ (1 - alp) + (1 - del) * exp( - (gam + log(e[1])))) / (c[2] * P[2] * m[1])=0

    W[0] = l[0] / n[0]

    - (psi / (1 - psi)) * (c[0] * P[0] / (1 - n[0])) + l[0] / n[0] = 0

    R[0] = P[0] * (1 - alp) * exp( - alp * (gam + z_e_a  *  e_a[x])) * k[-1] ^ alp * n[0] ^ ( - alp) / W[0]

    1 / (c[0] * P[0]) - bet * P[0] * (1 - alp) * exp( - alp * (gam + z_e_a  *  e_a[x])) * k[-1] ^ alp * n[0] ^ (1 - alp) / (m[0] * l[0] * c[1] * P[1]) = 0

    c[0] + k[0] = exp( - alp * (gam + z_e_a  *  e_a[x])) * k[-1] ^ alp * n[0] ^ (1 - alp) + (1 - del) * exp( - (gam + z_e_a  *  e_a[x])) * k[-1]

    P[0] * c[0] = m[0]

    m[0] - 1 + d[0] = l[0]

    e[0] = exp(z_e_a  *  e_a[x])

    y[0] = k[-1] ^ alp * n[0] ^ (1 - alp) * exp( - alp * (gam + z_e_a  *  e_a[x]))

    gy_obs[0] = dA[0] * y[0] / y[-1]

    gp_obs[0] = (P[0] / P[-1]) * m[-1] / dA[0]

    log_gy_obs[0] = log(gy_obs[0])

    log_gp_obs[0] = log(gp_obs[0])
end
```

First, the package is loaded and then the [`@model`](@ref) macro is used to define the model. The first argument after [`@model`](@ref) is the model name and will be the name of the object in the global environment containing all information regarding the model. The second argument to the macro are the equations, which are written down between `begin` and `end`. Equations can contain an equality sign or the expression is assumed to equal 0. Equations cannot span multiple lines (unless the expression is wrapped in brackets) and the timing of endogenous variables are expressed in the square brackets following the variable name (e.g. `[-1]` for the past period). Exogenous variables (shocks) are followed by a keyword in square brackets indicating them being exogenous (in this case `[x]`). Note that names can leverage julia's unicode capabilities (e.g. alpha can be written as α).

## Define the parameters

Next the parameters of the model need to be added. The macro [`@parameters`](@ref) takes care of this:

```@repl tutorial_2
@parameters FS2000 begin  
    alp     = 0.356
    bet     = 0.993
    gam     = 0.0085
    mst     = 1.0002
    rho     = 0.129
    psi     = 0.65
    del     = 0.01
    z_e_a   = 0.035449
    z_e_m   = 0.008862
end
```

The block defining the parameters above only describes the simple parameter definitions the same way values are assigned (e.g. `alp = .356`).

Note that one parameter definition per line is required.

## Load data

Given the equations and parameters, only the entries in the data which correspond to the observables in the model (need to have the exact same name) are needed to estimate the model.
First, the data is loaded from a CSV file (using the CSV and DataFrames packages) and converted to a `KeyedArray` (provided by the `AxisKeys` package). Furthermore, the data provided in levels is log transformed, and last but not least only those variables in the data which are observables in the model are selected.

```@repl tutorial_2
using CSV, DataFrames, AxisKeys

# load data
dat = CSV.read("../assets/FS2000_data.csv", DataFrame)
data = KeyedArray(Array(dat)',Variable = Symbol.("log_".*names(dat)),Time = 1:size(dat)[1])
data = log.(data)

# declare observables
observables = sort(Symbol.("log_".*names(dat)))

# subset observables in data
data = data(observables,:)
```

## Define bayesian model

Next the parameter priors are defined using the Turing package. The `@model` macro of the Turing package allows defining the prior distributions over the parameters and combining it with the (Kalman filter) loglikelihood of the model and parameters given the data with the help of the `get_loglikelihood` function. The prior distributions are defined in an array and passed on to the `product_distribution` function inside the `@model` macro from the Turing package. It is also possible to define the prior distributions inside the macro but especially for reverse mode auto differentiation the `product_distribution` function is substantially faster. When defining the prior distributions the distribution implemented in the Distributions package can be relied upon. Note that the `μσ` parameter allows handing over the moments (`μ` and `σ`) of the distribution as parameters in case of the non-normal distributions (Gamma, Beta, InverseGamma), and upper and lower bounds truncating the distribution can also be defined as third and fourth arguments to the distribution functions. Last but not least, the loglikelihood is defined and added to the posterior loglikelihood with the help of the `@addlogprob!` macro.

```@repl tutorial_2
import Turing
import Turing: NUTS, sample, logpdf
import ADTypes: AutoMooncake
import Mooncake

prior_distributions = [
    Beta(0.356, 0.02, μσ = true),           # alp
    Beta(0.993, 0.002, μσ = true),          # bet
    Normal(0.0085, 0.003),                  # gam
    Normal(1.0002, 0.007),                  # mst
    Beta(0.129, 0.223, μσ = true),          # rho
    Beta(0.65, 0.05, μσ = true),            # psi
    Beta(0.01, 0.005, μσ = true),           # del
    InverseGamma(0.035449, Inf, μσ = true), # z_e_a
    InverseGamma(0.008862, Inf, μσ = true)  # z_e_m
]

Turing.@model function FS2000_loglikelihood_function(prior_distributions, data, m; verbose = false)
    parameters ~ Turing.product_distribution(prior_distributions)

    Turing.@addlogprob! get_loglikelihood(m, data, parameters)
end
```

## Sample from posterior: No-U-Turn Sampler (NUTS)

The No-U-Turn Sampler (NUTS) is used to obtain the posterior distribution of the parameters. It exploits gradients of the posterior log‑likelihood with respect to model parameters to navigate the parameter space efficiently. NUTS is regarded as robust and fast, and it simplifies tuning by automatically adapting its hyperparameters.

[Mooncake.jl](https://github.com/compintell/Mooncake.jl) is the recommended reverse-mode automatic differentiation backend for gradient-based sampling. The package provides custom `rrule` definitions (via ChainRulesCore) for all solvers and filters, so other ChainRules-compatible backends (e.g. Zygote.jl) also work. [Enzyme.jl](https://github.com/EnzymeAD/Enzyme.jl) is supported through a package extension that wraps these rules for [`get_loglikelihood`](@ref), [`get_solution`](@ref), [`get_irf`](@ref), and [`get_statistics`](@ref) (`Float64` parameters only). For forward-mode AD (e.g. computing Jacobians of solutions or moments), [ForwardDiff.jl](https://github.com/JuliaDiff/ForwardDiff.jl) is supported via a package extension.

First the loglikelihood model is defined with the specific data, and model. Next, 1000 samples are drawn from the model:

```@repl tutorial_2
FS2000_loglikelihood = FS2000_loglikelihood_function(prior_distributions, data, FS2000)

n_samples = 1000

chain_NUTS = sample(FS2000_loglikelihood, NUTS(), n_samples, progress = false, initial_params = Turing.InitFromParams((; parameters = FS2000.parameter_values)))
```

### Inspect posterior

In order to understand the posterior distribution and the sequence of samples they are plotted:

```@repl tutorial_2
using StatsPlots

plot(chain_NUTS);
```

![NUTS chain](../assets/FS2000_chain_NUTS.png)

Next, the posterior loglikelihood is plotted along two parameters dimensions, with the other parameters kept at the posterior mean, and the samples are added to the visualisation. This visualisation allows understanding the curvature of the posterior and puts the samples in context.

```@repl tutorial_2
import DynamicPPL: logjoint

parameter_mean = collect(values(Turing.mean(chain_NUTS); parameters_only = true))

pars = (; parameters = parameter_mean);

logjoint(FS2000_loglikelihood, pars)

function calculate_log_probability(par1, par2, pars_idx, base_pars, model)
    pvec = copy(base_pars.parameters)
    pvec[pars_idx[1]] = par1
    pvec[pars_idx[2]] = par2
    logjoint(model, (; parameters = pvec))
end

granularity = 32;

par1 = :del;
par2 = :gam;

param_syms = Symbol.(get_parameters(FS2000));
paridx1 = indexin([par1], param_syms)[1];
paridx2 = indexin([par2], param_syms)[1];

parameter_samples = chain_NUTS[:parameters, stack = true]

par_range1 = collect(range(minimum(parameter_samples[:, :, paridx1]), stop = maximum(parameter_samples[:, :, paridx1]), length = granularity));
par_range2 = collect(range(minimum(parameter_samples[:, :, paridx2]), stop = maximum(parameter_samples[:, :, paridx2]), length = granularity));

p = surface(par_range1, par_range2, 
            (x,y) -> calculate_log_probability(x, y, [paridx1, paridx2], pars, FS2000_loglikelihood),
            camera=(30, 65),
            colorbar=false,
            color=:inferno);

joint_loglikelihood = vec(collect(logjoint(FS2000_loglikelihood, chain_NUTS)));

scatter3d!(vec(collect(parameter_samples[:, :, paridx1])),
            vec(collect(parameter_samples[:, :, paridx2])),
            joint_loglikelihood,
            mc = :viridis, 
            marker_z = collect(1:length(joint_loglikelihood)), 
            msw = 0,
            legend = false, 
            colorbar = false, 
            xlabel = string(par1),
            ylabel = string(par2),
            zlabel = "Log probability",
            alpha = 0.5);

p
```

![Posterior surface](../assets/FS2000_posterior_surface.png)

## Find posterior mode

Other than the mean and median of the posterior distribution the mode can also be calculated as follows:

```@repl tutorial_2
modeFS2000 = Turing.maximum_a_posteriori(FS2000_loglikelihood, 
                                        adtype = AutoMooncake(; config=nothing), 
                                        initial_params = Turing.InitFromParams((; parameters = FS2000.parameter_values)))
```

## Model estimates given the data and the model solution

Having found the parameters at the posterior mode model estimates of the shocks which explain the data used to estimate it can be retrieved. This can be done with the `get_estimated_shocks` function:

```@repl tutorial_2
get_estimated_shocks(FS2000, data, parameters = NamedTuple(modeFS2000.params).parameters)
```

As the first argument the model is passed, followed by the data (in levels), and then the parameters at the posterior mode. The model is solved with this parameterisation and the shocks are calculated using the Kalman smoother.

The model was estimated on two variables but the model allows examining all variables given the data. Looking at the estimated variables can be done using the `get_estimated_variables` function:

```@repl tutorial_2
get_estimated_variables(FS2000, data)
```

Since the model was already solved with the parameters at the posterior mode there is no need to do so again. The function returns a `KeyedArray` (from the `AxisKeys` package) with the values of the variables in levels at each point in time.

Another useful tool is a historical shock decomposition. It allows understanding the contribution of the shocks for each variable. This can be done using the `get_shock_decomposition` function:

```@repl tutorial_2
get_shock_decomposition(FS2000, data)
```

A 3-dimensional array is returned with variables, shocks, and time periods as dimensions. The shocks dimension also includes the initial value as a residual between the actual value and what was explained by the shocks. This computation also relies on the Kalman smoother.

Last but not least, the model estimates and the shock decomposition can also be plotted. The model estimates plot, using `plot_model_estimates`:

```@repl tutorial_2
plot_model_estimates(FS2000, data)
```

![Model estimates](../assets/estimates__FS2000__3.png)

shows the variables of the model (blue), data (red), the shock decomposition for each endogenous variable and in the last panel the estimated shocks used to estimate the model.

## Nonlinear estimation with the particle filter

For genuinely nonlinear models the structural shocks can be integrated out by Monte Carlo using a particle filter. These work for every perturbation order (`:first_order` through `:pruned_third_order`) and require measurement error on the observables. That is what `measurement_error` supplies: the covariance of the Gaussian measurement error, as a scalar variance, a vector of per-observable variances, or a full covariance matrix — not a standard deviation. It defaults to `:auto`, which is a variance of `(0.1 s_i)^2` per observable, `s_i` being that observable's sample standard deviation. Because it is scale-free that default is a reasonable starting point on any dataset, from a two-observable RBC model to Smets-Wouters (2007); set it explicitly (or estimate it) once you care about the level of the likelihood. Each variant is its own `filter` value:

- `:bootstrap_particle` — the sequential-importance-resampling filter of Gordon, Salmond & Smith (1993), applied to DSGE models by Fernández-Villaverde & Rubio-Ramírez (2007),
- `:auxiliary_particle` — the auxiliary particle filter of Pitt & Shephard (1999), which uses a look-ahead proposal,
- `:tempered_particle` — the tempered particle filter of Herbst & Schorfheide (2019), which yields a much lower-variance likelihood estimate for the same number of particles.

The particle-filter likelihood is a stochastic estimator and is **not** differentiable (resampling is discontinuous), so it must be used with gradient-free samplers such as the slice sampler in `Pigeons.jl` or nested sampling. Pass a seeded `particle_rng` for reproducibility.

See the [Filters](../filters.md) page for the full comparison, the maths behind each filter, and guidance on choosing between them.

```julia
using MacroModelling
import Pigeons, Random

Random.seed!(1)

Turing.@model function FS2000_particle(data, m)
    parameters ~ Turing.product_distribution(prior_distributions)
    Turing.@addlogprob! get_loglikelihood(m, data, parameters;
                                          algorithm = :pruned_second_order,
                                          filter = :tempered_particle,
                                          n_particles = 5000,
                                          particle_rng = Random.Xoshiro(1))
end

pt = Pigeons.pigeons(target = Pigeons.TuringLogPotential(FS2000_particle(data, FS2000)),
                     n_rounds = 8)
```

Because the likelihood is noisy, `on_failure_loglikelihood` already defaults to a large finite penalty (`-1e6`) for the particle filters rather than `-Inf`, so an occasional failed evaluation rejects one proposal instead of killing the chain; override it if your posterior legitimately reaches values that low. Prefer a larger `n_particles` (and the `:tempered_particle` filter) to reduce the estimate's variance.
