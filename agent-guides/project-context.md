# Project Context (On-Demand)

Read this file only when project background or codebase orientation is needed.

## Overview

`MacroModelling.jl` is a Julia package for developing and solving dynamic stochastic general equilibrium (DSGE) models.

Key capabilities:

- Parse models with time-indexed syntax (`[0]`, `[-1]`, `[1]`)
- Solve models automatically from equations and parameters
- Compute first-, second-, and third-order (pruned) perturbation solutions
- Handle occasionally binding constraints
- Compute IRFs, simulations, and conditional forecasts
- Estimate models using gradient-based samplers (NUTS/HMC) or inversion filters
- Differentiate solutions and moments w.r.t. parameters

Target audience: central banks, regulators, graduate students, and researchers.

Timing convention: end-of-period.

## High-Level Repository Structure

```text
MacroModelling.jl/
├── src/                    # Core package code
├── test/                   # Test suite
├── models/                 # Example DSGE models
├── agent-guides/           # Guides for AI coding agents
├── benchmark/              # Benchmark scripts
└── ext/                    # Package extensions
```

The Documenter-based docs live in [MacroModellingDocs.jl](https://github.com/thorek1/MacroModellingDocs.jl).

Common files in `src/`:

- `MacroModelling.jl` (module/exports/types)
- `get_functions.jl` (user-facing API)
- `moments.jl`, `pruned_second_order_moments.jl`, `pruned_third_order_moments.jl` (moments; closed-form pruned 2nd/3rd-order covariances)
- `structures.jl`, `options_and_caches.jl`, `default_options.jl`
- `dynare.jl`, `inspect.jl`, `aumann_shapley.jl`, `impulse_response_function.jl`
- `common_docstrings.jl` (shared docstring constants with `®` suffix)
- `occasionally_binding_constraints.jl` (occasionally binding constraints)
- `piecewise_perturbation.jl` (piecewise perturbation solution for occasionally binding constraints, orders 1 to 3)
- `rrules.jl` (ChainRules `rrule`s; Mooncake and Enzyme rules in `ext/` wrap them)
- `parser/` (`@model`, `@parameters`, model setup, equation modification)
- `symbolic/` (native symbolic engine: expressions, derivatives, closed-form solving, code generation)
- `perturbation/` (1st-3rd order solutions, structured Schur/Stein solvers for 2nd/3rd order)
- `steady_state/` (non-stochastic and stochastic steady state, solver parameters)
- `algorithms/` (QME, Sylvester, Lyapunov, nonlinear solver), `filter/` (Kalman, higher-order Gaussian, inversion, particle filters)

## Model Syntax Quick Reference

- Variables use time indices: `...[2], [1], [0], [-1], [-2]...`
- Shocks use `[x]`: `eps_z[x]`
- Calibration equations use `|` in `@parameters`
- Custom steady state can be provided via `steady_state_function`

## Design Considerations

- Performance is critical (type stability and allocations matter)
- Symbolic stack is native (`src/symbolic/`): interned expression nodes, canonical simplification, differentiation, closed-form isolation and code generation
- Supports forward/reverse AD for parameter gradients
- Thread safety matters for estimation workloads
