# Baseline New Keynesian model with sticky prices and wages, habits, and capacity utilisation
# Source: Fernández-Villaverde and Rubio-Ramírez (2006), A Baseline DSGE Model
# https://perhuaman.wordpress.com/wp-content/uploads/2014/09/a-baseline-dsge-model-jesus-fernandez-villaverde.pdf
# Written in detrended units. The notes give no calibration; the parameter values are illustrative.

@model Fernandez_Villaverde_Rubio_Ramirez_2006 begin
	# Household marginal utility and nominal bond Euler equations.
	pref[0] * (cons[0] - habit * cons[-1] / growth_z[0]) ^ (-1) -
		habit * β * pref[1] * (cons[1] * growth_z[1] - habit * cons[0]) ^ (-1) = marginal_utility[0]

	marginal_utility[0] = β * marginal_utility[1] * gross_rate[0] / (growth_z[1] * inflation[1])

	# Money demand implied by the household's real-balance utility and bond FOC.
	money_balances[0] = money_utility * pref[0] /
		(marginal_utility[0] * (1 - 1 / gross_rate[0]))

	# Utilization, installed-capital value, and investment adjustment costs.
	capital_return[0] = gamma1 + gamma2 * (utilization[0] - 1)

	tobin_q[0] = β * marginal_utility[1] / marginal_utility[0] /
		(growth_z[1] * growth_mu[1]) *
		((1 - δ) * tobin_q[1] + capital_return[1] * utilization[1] -
		 gamma1 * (utilization[1] - 1) - gamma2 / 2 * (utilization[1] - 1) ^ 2)

	1 = tobin_q[0] *
		(1 - κ / 2 * (investment[0] * growth_z[0] / investment[-1] - growth_z_bar) ^ 2 -
		 κ * (investment[0] * growth_z[0] / investment[-1] - growth_z_bar) *
		 investment[0] * growth_z[0] / investment[-1]) +
		β * tobin_q[1] * marginal_utility[1] / marginal_utility[0] *
		κ * (investment[1] * growth_z[1] / investment[0] - growth_z_bar) *
		(investment[1] * growth_z[1] / investment[0]) ^ 2

	# Calvo wage setting: the two recursive reset-wage conditions share f.
	wage_f[0] = (η - 1) / η * marginal_utility[0] * wage[0] *
		wage_opt_ratio[0] ^ (1 - η) * labor_d[0] +
		β * θ_w * (inflation[0] ^ χ_w / inflation[1]) ^ (1 - η) *
		(wage[1] * wage_opt_ratio[1] * growth_z[1] /
		 (wage[0] * wage_opt_ratio[0])) ^ (η - 1) * wage_f[1]

	wage_f[0] = ψ * pref[0] * labor_shock[0] *
		wage_opt_ratio[0] ^ (-η * (1 + γ)) * labor_d[0] ^ (1 + γ) +
		β * θ_w * (inflation[0] ^ χ_w / inflation[1]) ^ (-η * (1 + γ)) *
		(wage[1] * wage_opt_ratio[1] * growth_z[1] /
		 (wage[0] * wage_opt_ratio[0])) ^ (η * (1 + γ)) * wage_f[1]

	# Calvo price setting and the optimal reset-price condition.
	price_g1[0] = marginal_utility[0] * marginal_cost[0] * output_d[0] +
		β * θ_p * (inflation[0] ^ χ_p / inflation[1]) ^ (-ϵ) * price_g1[1]

	price_g2[0] = marginal_utility[0] * price_opt_ratio[0] * output_d[0] +
		β * θ_p * (inflation[0] ^ χ_p / inflation[1]) ^ (1 - ϵ) *
		(price_opt_ratio[0] / price_opt_ratio[1]) * price_g2[1]

	ϵ * price_g1[0] = (ϵ - 1) * price_g2[0]

	# Static factor demands and real marginal cost.
	utilization[0] * capital[-1] / labor_d[0] = α * wage[0] * growth_z[0] * growth_mu[0] /
		((1 - α) * capital_return[0])

	marginal_cost[0] = (1 / (1 - α)) ^ (1 - α) *
		(1 / α) ^ α * wage[0] ^ (1 - α) * capital_return[0] ^ α

	# Wage and price index evolution, including dispersion.
	1 = θ_w * (inflation[-1] ^ χ_w / inflation[0]) ^ (1 - η) *
		(wage[-1] / (wage[0] * growth_z[0])) ^ (1 - η) +
		(1 - θ_w) * wage_opt_ratio[0] ^ (1 - η)

	1 = θ_p * (inflation[-1] ^ χ_p / inflation[0]) ^ (1 - ϵ) +
		(1 - θ_p) * price_opt_ratio[0] ^ (1 - ϵ)

	price_dispersion[0] = θ_p * (inflation[0] / inflation[-1] ^ χ_p) ^ ϵ *
		price_dispersion[-1] + (1 - θ_p) * price_opt_ratio[0] ^ (-ϵ)

	wage_dispersion[0] = θ_w *
		((wage[-1] / (wage[0] * growth_z[0])) *
		 (inflation[-1] ^ χ_w / inflation[0])) ^ (-η) * wage_dispersion[-1] +
		(1 - θ_w) * wage_opt_ratio[0] ^ (-η)

	# Taylor rule, resource constraint, production, and labor aggregation.
	gross_rate[0] / gross_rate_bar = (gross_rate[-1] / gross_rate_bar) ^ ρ_R *
		((inflation[0] / inflation_bar) ^ γ_pi *
		 (output_d[0] * growth_z[0] / (output_d[-1] * growth_z_bar)) ^ γ_y) ^ (1 - ρ_R) *
		monetary_shock[0]

	output_d[0] = cons[0] + investment[0] +
		(gamma1 * (utilization[0] - 1) + gamma2 / 2 * (utilization[0] - 1) ^ 2) *
		capital[-1] / (growth_z[0] * growth_mu[0])

	output_d[0] = ((growth_A[0] / growth_z[0]) *
		(utilization[0] * capital[-1]) ^ α * labor_d[0] ^ (1 - α) - fixed_cost) /
		price_dispersion[0]

	labor[0] = wage_dispersion[0] * labor_d[0]

	# Stationary capital accumulation and exogenous processes.
	capital[0] * growth_z[0] * growth_mu[0] = (1 - δ) * capital[-1] +
		growth_z[0] * growth_mu[0] *
		(1 - κ / 2 * (investment[0] * growth_z[0] / investment[-1] - growth_z_bar) ^ 2) * investment[0]

	growth_A[0] = exp(trend_A + σ_A * eps_A[x])

	growth_mu[0] = exp(trend_mu + σ_mu * eps_mu[x])

	growth_z[0] = (growth_A[0] * growth_mu[0] ^ α) ^ (1 / (1 - α))

	pref[0] = exp(ρ_pref * log(pref[-1]) + σ_pref * eps_pref[x])

	labor_shock[0] = exp(ρ_labor * log(labor_shock[-1]) + σ_labor * eps_labor[x])

	monetary_shock[0] = exp(σ_m * eps_m[x])
end


@parameters Fernandez_Villaverde_Rubio_Ramirez_2006 begin
	# Preferences, technology, and balanced-growth trend.
	β = 0.99

	habit = 0.65

	money_utility = 0.05

	γ = 1.0

	α = 0.36

	δ = 0.025

	trend_A = 0.0

	trend_mu = 0.0

	growth_mu_bar = exp(trend_mu)

	growth_z_bar = exp((trend_A + α * trend_mu) / (1 - α))

	# Capacity utilization and investment adjustment costs.
	gamma1 = growth_z_bar * growth_mu_bar / β - (1 - δ)

	gamma2 = 0.01

	κ = 2.0

	# Calvo price and wage setting, with partial indexation.
	ϵ = 6.0

	η = 6.0

	θ_p = 0.75

	χ_p = 0.5

	θ_w = 0.75

	χ_w = 0.5

	# Monetary policy and steady-state targets.
	inflation_bar = 1.0

	gross_rate_bar = growth_z_bar * inflation_bar / β

	ρ_R = 0.8

	γ_pi = 1.5

	γ_y = 0.125

	# Shock processes from the notes. Growth shocks are innovations to trends;
	# preference and labor-supply shifters follow AR(1) processes in logs.
	ρ_pref = 0.9

	σ_pref = 0.01

	ρ_labor = 0.9

	σ_labor = 0.01

	σ_A = 0.007

	σ_mu = 0.01

	σ_m = 0.002

	# One third of time is spent working, and firms make zero profits in the steady state.
	labor[ss] = 1 / 3 | ψ

	output_d[ss] = wage[ss] * labor_d[ss] +
		capital_return[ss] * utilization[ss] * capital[ss] /
		(growth_z[ss] * growth_mu[ss]) | fixed_cost
end
