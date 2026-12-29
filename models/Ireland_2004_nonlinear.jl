# New Keynesian model with technology, preference, cost-push, and policy shocks - nonlinear version
# Source: Ireland (2004), Technology Shocks in the New Keynesian Model, Review of Economics and Statistics 86(4)
# http://irelandp.com/pubs/tshocksnk.pdf
# Quantities are divided by the level of technology. The backward-looking terms of the empirical
# IS and Phillips curves (αˣ and αᵖ) have no nonlinear form in the paper. Here they enter as wedges
# in the Euler equation and in the pricing condition; αˣ = αᵖ = 0 gives the structural model.

@model Ireland_2004_nonlinear begin
	exp(a[0]) / C[0] = Λ[0]

	Y[0] ^ (1 / ω - 1) = Λ[0] * W[0]

	Λ[0] = β * Λ[1] * R[0] * euler_wedge[0] / (Π[1] * z[1])

	euler_wedge[0] = exp(αˣ * (x_forecast[0] - x[-1]))

	x_forecast[0] = x[1]

	ϵ[0] = ϵ̄ * exp(ϕ * e[0])

	ϕ * Π[0] * (Π[0] - 1) = 1 - ϵ[0] * (1 - W[0]) - ϕ * β * αᵖ * (π̂[1] - π̂[-1]) + β * ϕ * Λ[1] / Λ[0] * Π[1] * (Π[1] - 1) * Y[1] / Y[0]

	Y[0] = C[0] + ϕ / 2 * (Π[0] - 1) ^ 2 * Y[0]

	R[0] / R[-1] = Π[0] ^ ρᵖ * exp(ρᵍ * ĝ[0] + ρˣ * x[0] + σʳ * ϵʳ[x])

	x[0] = log(Y[0] / Y[ss]) - ω * a[0]

	ŷ[0] = log(Y[0] / Y[ss])

	π̂[0] = log(Π[0])

	r̂[0] = log(β * R[0])

	ĝ[0] = log(z[0] * Y[0] / Y[-1])

	a[0] = ρᵃ * a[-1] + σᵃ * ϵᵃ[x]

	e[0] = ρᵉ * e[-1] + σᵉ * ϵᵉ[x]

	log(z[0]) = σᶻ * ϵᶻ[x]
end


@parameters Ireland_2004_nonlinear begin
	β = 0.99

	ψ = 0.1

	ω = 0.0581

	αˣ = 0.00001

	αᵖ = 0.00001

	ρᵖ = 0.3866

	ρᵍ = 0.3960

	ρˣ = 0.1654

	ρᵃ = 0.9048

	ρᵉ = 0.9907

	σʳ = 0.0028

	σᵃ = 0.0302

	σᵉ = 0.0002

	σᶻ = 0.0089

	ϵ̄ = 6

	ϕ = (ϵ̄ - 1) / (ω * ψ)
end
