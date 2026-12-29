# Basic neoclassical growth model
# Source: King, Plosser, and Rebelo (1988), Production, growth and business cycles: I. The basic neoclassical model, Journal of Monetary Economics 21(2-3)
# https://doi.org/10.1016/0304-3932(88)90030-X
# Written in units detrended by the balanced growth path. The calibration is illustrative.

@model King_Plosser_Rebelo_1988 begin
	y[0] = z[0] * (k[-1] / γˣ) ^ α * N[0] ^ (1 - α)

	k[0] = (1 - δ) * k[-1] / γˣ + i[0]

	c[0] + i[0] = y[0]

	1 / c[0] = β / (γˣ * c[1]) * (α * γˣ * y[1] / k[0] + 1 - δ)

	ψ * c[0] / (1 - N[0]) = (1 - α) * y[0] / N[0]

	w[0] = (1 - α) * y[0] / N[0]

	R[0] = α * γˣ * y[0] / k[-1] + 1 - δ

	z[0] = (1 - ρᶻ) + ρᶻ * z[-1] + σᶻ * ϵᶻ[x]
end


@parameters King_Plosser_Rebelo_1988 begin
	α = 0.3

	δ = 0.1

	β = 0.99

	ψ = 2.0

	γˣ = 1.016

	ρᶻ = 0.95

	σᶻ = 0.01
end
