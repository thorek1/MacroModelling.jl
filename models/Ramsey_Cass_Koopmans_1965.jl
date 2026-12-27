# Ramsey-Cass-Koopmans optimal growth model
# Source: Ramsey (1928), A Mathematical Theory of Saving, Economic Journal 38(152); Cass (1965), Optimum Growth in an Aggregative Model of Capital Accumulation, Review of Economic Studies 32(3); Koopmans (1965), On the Concept of Optimal Economic Growth
# https://doi.org/10.2307/2224098
# Written in units detrended by the balanced growth path. The productivity shock is not
# in the papers and the calibration is illustrative.

@model Ramsey_Cass_Koopmans_1965 begin
	y[0] = z[0] * (k[-1] / ((1 + g) * (1 + n))) ^ α

	k[0] = (1 - δ) * k[-1] / ((1 + g) * (1 + n)) + i[0]

	c[0] + i[0] = y[0]

	c[0] ^ (-σ) = β * ((1 + g) * (1 + n) * c[1]) ^ (-σ) * (α * (1 + g) * (1 + n) * y[1] / k[0] + 1 - δ)

	z[0] = (1 - ρᶻ) + ρᶻ * z[-1] + σᶻ * ϵᶻ[x]

	R[0] = α * (1 + g) * (1 + n) * y[0] / k[-1] + 1 - δ

	w[0] = (1 - α) * y[0]
end


@parameters Ramsey_Cass_Koopmans_1965 begin
	α = 0.3

	δ = 0.1

	β = 0.99

	σ = 1.5

	g = 0.02

	n = 0.01

	ρᶻ = 0.95

	σᶻ = 0.01
end
