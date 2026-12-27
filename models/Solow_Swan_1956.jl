# Solow-Swan growth model
# Source: Solow (1956), A Contribution to the Theory of Economic Growth, Quarterly Journal of Economics 70(1); Swan (1956), Economic Growth and Capital Accumulation, Economic Record 32(2)
# https://doi.org/10.2307/1884513
# Written in units detrended by the balanced growth path. The productivity shock is not
# in the papers and the calibration is illustrative.

@model Solow_Swan_1956 begin
	y[0] = z[0] * (k[-1] / ((1 + g) * (1 + n))) ^ α

	k[0] = (1 - δ) * k[-1] / ((1 + g) * (1 + n)) + i[0]

	i[0] = s * y[0]

	c[0] = y[0] - i[0]

	z[0] = (1 - ρᶻ) + ρᶻ * z[-1] + σᶻ * ϵᶻ[x]

	gc[0] = (1 + g) * (1 + n) * c[1] / c[0]

	k_y[0] = k[0] / y[0]
end


@parameters Solow_Swan_1956 begin
	α = 0.3

	δ = 0.1

	s = 0.2

	g = 0.02

	n = 0.01

	ρᶻ = 0.95

	σᶻ = 0.01
end
