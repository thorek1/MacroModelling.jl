# Housing collateral, patient and impatient households, and entrepreneurs - nonlinear version
# Source: Iacoviello (2005), House Prices, Borrowing Constraints, and Monetary Policy in the Business Cycle, American Economic Review 95(3)
# https://www.matteoiacoviello.com/research_files/AER_2005.pdf
# Both collateral constraints always bind. The housing weight of patient households (j1) reproduces the
# steady-state housing share of the linear version.

@model Iacoviello_2005_nonlinear begin
	# Entrepreneurs
	Yʷ[0] = A[0] * K[-1] ^ my * h[-1] ^ υ * N1[0] ^ (α * (1 - my - υ)) * N2[0] ^ ((1 - α) * (1 - my - υ))

	c[0] + I[0] + ψ / (2 * δ) * (I[0] / K[-1] - δ) ^ 2 * K[-1] + fie * q[0] / 2 * (h[0] / h[-1] - 1) ^ 2 * h[-1] + q[0] * (h[0] - h[-1]) + R[-1] * b[-1] / Π[0] + W1[0] * N1[0] + W2[0] * N2[0] = Yʷ[0] / X[0] + b[0]

	K[0] = (1 - δ) * K[-1] + I[0]

	R[0] * b[0] = m * q[1] * Π[1] * h[0]

	v[0] = (1 + ψ / δ * (I[0] / K[-1] - δ)) / c[0]

	v[0] = γ * (1 / c[1] * (my * Yʷ[1] / (X[1] * K[0]) + ψ / δ * (I[1] / K[0] - δ) * I[1] / K[0] - ψ / (2 * δ) * (I[1] / K[0] - δ) ^ 2) + (1 - δ) * v[1])

	q[0] / c[0] * (1 + fie * (h[0] / h[-1] - 1)) = γ / c[1] * (υ * Yʷ[1] / (X[1] * h[0]) + q[1] * (1 + fie * ((h[1] / h[0] - 1) * h[1] / h[0] - (h[1] / h[0] - 1) ^ 2 / 2))) + μ[0] * m * q[1] * Π[1]

	1 / c[0] = γ * R[0] / (c[1] * Π[1]) + μ[0] * R[0]

	W1[0] = α * (1 - my - υ) * Yʷ[0] / (X[0] * N1[0])

	W2[0] = (1 - α) * (1 - my - υ) * Yʷ[0] / (X[0] * N2[0])

	# Patient households
	1 / c1[0] = β * R[0] / (c1[1] * Π[1])

	N1[0] ^ (η - 1) = W1[0] / c1[0]

	q[0] / c1[0] * (1 + fih * (h1[0] / h1[-1] - 1)) = j1 * exp(ĵ[0]) / h1[0] + β * q[1] / c1[1] * (1 + fih * ((h1[1] / h1[0] - 1) * h1[1] / h1[0] - (h1[1] / h1[0] - 1) ^ 2 / 2))

	c1[0] + q[0] * (h1[0] - h1[-1]) + fih * q[0] / 2 * (h1[0] / h1[-1] - 1) ^ 2 * h1[-1] - R[-1] * (b[-1] + b2[-1]) / Π[0] = W1[0] * N1[0] - b[0] - b2[0] + Y[0] - Yʷ[0] / X[0]

	# Impatient households
	1 / c2[0] = β2 * R[0] / (c2[1] * Π[1]) + μ2[0] * R[0]

	N2[0] ^ (η - 1) = W2[0] / c2[0]

	q[0] / c2[0] * (1 + fih * (h2[0] / h2[-1] - 1)) = j * exp(ĵ[0]) / h2[0] + β2 * q[1] / c2[1] * (1 + fih * ((h2[1] / h2[0] - 1) * h2[1] / h2[0] - (h2[1] / h2[0] - 1) ^ 2 / 2)) + μ2[0] * m2 * q[1] * Π[1]

	c2[0] + q[0] * (h2[0] - h2[-1]) + fih * q[0] / 2 * (h2[0] / h2[-1] - 1) ^ 2 * h2[-1] + R[-1] * b2[-1] / Π[0] = W2[0] * N2[0] + b2[0]

	R[0] * b2[0] = m2 * q[1] * Π[1] * h2[0]

	h[0] + h1[0] + h2[0] = H̄

	# Retailers
	Yʷ[0] = Δ[0] * Y[0]

	F[0] = Y[0] * exp(û[0] / κ) / (c1[0] * X[0]) + β * thη * Π[1] ^ ϵ * F[1]

	D[0] = Y[0] / c1[0] + β * thη * Π[1] ^ (ϵ - 1) * D[1]

	P̃[0] = X̄ * F[0] / D[0]

	1 = thη * Π[0] ^ (ϵ - 1) + (1 - thη) * P̃[0] ^ (1 - ϵ)

	Δ[0] = thη * Π[0] ^ ϵ * Δ[-1] + (1 - thη) * P̃[0] ^ (-ϵ)

	# Monetary policy
	R[0] * β = (R[-1] * β) ^ rR * (Π[-1] ^ (1 + rpi) * (Y[-1] / Y[ss]) ^ rY) ^ (1 - rR) * exp(σR / 100 * eR̂[x])

	# Shocks
	A[0] = Ā * exp(Â[0])

	ĵ[0] = ρj * ĵ[-1] + σj / 100 * eĵ[x]

	û[0] = ρu * û[-1] + σu / 100 * eû[x]

	Â[0] = ρA * Â[-1] + σA / 100 * eÂ[x]
end


@parameters Iacoviello_2005_nonlinear begin
	β = 0.99

	β2 = 0.95

	γ = 0.98

	j = 0.1

	η = 1.01

	my = 0.3

	υ = 0.03

	ψ = 2

	δ = 0.03

	fie = 0

	fih = 0

	X̄ = 1.05

	thη = 0.75

	α = 0.64

	m = 0.89

	m2 = 0.55

	ρu = 0.59

	ρj = 0.85

	ρA = 0.03

	σu = 0.17

	σj = 24.89

	σA = 2.24

	σR = 0.29

	rR = 0.73

	rpi = 0.27

	rY = 0.13

	ϵ = X̄ / (X̄ - 1)

	κ = (1 - thη) * (1 - β * thη) / thη

	γe = (1 - m) * γ + m * β

	s1 = (α * (1 - my - υ) + X̄ - 1) / X̄

	s2 = (1 - my - υ) * (1 - α) / X̄

	qhtoY = γ * υ / (X̄ * (1 - γe))

	qh2toY = j * s2 / (1 - β2 - m2 * (β - β2 - j * (1 - β)))

	qh1toY = j * s1 / (1 - β) + qhtoY * m * j + m2 * qh2toY

	c1toY = s1 + (1 - β) * (m * qhtoY + m2 * qh2toY)

	j1 = (1 - β) * qh1toY / c1toY

	Y[ss] = 1 | Ā

	q[ss] = 1 | H̄
end
