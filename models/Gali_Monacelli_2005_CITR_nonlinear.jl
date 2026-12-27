# Small open economy with a CPI inflation-based Taylor rule - nonlinear version
# Source: Galí and Monacelli (2005), Monetary Policy and Exchange Rate Volatility in a Small Open Economy, Review of Economic Studies 72(3)
# https://crei.cat/wp-content/uploads/users/pages/roes8739.pdf
# Written for a unit elasticity of substitution between domestic and foreign goods (η = 1 in the paper).
# The autocorrelation of technology (0.9) is the value of the linear version; the paper uses 0.66.

@model Gali_Monacelli_2005_CITR_nonlinear begin
	C[0] ^ (-σ) = Λ[0] * Pc[0]

	κᴺ * N[0] ^ ϕ = Λ[0] * W[0]

	Λ[0] = β * Λ[1] * R[0] / Πᴴ[1]

	W[0] = MC[0] * A[0]

	Y[0] * Δ[0] = A[0] * N[0]

	Pc[0] = S[0] ^ α

	C[0] = Cˢ[0] * (S[0] / Pc[0]) ^ (1 / σ)

	Y[0] = (1 - α) * Pc[0] * C[0] + α * S[0] ^ γ * Cˢ[0]

	F[0] = Λ[0] * MC[0] * Y[0] + β * θ * Πᴴ[1] ^ ϵ * F[1]

	K[0] = Λ[0] * Y[0] + β * θ * Πᴴ[1] ^ (ϵ - 1) * K[1]

	P̃[0] = ϵ / (ϵ - 1) * F[0] / K[0]

	1 = θ * Πᴴ[0] ^ (ϵ - 1) + (1 - θ) * P̃[0] ^ (1 - ϵ)

	Δ[0] = θ * Πᴴ[0] ^ ϵ * Δ[-1] + (1 - θ) * P̃[0] ^ (-ϵ)

	Π[0] = Πᴴ[0] * Pc[0] / Pc[-1]

	R[0] = Π[0] ^ ϕᵖⁱ / β

	Pcⁿ[0] = Sⁿ[0] ^ α

	Cⁿ[0] = Cˢ[0] * (Sⁿ[0] / Pcⁿ[0]) ^ (1 / σ)

	Yⁿ[0] = (1 - α) * Pcⁿ[0] * Cⁿ[0] + α * Sⁿ[0] ^ γ * Cˢ[0]

	(ϵ - 1) / ϵ = κᴺ * Cⁿ[0] ^ σ * (Yⁿ[0] / A[0]) ^ ϕ * Pcⁿ[0] / A[0]

	x[0] = log(Y[0] / Yⁿ[0])

	exp(-rnat[0]) = (Cⁿ[1] / Cⁿ[0]) ^ (-σ) * Pcⁿ[0] / Pcⁿ[1]

	y[0] = log(Y[0])

	c[0] = log(C[0])

	s[0] = log(S[0])

	pi[0] = log(Π[0])

	pih[0] = log(Πᴴ[0])

	r[0] = log(β * R[0])

	deprec_rate[0] = log(Πᴴ[0] * S[0] / S[-1])

	nx[0] = (Y[0] - Pc[0] * C[0]) / Y[0]

	log(A[0]) = ρᵃ * log(A[-1]) + σᵃ * ϵ_a[x]

	log(Cˢ[0]) = ρʸ * log(Cˢ[-1]) + σʸ * ϵ_star[x]
end


@parameters Gali_Monacelli_2005_CITR_nonlinear begin
	σ = 1

	γ = 1

	ϕ = 3

	θ = 0.75

	β = 0.99

	α = 0.4

	ϵ = 6

	ϕᵖⁱ = 1.5

	ρᵃ = 0.9

	ρʸ = 0.86

	σᵃ = 0.0071

	σʸ = 0.0078

	κᴺ = (ϵ - 1) / ϵ
end
