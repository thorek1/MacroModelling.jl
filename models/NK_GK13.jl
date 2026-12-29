# New Keynesian model with banks and asset purchases
# Source: Gertler and Karadi (2013), QE 1 vs. 2 vs. 3...: A Framework for Analyzing Large-Scale Asset Purchases as a Monetary Policy Tool, International Journal of Central Banking 9(S1)
# https://www.ijcb.org/journal/ijcb13q0a1.htm
# Implementation follows the Macroeconomic Model Data Base (MMB) version. The interest rate
# rule is the common MMB comparison rule (smoothing 0.87^3, inflation 1.93, output gap 0.28),
# not the rule from the paper.

@model NK_GK13 begin
	interest[0] = 4 * ir[0]

	inflation[0] = infl[0] + infl[-1] + infl[-2] + infl[-3]

	inflationq[0] = 4 * infl[0]

	outputgap[0] = Y[0] - Yf[0]

	output[0] = Y[0]

	interest[0] = cofintintb1 * interest[-1] + (cofintinf0 * inflationq[0]) + (cofintinfb1 * inflationq[-1]) + (cofintinfb2 * inflationq[-2]) + (cofintinfb3 * inflationq[-3]) + (cofintout * outputgap[0])

	C[0] * (sig * exp(C_ss) / (exp(C_ss) - (hh * exp(C_ss))) ^ (sig + 1) + (betta * hh ^ 2 * sig * exp(C_ss) / (exp(C_ss) - (hh * exp(C_ss))) ^ (sig + 1))) + (varrho[0] * exp(varrho_ss)) - (C[-1] * hh * sig * exp(C_ss) / (exp(C_ss) - (hh * exp(C_ss))) ^ (sig + 1)) - (C[1] * betta * hh * sig * exp(C_ss) / (exp(C_ss) - (hh * exp(C_ss))) ^ (sig + 1)) = 0

	R[0] * betta * exp(R_ss) - (betta * varrho[0] * exp(R_ss)) + (betta * varrho[1] * exp(R_ss)) = 0

	varrho[-1] - varrho[0] + (Lambda[0] * exp(Lambda_ss)) = 0

	L[0] * (χ * varphi * exp(L_ss) * exp(L_ss) ^ (varphi - 1) - (exp(Pm_ss) * exp(Y_ss) * exp(varrho_ss) * (alfa - 1) / exp(L_ss))) + (Pm[0] * exp(Pm_ss) * exp(Y_ss) * exp(varrho_ss) * (alfa - 1) / exp(L_ss)) + (Y[0] * exp(Pm_ss) * exp(Y_ss) * exp(varrho_ss) * (alfa - 1) / exp(L_ss)) + (varrho[0] * exp(Pm_ss) * exp(Y_ss) * exp(varrho_ss) * (alfa - 1) / exp(L_ss)) = 0

	mu_s[0] * exp(μ_s_ss) - (betta * varrho[0] * (exp(R_ss) - (exp(ksi_ss) * (exp(Z_ss) - (exp(Q_ss) * (δ - 1))) / exp(Q_ss))) * (θ * (exp(ν_ss) + (exp(μ_s_ss) * exp(ν_ss) / (λ - exp(μ_s_ss)))) - θ + 1)) + (betta * varrho[1] * (exp(R_ss) - (exp(ksi_ss) * (exp(Z_ss) - (exp(Q_ss) * (δ - 1))) / exp(Q_ss))) * (θ * (exp(ν_ss) + (exp(μ_s_ss) * exp(ν_ss) / (λ - exp(μ_s_ss)))) - θ + 1)) + (R[0] * betta * exp(R_ss) * (θ * (exp(ν_ss) + (exp(μ_s_ss) * exp(ν_ss) / (λ - exp(μ_s_ss)))) - θ + 1)) + (Q[1] * betta * exp(ksi_ss) * (δ - 1) * (θ * (exp(ν_ss) + (exp(μ_s_ss) * exp(ν_ss) / (λ - exp(μ_s_ss)))) - θ + 1)) + (betta * mu_s[1] * θ * (exp(R_ss) - (exp(ksi_ss) * (exp(Z_ss) - (exp(Q_ss) * (δ - 1))) / exp(Q_ss))) * (exp(μ_s_ss) * exp(ν_ss) / (λ - exp(μ_s_ss)) + (exp(2 * μ_s_ss) * exp(ν_ss) / (λ - exp(μ_s_ss)) ^ 2))) + (betta * nu[1] * θ * (exp(R_ss) - (exp(ksi_ss) * (exp(Z_ss) - (exp(Q_ss) * (δ - 1))) / exp(Q_ss))) * (exp(ν_ss) + (exp(μ_s_ss) * exp(ν_ss) / (λ - exp(μ_s_ss))))) - (Z[1] * betta * exp(Z_ss) * exp(ksi_ss) * (θ * (exp(ν_ss) + (exp(μ_s_ss) * exp(ν_ss) / (λ - exp(μ_s_ss)))) - θ + 1) / exp(Q_ss)) + (Q[0] * betta * exp(ksi_ss) * (exp(Z_ss) - (exp(Q_ss) * (δ - 1))) * (θ * (exp(ν_ss) + (exp(μ_s_ss) * exp(ν_ss) / (λ - exp(μ_s_ss)))) - θ + 1) / exp(Q_ss)) - (betta * ksi[1] * exp(ksi_ss) * (exp(Z_ss) - (exp(Q_ss) * (δ - 1))) * (θ * (exp(ν_ss) + (exp(μ_s_ss) * exp(ν_ss) / (λ - exp(μ_s_ss)))) - θ + 1) / exp(Q_ss)) = 0

	mu_b[0] * exp(μ_b_ss) - (betta * varrho[0] * (exp(R_ss) - ((Xi + exp(qn_ss)) / (exp(infl_ss) * exp(qn_ss)))) * (θ * (exp(ν_ss) + (exp(μ_s_ss) * exp(ν_ss) / (λ - exp(μ_s_ss)))) - θ + 1)) + (betta * varrho[1] * (exp(R_ss) - ((Xi + exp(qn_ss)) / (exp(infl_ss) * exp(qn_ss)))) * (θ * (exp(ν_ss) + (exp(μ_s_ss) * exp(ν_ss) / (λ - exp(μ_s_ss)))) - θ + 1)) + (R[0] * betta * exp(R_ss) * (θ * (exp(ν_ss) + (exp(μ_s_ss) * exp(ν_ss) / (λ - exp(μ_s_ss)))) - θ + 1)) - (betta * qn[1] * (θ * (exp(ν_ss) + (exp(μ_s_ss) * exp(ν_ss) / (λ - exp(μ_s_ss)))) - θ + 1) / exp(infl_ss)) + (betta * mu_s[1] * θ * (exp(R_ss) - ((Xi + exp(qn_ss)) / (exp(infl_ss) * exp(qn_ss)))) * (exp(μ_s_ss) * exp(ν_ss) / (λ - exp(μ_s_ss)) + (exp(2 * μ_s_ss) * exp(ν_ss) / (λ - exp(μ_s_ss)) ^ 2))) + (betta * nu[1] * θ * (exp(R_ss) - ((Xi + exp(qn_ss)) / (exp(infl_ss) * exp(qn_ss)))) * (exp(ν_ss) + (exp(μ_s_ss) * exp(ν_ss) / (λ - exp(μ_s_ss))))) + (betta * infl[1] * (Xi + exp(qn_ss)) * (θ * (exp(ν_ss) + (exp(μ_s_ss) * exp(ν_ss) / (λ - exp(μ_s_ss)))) - θ + 1) / (exp(infl_ss) * exp(qn_ss))) + (betta * qn[0] * (Xi + exp(qn_ss)) * (θ * (exp(ν_ss) + (exp(μ_s_ss) * exp(ν_ss) / (λ - exp(μ_s_ss)))) - θ + 1) / (exp(infl_ss) * exp(qn_ss))) = 0

	nu[0] * exp(ν_ss) - (R[0] * betta * exp(R_ss) * (θ * (exp(ν_ss) + (exp(μ_s_ss) * exp(ν_ss) / (λ - exp(μ_s_ss)))) - θ + 1)) + (betta * varrho[0] * exp(R_ss) * (θ * (exp(ν_ss) + (exp(μ_s_ss) * exp(ν_ss) / (λ - exp(μ_s_ss)))) - θ + 1)) - (betta * varrho[1] * exp(R_ss) * (θ * (exp(ν_ss) + (exp(μ_s_ss) * exp(ν_ss) / (λ - exp(μ_s_ss)))) - θ + 1)) - (betta * mu_s[1] * θ * exp(R_ss) * (exp(μ_s_ss) * exp(ν_ss) / (λ - exp(μ_s_ss)) + (exp(2 * μ_s_ss) * exp(ν_ss) / (λ - exp(μ_s_ss)) ^ 2))) - (betta * nu[1] * θ * exp(R_ss) * (exp(ν_ss) + (exp(μ_s_ss) * exp(ν_ss) / (λ - exp(μ_s_ss))))) = 0

	Delta * mu_s[0] * exp(μ_s_ss) - (mu_b[0] * exp(μ_b_ss)) = 0

	Omega[0] * exp(Omega_ss) - (nu[0] * θ * exp(ν_ss)) + (psi[0] * θ * exp(μ_s_ss) * exp(ϕ_ss) * (Delta * exp(x_ss) + 1)) + (mu_s[0] * θ * exp(μ_s_ss) * exp(ϕ_ss) * (ψ_ss - 1) * (Delta * exp(x_ss) + 1)) + (phi[0] * θ * exp(μ_s_ss) * exp(ϕ_ss) * (ψ_ss - 1) * (Delta * exp(x_ss) + 1)) + (Delta * θ * x[0] * exp(μ_s_ss) * exp(ϕ_ss) * exp(x_ss) * (ψ_ss - 1)) = 0

	x[0] * exp(x_ss) - (Bb[0] * exp(Bb_ss) * exp(qn_ss) / (exp(Kb_ss) * exp(Q_ss))) + (Kb[0] * exp(Bb_ss) * exp(qn_ss) / (exp(Kb_ss) * exp(Q_ss))) + (Q[0] * exp(Bb_ss) * exp(qn_ss) / (exp(Kb_ss) * exp(Q_ss))) - (qn[0] * exp(Bb_ss) * exp(qn_ss) / (exp(Kb_ss) * exp(Q_ss))) = 0

	phi[0] * exp(ϕ_ss) + (nu[0] * exp(ν_ss) / ((ψ_ss - 1) * (Delta * exp(x_ss) + 1) * (λ - exp(μ_s_ss)))) - (psi[0] * exp(ν_ss) / ((ψ_ss - 1) ^ 2 * (Delta * exp(x_ss) + 1) * (λ - exp(μ_s_ss)))) + (mu_s[0] * exp(μ_s_ss) * exp(ν_ss) / ((ψ_ss - 1) * (Delta * exp(x_ss) + 1) * (λ - exp(μ_s_ss)) ^ 2)) - (Delta * x[0] * exp(ν_ss) * exp(x_ss) / ((ψ_ss - 1) * (Delta * exp(x_ss) + 1) ^ 2 * (λ - exp(μ_s_ss)))) = 0

	Kb[0] * exp(Kb_ss) * exp(Q_ss) + (Q[0] * exp(Kb_ss) * exp(Q_ss)) + (psi[0] * exp(N_ss) * exp(ϕ_ss)) + (N[0] * exp(N_ss) * exp(ϕ_ss) * (ψ_ss - 1)) + (phi[0] * exp(N_ss) * exp(ϕ_ss) * (ψ_ss - 1)) = 0

	N[0] * exp(N_ss) - (Ne[0] * exp(Ne_ss)) = 0

	Ne[0] * exp(Ne_ss) - (N[-1] * θ * exp(N_ss) * (exp(R_ss) + (exp(ϕ_ss) * (exp(R_ss) - exp(Rk_ss)) * (ψ_ss - 1) * (Delta * exp(x_ss) + 1))) / exp(std_e_Ne * e_Ne[x])) + (std_e_Ne * e_Ne[x] * θ * exp(N_ss) * (exp(R_ss) + (exp(ϕ_ss) * (exp(R_ss) - exp(Rk_ss)) * (ψ_ss - 1) * (Delta * exp(x_ss) + 1))) / exp(std_e_Ne * e_Ne[x])) - (R[-1] * θ * exp(N_ss) * (exp(R_ss) + (exp(R_ss) * exp(ϕ_ss) * (ψ_ss - 1) * (Delta * exp(x_ss) + 1))) / exp(std_e_Ne * e_Ne[x])) - (psi[-1] * θ * exp(N_ss) * exp(ϕ_ss) * (exp(R_ss) - exp(Rk_ss)) * (Delta * exp(x_ss) + 1) / exp(std_e_Ne * e_Ne[x])) + (Rk[0] * θ * exp(N_ss) * exp(Rk_ss) * exp(ϕ_ss) * (ψ_ss - 1) * (Delta * exp(x_ss) + 1) / exp(std_e_Ne * e_Ne[x])) - (phi[-1] * θ * exp(N_ss) * exp(ϕ_ss) * (exp(R_ss) - exp(Rk_ss)) * (ψ_ss - 1) * (Delta * exp(x_ss) + 1) / exp(std_e_Ne * e_Ne[x])) - (Delta * θ * x[-1] * exp(N_ss) * exp(ϕ_ss) * exp(x_ss) * (exp(R_ss) - exp(Rk_ss)) * (ψ_ss - 1) / exp(std_e_Ne * e_Ne[x])) = 0

	Z[0] * exp(Z_ss) + (K[-1] * alfa * exp(Pm_ss) * exp(Ym_ss) / (exp(K_ss) * exp(ksi_ss))) - (Pm[0] * alfa * exp(Pm_ss) * exp(Ym_ss) / (exp(K_ss) * exp(ksi_ss))) - (Ym[0] * alfa * exp(Pm_ss) * exp(Ym_ss) / (exp(K_ss) * exp(ksi_ss))) + (alfa * ksi[0] * exp(Pm_ss) * exp(Ym_ss) / (exp(K_ss) * exp(ksi_ss))) = 0

	Rk[0] * exp(Rk_ss) + (Q[0] * exp(ksi_ss) * (δ - 1)) - (Z[0] * exp(Z_ss) * exp(ksi_ss) / exp(Q_ss)) + (Q[-1] * exp(ksi_ss) * (exp(Z_ss) - (exp(Q_ss) * (δ - 1))) / exp(Q_ss)) - (ksi[0] * exp(ksi_ss) * (exp(Z_ss) - (exp(Q_ss) * (δ - 1))) / exp(Q_ss)) = 0

	Rb[0] * exp(Rb_ss) - (qn[0] / exp(infl_ss)) + (infl[0] * (Xi + exp(qn_ss)) / (exp(infl_ss) * exp(qn_ss))) + (qn[-1] * (Xi + exp(qn_ss)) / (exp(infl_ss) * exp(qn_ss))) = 0

	ib[0] * exp(ib_ss) + (Xi * qn[0] / exp(qn_ss)) = 0

	Ym[0] * exp(Ym_ss) - (a[0] * exp(a_ss) * exp(L_ss) ^ (1 - alfa) * (exp(K_ss) * exp(ksi_ss)) ^ alfa) + (L[0] * exp(L_ss) * exp(a_ss) * (alfa - 1) * (exp(K_ss) * exp(ksi_ss)) ^ alfa / exp(L_ss) ^ alfa) - (K[-1] * alfa * exp(K_ss) * exp(a_ss) * exp(ksi_ss) * exp(L_ss) ^ (1 - alfa) * (exp(K_ss) * exp(ksi_ss)) ^ (alfa - 1)) - (alfa * ksi[0] * exp(K_ss) * exp(a_ss) * exp(ksi_ss) * exp(L_ss) ^ (1 - alfa) * (exp(K_ss) * exp(ksi_ss)) ^ (alfa - 1)) = 0

	I[-1] * η_i + (Q[0] * exp(Q_ss)) - (I[0] * (η_i + (betta * η_i))) + (I[1] * betta * η_i) = 0

	K[0] * exp(K_ss) - (I[0] * exp(I_ss)) + (ksi[0] * exp(K_ss) * exp(ksi_ss) * (δ - 1)) + (K[-1] * exp(K_ss) * exp(ksi_ss) * (δ - 1)) = 0

	Ym[0] * exp(Ym_ss) - (D[0] * exp(D_ss) * exp(Y_ss)) - (Y[0] * exp(D_ss) * exp(Y_ss)) = 0

	D[0] * exp(D_ss) + (infl[0] * (ϵ * gam * exp(infl_ss) * exp(infl_ss) ^ (gam - 2) * ((gam * exp(infl_ss) ^ (gam - 1) / exp(infl_ss) ^ (gam_P * (gam - 1)) - 1) / (gam - 1)) ^ (ϵ / (gam - 1) - 1) / exp(infl_ss) ^ (gam_P * (gam - 1)) - (ϵ * gam * exp(D_ss) * exp(infl_ss) * exp(infl_ss) ^ (ϵ - 1) / exp(infl_ss) ^ (ϵ * gam_P)))) + (infl[-1] * (ϵ * gam * gam_P * exp(D_ss) * exp(infl_ss) * exp(infl_ss) ^ ϵ / exp(infl_ss) ^ (ϵ * gam_P + 1) - (ϵ * gam * gam_P * exp(infl_ss) * exp(infl_ss) ^ (gam - 1) * ((gam * exp(infl_ss) ^ (gam - 1) / exp(infl_ss) ^ (gam_P * (gam - 1)) - 1) / (gam - 1)) ^ (ϵ / (gam - 1) - 1) / exp(infl_ss) ^ (gam_P * (gam - 1) + 1)))) - (D[-1] * gam * exp(D_ss) * exp(infl_ss) ^ ϵ / exp(infl_ss) ^ (ϵ * gam_P)) = 0

	X[0] * exp(X_ss) + (Pm[0] / exp(Pm_ss)) = 0

	F[0] * exp(F_ss) - (Pm[0] * exp(Pm_ss) * exp(Y_ss)) - (Y[0] * exp(Pm_ss) * exp(Y_ss)) - (F[1] * betta * gam * exp(F_ss) * exp(infl_ss) ^ ϵ / exp(infl_ss) ^ (ϵ * gam_P)) + (betta * gam * varrho[0] * exp(F_ss) * exp(infl_ss) ^ ϵ / exp(infl_ss) ^ (ϵ * gam_P)) - (betta * gam * varrho[1] * exp(F_ss) * exp(infl_ss) ^ ϵ / exp(infl_ss) ^ (ϵ * gam_P)) - (betta * ϵ * gam * infl[1] * exp(F_ss) * exp(infl_ss) * exp(infl_ss) ^ (ϵ - 1) / exp(infl_ss) ^ (ϵ * gam_P)) + (betta * ϵ * gam * gam_P * infl[0] * exp(F_ss) * exp(infl_ss) * exp(infl_ss) ^ ϵ / exp(infl_ss) ^ (ϵ * gam_P + 1)) = 0

	H[0] * exp(H_ss) - (Y[0] * exp(Y_ss)) - (H[1] * betta * gam * exp(H_ss) * exp(infl_ss) ^ (ϵ - 1) / exp(infl_ss) ^ (gam_P * (ϵ - 1))) + (betta * gam * varrho[0] * exp(H_ss) * exp(infl_ss) ^ (ϵ - 1) / exp(infl_ss) ^ (gam_P * (ϵ - 1))) - (betta * gam * varrho[1] * exp(H_ss) * exp(infl_ss) ^ (ϵ - 1) / exp(infl_ss) ^ (gam_P * (ϵ - 1))) - (betta * gam * infl[1] * exp(H_ss) * exp(infl_ss) * exp(infl_ss) ^ (ϵ - 2) * (ϵ - 1) / exp(infl_ss) ^ (gam_P * (ϵ - 1))) + (betta * gam * gam_P * infl[0] * exp(H_ss) * exp(infl_ss) * exp(infl_ss) ^ (ϵ - 1) * (ϵ - 1) / exp(infl_ss) ^ (gam_P * (ϵ - 1) + 1)) = 0

	inflstar[0] * exp(inflstar_ss) - (F[0] * ϵ * exp(F_ss) * exp(infl_ss) / (exp(H_ss) * (ϵ - 1))) + (H[0] * ϵ * exp(F_ss) * exp(infl_ss) / (exp(H_ss) * (ϵ - 1))) - (ϵ * infl[0] * exp(F_ss) * exp(infl_ss) / (exp(H_ss) * (ϵ - 1))) = 0

	gam * gam_P * infl[-1] * exp(infl_ss) * (ϵ - 1) / exp(infl_ss) ^ (gam_P * (ϵ - 1) + 1) - (inflstar[0] * exp(inflstar_ss) * (ϵ - 1) * (gam - 1) / exp(inflstar_ss) ^ ϵ) - (infl[0] * exp(infl_ss) * (ϵ - 1) / exp(infl_ss) ^ ϵ) = 0

	ir[0] * exp(ir_ss) - (R[0] * exp(R_ss) * exp(infl_ss)) - (infl[1] * exp(R_ss) * exp(infl_ss)) = 0

	G[0] * exp(G_ss) - (g[0] * exp(G_ss) * exp(g_ss)) = 0

	psi[0] - shock_psi[0] - (psi[-1] * ρ_psi) - (R[0] * ν_K * (ρ_psi - 1)) + (Rk[1] * ν_K * (ρ_psi - 1)) = 0

	Gamma[0] - shock_Gamma[0] - (Gamma[-1] * ρ_Gamma) - (R[0] * ν_B * (ρ_Gamma - 1)) + (Rb[1] * ν_B * (ρ_Gamma - 1)) = 0

	Y[0] * exp(Y_ss) - (G[0] * exp(G_ss)) - (I[0] * exp(I_ss)) - (C[0] * exp(C_ss)) - (psi[0] * τ * exp(K_ss)) - (K[0] * ψ_ss * τ * exp(K_ss)) = 0

	a[0] + (std_e_a * e_a[x]) - (a[-1] * ρ_a) = 0

	std_e_ksi * e_ksi[x] + ksi[0] - (ksi[-1] * ρ_ksi) = 0

	e_g + g[0] - (g[-1] * ρ_g) = 0

	shock_psi[0] - (std_e_psi * e_psi[x]) - (rho1_shock_psi * shock_psi[-1]) - (rho2_shock_psi * shock_psi[-2]) = 0

	shock_Gamma[0] - (std_e_Gamma * e_Gamma[x]) - (rho1_shock_Gamma * shock_Gamma[-1]) - (rho2_shock_Gamma * shock_Gamma[-2]) = 0

	Keff[0] * exp(Keff_ss) - (K[-1] * exp(K_ss) * exp(ksi_ss)) - (ksi[0] * exp(K_ss) * exp(ksi_ss)) = 0

	w[0] * exp(w_ss) - (L[0] * exp(Pm_ss) * exp(Y_ss) * (alfa - 1) / exp(L_ss)) + (Pm[0] * exp(Pm_ss) * exp(Y_ss) * (alfa - 1) / exp(L_ss)) + (Y[0] * exp(Pm_ss) * exp(Y_ss) * (alfa - 1) / exp(L_ss)) = 0

	Welf[0] - (Welf[1] * betta) - (C[0] * exp(C_ss) / (exp(C_ss) - (hh * exp(C_ss)))) + (L[0] * χ * exp(L_ss) * exp(L_ss) ^ varphi) + (C[-1] * hh * exp(C_ss) / (exp(C_ss) - (hh * exp(C_ss)))) = 0

	prem_K[0] * exp(prem_K_ss) + (Q[1] * exp(ksi_ss) * (δ - 1) / exp(R_ss)) - (Z[1] * exp(Z_ss) * exp(ksi_ss) / (exp(Q_ss) * exp(R_ss))) + (Q[0] * exp(ksi_ss) * (exp(Z_ss) - (exp(Q_ss) * (δ - 1))) / (exp(Q_ss) * exp(R_ss))) + (R[0] * exp(ksi_ss) * (exp(Z_ss) - (exp(Q_ss) * (δ - 1))) / (exp(Q_ss) * exp(R_ss))) - (ksi[1] * exp(ksi_ss) * (exp(Z_ss) - (exp(Q_ss) * (δ - 1))) / (exp(Q_ss) * exp(R_ss))) = 0

	prem_B[0] * exp(prem_B_ss) - (qn[1] / (exp(R_ss) * exp(infl_ss))) + (R[0] * (Xi + exp(qn_ss)) / (exp(R_ss) * exp(infl_ss) * exp(qn_ss))) + (infl[1] * (Xi + exp(qn_ss)) / (exp(R_ss) * exp(infl_ss) * exp(qn_ss))) + (qn[0] * (Xi + exp(qn_ss)) / (exp(R_ss) * exp(infl_ss) * exp(qn_ss))) = 0

	QKg_Y[0] - (psi[0] * exp(K_ss) * exp(Q_ss) / (4 * exp(Y_ss))) - (K[0] * ψ_ss * exp(K_ss) * exp(Q_ss) / (4 * exp(Y_ss))) - (Q[0] * ψ_ss * exp(K_ss) * exp(Q_ss) / (4 * exp(Y_ss))) + (Y[0] * ψ_ss * exp(K_ss) * exp(Q_ss) / (4 * exp(Y_ss))) = 0

	qBg_Y[0] - (B * Gamma[0] * exp(qn_ss) / (4 * exp(Y_ss))) + (B * Gamma_ss * Y[0] * exp(qn_ss) / (4 * exp(Y_ss))) - (B * Gamma_ss * qn[0] * exp(qn_ss) / (4 * exp(Y_ss))) = 0

	QKg_A[0] - (K[0] * (ψ_ss * exp(K_ss) * exp(Q_ss) / (B * exp(qn_ss) + (exp(K_ss) * exp(Q_ss))) - (ψ_ss * exp(2 * K_ss) * exp(2 * Q_ss) / (B * exp(qn_ss) + (exp(K_ss) * exp(Q_ss))) ^ 2))) - (Q[0] * (ψ_ss * exp(K_ss) * exp(Q_ss) / (B * exp(qn_ss) + (exp(K_ss) * exp(Q_ss))) - (ψ_ss * exp(2 * K_ss) * exp(2 * Q_ss) / (B * exp(qn_ss) + (exp(K_ss) * exp(Q_ss))) ^ 2))) - (psi[0] * exp(K_ss) * exp(Q_ss) / (B * exp(qn_ss) + (exp(K_ss) * exp(Q_ss)))) + (B * ψ_ss * qn[0] * exp(K_ss) * exp(Q_ss) * exp(qn_ss) / (B * exp(qn_ss) + (exp(K_ss) * exp(Q_ss))) ^ 2) = 0

	qBg_A[0] + (qn[0] * (B ^ 2 * Gamma_ss * exp(2 * qn_ss) / (B * exp(qn_ss) + (exp(K_ss) * exp(Q_ss))) ^ 2 - (B * Gamma_ss * exp(qn_ss) / (B * exp(qn_ss) + (exp(K_ss) * exp(Q_ss)))))) - (B * Gamma[0] * exp(qn_ss) / (B * exp(qn_ss) + (exp(K_ss) * exp(Q_ss)))) + (B * Gamma_ss * K[0] * exp(K_ss) * exp(Q_ss) * exp(qn_ss) / (B * exp(qn_ss) + (exp(K_ss) * exp(Q_ss))) ^ 2) + (B * Gamma_ss * Q[0] * exp(K_ss) * exp(Q_ss) * exp(qn_ss) / (B * exp(qn_ss) + (exp(K_ss) * exp(Q_ss))) ^ 2) = 0

	qn_rf[0] * exp(qn_rf_ss) + (ir[0] * (Xi + exp(qn_rf_ss)) / exp(ir_ss)) - (qn_rf[1] * exp(qn_rf_ss) / exp(ir_ss)) = 0

	iir[0] * exp(iir_ss) + (Xi * qn_rf[0] / exp(qn_rf_ss)) = 0

	prem_ib[0] * exp(prem_ib_ss) - (ib[0] * exp(ib_ss) / exp(iir_ss)) + (iir[0] * exp(ib_ss) / exp(iir_ss)) = 0

	q[0] * exp(q_ss) + (Rb[0] * (Xi + exp(q_ss)) / exp(Rb_ss)) - (q[1] * exp(q_ss) / exp(Rb_ss)) = 0

	rb[0] * exp(rb_ss) + (Xi * q[0] / exp(q_ss)) = 0

	qB[0] * exp(qB_ss) - (B * qn[0] * exp(qn_ss)) = 0

	Kb[0] * exp(Kb_ss) + (psi[0] * exp(K_ss)) + (K[0] * exp(K_ss) * (ψ_ss - 1)) - (R[0] * betta * κ_s * exp(R_ss)) + (Rk[1] * betta * κ_s * exp(Rk_ss)) + (betta * κ_s * varrho[0] * (exp(R_ss) - exp(Rk_ss))) - (betta * κ_s * varrho[1] * (exp(R_ss) - exp(Rk_ss))) + (Kh_bar * ksi[0] * switch_Kh_bar * exp(ksi_ss) * exp(ksi_ss) ^ (switch_Kh_bar - 1)) = 0

	Bb[0] * exp(Bb_ss) + (B * Gamma[0]) + (Delta * betta * κ_b * varrho[0] * (exp(R_ss) - exp(Rk_ss))) - (Delta * betta * κ_b * varrho[1] * (exp(R_ss) - exp(Rk_ss))) - (Delta * R[0] * betta * κ_b * exp(R_ss)) + (Delta * Rk[1] * betta * κ_b * exp(Rk_ss)) = 0

	Kb[0] * exp(Kb_ss) - (K[0] * exp(K_ss)) + (Kh[0] * exp(Kh_ss)) = 0

	Bb[0] * exp(Bb_ss) + (Bh[0] * exp(Bh_ss)) = 0

	Dep[0] * exp(Dep_ss) + (N[0] * exp(N_ss)) - (Kb[0] * exp(Kb_ss) * exp(Q_ss)) - (Q[0] * exp(Kb_ss) * exp(Q_ss)) - (Bb[0] * exp(Bb_ss) * exp(qn_ss)) - (qn[0] * exp(Bb_ss) * exp(qn_ss)) = 0

	Dep[0] * exp(Dep_ss) - (qn[0] * (w_book * exp(Bb_ss) * exp(qn_ss) - (exp(Bb_ss) * exp(qn_ss) * (w_book - 1)))) - (Bb[0] * (w_book * exp(Bb_ss) * exp(qn_ss) - (exp(Bb_ss) * exp(qn_ss) * (w_book - 1)))) + (Nbook[0] * exp(Nbook_ss)) + (Kb[0] * (exp(Kb_ss) * exp(Q_ss) * (w_book - 1) - (w_book * exp(Kb_ss) * exp(Kbook_ss) / exp(K_ss)))) + (Q[0] * exp(Kb_ss) * exp(Q_ss) * (w_book - 1)) + (K[0] * w_book * exp(Kb_ss) * exp(Kbook_ss) / exp(K_ss)) - (Kbook[0] * w_book * exp(Kb_ss) * exp(Kbook_ss) / exp(K_ss)) = 0

	phibook[0] * exp(phibook_ss) - (Dep[0] * exp(Dep_ss) / exp(Nbook_ss)) + (Nbook[0] * exp(Dep_ss) / exp(Nbook_ss)) = 0

	Kbook[0] * exp(Kbook_ss) - (I[0] * exp(I_ss)) + (Kbook[-1] * exp(Kbook_ss) * (δ - 1)) = 0

	Qfair[1] * (δ - 1) - (Z[1] * exp(Z_ss) / exp(Qfair_ss)) + (Qfair[0] * (exp(Z_ss) - (exp(Qfair_ss) * (δ - 1))) / exp(Qfair_ss)) = 0

	Qbook[0] * exp(Qbook_ss) - (K[0] * (w_book * exp(Kb_ss) * exp(Kbook_ss) / (exp(K_ss) * (exp(Kb_ss) * (w_book - 1) - (w_book * exp(Kb_ss) * exp(Kbook_ss) / exp(K_ss)))) - (w_book * exp(Kb_ss) * exp(Kbook_ss) * (exp(Kb_ss) * exp(Q_ss) * (w_book - 1) - (w_book * exp(Kb_ss) * exp(Kbook_ss) / exp(K_ss))) / (exp(K_ss) * (exp(Kb_ss) * (w_book - 1) - (w_book * exp(Kb_ss) * exp(Kbook_ss) / exp(K_ss))) ^ 2)))) + (Kbook[0] * (w_book * exp(Kb_ss) * exp(Kbook_ss) / (exp(K_ss) * (exp(Kb_ss) * (w_book - 1) - (w_book * exp(Kb_ss) * exp(Kbook_ss) / exp(K_ss)))) - (w_book * exp(Kb_ss) * exp(Kbook_ss) * (exp(Kb_ss) * exp(Q_ss) * (w_book - 1) - (w_book * exp(Kb_ss) * exp(Kbook_ss) / exp(K_ss))) / (exp(K_ss) * (exp(Kb_ss) * (w_book - 1) - (w_book * exp(Kb_ss) * exp(Kbook_ss) / exp(K_ss))) ^ 2)))) - (Q[0] * exp(Kb_ss) * exp(Q_ss) * (w_book - 1) / (exp(Kb_ss) * (w_book - 1) - (w_book * exp(Kb_ss) * exp(Kbook_ss) / exp(K_ss)))) = 0

	qnbook[0] * exp(qnbook_ss) + (qn[0] * exp(qn_ss) * (w_book - 1)) = 0

	Cf[0] * (sig * exp(C_ss) / (exp(C_ss) - (hh * exp(C_ss))) ^ (sig + 1) + (betta * hh ^ 2 * sig * exp(C_ss) / (exp(C_ss) - (hh * exp(C_ss))) ^ (sig + 1))) + (varrhof[0] * exp(varrho_ss)) - (Cf[-1] * hh * sig * exp(C_ss) / (exp(C_ss) - (hh * exp(C_ss))) ^ (sig + 1)) - (Cf[1] * betta * hh * sig * exp(C_ss) / (exp(C_ss) - (hh * exp(C_ss))) ^ (sig + 1)) = 0

	Rf[0] * betta * exp(R_ss) - (betta * varrhof[0] * exp(R_ss)) + (betta * varrhof[1] * exp(R_ss)) = 0

	varrhof[-1] - varrhof[0] + (Lambdaf[0] * exp(Lambda_ss)) = 0

	Lf[0] * (χ * varphi * exp(L_ss) * exp(L_ss) ^ (varphi - 1) - (exp(Pm_ss) * exp(Y_ss) * exp(varrho_ss) * (alfa - 1) / exp(L_ss))) + (Pmf * exp(Pm_ss) * exp(Y_ss) * exp(varrho_ss) * (alfa - 1) / exp(L_ss)) + (Yf[0] * exp(Pm_ss) * exp(Y_ss) * exp(varrho_ss) * (alfa - 1) / exp(L_ss)) + (varrhof[0] * exp(Pm_ss) * exp(Y_ss) * exp(varrho_ss) * (alfa - 1) / exp(L_ss)) = 0

	mu_sf[0] * exp(μ_s_ss) - (betta * varrhof[0] * (exp(R_ss) - (exp(ksi_ss) * (exp(Z_ss) - (exp(Q_ss) * (δ - 1))) / exp(Q_ss))) * (θ * (exp(ν_ss) + (exp(μ_s_ss) * exp(ν_ss) / (λ - exp(μ_s_ss)))) - θ + 1)) + (betta * varrhof[1] * (exp(R_ss) - (exp(ksi_ss) * (exp(Z_ss) - (exp(Q_ss) * (δ - 1))) / exp(Q_ss))) * (θ * (exp(ν_ss) + (exp(μ_s_ss) * exp(ν_ss) / (λ - exp(μ_s_ss)))) - θ + 1)) + (Rf[0] * betta * exp(R_ss) * (θ * (exp(ν_ss) + (exp(μ_s_ss) * exp(ν_ss) / (λ - exp(μ_s_ss)))) - θ + 1)) + (Qf[1] * betta * exp(ksi_ss) * (δ - 1) * (θ * (exp(ν_ss) + (exp(μ_s_ss) * exp(ν_ss) / (λ - exp(μ_s_ss)))) - θ + 1)) + (betta * mu_sf[1] * θ * (exp(R_ss) - (exp(ksi_ss) * (exp(Z_ss) - (exp(Q_ss) * (δ - 1))) / exp(Q_ss))) * (exp(μ_s_ss) * exp(ν_ss) / (λ - exp(μ_s_ss)) + (exp(2 * μ_s_ss) * exp(ν_ss) / (λ - exp(μ_s_ss)) ^ 2))) + (betta * nuf[1] * θ * (exp(R_ss) - (exp(ksi_ss) * (exp(Z_ss) - (exp(Q_ss) * (δ - 1))) / exp(Q_ss))) * (exp(ν_ss) + (exp(μ_s_ss) * exp(ν_ss) / (λ - exp(μ_s_ss))))) - (Zf[1] * betta * exp(Z_ss) * exp(ksi_ss) * (θ * (exp(ν_ss) + (exp(μ_s_ss) * exp(ν_ss) / (λ - exp(μ_s_ss)))) - θ + 1) / exp(Q_ss)) + (Qf[0] * betta * exp(ksi_ss) * (exp(Z_ss) - (exp(Q_ss) * (δ - 1))) * (θ * (exp(ν_ss) + (exp(μ_s_ss) * exp(ν_ss) / (λ - exp(μ_s_ss)))) - θ + 1) / exp(Q_ss)) - (betta * ksif[1] * exp(ksi_ss) * (exp(Z_ss) - (exp(Q_ss) * (δ - 1))) * (θ * (exp(ν_ss) + (exp(μ_s_ss) * exp(ν_ss) / (λ - exp(μ_s_ss)))) - θ + 1) / exp(Q_ss)) = 0

	mu_bf[0] * exp(μ_b_ss) - (betta * varrhof[0] * (exp(R_ss) - ((Xi + exp(qn_ss)) / (exp(infl_ss) * exp(qn_ss)))) * (θ * (exp(ν_ss) + (exp(μ_s_ss) * exp(ν_ss) / (λ - exp(μ_s_ss)))) - θ + 1)) + (betta * varrhof[1] * (exp(R_ss) - ((Xi + exp(qn_ss)) / (exp(infl_ss) * exp(qn_ss)))) * (θ * (exp(ν_ss) + (exp(μ_s_ss) * exp(ν_ss) / (λ - exp(μ_s_ss)))) - θ + 1)) + (Rf[0] * betta * exp(R_ss) * (θ * (exp(ν_ss) + (exp(μ_s_ss) * exp(ν_ss) / (λ - exp(μ_s_ss)))) - θ + 1)) - (betta * qnf[1] * (θ * (exp(ν_ss) + (exp(μ_s_ss) * exp(ν_ss) / (λ - exp(μ_s_ss)))) - θ + 1) / exp(infl_ss)) + (betta * mu_sf[1] * θ * (exp(R_ss) - ((Xi + exp(qn_ss)) / (exp(infl_ss) * exp(qn_ss)))) * (exp(μ_s_ss) * exp(ν_ss) / (λ - exp(μ_s_ss)) + (exp(2 * μ_s_ss) * exp(ν_ss) / (λ - exp(μ_s_ss)) ^ 2))) + (betta * nuf[1] * θ * (exp(R_ss) - ((Xi + exp(qn_ss)) / (exp(infl_ss) * exp(qn_ss)))) * (exp(ν_ss) + (exp(μ_s_ss) * exp(ν_ss) / (λ - exp(μ_s_ss))))) + (betta * inflf * (Xi + exp(qn_ss)) * (θ * (exp(ν_ss) + (exp(μ_s_ss) * exp(ν_ss) / (λ - exp(μ_s_ss)))) - θ + 1) / (exp(infl_ss) * exp(qn_ss))) + (betta * qnf[0] * (Xi + exp(qn_ss)) * (θ * (exp(ν_ss) + (exp(μ_s_ss) * exp(ν_ss) / (λ - exp(μ_s_ss)))) - θ + 1) / (exp(infl_ss) * exp(qn_ss))) = 0

	nuf[0] * exp(ν_ss) - (Rf[0] * betta * exp(R_ss) * (θ * (exp(ν_ss) + (exp(μ_s_ss) * exp(ν_ss) / (λ - exp(μ_s_ss)))) - θ + 1)) + (betta * varrhof[0] * exp(R_ss) * (θ * (exp(ν_ss) + (exp(μ_s_ss) * exp(ν_ss) / (λ - exp(μ_s_ss)))) - θ + 1)) - (betta * varrhof[1] * exp(R_ss) * (θ * (exp(ν_ss) + (exp(μ_s_ss) * exp(ν_ss) / (λ - exp(μ_s_ss)))) - θ + 1)) - (betta * mu_sf[1] * θ * exp(R_ss) * (exp(μ_s_ss) * exp(ν_ss) / (λ - exp(μ_s_ss)) + (exp(2 * μ_s_ss) * exp(ν_ss) / (λ - exp(μ_s_ss)) ^ 2))) - (betta * nuf[1] * θ * exp(R_ss) * (exp(ν_ss) + (exp(μ_s_ss) * exp(ν_ss) / (λ - exp(μ_s_ss))))) = 0

	Delta * mu_sf[0] * exp(μ_s_ss) - (mu_bf[0] * exp(μ_b_ss)) = 0

	Omegaf[0] * exp(Omega_ss) - (nuf[0] * θ * exp(ν_ss)) + (psif[0] * θ * exp(μ_s_ss) * exp(ϕ_ss) * (Delta * exp(x_ss) + 1)) + (mu_sf[0] * θ * exp(μ_s_ss) * exp(ϕ_ss) * (ψ_ss - 1) * (Delta * exp(x_ss) + 1)) + (phif[0] * θ * exp(μ_s_ss) * exp(ϕ_ss) * (ψ_ss - 1) * (Delta * exp(x_ss) + 1)) + (Delta * θ * xf[0] * exp(μ_s_ss) * exp(ϕ_ss) * exp(x_ss) * (ψ_ss - 1)) = 0

	xf[0] * exp(x_ss) - (Bbf[0] * exp(Bb_ss) * exp(qn_ss) / (exp(Kb_ss) * exp(Q_ss))) + (Kbf[0] * exp(Bb_ss) * exp(qn_ss) / (exp(Kb_ss) * exp(Q_ss))) + (Qf[0] * exp(Bb_ss) * exp(qn_ss) / (exp(Kb_ss) * exp(Q_ss))) - (qnf[0] * exp(Bb_ss) * exp(qn_ss) / (exp(Kb_ss) * exp(Q_ss))) = 0

	phif[0] * exp(ϕ_ss) + (nuf[0] * exp(ν_ss) / ((ψ_ss - 1) * (Delta * exp(x_ss) + 1) * (λ - exp(μ_s_ss)))) - (psif[0] * exp(ν_ss) / ((ψ_ss - 1) ^ 2 * (Delta * exp(x_ss) + 1) * (λ - exp(μ_s_ss)))) + (mu_sf[0] * exp(μ_s_ss) * exp(ν_ss) / ((ψ_ss - 1) * (Delta * exp(x_ss) + 1) * (λ - exp(μ_s_ss)) ^ 2)) - (Delta * xf[0] * exp(ν_ss) * exp(x_ss) / ((ψ_ss - 1) * (Delta * exp(x_ss) + 1) ^ 2 * (λ - exp(μ_s_ss)))) = 0

	Kbf[0] * exp(Kb_ss) * exp(Q_ss) + (Qf[0] * exp(Kb_ss) * exp(Q_ss)) + (psif[0] * exp(N_ss) * exp(ϕ_ss)) + (Nf[0] * exp(N_ss) * exp(ϕ_ss) * (ψ_ss - 1)) + (phif[0] * exp(N_ss) * exp(ϕ_ss) * (ψ_ss - 1)) = 0

	Nf[0] * exp(N_ss) - (Nef[0] * exp(Ne_ss)) = 0

	Nef[0] * exp(Ne_ss) - (Nf[-1] * θ * exp(N_ss) * (exp(R_ss) + (exp(ϕ_ss) * (exp(R_ss) - exp(Rk_ss)) * (ψ_ss - 1) * (Delta * exp(x_ss) + 1))) / exp(std_e_Ne * e_Ne[x])) + (std_e_Ne * e_Ne[x] * θ * exp(N_ss) * (exp(R_ss) + (exp(ϕ_ss) * (exp(R_ss) - exp(Rk_ss)) * (ψ_ss - 1) * (Delta * exp(x_ss) + 1))) / exp(std_e_Ne * e_Ne[x])) - (Rf[-1] * θ * exp(N_ss) * (exp(R_ss) + (exp(R_ss) * exp(ϕ_ss) * (ψ_ss - 1) * (Delta * exp(x_ss) + 1))) / exp(std_e_Ne * e_Ne[x])) - (psif[-1] * θ * exp(N_ss) * exp(ϕ_ss) * (exp(R_ss) - exp(Rk_ss)) * (Delta * exp(x_ss) + 1) / exp(std_e_Ne * e_Ne[x])) + (Rkf[0] * θ * exp(N_ss) * exp(Rk_ss) * exp(ϕ_ss) * (ψ_ss - 1) * (Delta * exp(x_ss) + 1) / exp(std_e_Ne * e_Ne[x])) - (phif[-1] * θ * exp(N_ss) * exp(ϕ_ss) * (exp(R_ss) - exp(Rk_ss)) * (ψ_ss - 1) * (Delta * exp(x_ss) + 1) / exp(std_e_Ne * e_Ne[x])) - (Delta * θ * xf[-1] * exp(N_ss) * exp(ϕ_ss) * exp(x_ss) * (exp(R_ss) - exp(Rk_ss)) * (ψ_ss - 1) / exp(std_e_Ne * e_Ne[x])) = 0

	Zf[0] * exp(Z_ss) + (Kf[-1] * alfa * exp(Pm_ss) * exp(Ym_ss) / (exp(K_ss) * exp(ksi_ss))) - (Pmf * alfa * exp(Pm_ss) * exp(Ym_ss) / (exp(K_ss) * exp(ksi_ss))) - (Ymf[0] * alfa * exp(Pm_ss) * exp(Ym_ss) / (exp(K_ss) * exp(ksi_ss))) + (alfa * ksif[0] * exp(Pm_ss) * exp(Ym_ss) / (exp(K_ss) * exp(ksi_ss))) = 0

	Rkf[0] * exp(Rk_ss) + (Qf[0] * exp(ksi_ss) * (δ - 1)) - (Zf[0] * exp(Z_ss) * exp(ksi_ss) / exp(Q_ss)) + (Qf[-1] * exp(ksi_ss) * (exp(Z_ss) - (exp(Q_ss) * (δ - 1))) / exp(Q_ss)) - (ksif[0] * exp(ksi_ss) * (exp(Z_ss) - (exp(Q_ss) * (δ - 1))) / exp(Q_ss)) = 0

	Rbf[0] * exp(Rb_ss) - (qnf[0] / exp(infl_ss)) + (inflf * (Xi + exp(qn_ss)) / (exp(infl_ss) * exp(qn_ss))) + (qnf[-1] * (Xi + exp(qn_ss)) / (exp(infl_ss) * exp(qn_ss))) = 0

	ibf[0] * exp(ib_ss) + (Xi * qnf[0] / exp(qn_ss)) = 0

	Ymf[0] * exp(Ym_ss) - (af[0] * exp(a_ss) * exp(L_ss) ^ (1 - alfa) * (exp(K_ss) * exp(ksi_ss)) ^ alfa) + (Lf[0] * exp(L_ss) * exp(a_ss) * (alfa - 1) * (exp(K_ss) * exp(ksi_ss)) ^ alfa / exp(L_ss) ^ alfa) - (Kf[-1] * alfa * exp(K_ss) * exp(a_ss) * exp(ksi_ss) * exp(L_ss) ^ (1 - alfa) * (exp(K_ss) * exp(ksi_ss)) ^ (alfa - 1)) - (alfa * ksif[0] * exp(K_ss) * exp(a_ss) * exp(ksi_ss) * exp(L_ss) ^ (1 - alfa) * (exp(K_ss) * exp(ksi_ss)) ^ (alfa - 1)) = 0

	If[-1] * η_i + (Qf[0] * exp(Q_ss)) - (If[0] * (η_i + (betta * η_i))) + (If[1] * betta * η_i) = 0

	Kf[0] * exp(K_ss) - (If[0] * exp(I_ss)) + (ksif[0] * exp(K_ss) * exp(ksi_ss) * (δ - 1)) + (Kf[-1] * exp(K_ss) * exp(ksi_ss) * (δ - 1)) = 0

	Ymf[0] * exp(Ym_ss) - (Df * exp(D_ss) * exp(Y_ss)) - (Yf[0] * exp(D_ss) * exp(Y_ss)) = 0

	Gf[0] * exp(G_ss) - (gf[0] * exp(G_ss) * exp(g_ss)) = 0

	psif[0] - shock_psif[0] - (psif[-1] * ρ_psi) - (Rf[0] * ν_K * (ρ_psi - 1)) + (Rkf[1] * ν_K * (ρ_psi - 1)) = 0

	Gammaf[0] - shock_Gammaf[0] - (Gammaf[-1] * ρ_Gamma) - (Rf[0] * ν_B * (ρ_Gamma - 1)) + (Rbf[1] * ν_B * (ρ_Gamma - 1)) = 0

	Yf[0] * exp(Y_ss) - (Gf[0] * exp(G_ss)) - (If[0] * exp(I_ss)) - (Cf[0] * exp(C_ss)) - (psif[0] * τ * exp(K_ss)) - (Kf[0] * ψ_ss * τ * exp(K_ss)) = 0

	af[0] + (std_e_a * e_a[x]) - (af[-1] * ρ_a) = 0

	std_e_ksi * e_ksi[x] + ksif[0] - (ksif[-1] * ρ_ksi) = 0

	e_g + gf[0] - (gf[-1] * ρ_g) = 0

	shock_psif[0] - (std_e_psi * e_psi[x]) - (rho1_shock_psi * shock_psif[-1]) - (rho2_shock_psi * shock_psif[-2]) = 0

	shock_Gammaf[0] - (std_e_Gamma * e_Gamma[x]) - (rho1_shock_Gamma * shock_Gammaf[-1]) - (rho2_shock_Gamma * shock_Gammaf[-2]) = 0

	Kefff[0] * exp(Keff_ss) - (Kf[-1] * exp(K_ss) * exp(ksi_ss)) - (ksif[0] * exp(K_ss) * exp(ksi_ss)) = 0

	wf[0] * exp(w_ss) - (Lf[0] * exp(Pm_ss) * exp(Y_ss) * (alfa - 1) / exp(L_ss)) + (Pmf * exp(Pm_ss) * exp(Y_ss) * (alfa - 1) / exp(L_ss)) + (Yf[0] * exp(Pm_ss) * exp(Y_ss) * (alfa - 1) / exp(L_ss)) = 0

	Welff[0] - (Welff[1] * betta) - (Cf[0] * exp(C_ss) / (exp(C_ss) - (hh * exp(C_ss)))) + (Lf[0] * χ * exp(L_ss) * exp(L_ss) ^ varphi) + (Cf[-1] * hh * exp(C_ss) / (exp(C_ss) - (hh * exp(C_ss)))) = 0

	prem_Kf[0] * exp(prem_K_ss) + (Qf[1] * exp(ksi_ss) * (δ - 1) / exp(R_ss)) - (Zf[1] * exp(Z_ss) * exp(ksi_ss) / (exp(Q_ss) * exp(R_ss))) + (Qf[0] * exp(ksi_ss) * (exp(Z_ss) - (exp(Q_ss) * (δ - 1))) / (exp(Q_ss) * exp(R_ss))) + (Rf[0] * exp(ksi_ss) * (exp(Z_ss) - (exp(Q_ss) * (δ - 1))) / (exp(Q_ss) * exp(R_ss))) - (ksif[1] * exp(ksi_ss) * (exp(Z_ss) - (exp(Q_ss) * (δ - 1))) / (exp(Q_ss) * exp(R_ss))) = 0

	prem_Bf[0] * exp(prem_B_ss) - (qnf[1] / (exp(R_ss) * exp(infl_ss))) + (Rf[0] * (Xi + exp(qn_ss)) / (exp(R_ss) * exp(infl_ss) * exp(qn_ss))) + (inflf * (Xi + exp(qn_ss)) / (exp(R_ss) * exp(infl_ss) * exp(qn_ss))) + (qnf[0] * (Xi + exp(qn_ss)) / (exp(R_ss) * exp(infl_ss) * exp(qn_ss))) = 0

	QKg_Yf[0] - (psif[0] * exp(K_ss) * exp(Q_ss) / (4 * exp(Y_ss))) - (Kf[0] * ψ_ss * exp(K_ss) * exp(Q_ss) / (4 * exp(Y_ss))) - (Qf[0] * ψ_ss * exp(K_ss) * exp(Q_ss) / (4 * exp(Y_ss))) + (Yf[0] * ψ_ss * exp(K_ss) * exp(Q_ss) / (4 * exp(Y_ss))) = 0

	qBg_Yf[0] - (B * Gammaf[0] * exp(qn_ss) / (4 * exp(Y_ss))) + (B * Gamma_ss * Yf[0] * exp(qn_ss) / (4 * exp(Y_ss))) - (B * Gamma_ss * qnf[0] * exp(qn_ss) / (4 * exp(Y_ss))) = 0

	QKg_Af[0] - (Kf[0] * (ψ_ss * exp(K_ss) * exp(Q_ss) / (B * exp(qn_ss) + (exp(K_ss) * exp(Q_ss))) - (ψ_ss * exp(2 * K_ss) * exp(2 * Q_ss) / (B * exp(qn_ss) + (exp(K_ss) * exp(Q_ss))) ^ 2))) - (Qf[0] * (ψ_ss * exp(K_ss) * exp(Q_ss) / (B * exp(qn_ss) + (exp(K_ss) * exp(Q_ss))) - (ψ_ss * exp(2 * K_ss) * exp(2 * Q_ss) / (B * exp(qn_ss) + (exp(K_ss) * exp(Q_ss))) ^ 2))) - (psif[0] * exp(K_ss) * exp(Q_ss) / (B * exp(qn_ss) + (exp(K_ss) * exp(Q_ss)))) + (B * ψ_ss * qnf[0] * exp(K_ss) * exp(Q_ss) * exp(qn_ss) / (B * exp(qn_ss) + (exp(K_ss) * exp(Q_ss))) ^ 2) = 0

	qBg_Af[0] + (qnf[0] * (B ^ 2 * Gamma_ss * exp(2 * qn_ss) / (B * exp(qn_ss) + (exp(K_ss) * exp(Q_ss))) ^ 2 - (B * Gamma_ss * exp(qn_ss) / (B * exp(qn_ss) + (exp(K_ss) * exp(Q_ss)))))) - (B * Gammaf[0] * exp(qn_ss) / (B * exp(qn_ss) + (exp(K_ss) * exp(Q_ss)))) + (B * Gamma_ss * Kf[0] * exp(K_ss) * exp(Q_ss) * exp(qn_ss) / (B * exp(qn_ss) + (exp(K_ss) * exp(Q_ss))) ^ 2) + (B * Gamma_ss * Qf[0] * exp(K_ss) * exp(Q_ss) * exp(qn_ss) / (B * exp(qn_ss) + (exp(K_ss) * exp(Q_ss))) ^ 2) = 0

	qn_rff[0] * exp(qn_rf_ss) + (Rf[0] * (Xi + exp(qn_rf_ss)) / exp(ir_ss)) - (qn_rff[1] * exp(qn_rf_ss) / exp(ir_ss)) = 0

	iirf[0] * exp(iir_ss) + (Xi * qn_rff[0] / exp(qn_rf_ss)) = 0

	prem_ibf[0] * exp(prem_ib_ss) - (ibf[0] * exp(ib_ss) / exp(iir_ss)) + (iirf[0] * exp(ib_ss) / exp(iir_ss)) = 0

	qf[0] * exp(q_ss) + (Rbf[0] * (Xi + exp(q_ss)) / exp(Rb_ss)) - (qf[1] * exp(q_ss) / exp(Rb_ss)) = 0

	rbf[0] * exp(rb_ss) + (Xi * qf[0] / exp(q_ss)) = 0

	qBf[0] * exp(qB_ss) - (B * qnf[0] * exp(qn_ss)) = 0

	Kbf[0] * exp(Kb_ss) + (psif[0] * exp(K_ss)) + (Kf[0] * exp(K_ss) * (ψ_ss - 1)) - (Rf[0] * betta * κ_s * exp(R_ss)) + (Rkf[1] * betta * κ_s * exp(Rk_ss)) + (betta * κ_s * varrhof[0] * (exp(R_ss) - exp(Rk_ss))) - (betta * κ_s * varrhof[1] * (exp(R_ss) - exp(Rk_ss))) + (Kh_bar * ksif[0] * switch_Kh_bar * exp(ksi_ss) * exp(ksi_ss) ^ (switch_Kh_bar - 1)) = 0

	Bbf[0] * exp(Bb_ss) + (B * Gammaf[0]) + (Delta * betta * κ_b * varrhof[0] * (exp(R_ss) - exp(Rk_ss))) - (Delta * betta * κ_b * varrhof[1] * (exp(R_ss) - exp(Rk_ss))) - (Delta * Rf[0] * betta * κ_b * exp(R_ss)) + (Delta * Rkf[1] * betta * κ_b * exp(Rk_ss)) = 0

	Kbf[0] * exp(Kb_ss) - (Kf[0] * exp(K_ss)) + (Khf[0] * exp(Kh_ss)) = 0

	Bbf[0] * exp(Bb_ss) + (Bhf[0] * exp(Bh_ss)) = 0

	Depf[0] * exp(Dep_ss) + (Nf[0] * exp(N_ss)) - (Kbf[0] * exp(Kb_ss) * exp(Q_ss)) - (Qf[0] * exp(Kb_ss) * exp(Q_ss)) - (Bbf[0] * exp(Bb_ss) * exp(qn_ss)) - (qnf[0] * exp(Bb_ss) * exp(qn_ss)) = 0

	Depf[0] * exp(Dep_ss) - (qnf[0] * (w_book * exp(Bb_ss) * exp(qn_ss) - (exp(Bb_ss) * exp(qn_ss) * (w_book - 1)))) - (Bbf[0] * (w_book * exp(Bb_ss) * exp(qn_ss) - (exp(Bb_ss) * exp(qn_ss) * (w_book - 1)))) + (Nbookf[0] * exp(Nbook_ss)) + (Kbf[0] * (exp(Kb_ss) * exp(Q_ss) * (w_book - 1) - (w_book * exp(Kb_ss) * exp(Kbook_ss) / exp(K_ss)))) + (Qf[0] * exp(Kb_ss) * exp(Q_ss) * (w_book - 1)) + (Kf[0] * w_book * exp(Kb_ss) * exp(Kbook_ss) / exp(K_ss)) - (Kbookf[0] * w_book * exp(Kb_ss) * exp(Kbook_ss) / exp(K_ss)) = 0

	phibookf[0] * exp(phibook_ss) - (Depf[0] * exp(Dep_ss) / exp(Nbook_ss)) + (Nbookf[0] * exp(Dep_ss) / exp(Nbook_ss)) = 0

	Kbookf[0] * exp(Kbook_ss) - (If[0] * exp(I_ss)) + (Kbookf[-1] * exp(Kbook_ss) * (δ - 1)) = 0

	Qfairf[1] * (δ - 1) - (Zf[1] * exp(Z_ss) / exp(Qfair_ss)) + (Qfairf[0] * (exp(Z_ss) - (exp(Qfair_ss) * (δ - 1))) / exp(Qfair_ss)) = 0

	Qbookf[0] * exp(Qbook_ss) - (Kf[0] * (w_book * exp(Kb_ss) * exp(Kbook_ss) / (exp(K_ss) * (exp(Kb_ss) * (w_book - 1) - (w_book * exp(Kb_ss) * exp(Kbook_ss) / exp(K_ss)))) - (w_book * exp(Kb_ss) * exp(Kbook_ss) * (exp(Kb_ss) * exp(Q_ss) * (w_book - 1) - (w_book * exp(Kb_ss) * exp(Kbook_ss) / exp(K_ss))) / (exp(K_ss) * (exp(Kb_ss) * (w_book - 1) - (w_book * exp(Kb_ss) * exp(Kbook_ss) / exp(K_ss))) ^ 2)))) + (Kbookf[0] * (w_book * exp(Kb_ss) * exp(Kbook_ss) / (exp(K_ss) * (exp(Kb_ss) * (w_book - 1) - (w_book * exp(Kb_ss) * exp(Kbook_ss) / exp(K_ss)))) - (w_book * exp(Kb_ss) * exp(Kbook_ss) * (exp(Kb_ss) * exp(Q_ss) * (w_book - 1) - (w_book * exp(Kb_ss) * exp(Kbook_ss) / exp(K_ss))) / (exp(K_ss) * (exp(Kb_ss) * (w_book - 1) - (w_book * exp(Kb_ss) * exp(Kbook_ss) / exp(K_ss))) ^ 2)))) - (Qf[0] * exp(Kb_ss) * exp(Q_ss) * (w_book - 1) / (exp(Kb_ss) * (w_book - 1) - (w_book * exp(Kb_ss) * exp(Kbook_ss) / exp(K_ss)))) = 0

	qnbookf[0] * exp(qnbook_ss) + (qnf[0] * exp(qn_ss) * (w_book - 1)) = 0
end


@parameters NK_GK13 begin
	e_g = fispol

	fispol = coffispol * 0

	cofintintb1 = 0.87 ^ 3

	cofintinf0 = (1 - 0.87 ^ 3) * 1.93 / 4

	cofintinfb1 = (1 - 0.87 ^ 3) * 1.93 / 4

	cofintinfb2 = (1 - 0.87 ^ 3) * 1.93 / 4

	cofintinfb3 = (1 - 0.87 ^ 3) * 1.93 / 4

	cofintout = (1 - 0.87 ^ 3) * 0.28

	betta = 0.99500000

	sig = 1.00000000

	hh = 0.81500000

	varphi = 0.27600000

	θ = 0.97155955

	Delta = 0.50000000

	alfa = 0.33000000

	δ = 0.02500000

	G_over_Y = 0.20000000

	η_i = 1.72800000

	Psi = 0.50000000

	Sigma = 0.75000000

	κ_s = 1.00000000

	κ_b = 1.00000000

	switch_Kh_bar = 0.00000000

	ϵ = 4.16700000

	gam = 0.77900000

	gam_P = 0.00000000

	ρ_ksi = 0.70000000

	σ_ksi = 0.04000000

	ρ_a = 0.95000000

	σ_a = 0.01000000

	ρ_g = 0.95000000

	σ_Ne = 0.30000000

	rho1_shock_psi = 1.50000000

	rho2_shock_psi = -0.55000000

	σ_psi = 0.00758333

	rho1_shock_Gamma = 1.50000000

	rho2_shock_Gamma = -0.55000000

	σ_Gamma = 0.03159722

	ν_K = 0.00000000

	ν_B = 0.00000000

	ρ_psi = 0.00000000

	ρ_Gamma = 0.00000000

	τ = 0.00100000

	w_book = 0.75000000

	ω = 0.00072872

	λ = 0.34530233

	a_ss = 0

	ksi_ss = 0

	g_ss = 0

	ψ_ss = 0

	Gamma_ss = 0

	L_ss = log(0.333333333333333)

	ϕ_ss = log(5.31250000)

	RkmR_ss = 0.002484411292921

	x_ss = log(0.12)

	Q_ss = log(1)

	Qfair_ss = log(1)

	Qbook_ss = log(1)

	Pm_ss = log((ϵ - 1) / ϵ)

	X_ss = log(1 / exp(Pm_ss))

	D_ss = log(1)

	Lambda_ss = log(1)

	R_ss = log(1 / betta)

	Rk_ss = RkmR_ss + R_ss

	K_ss = log(((exp(Rk_ss) - (1 - δ)) / (exp(Pm_ss) * alfa)) ^ (1 / (alfa - 1)) * exp(L_ss))

	Y_ss = log(exp(K_ss) ^ alfa * exp(L_ss) ^ (1 - alfa))

	Ym_ss = Y_ss

	I_ss = log(δ * exp(K_ss))

	G_ss = log(G_over_Y * exp(Y_ss))

	C_ss = log(exp(Y_ss) - exp(I_ss) - exp(G_ss))

	varrho_ss = log((1 - (betta * hh)) * ((1 - hh) * exp(C_ss)) ^ (-sig))

	Rb_ss = Delta * Rk_ss + ((1 - Delta) * R_ss)

	RbmR_ss = Rb_ss - R_ss

	Xi = exp(Rb_ss) - 1

	ib_ss = log(Xi + 1)

	rb_ss = log(Xi + 1)

	qn_ss = log(Xi / (exp(Rb_ss) - 1))

	qnbook_ss = qn_ss

	q_ss = qn_ss

	w_ss = log(exp(Pm_ss) * (1 - alfa) * exp(Y_ss) / exp(L_ss))

	Z_ss = log(exp(Pm_ss) * alfa * exp(Y_ss) / exp(K_ss))

	χ = exp(Pm_ss) * (1 - alfa) * exp(Y_ss) / exp(L_ss) / (1 / exp(varrho_ss) * exp(L_ss) ^ varphi)

	F_ss = log(exp(Y_ss) * exp(Pm_ss) / (1 - (betta * gam)))

	H_ss = log(exp(Y_ss) / (1 - (betta * gam)))

	infl_ss = 0

	inflstar_ss = 0

	ir_ss = R_ss

	iir_ss = ir_ss

	qn_rf_ss = log(Xi / (exp(ir_ss) - 1))

	B = exp(x_ss) * (1 - Psi) * exp(K_ss) / (1 - Sigma)

	Omega_ss = log((1 - θ) / (1 - θ - (θ * betta * RkmR_ss * (1 + (Delta * exp(x_ss))) * exp(ϕ_ss))))

	μ_s_ss = log(betta * exp(Omega_ss) * RkmR_ss)

	μ_b_ss = log(betta * exp(Omega_ss) * RbmR_ss)

	ν_ss = log(betta * exp(Omega_ss) * exp(R_ss))

	N_ss = log(ω * (exp(K_ss) + (exp(qn_ss) * B)) / (1 - (θ * (RkmR_ss * exp(ϕ_ss) + (RbmR_ss * exp(ϕ_ss) * exp(x_ss)) + exp(R_ss)))))

	Ne_ss = log(θ * (RkmR_ss * exp(ϕ_ss) + (RbmR_ss * exp(ϕ_ss) * exp(x_ss)) + exp(R_ss)) * exp(N_ss))

	qB_ss = log(exp(q_ss) * B)

	Kh_bar = exp(K_ss) * Psi - (κ_s * betta * (exp(Rk_ss) - exp(R_ss)))

	Bh_bar = B * Sigma - (κ_b * Delta * betta * (exp(Rk_ss) - exp(R_ss)))

	Kb_ss = log(exp(K_ss) - Kh_bar - (κ_s * betta * (exp(Rk_ss) - exp(R_ss))))

	Bb_ss = log(B - Bh_bar - (κ_b * Delta * betta * (exp(Rk_ss) - exp(R_ss))))

	Kh_ss = log(exp(K_ss) - exp(Kb_ss))

	Bh_ss = log(B - exp(Bb_ss))

	Dep_ss = log(exp(Kb_ss) + exp(Bb_ss) - exp(N_ss))

	Nbook_ss = N_ss

	phibook_ss = log(exp(Dep_ss) / exp(Nbook_ss))

	Kbook_ss = K_ss

	Keff_ss = K_ss

	prem_K_ss = log(exp(Rk_ss) / exp(R_ss))

	prem_B_ss = log(exp(Rb_ss) / exp(R_ss))

	prem_ib_ss = log(exp(ib_ss) / exp(iir_ss))

	inflf = 0

	Pmf = 0

	Df = 0

	coffispol = -1 / G_over_Y

	std_e_a = (σ_a ^ 2) ^ 0.5

	std_e_ksi = (σ_ksi ^ 2) ^ 0.5

	std_e_Ne = (σ_Ne ^ 2) ^ 0.5

	std_e_psi = (σ_psi ^ 2) ^ 0.5

	std_e_Gamma = (σ_Gamma ^ 2) ^ 0.5
end
