# Euro area model with bank capital and borrower default
# Source: Darracq Pariès, Kok Sørensen, and Rodríguez-Palenzuela (2011), Macroeconomic Propagation under Different Regulatory Regimes: Evidence from an Estimated DSGE Model for the Euro Area, International Journal of Central Banking 7(4)
# https://www.ijcb.org/journal/ijcb11q4a3.htm
# Implementation follows the Macroeconomic Model Data Base (MMB) version. The interest rate
# rule is the common MMB comparison rule (smoothing 0.87^3, inflation 1.93, output gap 0.28),
# not the rule from the paper.

@model EA_DKR11 begin
	interest[0] = log((1 + R[0]) / (1 + RSS)) * 4

	inflation[0] = log(1 + CPI[0]) + log(1 + CPI[-1]) + log(1 + CPI[-2]) + log(1 + CPI[-3])

	inflationq[0] = log(1 + CPI[0]) * 4

	outputgap[0] = log(YGAP[0])

	output[0] = log(Y[0] / YSS)

	fispol[0] = E_G[0]

	interest[0] = cofintintb1 * interest[-1] + (cofintinf0 * inflationq[0]) + (cofintinfb1 * inflationq[-1]) + (cofintinfb2 * inflationq[-2]) + (cofintinfb3 * inflationq[-3]) + (cofintout * outputgap[0])

	fispol[0] = coffispol / ZSS * (std_fiscal_ * fiscal_[x])

	WELFARE[0] = exp(EE_B[0]) * (X[0] ^ (1 - sig_c) / (1 - sig_c) - (LC_BAR * exp(-EE_L) * N_C_S[0] ^ (1 + sig_l_C) / (1 + sig_l_C)) - (LD_BAR * exp(-EE_L) * N_D_S[0] ^ (1 + sig_l_D) / (1 + sig_l_D))) + (betta * WELFARE[1])

	WELFARENR[0] = exp(EE_B[0]) * (XNR[0] ^ (1 - sig_c) / (1 - sig_c) - (LC_NR_BAR * exp(-EE_L) * N_C_NR[0] ^ (1 + sig_l_C_NR) / (1 + sig_l_C_NR)) - (LD_NR_BAR * exp(-EE_L) * N_D_NR[0] ^ (1 + sig_l_D_NR) / (1 + sig_l_D_NR))) + (betta_NR * WELFARENR[1])

	ATCU[0] = 1 / czcap * R_KSS * (exp(czcap * (TCU[0] - 1)) - 1)

	ATCU1[0] = R_KSS * exp(czcap * (TCU[0] - 1))

	SI[0] = ϕ_i / 2 * (I_C[0] / I_C[-1] * exp(-EE_Q[0]) - 1) ^ 2

	SI1[0] = ϕ_i * (I_C[0] / I_C[-1] * exp(-EE_Q[0]) - 1)

	ATCU_D[0] = 1 / czcap * R_KSS * (exp(czcap * (TCU_D[0] - 1)) - 1)

	ATCU1_D[0] = R_KSS * exp(czcap * (TCU_D[0] - 1))

	SI_D[0] = ϕ_i / 2 * (I_D[0] / I_D[-1] * exp(-EE_Q[0]) - 1) ^ 2

	SI1_D[0] = ϕ_i * (I_D[0] / I_D[-1] * exp(-EE_Q[0]) - 1)

	SI_H[0] = ϕ_i_h / 2 * (I_H[0] / I_H[-1] - 1) ^ 2

	SI1_H[0] = ϕ_i_h * (I_H[0] / I_H[-1] - 1)

	SI_H_NR[0] = ϕ_i_h / 2 * (I_H_NR[0] / I_H_NR[-1] - 1) ^ 2

	SI1_H_NR[0] = ϕ_i_h * (I_H_NR[0] / I_H_NR[-1] - 1)

	AP[0] = (1 + PI[0]) * (1 + PI[-1]) ^ (-γ_p) * (1 + PI_BAR) ^ (γ_p - 1)

	AP_D[0] = (1 + PI_D[0]) * (1 + PI_D[-1]) ^ (-γ_p_D) * (1 + PI_BAR) ^ (γ_p_D - 1)

	AW_C[0] = (1 + CPI[0]) * (1 + CPI[-1]) ^ (-γ_w_C) * (1 + PI_BAR) ^ (γ_w_C - 1)

	AW_D[0] = (1 + CPI[0]) * (1 + CPI[-1]) ^ (-γ_w_D) * (1 + PI_BAR) ^ (γ_w_D - 1)

	AW_C_NR[0] = (1 + CPI[0]) * (1 + CPI[-1]) ^ (-γ_w_C_NR) * (1 + PI_BAR) ^ (γ_w_C_NR - 1)

	AW_D_NR[0] = (1 + CPI[0]) * (1 + CPI[-1]) ^ (-γ_w_D_NR) * (1 + PI_BAR) ^ (γ_w_D_NR - 1)

	R_K[0] = ATCU1[0]

	MC[0] = R_K[0] ^ alph * W_C[0] ^ (1 - alph) / (alph ^ alph * (1 - alph) ^ (1 - alph)) * exp(-EE_A[0])

	MC_D[0] = ATCU1_D[0] ^ alph_D * W_D[0] ^ (1 - alph_D - alph_LAN) / (alph_D ^ alph_D * (1 - alph_D - alph_LAN) ^ (1 - alph_D - alph_LAN)) * (P_L[0] / alph_LAN) ^ alph_LAN * exp(-EE_A_D[0]) / T_D[0]

	X[0] = ((1 - (exp(EE_H[0]) * ω_D)) ^ (1 / hetha_D) * (C[0] - (h * C[-1])) ^ ((hetha_D - 1) / hetha_D) + ((exp(EE_H[0]) * ω_D) ^ (1 / hetha_D) * D[0] ^ ((hetha_D - 1) / hetha_D))) ^ (hetha_D / (hetha_D - 1))

	UCbis[0] = exp(EE_B[0]) * X[0] ^ (-sig_c)

	XNR[0] = ((1 - (exp(EE_H[0]) * ω_D)) ^ (1 / hetha_D) * (CNR[0] - (h_NR * CNR[-1])) ^ ((hetha_D - 1) / hetha_D) + ((exp(EE_H[0]) * ω_D) ^ (1 / hetha_D) * DNR[0] ^ ((hetha_D - 1) / hetha_D))) ^ (hetha_D / (hetha_D - 1))

	UCbisNR[0] = exp(EE_B[0]) * XNR[0] ^ (-sig_c)

	K[0] = K_C[0] + K_D[0]

	L[0] = L_C[0] + L_D[0]

	I[0] = I_C[0] + I_D[0]

	W[0] = (L_C[0] * W_C[0] + (L_D[0] * W_D[0])) / L[0]

	Z[0] = (TCU[0] * K_C[-1]) ^ alph * L_C[0] ^ (1 - alph) * exp(EE_A[0]) - ((ϕ_y - 1) * ZSS)

	Z_D[0] = ((TCU_D[0] * K_D[-1]) ^ alph_D * L_D[0] ^ (1 - alph_D - alph_LAN) * LAND ^ alph_LAN * exp(EE_A_D[0]) - ((ϕ_y_D - 1) * ZDSS)) / Dp_D[0]

	Y[0] = C_E[0] + (ω_NR * CNR[0]) + ((1 - ω_NR) * C[0]) + I[0] + (GSS * ZSS * exp(EE_G[0])) + (1 / czcap * R_KSS * (exp(czcap * (TCU[0] - 1)) - 1) * K_C[-1]) + (1 / czcap * R_KSS * (exp(czcap * (TCU_D[0] - 1)) - 1) * K_D[-1])

	-UC[0] + ((1 - (exp(EE_H[0]) * ω_D)) ^ (1 / hetha_D) * X[0] ^ (1 / hetha_D) * (C[0] - (h * C[-1])) ^ (-1 / hetha_D) * UCbis[0]) - (betta * h * (1 - (exp(EE_H[1]) * ω_D)) ^ (1 / hetha_D) * X[1] ^ (1 / hetha_D) * (C[1] - (h * C[0])) ^ (-1 / hetha_D) * UCbis[1])

	-UC_D[0] + ((exp(EE_H[0]) * ω_D) ^ (1 / hetha_D) * (D[0] / X[0]) ^ (-1 / hetha_D) * UCbis[0])

	-T_D[0] * UC[0] * Q_H[0] + UC_D[0] + (betta * (1 - τ_D) * UC[1] * T_D[1] * Q_H[1])

	-UC[0] + (UC[1] * betta * (1 + R_D[0]) / (1 + CPI[1]))

	Q_H[0] * (1 - SI_H[0] - (I_H[0] / I_H[-1] * SI1_H[0])) * exp(EE_IH[0]) + (betta * Q_H[1] * (T_D[1] / T_D[0]) * UC[1] / UC[0] * SI1_H[1] * (I_H[1] / I_H[0]) ^ 2 * exp(EE_IH[1])) - 1

	-D[0] + ((1 - τ_D) * D[-1]) + ((1 - SI_H[0]) * I_H[0] * exp(EE_IH[0]))

	Q_H_NR[0] * (1 - SI_H_NR[0] - (I_H_NR[0] / I_H_NR[-1] * SI1_H_NR[0])) * exp(EE_IH[0]) + (betta_NR * Q_H_NR[1] * (T_D[1] / T_D[0]) * UCNR[1] / UCNR[0] * SI1_H_NR[1] * (I_H_NR[1] / I_H_NR[0]) ^ 2 * exp(EE_IH[1])) - 1

	-DNR[0] + ((1 - τ_D) * DNR[-1]) + ((1 - SI_H_NR[0]) * I_H_NR[0] * exp(EE_IH[0]))

	H_OMEG_HH[0] = -(normcdf((log(OMEG_HH[0]) - (0.5 * σ_HH ^ 2 * exp(EE_SIG_HH[-1] * 2))) / (σ_HH * exp(EE_SIG_HH[-1]))) + (OMEG_HH[0] * (1 - normcdf((log(OMEG_HH[0]) + (0.5 * σ_HH ^ 2 * exp(EE_SIG_HH[-1] * 2))) / (σ_HH * exp(EE_SIG_HH[-1]))))))

	G_OMEG_HH[0] = (1 - μ_HH) * normcdf((log(OMEG_HH[0]) - (0.5 * σ_HH ^ 2 * exp(EE_SIG_HH[-1] * 2))) / (σ_HH * exp(EE_SIG_HH[-1]))) + (OMEG_HH[0] * (1 - normcdf((log(OMEG_HH[0]) + (0.5 * σ_HH ^ 2 * exp(EE_SIG_HH[-1] * 2))) / (σ_HH * exp(EE_SIG_HH[-1])))))

	EFP_OMEG_HH[0] = (1 - normcdf((log(OMEG_HH[0]) + (0.5 * σ_HH ^ 2 * exp(EE_SIG_HH[-1] * 2))) / (σ_HH * exp(EE_SIG_HH[-1])))) / (1 - normcdf((log(OMEG_HH[0]) + (0.5 * σ_HH ^ 2 * exp(EE_SIG_HH[-1] * 2))) / (σ_HH * exp(EE_SIG_HH[-1]))) - (μ_HH * OMEG_HH[0] * (1 / (OMEG_HH[0] * (σ_HH * exp(EE_SIG_HH[-1])) * sqrt(2 * 3.141592653589793))) * exp(-(log(OMEG_HH[0]) + (0.5 * σ_HH ^ 2 * exp(EE_SIG_HH[-1] * 2))) ^ 2 / (2 * (σ_HH ^ 2 * exp(EE_SIG_HH[-1] * 2))))))

	PSI[0] = EFP_OMEG_HH[0]

	(1 - μ_HH) * normcdf((log(OMEG_HH[0]) - (0.5 * σ_HH ^ 2 * exp(EE_SIG_HH[-1] * 2))) / (σ_HH * exp(EE_SIG_HH[-1]))) + (OMEG_HH[0] * (1 - normcdf((log(OMEG_HH[0]) + (0.5 * σ_HH ^ 2 * exp(EE_SIG_HH[-1] * 2))) / (σ_HH * exp(EE_SIG_HH[-1]))))) = Debt[-1] * (1 + R_L[-1]) / (1 + CPI[0]) / exp(EE_LTV[-1]) / (1 - χ_NR) / (1 - τ_D) / (Q_H_NR[0] * T_D[0] * DNR[-1])

	-CNR[0] - (Q_H_NR[0] * T_D[0] * (DNR[0] - ((1 - τ_D) * DNR[-1]))) + (H_OMEG_HH[0] * exp(EE_LTV[-1]) * (1 - χ_NR) * (1 - τ_D) * (Q_H_NR[0] * T_D[0] * DNR[-1])) + Debt[0] + (N_C_NR[0] ^ (1 + sig_l_C_NR) * exp(-EE_L) * LC_NR_BAR / UCNR[0]) + (N_D_NR[0] ^ (1 + sig_l_D_NR) * exp(-EE_L) * LD_NR_BAR / UCNR[0]) - (NCSS ^ (1 + sig_l_C_NR) * LC_NR_BAR / UCNRSS) - (NDSS ^ (1 + sig_l_D_NR) * LD_NR_BAR / UCNRSS) + WSS + TRSS

	-UCNR[0] + ((1 - (exp(EE_H[0]) * ω_D)) ^ (1 / hetha_D) * XNR[0] ^ (1 / hetha_D) * (CNR[0] - (h_NR * CNR[-1])) ^ (-1 / hetha_D) * UCbisNR[0]) - (betta_NR * h_NR * (1 - (exp(EE_H[1]) * ω_D)) ^ (1 / hetha_D) * XNR[1] ^ (1 / hetha_D) * (CNR[1] - (h_NR * CNR[0])) ^ (-1 / hetha_D) * UCbisNR[1])

	-UC_DNR[0] + ((exp(EE_H[0]) * ω_D) ^ (1 / hetha_D) * (DNR[0] / XNR[0]) ^ (-1 / hetha_D) * UCbisNR[0])

	1 - (betta_NR * PSI[1] * UCNR[1] / UCNR[0] * (1 + R_L[0]) / (1 + CPI[1]))

	-T_D[0] * Q_H_NR[0] + (UC_DNR[0] / UCNR[0]) + (betta_NR * (1 - τ_D) * UCNR[1] / UCNR[0] * T_D[1] * Q_H_NR[1]) + (betta_NR * (1 - τ_D) * UCNR[1] / UCNR[0] * T_D[1] * Q_H_NR[1] * exp(EE_LTV[0]) * (1 - χ_NR) * (H_OMEG_HH[1] + (G_OMEG_HH[1] * EFP_OMEG_HH[1])))

	R_LL[0] = (1 + R_L[-1]) * OMEG_HH[0] / G_OMEG_HH[0] - 1

	H_OMEG[0] = -(normcdf((log(OMEG[0]) - (0.5 * σ ^ 2 * exp(EE_SIG[-1] * 2))) / (σ * exp(EE_SIG[-1]))) + (OMEG[0] * exp(0 * EE_LTV_E[-1]) * (1 - normcdf((log(OMEG[0]) + (0.5 * σ ^ 2 * exp(EE_SIG[-1] * 2))) / (σ * exp(EE_SIG[-1]))))))

	G_OMEG[0] = (1 - μ_NFC) * normcdf((log(OMEG[0]) - (0.5 * σ ^ 2 * exp(EE_SIG[-1] * 2))) / (σ * exp(EE_SIG[-1]))) + (OMEG[0] * exp(0 * EE_LTV_E[-1]) * (1 - normcdf((log(OMEG[0]) + (0.5 * σ ^ 2 * exp(EE_SIG[-1] * 2))) / (σ * exp(EE_SIG[-1])))))

	EFP_OMEG[0] = ((1 - normcdf((log(OMEG[0]) + (0.5 * σ ^ 2 * exp(EE_SIG[-1] * 2))) / (σ * exp(EE_SIG[-1])))) * exp(0 * EE_LTV_E[-1]) + ((exp(0 * EE_LTV_E[-1]) - 1) * (OMEG[0] * (1 / (OMEG[0] * (σ * exp(EE_SIG[-1])) * sqrt(2 * 3.141592653589793))) * exp(-(log(OMEG[0]) + (0.5 * σ ^ 2 * exp(EE_SIG[-1] * 2))) ^ 2 / (2 * (σ ^ 2 * exp(EE_SIG[-1] * 2))))))) / (1 - normcdf((log(OMEG[0]) + (0.5 * σ ^ 2 * exp(EE_SIG[-1] * 2))) / (σ * exp(EE_SIG[-1]))) - (μ_NFC * OMEG[0] * (1 / (OMEG[0] * (σ * exp(EE_SIG[-1])) * sqrt(2 * 3.141592653589793))) * exp(-(log(OMEG[0]) + (0.5 * σ ^ 2 * exp(EE_SIG[-1] * 2))) ^ 2 / (2 * (σ ^ 2 * exp(EE_SIG[-1] * 2))))))

	PSI_E[0] = EFP_OMEG[0]

	(1 - μ_NFC) * normcdf((log(OMEG[0]) - (0.5 * σ ^ 2 * exp(EE_SIG[-1] * 2))) / (σ * exp(EE_SIG[-1]))) + (OMEG[0] * exp(0 * EE_LTV_E[-1]) * (1 - normcdf((log(OMEG[0]) + (0.5 * σ ^ 2 * exp(EE_SIG[-1] * 2))) / (σ * exp(EE_SIG[-1]))))) = Debt_E[-1] * (1 + R_L_E[-1]) / (1 + CPI[0]) / exp(EE_LTV_E[-1]) / (1 - χ_NR_E) / (1 - τ) / (Q[0] * K_C[-1] + (Q_D[0] * K_D[-1]))

	-C_E[0] - (Q[0] * (K_C[0] - ((1 - τ) * K_C[-1])) * exp(-0 * EE_Q[0])) - (Q_D[0] * (K_D[0] - ((1 - τ) * K_D[-1])) * exp(-0 * EE_Q[0])) - (1 / czcap * R_KSS * (exp(czcap * (TCU[0] - 1)) - 1) * K_C[-1]) - (1 / czcap * R_KSS * (exp(czcap * (TCU_D[0] - 1)) - 1) * K_D[-1]) + Debt_E[0] + (MC[0] * Z[0]) + (MC_D[0] * Z_D[0]) - (W_C[0] * L_C[0]) - (W_D[0] * L_D[0]) + TRESS - ((normcdf((log(OMEG[0]) - (0.5 * σ ^ 2 * exp(EE_SIG[-1] * 2))) / (σ * exp(EE_SIG[-1]))) + (OMEG[0] * exp(0 * EE_LTV_E[-1]) * (1 - normcdf((log(OMEG[0]) + (0.5 * σ ^ 2 * exp(EE_SIG[-1] * 2))) / (σ * exp(EE_SIG[-1])))))) * exp(EE_LTV_E[-1]) * (1 - χ_NR_E) * (1 - τ) * (Q[0] * K_C[-1] + (Q_D[0] * K_D[-1])))

	UCbis_E[0] = exp(EE_B[0]) * (C_E[0] - (h_E * C_E[-1])) ^ (-sig_c_E)

	-UC_E[0] + UCbis_E[0] - (betta_NR_E * h_E * UCbis_E[1])

	1 - (betta_NR_E * PSI_E[1] * UC_E[1] / UC_E[0] * (1 + R_L_E[0]) / (1 + CPI[1]))

	-Q[0] + (betta_NR_E * UC_E[1] / UC_E[0] * (Q[1] * (1 - τ) + (TCU[1] * ATCU1[1]) - ATCU[1])) + (betta_NR_E * UC_E[1] / UC_E[0] * (1 - τ) * exp(EE_LTV_E[0]) * (1 - χ_NR_E) * Q[1] * (H_OMEG[1] + (G_OMEG[1] * EFP_OMEG[1])))

	-Q_D[0] + (betta_NR_E * UC_E[1] / UC_E[0] * (Q_D[1] * (1 - τ) + (TCU_D[1] * ATCU1_D[1]) - ATCU_D[1])) + (betta_NR_E * UC_E[1] / UC_E[0] * (1 - τ) * exp(EE_LTV_E[0]) * (1 - χ_NR_E) * Q_D[1] * (H_OMEG[1] + (G_OMEG[1] * EFP_OMEG[1])))

	R_LL_E[0] = (1 + R_L_E[-1]) * OMEG[0] / G_OMEG[0] - 1

	Q[0] * (1 - SI[0] - (I_C[0] / I_C[-1] * exp(-EE_Q[0]) * SI1[0])) * exp(EE_I[0]) + (betta * Q[1] * UC[1] / UC[0] * SI1[1] * (I_C[1] / I_C[0] * exp(-EE_Q[1])) ^ 2 * exp(EE_I[1])) - exp(-0 * EE_Q[0])

	Q_D[0] * (1 - SI_D[0] - (I_D[0] / I_D[-1] * exp(-EE_Q[0]) * SI1_D[0])) * exp(EE_I[0]) + (betta * Q_D[1] * UC[1] / UC[0] * SI1_D[1] * (I_D[1] / I_D[0] * exp(-EE_Q[1])) ^ 2 * exp(EE_I[1])) - exp(-0 * EE_Q[0])

	-K_C[0] + ((1 - τ) * K_C[-1]) + ((1 - SI[0]) * I_C[0] * exp(EE_I[0]))

	-K_D[0] + ((1 - τ) * K_D[-1]) + ((1 - SI_D[0]) * I_D[0] * exp(EE_I[0]))

	-L_C[0] * W_C[0] + ((1 - alph) / alph * (ATCU1[0] * TCU[0] * K_C[-1]))

	-L_D[0] * W_D[0] + ((1 - alph_D - alph_LAN) / alph_D * (ATCU1_D[0] * TCU_D[0] * K_D[-1]))

	-Z[0] + (Dp[0] * Y[0])

	-Z_D[0] + ((1 - ω_NR) * I_H[0]) + (ω_NR * I_H_NR[0]) + (GDSS * ZDSS * exp(EE_G[0]))

	-P_L[0] + (alph_LAN * T_D[0] * Z_D[0] / LAND)

	W_C[0] = W_C_S[0] ^ (1 - ω_NR) * W_C_NR[0] ^ ω_NR / (ω_NR ^ ω_NR * (1 - ω_NR) ^ (1 - ω_NR))

	W_D[0] = W_D_S[0] ^ (1 - ω_NR) * W_D_NR[0] ^ ω_NR / (ω_NR ^ ω_NR * (1 - ω_NR) ^ (1 - ω_NR))

	-L_C[0] + (ω_NR ^ ω_NR * (1 - ω_NR) ^ (1 - ω_NR) * (N_C_S[0] / Dw_C[0]) ^ (1 - ω_NR) * (N_C_NR[0] / Dw_C_NR[0]) ^ ω_NR)

	-L_D[0] + (ω_NR ^ ω_NR * (1 - ω_NR) ^ (1 - ω_NR) * (N_D_S[0] / Dw_D[0]) ^ (1 - ω_NR) * (N_D_NR[0] / Dw_D_NR[0]) ^ ω_NR)

	-(N_C_S[0] / Dw_C[0]) * W_C_S[0] + (N_C_NR[0] / Dw_C_NR[0] * W_C_NR[0])

	-(N_D_S[0] / Dw_C_NR[0]) * W_D_S[0] + (N_D_NR[0] / Dw_D_NR[0] * W_D_NR[0])

	-W_C_S[0] ^ (1 / (1 - muw_C)) + ((1 - ξ_w_C) * (muw_C * (1 - subvw) * ZW1_C[0] / ZW2_C[0]) ^ (-1 / (muw_C - 1))) + (ξ_w_C * W_C_S[-1] ^ (1 / (1 - muw_C)) * AW_C[0] ^ (-1 / (1 - muw_C)))

	-ZW1_C[0] + (exp(EE_B[0]) * exp(-EE_L) * LC_BAR * N_C_S[0] ^ (1 + sig_l_C) * W_C_S[0] ^ (muw_C / (muw_C - 1))) + (betta * ξ_w_C * AW_C[1] ^ (muw_C / (muw_C - 1)) * ZW1_C[1])

	-ZW2_C[0] + ((1 - tauwSS) * exp(EE_W[0]) * UC[0] * N_C_S[0] * W_C_S[0] ^ (muw_C / (muw_C - 1))) + (betta * ξ_w_C * AW_C[1] ^ (1 / (muw_C - 1)) * ZW2_C[1])

	-Dw_C[0] + ((1 - ξ_w_C) * W_C_S[0] ^ (muw_C / (muw_C - 1)) * (muw_C * (1 - subvw) * ZW1_C[0] / ZW2_C[0]) ^ (-muw_C / (muw_C - 1))) + (ξ_w_C * Dw_C[-1] * (W_C_S[0] / W_C_S[-1]) ^ (muw_C / (muw_C - 1)) * AW_C[0] ^ (muw_C / (muw_C - 1)))

	-W_C_NR[0] ^ (1 / (1 - muw_C)) + ((1 - ξ_w_C_NR) * (muw_C * (1 - subvw) * ZWNR1_C[0] / ZWNR2_C[0]) ^ (-1 / (muw_C - 1))) + (ξ_w_C_NR * W_C_NR[-1] ^ (1 / (1 - muw_C)) * AW_C_NR[0] ^ (-1 / (1 - muw_C)))

	-ZWNR1_C[0] + (exp(EE_B[0]) * exp(-EE_L) * LC_NR_BAR * N_C_NR[0] ^ (1 + sig_l_C_NR) * W_C_NR[0] ^ (muw_C / (muw_C - 1))) + (betta_NR * ξ_w_C_NR * AW_C_NR[1] ^ (muw_C / (muw_C - 1)) * ZWNR1_C[1])

	-ZWNR2_C[0] + ((1 - tauwSS) * exp(EE_W[0]) * UCNR[0] * N_C_NR[0] * W_C_NR[0] ^ (muw_C / (muw_C - 1))) + (betta_NR * ξ_w_C_NR * AW_C_NR[1] ^ (1 / (muw_C - 1)) * ZWNR2_C[1])

	-Dw_C_NR[0] + ((1 - ξ_w_C_NR) * W_C_NR[0] ^ (muw_C / (muw_C - 1)) * (muw_C * (1 - subvw) * ZWNR1_C[0] / ZWNR2_C[0]) ^ (-muw_C / (muw_C - 1))) + (ξ_w_C_NR * Dw_C_NR[-1] * (W_C_NR[0] / W_C_NR[-1]) ^ (muw_C / (muw_C - 1)) * AW_C_NR[0] ^ (muw_C / (muw_C - 1)))

	-W_D_S[0] ^ (1 / (1 - muw_D)) + ((1 - ξ_w_D) * (muw_D * (1 - subvw) * ZW1_D[0] / ZW2_D[0]) ^ (-1 / (muw_D - 1))) + (ξ_w_D * W_D_S[-1] ^ (1 / (1 - muw_D)) * AW_D[0] ^ (-1 / (1 - muw_D)))

	-ZW1_D[0] + (exp(EE_B[0]) * exp(-EE_L) * LD_BAR * N_D_S[0] ^ (1 + sig_l_D) * W_D_S[0] ^ (muw_D / (muw_D - 1))) + (betta * ξ_w_D * AW_D[1] ^ (muw_D / (muw_D - 1)) * ZW1_D[1])

	-ZW2_D[0] + ((1 - tauwSS) * exp(EE_W[0]) * UC[0] * N_D_S[0] * W_D_S[0] ^ (muw_D / (muw_D - 1))) + (betta * ξ_w_D * AW_D[1] ^ (1 / (muw_D - 1)) * ZW2_D[1])

	-Dw_D[0] + ((1 - ξ_w_D) * W_D_S[0] ^ (muw_D / (muw_D - 1)) * (muw_D * (1 - subvw) * ZW1_D[0] / ZW2_D[0]) ^ (-muw_D / (muw_D - 1))) + (ξ_w_D * Dw_D[-1] * (W_D_S[0] / W_D_S[-1]) ^ (muw_D / (muw_D - 1)) * AW_D[0] ^ (muw_D / (muw_D - 1)))

	-W_D_NR[0] ^ (1 / (1 - muw_D)) + ((1 - ξ_w_D_NR) * (muw_D * (1 - subvw) * ZWNR1_D[0] / ZWNR2_D[0]) ^ (-1 / (muw_D - 1))) + (ξ_w_D_NR * W_D_NR[-1] ^ (1 / (1 - muw_D)) * AW_D_NR[0] ^ (-1 / (1 - muw_D)))

	-ZWNR1_D[0] + (exp(EE_B[0]) * exp(-EE_L) * LD_NR_BAR * N_D_NR[0] ^ (1 + sig_l_D_NR) * W_D_NR[0] ^ (muw_D / (muw_D - 1))) + (betta_NR * ξ_w_D_NR * AW_D_NR[1] ^ (muw_D / (muw_D - 1)) * ZWNR1_D[1])

	-ZWNR2_D[0] + ((1 - tauwSS) * exp(EE_W[0]) * UCNR[0] * N_D_NR[0] * W_D_NR[0] ^ (muw_D / (muw_D - 1))) + (betta_NR * ξ_w_D_NR * AW_D_NR[1] ^ (1 / (muw_D - 1)) * ZWNR2_D[1])

	-Dw_D_NR[0] + ((1 - ξ_w_D_NR) * W_D_NR[0] ^ (muw_D / (muw_D - 1)) * (muw_D * (1 - subvw) * ZWNR1_D[0] / ZWNR2_D[0]) ^ (-muw_D / (muw_D - 1))) + (ξ_w_D_NR * Dw_D_NR[-1] * (W_D_NR[0] / W_D_NR[-1]) ^ (muw_D / (muw_D - 1)) * AW_D_NR[0] ^ (muw_D / (muw_D - 1)))

	-Dp_D[0] + ((1 - ξ_p_D) * (μ_D * (1 - subv_D) * ZP1_D[0] / ZP2_D[0]) ^ (-μ_D / (μ_D - 1))) + (ξ_p_D * Dp_D[-1] * AP_D[0] ^ (μ_D / (μ_D - 1)))

	-(μ_D * (1 - subv_D) * ZP1_D[0] / ZP2_D[0]) ^ (1 / (1 - μ_D)) * (1 - ξ_p_D) + 1 - (ξ_p_D * AP_D[0] ^ (1 / (μ_D - 1)))

	-ZP1_D[0] + (UC[0] * MC_D[0] * Z_D[0] * T_D[0]) + (betta * ξ_p_D * AP_D[1] ^ (μ_D / (μ_D - 1)) * ZP1_D[1])

	-ZP2_D[0] + ((1 - tauSS) * exp(EE_P_D[0]) * UC[0] * Z_D[0] * T_D[0]) + (betta * ξ_p_D * AP_D[1] ^ (1 / (μ_D - 1)) * ZP2_D[1])

	-Dp[0] + ((1 - ξ_p) * (μ * (1 - subv) * ZP1[0] / ZP2[0]) ^ (-μ / (μ - 1))) + (ξ_p * Dp[-1] * AP[0] ^ (μ / (μ - 1)))

	-(μ * (1 - subv) * ZP1[0] / ZP2[0]) ^ (1 / (1 - μ)) * (1 - ξ_p) + 1 - (ξ_p * AP[0] ^ (1 / (μ - 1)))

	-ZP1[0] + (UC[0] * MC[0] * Y[0]) + (betta * ξ_p * AP[1] ^ (μ / (μ - 1)) * ZP1[1])

	-ZP2[0] + ((1 - tauSS) * exp(EE_P[0]) * UC[0] * Y[0]) + (betta * ξ_p * AP[1] ^ (1 / (μ - 1)) * ZP2[1])

	-CPI[0] + PI[0]

	-T_D[0] + (T_D[-1] * (1 + PI_D[0]) / (1 + CPI[0]))

	(1 + PI[0]) * Bankcap[0] = exp(-EE_Bankcap[0]) * (1 - τ_B) * Bankcap[-1] + (ω_B * Profit_B[-1])

	Profit_B[0] = R_L[0] * ω_NR * Debt[0] + (R_L_E[0] * Debt_E[0]) - (R_D[0] * Depo[0]) - (κ_b / 2 * (Bankcap[0] / Debt_TOT_W[0] - ν_b) ^ 2)

	Debt_TOT[0] = ω_NR * Debt[0] * Dp_R_L[0] + (Debt_E[0] * Dp_R_L_E[0])

	Debt_TOT_W[0] = bw * ω_NR * Debt[0] * Dp_R_L[0] + (Debt_E[0] * Dp_R_L_E[0])

	Depo[0] * Dp_R_D[0] + Bankcap[0] = ω_NR * Debt[0] * Dp_R_L[0] + (Debt_E[0] * Dp_R_L_E[0])

	RB_D[0] = R[0]

	RB_L[0] = R[0] - (bw * κ_b * (Bankcap[0] / Debt_TOT_W[0] - ν_b) * (Bankcap[0] / Debt_TOT_W[0]) ^ 2)

	RB_L_E[0] = R[0] - (κ_b * (Bankcap[0] / Debt_TOT_W[0] - ν_b) * (Bankcap[0] / Debt_TOT_W[0]) ^ 2)

	LEV[0] = Debt_TOT[0] / Bankcap[0]

	SB_L[0] = RB_L[0] - R[0]

	SB_L_E[0] = RB_L_E[0] - R[0]

	AR_D[0] = R_D[0] / R_D[-1]

	-Dp_R_D[0] + ((1 - ξ_R_D) * (μ_R_D * (1 - subv_R_D) * Z1_R_D[0] / Z2_R_D[0]) ^ (-μ_R_D / (μ_R_D - 1))) + (ξ_R_D * Dp_R_D[-1] * AR_D[0] ^ (μ_R_D / (μ_R_D - 1)))

	-(μ_R_D * (1 - subv_R_D) * Z1_R_D[0] / Z2_R_D[0]) ^ (1 / (1 - μ_R_D)) * (1 - ξ_R_D) + 1 - (ξ_R_D * AR_D[0] ^ (1 / (μ_R_D - 1)))

	-Z1_R_D[0] + (RB_D[0] / R_D[0] * UC[0] * Depo[0]) + (betta * ξ_R_D * AR_D[1] ^ (μ_R_D / (μ_R_D - 1)) * Z1_R_D[1])

	-Z2_R_D[0] + (exp(EE_R_D[0]) * UC[0] * Depo[0]) + (betta * ξ_R_D * AR_D[1] ^ (μ_R_D / (μ_R_D - 1) - 1) * Z2_R_D[1])

	AR_L[0] = R_L[0] / R_L[-1]

	-Dp_R_L[0] + ((1 - ξ_R_L) * (μ_R_L * (1 - subv_R_L) * Z1_R_L[0] / Z2_R_L[0]) ^ (-μ_R_L / (μ_R_L - 1))) + (ξ_R_L * Dp_R_L[-1] * AR_L[0] ^ (μ_R_L / (μ_R_L - 1)))

	-(μ_R_L * (1 - subv_R_L) * Z1_R_L[0] / Z2_R_L[0]) ^ (1 / (1 - μ_R_L)) * (1 - ξ_R_L) + 1 - (ξ_R_L * AR_L[0] ^ (1 / (μ_R_L - 1)))

	-Z1_R_L[0] + (RB_L[0] / R_L[0] * UC[0] * Debt[0]) + (betta * ξ_R_L * AR_L[1] ^ (μ_R_L / (μ_R_L - 1)) * Z1_R_L[1])

	-Z2_R_L[0] + (exp(EE_R_L[0]) * UC[0] * Debt[0]) + (betta * ξ_R_L * AR_L[1] ^ (μ_R_L / (μ_R_L - 1) - 1) * Z2_R_L[1])

	AR_L_E[0] = R_L_E[0] / R_L_E[-1]

	-Dp_R_L_E[0] + ((1 - ξ_R_L_E) * (μ_R_L_E * (1 - subv_R_L_E) * Z1_R_L_E[0] / Z2_R_L_E[0]) ^ (-μ_R_L_E / (μ_R_L_E - 1))) + (ξ_R_L_E * Dp_R_L_E[-1] * AR_L_E[0] ^ (μ_R_L_E / (μ_R_L_E - 1)))

	-(μ_R_L_E * (1 - subv_R_L_E) * Z1_R_L_E[0] / Z2_R_L_E[0]) ^ (1 / (1 - μ_R_L_E)) * (1 - ξ_R_L_E) + 1 - (ξ_R_L_E * AR_L_E[0] ^ (1 / (μ_R_L_E - 1)))

	-Z1_R_L_E[0] + (RB_L_E[0] / R_L_E[0] * UC[0] * Debt_E[0]) + (betta * ξ_R_L_E * AR_L_E[1] ^ (μ_R_L_E / (μ_R_L_E - 1)) * Z1_R_L_E[1])

	-Z2_R_L_E[0] + (exp(EE_R_L_E[0]) * UC[0] * Debt_E[0]) + (betta * ξ_R_L_E * AR_L_E[1] ^ (μ_R_L_E / (μ_R_L_E - 1) - 1) * Z2_R_L_E[1])

	AR_L_E_R[0] = R_L_E_R[0] / R_L_E_R[-1]

	-(μ_R_L_E * (1 - subv_R_L_E) * Z1_R_L_E_R[0] / Z2_R_L_E_R[0]) ^ (1 / (1 - μ_R_L_E)) * (1 - ξ_R_L_E) + 1 - (ξ_R_L_E * AR_L_E_R[0] ^ (1 / (μ_R_L_E - 1)))

	-Z1_R_L_E_R[0] + (R[0] / R_L_E_R[0] * UC[0] * Debt_E[0]) + (betta * ξ_R_L_E * AR_L_E_R[1] ^ (μ_R_L_E / (μ_R_L_E - 1)) * Z1_R_L_E_R[1])

	-Z2_R_L_E_R[0] + (exp(0 * EE_R_L_E[0]) * UC[0] * Debt_E[0]) + (betta * ξ_R_L_E * AR_L_E_R[1] ^ (μ_R_L_E / (μ_R_L_E - 1) - 1) * Z2_R_L_E_R[1])

	AR_L_E_R_MU[0] = R_L_E_R_MU[0] / R_L_E_R_MU[-1]

	-(μ_R_L_E * (1 - subv_R_L_E) * Z1_R_L_E_R_MU[0] / Z2_R_L_E_R_MU[0]) ^ (1 / (1 - μ_R_L_E)) * (1 - ξ_R_L_E) + 1 - (ξ_R_L_E * AR_L_E_R_MU[0] ^ (1 / (μ_R_L_E - 1)))

	-Z1_R_L_E_R_MU[0] + (R[0] / R_L_E_R_MU[0] * UC[0] * Debt_E[0]) + (betta * ξ_R_L_E * AR_L_E_R_MU[1] ^ (μ_R_L_E / (μ_R_L_E - 1)) * Z1_R_L_E_R_MU[1])

	-Z2_R_L_E_R_MU[0] + (exp(EE_R_L_E[0]) * UC[0] * Debt_E[0]) + (betta * ξ_R_L_E * AR_L_E_R_MU[1] ^ (μ_R_L_E / (μ_R_L_E - 1) - 1) * Z2_R_L_E_R_MU[1])

	E_F[0] = 0.5 * E_F[-1] + (0.5 * E_F[1]) + ((1 - xie) * (1 - (betta * xie)) / xie * (100 * log(L[0] / LSS) - E_F[0]))

	YGAPobs[0] = 100 * log(YGAP[0])

	Robs[0] = 100 * ((1 + R[0]) / (1 + RSS) - 1)

	Yobs[0] = 100 * log(Y[0] / YSS)

	Zobs[0] = 100 * (ZSS / (ZSS + (ZDSS * TDSS)) * log(Z[0] / ZSS) + (ZDSS * TDSS / (ZSS + (ZDSS * TDSS)) * log(Z_D[0] / ZDSS)))

	Z_Dobs[0] = 100 * log(Z_D[0] / ZDSS)

	Cobs[0] = 100 * log((ω_NR * CNR[0] + ((1 - ω_NR) * C[0])) / CSS)

	Iobs[0] = 100 * log(I[0] / ISS)

	Lobs[0] = 100 * log(L[0] / LSS)

	Wobs[0] = 100 * log(W[0] / WSS)

	CPIobs[0] = 100 * CPI[0]

	PIobs[0] = 100 * PI[0]

	PI_Dobs[0] = 100 * PI_D[0]

	PIgdpobs[0] = PIobs[0]

	T_Dobs[0] = 100 * log(T_D[0] / TDSS)

	dDebtobs[0] = 100 * log(Debt[0] / Debt[-1])

	Debtobs[0] = 100 * log(Debt[0] / DebtSS)

	CRobs[0] = 100 * log(C[0] / CSS)

	CNRobs[0] = 100 * log(CNR[0] / CSS)

	DRobs[0] = 100 * log(D[0] / DSS)

	DNRobs[0] = 100 * log(DNR[0] / DNRSS)

	L_Cobs[0] = 100 * log(L_C[0] / LCSS)

	L_Dobs[0] = 100 * log(L_D[0] / (1 - LCSS))

	W_Cobs[0] = 100 * log(W_C[0] / WSS)

	W_Dobs[0] = 100 * log(W_D[0] / WSS)

	R_LLobs[0] = 100 * ((1 + R_LL[0]) / (1 + RLLSS) - 1)

	R_LL_Eobs[0] = 100 * ((1 + R_LL_E[0]) / (1 + RLLESS) - 1)

	R_Lobs[0] = 100 * ((1 + R_L[0]) / (1 + RLSS) - 1)

	R_Dobs[0] = 100 * ((1 + R_D[0]) / (1 + RDSS) - 1)

	RB_Lobs[0] = 100 * ((1 + RB_L[0]) / (1 + RBLSS) - 1)

	RB_L_Eobs[0] = 100 * ((1 + RB_L_E[0]) / (1 + RBLESS) - 1)

	R_L_Eobs[0] = 100 * ((1 + R_L_E[0]) / (1 + RLESS) - 1)

	RB_Dobs[0] = 100 * ((1 + RB_D[0]) / (1 + RBDSS) - 1)

	Debt_Eobs[0] = 100 * log(Debt_E[0] / DebtESS)

	Debt_TOTobs[0] = 100 * log(Debt_TOT[0] / DebtTOTSS)

	Depoobs[0] = 100 * log(Depo[0] / DepoSS)

	Bankcapobs[0] = 100 * log(Bankcap[0] / BankcapSS)

	LEVobs[0] = 100 * log(LEV[0] / DebtTOTSS * BankcapSS)

	SB_Lobs[0] = 100 * (RB_L[0] - R[0] - (RBLSS - RSS))

	S_Dobs[0] = 100 * (R_D[0] - R[0] - (RDSS - RSS))

	S_Lobs[0] = 100 * (R_L[0] - R[0] - (RLSS - RSS))

	S_LLobs[0] = 100 * (R_LL[0] - R_L[-1] - (RLLSS - RLSS))

	S_L_E_Robs[0] = 100 * (R_L_E_R[0] - R[0] - (RLESS - RSS))

	S_L_E_R_MUobs[0] = 100 * (R_L_E_R_MU[0] - R_L_E_R[0] - (RLESS - RLESS))

	S_L_Eobs[0] = 100 * (R_L_E[0] - R_L_E_R_MU[0] - (RLESS - RLESS))

	S_LL_Eobs[0] = 100 * (R_LL_E[0] - R_L_E[-1] - (RLLESS - RLESS))

	PD_HHobs[0] = 100 * (normcdf((log(OMEG_HH[0]) + (0.5 * σ_HH ^ 2 * exp(EE_SIG_HH[-1] * 2))) / (σ_HH * exp(EE_SIG_HH[-1]))) - normcdf((log(OMEGHHSS) + (0.5 * σ_HH ^ 2)) / σ_HH))

	PD_Eobs[0] = 100 * (normcdf((log(OMEG[0]) + (0.5 * σ ^ 2 * exp(EE_SIG[-1] * 2))) / (σ * exp(EE_SIG[-1]))) - normcdf((log(OMEGSS) + (0.5 * σ ^ 2)) / σ))

	EE_A[0] = ρ_a * EE_A[-1] + (std_E_A * E_A[x])

	EE_A_D[0] = ρ_a_D * EE_A_D[-1] + (std_E_A * E_A[x]) + (std_E_A_D * E_A_D[x])

	EE_B[0] = ρ_b * EE_B[-1] + (std_E_B * E_B[x])

	EE_G[0] = ρ_g * EE_G[-1] + E_G[0]

	EE_I[0] = ρ_i * EE_I[-1]

	EE_P[0] = 0 * EE_P[-1] - (std_E_P * E_P[x] / ((1 - ξ_p) * (1 - (betta * ξ_p)) / ξ_p))

	EE_P_D[0] = 0 * EE_P_D[-1] - (0 * (std_E_P * E_P[x]) / ((1 - ξ_p_D) * (1 - (betta * ξ_p_D)) / ξ_p_D))

	EE_Q[0] = ρ_i * EE_Q[-1] + (std_E_I * E_I[x] / 10) + (corIC * EE_B[0])

	EE_W[0] = ρ_l * EE_W[-1] + (std_E_W * E_W[x] / (1 / (1 + betta) * (1 - (betta * ξ_w_C)) * (1 - ξ_w_C) / ξ_w_C))

	EE_LTV[0] = ρ_LTV * EE_LTV[-1]

	EE_H[0] = ρ_H * EE_H[-1] + (std_E_H * E_H[x]) + (corHC * (std_E_B * E_B[x]) / 100)

	EE_R[0] = 0 * EE_R[-1] + (std_E_R * E_R[x])

	EE_R_D[0] = ρ_R_D * EE_R_D[-1] + (std_E_R_D * E_R_D[x] / RDSS / ((1 - ξ_R_D) * (1 - (betta * ξ_R_D)) / ξ_R_D))

	EE_R_L[0] = ρ_R_L * EE_R_L[-1] + (std_E_R_L * E_R_L[x] / RLSS / ((1 - ξ_R_L) * (1 - (betta * ξ_R_L)) / ξ_R_L))

	EE_R_L_E[0] = ρ_R_L_E * EE_R_L_E[-1] + (std_E_R_L_E * E_R_L_E[x] / RLESS / ((1 - ξ_R_L_E) * (1 - (betta * ξ_R_L_E)) / ξ_R_L_E))

	EE_LTV_E[0] = ρ_LTV_E * EE_LTV_E[-1]

	EE_IH[0] = ρ_i_H * EE_IH[-1]

	EE_Bankcap[0] = ρ_Bankcap * EE_Bankcap[-1] + (std_E_Bankcap * E_Bankcap[x] / 50)

	EE_SIG[0] = ρ_sig * EE_SIG[-1] + (std_E_SIG * E_SIG[x])

	EE_SIG_HH[0] = ρ_sig_HH * EE_SIG_HH[-1] + (std_E_SIG_HH * E_SIG_HH[x]) + (corHSIG * (std_E_H * E_H[x]))

	YGAP[0] = Y[0] / Yf[0]

	WELFAREf[0] = exp(EE_B[0]) * (Xf[0] ^ (1 - sig_c) / (1 - sig_c) - (LC_BAR * exp(-EE_L) * N_C_Sf[0] ^ (1 + sig_l_C) / (1 + sig_l_C)) - (LD_BAR * exp(-EE_L) * N_D_Sf[0] ^ (1 + sig_l_D) / (1 + sig_l_D))) + (betta * WELFAREf[1])

	WELFARENRf[0] = exp(EE_B[0]) * (XNRf[0] ^ (1 - sig_c) / (1 - sig_c) - (LC_NR_BAR * exp(-EE_L) * N_C_NRf[0] ^ (1 + sig_l_C_NR) / (1 + sig_l_C_NR)) - (LD_NR_BAR * exp(-EE_L) * N_D_NRf[0] ^ (1 + sig_l_D_NR) / (1 + sig_l_D_NR))) + (betta_NR * WELFARENRf[1])

	ATCUf[0] = 1 / czcap * R_KSS * (exp(czcap * (TCUf[0] - 1)) - 1)

	ATCU1f[0] = R_KSS * exp(czcap * (TCUf[0] - 1))

	SIf[0] = ϕ_i / 2 * (I_Cf[0] / I_Cf[-1] * exp(-EE_Q[0]) - 1) ^ 2

	SI1f[0] = ϕ_i * (I_Cf[0] / I_Cf[-1] * exp(-EE_Q[0]) - 1)

	ATCU_Df[0] = 1 / czcap * R_KSS * (exp(czcap * (TCU_Df[0] - 1)) - 1)

	ATCU1_Df[0] = R_KSS * exp(czcap * (TCU_Df[0] - 1))

	SI_Df[0] = ϕ_i / 2 * (I_Df[0] / I_Df[-1] * exp(-EE_Q[0]) - 1) ^ 2

	SI1_Df[0] = ϕ_i * (I_Df[0] / I_Df[-1] * exp(-EE_Q[0]) - 1)

	SI_Hf[0] = ϕ_i_h / 2 * (I_Hf[0] / I_Hf[-1] - 1) ^ 2

	SI1_Hf[0] = ϕ_i_h * (I_Hf[0] / I_Hf[-1] - 1)

	SI_H_NRf[0] = ϕ_i_h / 2 * (I_H_NRf[0] / I_H_NRf[-1] - 1) ^ 2

	SI1_H_NRf[0] = ϕ_i_h * (I_H_NRf[0] / I_H_NRf[-1] - 1)

	R_Kf[0] = ATCU1f[0]

	mc_f_bar = R_Kf[0] ^ alph * W_Cf[0] ^ (1 - alph) / (alph ^ alph * (1 - alph) ^ (1 - alph)) * exp(-EE_A[0])

	mc_Df_bar = ATCU1_Df[0] ^ alph_D * W_Df[0] ^ (1 - alph_D - alph_LAN) / (alph_D ^ alph_D * (1 - alph_D - alph_LAN) ^ (1 - alph_D - alph_LAN)) * (P_Lf[0] / alph_LAN) ^ alph_LAN * exp(-EE_A_D[0]) / T_Df[0]

	Xf[0] = ((1 - (exp(EE_H[0]) * ω_D)) ^ (1 / hetha_D) * (Cf[0] - (h * Cf[-1])) ^ ((hetha_D - 1) / hetha_D) + ((exp(EE_H[0]) * ω_D) ^ (1 / hetha_D) * Df[0] ^ ((hetha_D - 1) / hetha_D))) ^ (hetha_D / (hetha_D - 1))

	UCbisf[0] = exp(EE_B[0]) * Xf[0] ^ (-sig_c)

	XNRf[0] = ((1 - (exp(EE_H[0]) * ω_D)) ^ (1 / hetha_D) * (CNRf[0] - (h_NR * CNRf[-1])) ^ ((hetha_D - 1) / hetha_D) + ((exp(EE_H[0]) * ω_D) ^ (1 / hetha_D) * DNRf[0] ^ ((hetha_D - 1) / hetha_D))) ^ (hetha_D / (hetha_D - 1))

	UCbisNRf[0] = exp(EE_B[0]) * XNRf[0] ^ (-sig_c)

	Kf[0] = K_Cf[0] + K_Df[0]

	Lf[0] = L_Cf[0] + L_Df[0]

	If[0] = I_Cf[0] + I_Df[0]

	Wf[0] = (L_Cf[0] * W_Cf[0] + (L_Df[0] * W_Df[0])) / Lf[0]

	Zf[0] = (TCUf[0] * K_Cf[-1]) ^ alph * L_Cf[0] ^ (1 - alph) * exp(EE_A[0]) - ((ϕ_y - 1) * ZSS)

	Z_Df[0] = (TCU_Df[0] * K_Df[-1]) ^ alph_D * L_Df[0] ^ (1 - alph_D - alph_LAN) * LAND ^ alph_LAN * exp(EE_A_D[0]) - ((ϕ_y_D - 1) * ZDSS)

	Yf[0] = C_Ef[0] + (ω_NR * CNRf[0]) + ((1 - ω_NR) * Cf[0]) + If[0] + (GSS * ZSS * exp(EE_G[0])) + (1 / czcap * R_KSS * (exp(czcap * (TCUf[0] - 1)) - 1) * K_Cf[-1]) + (1 / czcap * R_KSS * (exp(czcap * (TCU_Df[0] - 1)) - 1) * K_Df[-1])

	-UCf[0] + ((1 - (exp(EE_H[0]) * ω_D)) ^ (1 / hetha_D) * Xf[0] ^ (1 / hetha_D) * (Cf[0] - (h * Cf[-1])) ^ (-1 / hetha_D) * UCbisf[0]) - (betta * h * (1 - (exp(EE_H[1]) * ω_D)) ^ (1 / hetha_D) * Xf[1] ^ (1 / hetha_D) * (Cf[1] - (h * Cf[0])) ^ (-1 / hetha_D) * UCbisf[1])

	-UC_Df[0] + ((exp(EE_H[0]) * ω_D) ^ (1 / hetha_D) * (Df[0] / Xf[0]) ^ (-1 / hetha_D) * UCbisf[0])

	-T_Df[0] * UCf[0] * Q_Hf[0] + UC_Df[0] + (betta * (1 - τ_D) * UCf[1] * T_Df[1] * Q_Hf[1])

	-UCf[0] + (UCf[1] * betta * (1 + R_Df[0]))

	Q_Hf[0] * (1 - SI_Hf[0] - (I_Hf[0] / I_Hf[-1] * SI1_Hf[0])) * exp(EE_IH[0]) + (betta * Q_Hf[1] * (T_Df[1] / T_Df[0]) * UCf[1] / UCf[0] * SI1_Hf[1] * (I_Hf[1] / I_Hf[0]) ^ 2 * exp(EE_IH[1])) - 1

	-Df[0] + ((1 - τ_D) * Df[-1]) + ((1 - SI_Hf[0]) * I_Hf[0] * exp(EE_IH[0]))

	Q_H_NRf[0] * (1 - SI_H_NRf[0] - (I_H_NRf[0] / I_H_NRf[-1] * SI1_H_NRf[0])) * exp(EE_IH[0]) + (betta_NR * Q_H_NRf[1] * (T_Df[1] / T_Df[0]) * UCNRf[1] / UCNRf[0] * SI1_H_NRf[1] * (I_H_NRf[1] / I_H_NRf[0]) ^ 2 * exp(EE_IH[1])) - 1

	-DNRf[0] + ((1 - τ_D) * DNRf[-1]) + ((1 - SI_H_NRf[0]) * I_H_NRf[0] * exp(EE_IH[0]))

	H_OMEG_HHf[0] = -(normcdf((log(OMEG_HHf[0]) - (0.5 * σ_HH ^ 2 * exp(EE_SIG_HH[-1] * 2))) / (σ_HH * exp(EE_SIG_HH[-1]))) + (OMEG_HHf[0] * (1 - normcdf((log(OMEG_HHf[0]) + (0.5 * σ_HH ^ 2 * exp(EE_SIG_HH[-1] * 2))) / (σ_HH * exp(EE_SIG_HH[-1]))))))

	G_OMEG_HHf[0] = (1 - μ_HH) * normcdf((log(OMEG_HHf[0]) - (0.5 * σ_HH ^ 2 * exp(EE_SIG_HH[-1] * 2))) / (σ_HH * exp(EE_SIG_HH[-1]))) + (OMEG_HHf[0] * (1 - normcdf((log(OMEG_HHf[0]) + (0.5 * σ_HH ^ 2 * exp(EE_SIG_HH[-1] * 2))) / (σ_HH * exp(EE_SIG_HH[-1])))))

	EFP_OMEG_HHf[0] = (1 - normcdf((log(OMEG_HHf[0]) + (0.5 * σ_HH ^ 2 * exp(EE_SIG_HH[-1] * 2))) / (σ_HH * exp(EE_SIG_HH[-1])))) / (1 - normcdf((log(OMEG_HHf[0]) + (0.5 * σ_HH ^ 2 * exp(EE_SIG_HH[-1] * 2))) / (σ_HH * exp(EE_SIG_HH[-1]))) - (μ_HH * OMEG_HHf[0] * (1 / (OMEG_HHf[0] * (σ_HH * exp(EE_SIG_HH[-1])) * sqrt(2 * 3.141592653589793))) * exp(-(log(OMEG_HHf[0]) + (0.5 * σ_HH ^ 2 * exp(EE_SIG_HH[-1] * 2))) ^ 2 / (2 * (σ_HH ^ 2 * exp(EE_SIG_HH[-1] * 2))))))

	PSIf[0] = EFP_OMEG_HHf[0]

	(1 - μ_HH) * normcdf((log(OMEG_HHf[0]) - (0.5 * σ_HH ^ 2 * exp(EE_SIG_HH[-1] * 2))) / (σ_HH * exp(EE_SIG_HH[-1]))) + (OMEG_HHf[0] * (1 - normcdf((log(OMEG_HHf[0]) + (0.5 * σ_HH ^ 2 * exp(EE_SIG_HH[-1] * 2))) / (σ_HH * exp(EE_SIG_HH[-1]))))) = Debtf[-1] * (1 + R_Lf[-1]) / exp(EE_LTV[-1]) / (1 - χ_NR) / (1 - τ_D) / (Q_H_NRf[0] * T_Df[0] * DNRf[-1])

	-CNRf[0] - (Q_H_NRf[0] * T_Df[0] * (DNRf[0] - ((1 - τ_D) * DNRf[-1]))) + (H_OMEG_HHf[0] * exp(EE_LTV[-1]) * (1 - χ_NR) * (1 - τ_D) * (Q_H_NRf[0] * T_Df[0] * DNRf[-1])) + Debtf[0] + (N_C_NRf[0] ^ (1 + sig_l_C_NR) * exp(-EE_L) * LC_NR_BAR / UCNRf[0]) + (N_D_NRf[0] ^ (1 + sig_l_D_NR) * exp(-EE_L) * LD_NR_BAR / UCNRf[0]) - (NCSS ^ (1 + sig_l_C_NR) * LC_NR_BAR / UCNRSS) - (NDSS ^ (1 + sig_l_D_NR) * LD_NR_BAR / UCNRSS) + WSS + TRSS

	-UCNRf[0] + ((1 - (exp(EE_H[0]) * ω_D)) ^ (1 / hetha_D) * XNRf[0] ^ (1 / hetha_D) * (CNRf[0] - (h_NR * CNRf[-1])) ^ (-1 / hetha_D) * UCbisNRf[0]) - (betta_NR * h_NR * (1 - (exp(EE_H[1]) * ω_D)) ^ (1 / hetha_D) * XNRf[1] ^ (1 / hetha_D) * (CNRf[1] - (h_NR * CNRf[0])) ^ (-1 / hetha_D) * UCbisNRf[1])

	-UC_DNRf[0] + ((exp(EE_H[0]) * ω_D) ^ (1 / hetha_D) * (DNRf[0] / XNRf[0]) ^ (-1 / hetha_D) * UCbisNRf[0])

	1 - (betta_NR * PSIf[1] * UCNRf[1] / UCNRf[0] * (1 + R_Lf[0]))

	-T_Df[0] * Q_H_NRf[0] + (UC_DNRf[0] / UCNRf[0]) + (betta_NR * (1 - τ_D) * UCNRf[1] / UCNRf[0] * T_Df[1] * Q_H_NRf[1]) + (betta_NR * (1 - τ_D) * UCNRf[1] / UCNRf[0] * T_Df[1] * Q_H_NRf[1] * exp(EE_LTV[0]) * (1 - χ_NR) * (H_OMEG_HHf[1] + (G_OMEG_HHf[1] * EFP_OMEG_HHf[1])))

	R_LLf[0] = (1 + R_Lf[-1]) * OMEG_HHf[0] / G_OMEG_HHf[0] - 1

	H_OMEGf[0] = -(normcdf((log(OMEGf[0]) - (0.5 * σ ^ 2 * exp(EE_SIG[-1] * 2))) / (σ * exp(EE_SIG[-1]))) + (OMEGf[0] * exp(0 * EE_LTV_E[-1]) * (1 - normcdf((log(OMEGf[0]) + (0.5 * σ ^ 2 * exp(EE_SIG[-1] * 2))) / (σ * exp(EE_SIG[-1]))))))

	G_OMEGf[0] = (1 - μ_NFC) * normcdf((log(OMEGf[0]) - (0.5 * σ ^ 2 * exp(EE_SIG[-1] * 2))) / (σ * exp(EE_SIG[-1]))) + (OMEGf[0] * exp(0 * EE_LTV_E[-1]) * (1 - normcdf((log(OMEGf[0]) + (0.5 * σ ^ 2 * exp(EE_SIG[-1] * 2))) / (σ * exp(EE_SIG[-1])))))

	EFP_OMEGf[0] = ((1 - normcdf((log(OMEGf[0]) + (0.5 * σ ^ 2 * exp(EE_SIG[-1] * 2))) / (σ * exp(EE_SIG[-1])))) * exp(0 * EE_LTV_E[-1]) + ((exp(0 * EE_LTV_E[-1]) - 1) * (OMEGf[0] * (1 / (OMEGf[0] * (σ * exp(EE_SIG[-1])) * sqrt(2 * 3.141592653589793))) * exp(-(log(OMEGf[0]) + (0.5 * σ ^ 2 * exp(EE_SIG[-1] * 2))) ^ 2 / (2 * (σ ^ 2 * exp(EE_SIG[-1] * 2))))))) / (1 - normcdf((log(OMEGf[0]) + (0.5 * σ ^ 2 * exp(EE_SIG[-1] * 2))) / (σ * exp(EE_SIG[-1]))) - (μ_NFC * OMEGf[0] * (1 / (OMEGf[0] * (σ * exp(EE_SIG[-1])) * sqrt(2 * 3.141592653589793))) * exp(-(log(OMEGf[0]) + (0.5 * σ ^ 2 * exp(EE_SIG[-1] * 2))) ^ 2 / (2 * (σ ^ 2 * exp(EE_SIG[-1] * 2))))))

	PSI_Ef[0] = EFP_OMEGf[0]

	(1 - μ_NFC) * normcdf((log(OMEGf[0]) - (0.5 * σ ^ 2 * exp(EE_SIG[-1] * 2))) / (σ * exp(EE_SIG[-1]))) + (OMEGf[0] * exp(0 * EE_LTV_E[-1]) * (1 - normcdf((log(OMEGf[0]) + (0.5 * σ ^ 2 * exp(EE_SIG[-1] * 2))) / (σ * exp(EE_SIG[-1]))))) = Debt_Ef[-1] * (1 + R_L_Ef[-1]) / exp(EE_LTV_E[-1]) / (1 - χ_NR_E) / (1 - τ) / (Qf[0] * K_Cf[-1] + (Q_Df[0] * K_Df[-1]))

	-C_Ef[0] - (Qf[0] * (K_Cf[0] - ((1 - τ) * K_Cf[-1])) * exp(-0 * EE_Q[0])) - (Q_Df[0] * (K_Df[0] - ((1 - τ) * K_Df[-1])) * exp(-0 * EE_Q[0])) - (1 / czcap * R_KSS * (exp(czcap * (TCUf[0] - 1)) - 1) * K_Cf[-1]) - (1 / czcap * R_KSS * (exp(czcap * (TCU_Df[0] - 1)) - 1) * K_Df[-1]) + Debt_Ef[0] + (mc_f_bar * Zf[0]) + (mc_Df_bar * Z_Df[0]) - (W_Cf[0] * L_Cf[0]) - (W_Df[0] * L_Df[0]) + TRESS - ((normcdf((log(OMEGf[0]) - (0.5 * σ ^ 2 * exp(EE_SIG[-1] * 2))) / (σ * exp(EE_SIG[-1]))) + (OMEGf[0] * exp(0 * EE_LTV_E[-1]) * (1 - normcdf((log(OMEGf[0]) + (0.5 * σ ^ 2 * exp(EE_SIG[-1] * 2))) / (σ * exp(EE_SIG[-1])))))) * exp(EE_LTV_E[-1]) * (1 - χ_NR_E) * (1 - τ) * (Qf[0] * K_Cf[-1] + (Q_Df[0] * K_Df[-1])))

	UCbis_Ef[0] = exp(EE_B[0]) * (C_Ef[0] - (h_E * C_Ef[-1])) ^ (-sig_c_E)

	-UC_Ef[0] + UCbis_Ef[0] - (betta_NR_E * h_E * UCbis_Ef[1])

	1 - (betta_NR_E * PSI_Ef[1] * UC_Ef[1] / UC_Ef[0] * (1 + R_L_Ef[0]))

	-Qf[0] + (betta_NR_E * UC_Ef[1] / UC_Ef[0] * (Qf[1] * (1 - τ) + (TCUf[1] * ATCU1f[1]) - ATCUf[1])) + (betta_NR_E * UC_Ef[1] / UC_Ef[0] * (1 - τ) * exp(EE_LTV_E[0]) * (1 - χ_NR_E) * Qf[1] * (H_OMEGf[1] + (G_OMEGf[1] * EFP_OMEGf[1])))

	-Q_Df[0] + (betta_NR_E * UC_Ef[1] / UC_Ef[0] * (Q_Df[1] * (1 - τ) + (TCU_Df[1] * ATCU1_Df[1]) - ATCU_Df[1])) + (betta_NR_E * UC_Ef[1] / UC_Ef[0] * (1 - τ) * exp(EE_LTV_E[0]) * (1 - χ_NR_E) * Q_Df[1] * (H_OMEGf[1] + (G_OMEGf[1] * EFP_OMEGf[1])))

	R_LL_Ef[0] = (1 + R_L_Ef[-1]) * OMEGf[0] / G_OMEGf[0] - 1

	Qf[0] * (1 - SIf[0] - (I_Cf[0] / I_Cf[-1] * exp(-EE_Q[0]) * SI1f[0])) * exp(EE_I[0]) + (betta * Qf[1] * UCf[1] / UCf[0] * SI1f[1] * (I_Cf[1] / I_Cf[0] * exp(-EE_Q[1])) ^ 2 * exp(EE_I[1])) - exp(-0 * EE_Q[0])

	Q_Df[0] * (1 - SI_Df[0] - (I_Df[0] / I_Df[-1] * exp(-EE_Q[0]) * SI1_Df[0])) * exp(EE_I[0]) + (betta * Q_Df[1] * UCf[1] / UCf[0] * SI1_Df[1] * (I_Df[1] / I_Df[0] * exp(-EE_Q[1])) ^ 2 * exp(EE_I[1])) - exp(-0 * EE_Q[0])

	-K_Cf[0] + ((1 - τ) * K_Cf[-1]) + ((1 - SIf[0]) * I_Cf[0] * exp(EE_I[0]))

	-K_Df[0] + ((1 - τ) * K_Df[-1]) + ((1 - SI_Df[0]) * I_Df[0] * exp(EE_I[0]))

	-L_Cf[0] * W_Cf[0] + ((1 - alph) / alph * (ATCU1f[0] * TCUf[0] * K_Cf[-1]))

	-L_Df[0] * W_Df[0] + ((1 - alph_D - alph_LAN) / alph_D * (ATCU1_Df[0] * TCU_Df[0] * K_Df[-1]))

	-Zf[0] + Yf[0]

	-Z_Df[0] + ((1 - ω_NR) * I_Hf[0]) + (ω_NR * I_H_NRf[0]) + (GDSS * ZDSS * exp(EE_G[0]))

	-P_Lf[0] + (alph_LAN * T_Df[0] * Z_Df[0] / LAND)

	W_Cf[0] = W_C_Sf[0] ^ (1 - ω_NR) * W_C_NRf[0] ^ ω_NR / (ω_NR ^ ω_NR * (1 - ω_NR) ^ (1 - ω_NR))

	W_Df[0] = W_D_Sf[0] ^ (1 - ω_NR) * W_D_NRf[0] ^ ω_NR / (ω_NR ^ ω_NR * (1 - ω_NR) ^ (1 - ω_NR))

	-L_Cf[0] + (ω_NR ^ ω_NR * (1 - ω_NR) ^ (1 - ω_NR) * N_C_Sf[0] ^ (1 - ω_NR) * N_C_NRf[0] ^ ω_NR)

	-L_Df[0] + (ω_NR ^ ω_NR * (1 - ω_NR) ^ (1 - ω_NR) * N_D_Sf[0] ^ (1 - ω_NR) * N_D_NRf[0] ^ ω_NR)

	-N_C_Sf[0] * W_C_Sf[0] + (N_C_NRf[0] * W_C_NRf[0])

	-N_D_Sf[0] * W_D_Sf[0] + (N_D_NRf[0] * W_D_NRf[0])

	-W_C_Sf[0] + (muw_C * (1 - subvw) * exp(EE_B[0]) * exp(-EE_L) * LC_BAR * N_C_Sf[0] ^ sig_l_C / ((1 - tauwSS) * UCf[0]))

	-W_C_NRf[0] + (muw_C * (1 - subvw) * exp(EE_B[0]) * exp(-EE_L) * LC_NR_BAR * N_C_NRf[0] ^ sig_l_C_NR / ((1 - tauwSS) * UCNRf[0]))

	-W_D_Sf[0] + (muw_D * (1 - subvw) * exp(EE_B[0]) * exp(-EE_L) * LD_BAR * N_D_Sf[0] ^ sig_l_D / ((1 - tauwSS) * UCf[0]))

	-W_D_NRf[0] + (muw_D * (1 - subvw) * exp(EE_B[0]) * exp(-EE_L) * LD_NR_BAR * N_D_NRf[0] ^ sig_l_D_NR / ((1 - tauwSS) * UCNRf[0]))

	Bankcapf[0] = exp(-EE_Bankcap[0]) * (1 - τ_B) * Bankcapf[-1] + (ω_B * Profit_Bf[-1])

	Profit_Bf[0] = R_Lf[0] * ω_NR * Debtf[0] + (R_L_Ef[0] * Debt_Ef[0]) - (R_Df[0] * Depof[0]) - (κ_b / 2 * (Bankcapf[0] / Debt_TOTf[0] - ν_b) ^ 2)

	Debt_TOTf[0] = ω_NR * Debtf[0] + Debt_Ef[0]

	Depof[0] + Bankcapf[0] = ω_NR * Debtf[0] + Debt_Ef[0]

	RB_Df[0] = Rf[0]

	RB_Lf[0] = Rf[0] - (κ_b * (Bankcapf[0] / Debt_TOTf[0] - ν_b) * (Bankcapf[0] / Debt_TOTf[0]) ^ 2)

	LEVf[0] = Debt_TOTf[0] / Bankcapf[0]

	SB_Lf[0] = RB_Lf[0] - Rf[0]

	-(μ_R_D * (1 - subv_R_D) * RB_Df[0]) / (R_Df[0]) + 1

	-(μ_R_L * (1 - subv_R_L) * RB_Lf[0]) / (R_Lf[0]) + 1

	-(μ_R_L_E * (1 - subv_R_L_E) * RB_Lf[0]) / (R_L_Ef[0]) + 1

	-(μ_R_L_E * (1 - subv_R_L_E) * Rf[0]) / (R_L_E_Rf[0]) + 1

	-(μ_R_L_E * (1 - subv_R_L_E) * Rf[0]) / (R_L_E_R_MUf[0]) + 1

	E_Ff[0] = 0.5 * E_Ff[-1] + (0.5 * E_Ff[1]) + ((1 - xie) * (1 - (betta * xie)) / xie * (100 * log(Lf[0] / LSS) - E_Ff[0]))

	Robsf[0] = 100 * ((1 + Rf[0]) / (1 + RSS) - 1)

	Yobsf[0] = 100 * log(Yf[0] / YSS)

	Zobsf[0] = 100 * (ZSS / (ZSS + (ZDSS * TDSS)) * log(Zf[0] / ZSS) + (ZDSS * TDSS / (ZSS + (ZDSS * TDSS)) * log(Z_Df[0] / ZDSS)))

	Z_Dobsf[0] = 100 * log(Z_Df[0] / ZDSS)

	Cobsf[0] = 100 * log((ω_NR * CNRf[0] + ((1 - ω_NR) * Cf[0])) / CSS)

	Iobsf[0] = 100 * log(If[0] / ISS)

	Lobsf[0] = 100 * log(Lf[0] / LSS)

	Wobsf[0] = 100 * log(Wf[0] / WSS)

	T_Dobsf[0] = 100 * log(T_Df[0] / TDSS)

	dDebtobsf[0] = 100 * log(Debtf[0] / Debtf[-1])

	Debtobsf[0] = 100 * log(Debtf[0] / DebtSS)

	CRobsf[0] = 100 * log(Cf[0] / CSS)

	CNRobsf[0] = 100 * log(CNRf[0] / CSS)

	DRobsf[0] = 100 * log(Df[0] / DSS)

	DNRobsf[0] = 100 * log(DNRf[0] / DNRSS)

	L_Cobsf[0] = 100 * log(L_Cf[0] / LCSS)

	L_Dobsf[0] = 100 * log(L_Df[0] / (1 - LCSS))

	W_Cobsf[0] = 100 * log(W_Cf[0] / WSS)

	W_Dobsf[0] = 100 * log(W_Df[0] / WSS)

	R_LLobsf[0] = 100 * ((1 + R_LLf[0]) / (1 + RLLSS) - 1)

	R_LL_Eobsf[0] = 100 * ((1 + R_LL_Ef[0]) / (1 + RLLESS) - 1)

	R_Lobsf[0] = 100 * ((1 + R_Lf[0]) / (1 + RLSS) - 1)

	R_Dobsf[0] = 100 * ((1 + R_Df[0]) / (1 + RDSS) - 1)

	RB_Lobsf[0] = 100 * ((1 + RB_Lf[0]) / (1 + RBLSS) - 1)

	R_L_Eobsf[0] = 100 * ((1 + R_L_Ef[0]) / (1 + RLESS) - 1)

	RB_Dobsf[0] = 100 * ((1 + RB_Df[0]) / (1 + RBDSS) - 1)

	Debt_Eobsf[0] = 100 * log(Debt_Ef[0] / DebtESS)

	Debt_TOTobsf[0] = 100 * log(Debt_TOTf[0] / DebtTOTSS)

	Depoobsf[0] = 100 * log(Depof[0] / DepoSS)

	Bankcapobsf[0] = 100 * log(Bankcapf[0] / BankcapSS)

	LEVobsf[0] = 100 * log(LEVf[0] / DebtTOTSS * BankcapSS)

	SB_Lobsf[0] = 100 * (RB_Lf[0] - Rf[0] - (RBLSS - RSS))

	S_Dobsf[0] = 100 * (R_Df[0] - Rf[0] - (RDSS - RSS))

	S_Lobsf[0] = 100 * (R_Lf[0] - Rf[0] - (RLSS - RSS))

	S_LLobsf[0] = 100 * (R_LLf[0] - R_Lf[0] - (RLLSS - RLSS))

	S_L_E_Robsf[0] = 100 * (R_L_E_Rf[0] - Rf[0] - (RLESS - RSS))

	S_L_E_R_MUobsf[0] = 100 * (R_L_E_R_MUf[0] - R_L_E_Rf[0] - (RLESS - RLESS))

	S_L_Eobsf[0] = 100 * (R_L_Ef[0] - R_L_E_R_MUf[0] - (RLESS - RLESS))

	S_LL_Eobsf[0] = 100 * (R_LL_Ef[0] - R_L_Ef[0] - (RLLESS - RLESS))

	PD_HHobsf[0] = 100 * (normcdf((log(OMEG_HHf[0]) + (0.5 * σ_HH ^ 2 * exp(EE_SIG_HH[-1] * 2))) / (σ_HH * exp(EE_SIG_HH[-1]))) - normcdf((log(OMEGHHSS) + (0.5 * σ_HH ^ 2)) / σ_HH))

	PD_Eobsf[0] = 100 * (normcdf((log(OMEGf[0]) + (0.5 * σ ^ 2 * exp(EE_SIG[-1] * 2))) / (σ * exp(EE_SIG[-1]))) - normcdf((log(OMEGSS) + (0.5 * σ ^ 2)) / σ))
end


@parameters EA_DKR11 guess = Dict(:OMEGf => 0.52, :PSIf => 1, :Profit_Bf => 0.022, :EFP_OMEG_HH => 1, :G_OMEG => 0.52, :OMEG_HH => 0.76, :UC => 0.98, :UCNR => 0.95, :UC_DNR => 0.031, :UCbisNR => 0.95) begin
	LAND = LANDSS

	EE_L = 0

	PI_BAR = 0

	cofintintb1 = 0.87 ^ 3

	cofintinf0 = (1 - 0.87 ^ 3) * 1.93 / 4

	cofintinfb1 = (1 - 0.87 ^ 3) * 1.93 / 4

	cofintinfb2 = (1 - 0.87 ^ 3) * 1.93 / 4

	cofintinfb3 = (1 - 0.87 ^ 3) * 1.93 / 4

	cofintout = (1 - 0.87 ^ 3) * 0.28

	bw = 1

	ρ_LTV = 0.8

	ρ_LTV_E = 0.8

	ρ_i_H = 0.3

	corIC = 0

	corHC = 0

	corHSIG = 0

	tauSS = 0.0

	tauwSS = 0.0

	μ = 1.3 * (1 - tauSS)

	muw = 1.5 * (1 - tauwSS)

	μ_D = μ

	muw_C = muw

	muw_D = muw

	subv = 0

	subvw = 0

	subv_D = 0

	subv_R_D = 0

	subv_R_L = 0

	subv_R_L_E = 0

	ϕ_y_D = μ_D * (1 - subv_D)

	ϕ_y = μ * (1 - subv)

	alph = 0.3

	alph_LAN = 0.15

	alph_D = 0.3

	hetha_D = 0.999

	ω_D = 0.2

	τ_D = 0.005

	τ = 0.025

	GDSS = 0.18

	GSS = 0.18

	CECSS = 0.01

	PLSS = 1

	LSS = 1

	ω_NR = 0.25

	χ_NR = 0.2

	χ_NR_E = 0.6

	betta = .995

	diff_betta = 2.25

	diff_betta_E = 2.25

	betta_NR = (1 / betta + (diff_betta / 100)) ^ (-1)

	betta_NR_E = (1 / betta + (diff_betta_E / 100)) ^ (-1)

	μ_R_D = 1 / (1 + (0.0025 / (1 / betta - 1)))

	μ_R_L = 1 + (0.0050 / (1 / betta - 1) * μ_R_D * (1 - subv_R_D))

	μ_R_L_E = 1 + (0.0030 / (1 / betta - 1) * μ_R_D * (1 - subv_R_D))

	σ = sqrt(log(1 + (0.1 / 1.5)))

	μ_NFC = 0.2

	σ_HH = sqrt(log(1 + (0.1 / 10)))

	μ_HH = 0.15

	OMEGSS = 0.522326967256881

	OMEGHHSS = 0.758034309637334

	HOMEGS = -(normcdf((log(OMEGSS) - (0.5 * σ ^ 2)) / σ) + (OMEGSS * (1 - normcdf((log(OMEGSS) + (0.5 * σ ^ 2)) / σ))))

	GOMEGS = (1 - μ_NFC) * normcdf((log(OMEGSS) - (0.5 * σ ^ 2)) / σ) + (OMEGSS * (1 - normcdf((log(OMEGSS) + (0.5 * σ ^ 2)) / σ)))

	EFPOMEGS = (1 - normcdf((log(OMEGSS) + (0.5 * σ ^ 2)) / σ)) / (1 - normcdf((log(OMEGSS) + (0.5 * σ ^ 2)) / σ) - (μ_NFC * OMEGSS * (1 / (OMEGSS * σ * sqrt(2 * 3.141592653589793))) * exp(-(log(OMEGSS) + (0.5 * σ ^ 2)) ^ 2 / (2 * σ ^ 2))))

	HOMEGSS = HOMEGS

	GOMEGSS = GOMEGS

	EFPOMEGSS = EFPOMEGS

	HOMEGHHS = -(normcdf((log(OMEGHHSS) - (0.5 * σ_HH ^ 2)) / σ_HH) + (OMEGHHSS * (1 - normcdf((log(OMEGHHSS) + (0.5 * σ_HH ^ 2)) / σ_HH))))

	GOMEGHHS = (1 - μ_HH) * normcdf((log(OMEGHHSS) - (0.5 * σ_HH ^ 2)) / σ_HH) + (OMEGHHSS * (1 - normcdf((log(OMEGHHSS) + (0.5 * σ_HH ^ 2)) / σ_HH)))

	EFPOMEGHHS = (1 - normcdf((log(OMEGHHSS) + (0.5 * σ_HH ^ 2)) / σ_HH)) / (1 - normcdf((log(OMEGHHSS) + (0.5 * σ_HH ^ 2)) / σ_HH) - (μ_HH * OMEGHHSS * (1 / (OMEGHHSS * σ_HH * sqrt(2 * 3.141592653589793))) * exp(-(log(OMEGHHSS) + (0.5 * σ_HH ^ 2)) ^ 2 / (2 * σ_HH ^ 2))))

	HOMEGHHSS = HOMEGHHS

	GOMEGHHSS = GOMEGHHS

	EFPOMEGHHSS = EFPOMEGHHS

	ν_b = 0.09

	ω_B = 0.95

	sig_c_E = 0.9999

	γ_p_D = 0.0

	ρ_a = 0.92

	ρ_b = 0.95

	ρ_g = 0.91

	ρ_l = 0.85

	ρ_i = 0.68

	ρ_a_D = 0.89

	ρ_H = 0.99

	ρ_R_L = 0.26

	ρ_R_L_E = 0.40

	ρ_R_D = 0.97

	ρ_Bankcap = 0.71

	ρ_sig = 0.98

	ρ_sig_HH = 0.98

	ϕ_i_h = 0.23

	ϕ_i = 7.72

	czcapbis = 0.75

	sig_c = 0.63

	h = 0.59

	sig_l_C = 1.32

	ξ_w_C = 0.73

	ξ_w_D = 0.87

	γ_w_C = 0.24

	ξ_p = 0.83

	γ_p = 0.58

	ξ_R_L = 0.92

	ξ_R_D = 0.32

	ξ_R_L_E = 0.76

	ξ_p_D = 0.81

	xie = 0.65

	κ_b = 18.58

	coffispol = 1 / GSS

	czcap = czcapbis / (1 - czcapbis)

	h_NR = h

	h_E = h

	sig_l_D = sig_l_C

	sig_l_C_NR = sig_l_C

	sig_l_D_NR = sig_l_D

	ξ_w_C_NR = ξ_w_C

	γ_w_C_NR = γ_w_C

	γ_w_D = γ_w_C

	ξ_w_D_NR = ξ_w_D

	γ_w_D_NR = γ_w_D

	MCSS = (1 - tauSS) / (μ * (1 - subv))

	MCDSS = (1 - tauSS) / (μ_D * (1 - subv_D))

	RSS = (1 / betta - 1) / (μ_R_D * (1 - subv_R_D))

	RBDSS = RSS

	RBLSS = RSS

	RBLESS = RSS

	RDSS = RBDSS * μ_R_D * (1 - subv_R_D)

	RLSS = RBLSS * μ_R_L * (1 - subv_R_L)

	RLESS = RBLESS * μ_R_L_E * (1 - subv_R_L_E)

	RLLSS = (1 + RLSS) * OMEGHHSS / GOMEGHHSS - 1

	RLLESS = (1 + RLESS) * OMEGSS / GOMEGSS - 1

	R_KSS = 1 / betta_NR_E - (1 - τ) - ((1 - τ) * (1 - χ_NR_E) * (HOMEGSS + (GOMEGSS * EFPOMEGSS)))

	WSS = (MCSS * R_KSS ^ (-alph) * alph ^ alph * (1 - alph) ^ (1 - alph)) ^ (1 / (1 - alph))

	TDSS = μ_D * (1 - subv_D) * WSS ^ (1 - alph_D - alph_LAN) * R_KSS ^ alph_D / (alph_D ^ alph_D * (1 - alph_D - alph_LAN) ^ (1 - alph_D - alph_LAN)) * (PLSS / alph_LAN) ^ alph_LAN

	KLSS = alph / (1 - alph) * WSS / R_KSS

	KLDSS = alph_D / (1 - alph_D - alph_LAN) * WSS / R_KSS

	DCSS = ω_D / (1 - ω_D) * (TDSS * (1 - (betta * (1 - τ_D)))) ^ (-hetha_D) * (1 - (betta * h)) ^ (-hetha_D) * (1 - h)

	DCNRSS = ω_D / (1 - ω_D) * (TDSS * (1 - (betta_NR * (1 - τ_D)) - (betta_NR * (1 - τ_D) * (1 - χ_NR) * (HOMEGHHSS + (GOMEGHHSS * EFPOMEGHHSS))))) ^ (-hetha_D) * (1 - (betta_NR * h_NR)) ^ (-hetha_D) * (1 - h_NR)

	LAND_LDSS = WSS / PLSS * (alph_LAN / (1 - alph_D - alph_LAN))

	ZLSS = KLSS ^ alph / ϕ_y

	ZLDSS = KLDSS ^ alph_D * LAND_LDSS ^ alph_LAN / ϕ_y_D

	CSS = -(ZLSS - (τ * KLSS) - (GSS * ZLSS) - (ZLSS * GDSS) + (τ * KLSS * GDSS) + (GSS * ZLSS * GDSS)) * ZLDSS / (-ZLDSS - (ZLDSS * CECSS) + (GDSS * ZLDSS) + (GDSS * ZLDSS * CECSS) - (τ_D * ω_NR * DCNRSS * ZLSS) - (τ_D * ω_NR * DCNRSS * τ * KLDSS) + (τ_D * ω_NR * DCNRSS * GSS * ZLSS) + (τ_D * ω_NR * DCNRSS * τ * KLSS) - (τ_D * DCSS * ZLSS) - (τ_D * DCSS * τ * KLDSS) + (τ_D * DCSS * GSS * ZLSS) + (τ_D * DCSS * τ * KLSS) + (τ_D * DCSS * ω_NR * ZLSS) + (τ_D * DCSS * ω_NR * τ * KLDSS) - (τ_D * DCSS * ω_NR * GSS * ZLSS) - (τ_D * DCSS * ω_NR * τ * KLSS))

	LCSS = -(ZLDSS + (ZLDSS * CECSS) - (GDSS * ZLDSS) - (GDSS * ZLDSS * CECSS) + (τ_D * ω_NR * DCNRSS * τ * KLDSS) + (τ_D * DCSS * τ * KLDSS) - (τ_D * DCSS * ω_NR * τ * KLDSS)) / (-ZLDSS - (ZLDSS * CECSS) + (GDSS * ZLDSS) + (GDSS * ZLDSS * CECSS) - (τ_D * ω_NR * DCNRSS * ZLSS) - (τ_D * ω_NR * DCNRSS * τ * KLDSS) + (τ_D * ω_NR * DCNRSS * GSS * ZLSS) + (τ_D * ω_NR * DCNRSS * τ * KLSS) - (τ_D * DCSS * ZLSS) - (τ_D * DCSS * τ * KLDSS) + (τ_D * DCSS * GSS * ZLSS) + (τ_D * DCSS * τ * KLSS) + (τ_D * DCSS * ω_NR * ZLSS) + (τ_D * DCSS * ω_NR * τ * KLDSS) - (τ_D * DCSS * ω_NR * GSS * ZLSS) - (τ_D * DCSS * ω_NR * τ * KLSS))

	CESS = CECSS * CSS

	KCSS = KLSS * LCSS

	KDSS = KLDSS * (1 - LCSS)

	ISS = τ * (KLSS * LCSS + (KLDSS * (1 - LCSS)))

	LANDSS = LAND_LDSS * (1 - LCSS)

	ZSS = KCSS ^ alph * LCSS ^ (1 - alph) / ϕ_y

	ZDSS = KDSS ^ alph_D * (1 - LCSS) ^ (1 - alph_D - alph_LAN) * LANDSS ^ alph_LAN / ϕ_y_D

	YSS = CSS + CESS + ISS + (GSS * ZSS)

	DSS = DCSS * CSS

	DNRSS = DCNRSS * CSS

	DebtSS = (1 - τ_D) * (1 - χ_NR) * TDSS * DNRSS / (1 + RLSS) * GOMEGHHSS

	TRSS = CSS + (TDSS * (DNRSS - ((1 - τ_D) * DNRSS))) - (HOMEGHHSS * (1 - χ_NR) * (1 - τ_D) * TDSS * DNRSS) - DebtSS - WSS

	DebtESS = GOMEGSS * (1 - χ_NR_E) * (1 - τ) * (KCSS + KDSS) / (1 + RLESS)

	TRESS = CESS + (τ * KCSS) + (τ * KDSS) - (HOMEGSS * (1 - χ_NR_E) * (1 - τ) * (KCSS + KDSS)) - DebtESS - (MCSS * ZSS) - (MCDSS * ZDSS) + WSS

	DebtTOTSS = ω_NR * DebtSS + DebtESS

	DebtTOTWSS = bw * ω_NR * DebtSS + DebtESS

	BankcapSS = ν_b * DebtTOTWSS

	DepoSS = DebtTOTSS - BankcapSS

	ProfitBSS = RLSS * ω_NR * DebtSS + (RLESS * DebtESS) - (RDSS * DepoSS)

	τ_B = ω_B * ProfitBSS / BankcapSS

	XSS = ((1 - ω_D) ^ (1 / hetha_D) * (CSS - (h * CSS)) ^ ((hetha_D - 1) / hetha_D) + (ω_D ^ (1 / hetha_D) * DSS ^ ((hetha_D - 1) / hetha_D))) ^ (hetha_D / (hetha_D - 1))

	XNRSS = ((1 - ω_D) ^ (1 / hetha_D) * (CSS - (h_NR * CSS)) ^ ((hetha_D - 1) / hetha_D) + (ω_D ^ (1 / hetha_D) * DNRSS ^ ((hetha_D - 1) / hetha_D))) ^ (hetha_D / (hetha_D - 1))

	UCbisSS = XSS ^ (-sig_c)

	UCbisNRSS = XNRSS ^ (-sig_c)

	UCSS = (1 - (betta * h)) * UCbisSS * (1 - ω_D) ^ (1 / hetha_D) * (CSS / XSS) ^ (-1 / hetha_D) * (1 - h) ^ (-1 / hetha_D)

	UCNRSS = (1 - (betta_NR * h_NR)) * (1 - ω_D) ^ (1 / hetha_D) * (CSS / XNRSS) ^ (-1 / hetha_D) * (1 - h_NR) ^ (-1 / hetha_D) * UCbisNRSS

	WTSS = ω_NR ^ ω_NR * (1 - ω_NR) ^ (1 - ω_NR) * WSS

	NCSS = LCSS / (ω_NR ^ ω_NR * (1 - ω_NR) ^ (1 - ω_NR))

	NDSS = (1 - LCSS) / (ω_NR ^ ω_NR * (1 - ω_NR) ^ (1 - ω_NR))

	WTILD_CSS = WTSS

	WTILD_DSS = WTSS

	WTILD_CNRSS = WTSS

	WTILD_DNRSS = WTSS

	LC_BAR = (1 - tauwSS) * UCSS * WTILD_CSS / (muw_C * (1 - subvw)) * NCSS ^ (-sig_l_C)

	LD_BAR = (1 - tauwSS) * UCSS * WTILD_DSS / (muw_D * (1 - subvw)) * NDSS ^ (-sig_l_D)

	LC_NR_BAR = (1 - tauwSS) * UCNRSS * WTILD_CNRSS / (muw_C * (1 - subvw)) * NCSS ^ (-sig_l_C_NR)

	LD_NR_BAR = (1 - tauwSS) * UCNRSS * WTILD_DNRSS / (muw_D * (1 - subvw)) * NDSS ^ (-sig_l_D_NR)

	std_E_A = 0.49

	std_E_I = 0.26

	std_E_B = 1.44

	std_E_P = 0.28

	std_E_W = 0.17

	std_E_R = 0.10

	std_E_A_D = 2.09

	std_E_H = 2.04

	std_E_SIG_HH = 0.08

	std_E_SIG = 0.06

	std_E_R_L = 0.06

	std_E_R_L_E = 0.12

	std_E_R_D = 0.06

	std_E_Bankcap = 2.32

	std_fiscal_ = 1

	mc_Df_bar = (1 - tauSS) / (μ_D * (1 - subv_D))

	mc_f_bar = (1 - tauSS) / (μ * (1 - subv))
end
