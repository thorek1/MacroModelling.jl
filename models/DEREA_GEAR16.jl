# GEAR - Germany, rest of the euro area, and rest of the world
# Source: Gadatsch, Hauzenberger, and Stähler (2016), Fiscal policy during the crisis: A look on Germany and the Euro area with GEAR, Economic Modelling 52
# https://doi.org/10.1016/j.econmod.2015.10.038
# Implementation follows the Macroeconomic Model Data Base (MMB) version. The interest rate
# rule is the common MMB comparison rule (smoothing 0.87^3, inflation 1.93, output gap 0.28),
# not the rule from the paper.

@model DEREA_GEAR16 begin
	interest[0] = 4 * log((1 + i_policy_t[0]) / (1 + i_policy_ts))

	inflation[0] = (inflationq[0] + inflationq[-1] + inflationq[-2] + inflationq[-3]) / 4

	inflationq[0] = 4 * (pop_a / (pop_b + pop_a) * log(pi_a_t[0] / π_ts) + (pop_b / (pop_b + pop_a) * log(pi_b_t[0] / π_ts)))

	outputgap[0] = 1 * (pop_a / (pop_b + pop_a) * log(GDP_a_t[0] / GDP_a_ts) + (pop_b / (pop_b + pop_a) * log(GDP_b_t[0] / GDP_b_ts)))

	output[0] = 1 * (pop_a / (pop_b + pop_a) * log(GDP_a_t[0]) + (pop_b / (pop_b + pop_a) * log(GDP_b_t[0])))

	interest[0] = cofintintb1 * interest[-1] + (cofintinf0 * inflationq[0]) + (cofintinfb1 * inflationq[-1]) + (cofintinfb2 * inflationq[-2]) + (cofintinfb3 * inflationq[-3]) + (cofintout * outputgap[0])

	consumption[0] = 1 * (pop_a / (pop_b + pop_a) * log(c_a_t[0]) + (pop_b / (pop_b + pop_a) * log(c_b_t[0])))

	investment[0] = 1 * (pop_a / (pop_b + pop_a) * log(in_a_t[0]) + (pop_b / (pop_b + pop_a) * log(in_b_t[0])))

	employment[0] = 1 * (pop_a / (pop_b + pop_a) * log(n_a_t[0]) + (pop_b / (pop_b + pop_a) * log(n_b_t[0])))

	wage[0] = 1 * (pop_a / (pop_b + pop_a) * log(wr_a_t[0]) + (pop_b / (pop_b + pop_a) * log(wr_b_t[0])))

	lambda_o_a_t[0] * pi_a_t[1] = betta_a * exp(e_rp_a_t[0]) * (1 + i_a_t[0]) * lambda_o_a_t[1]

	lambda_o_b_t[0] * pi_b_t[1] = betta_b * (1 + i_b_t[0]) * exp(e_rp_a_t[0]) * lambda_o_b_t[1]

	lambda_o_a_t[0] * pi_a_t[1] = betta_a * (1 + i_Ga_t[0]) * lambda_o_a_t[1]

	lambda_o_b_t[0] * pi_b_t[1] = betta_b * (1 + i_Gb_t[0]) * lambda_o_b_t[1]

	lambda_o_a_t[0] = exp(e_b_a_t[0]) * (c_o_a_t[0] - (hab_a * c_o_a_t[-1])) ^ (-σ_a) / (1 + tauc_a_t[0])

	lambda_o_b_t[0] = exp(e_b_b_t[0]) * (c_o_b_t[0] - (hab_b * c_o_b_t[-1])) ^ (-σ_b) / (1 + tauc_b_t[0])

	lambda_r_a_t[0] = exp(e_b_a_t[0]) * (c_r_a_t[0] - (hab_a * c_r_a_t[-1])) ^ (-σ_a) / (1 + tauc_a_t[0])

	lambda_r_b_t[0] = exp(e_b_b_t[0]) * (c_r_b_t[0] - (hab_b * c_r_b_t[-1])) ^ (-σ_b) / (1 + tauc_b_t[0])

	lambda_o_a_t[0] * ((1 - tauw_a_t[0]) * (wr_a_t[0] * nP_a_t[0] + (wrG_a_t[0] * nG_a_t[0])) + (UB_a_t * (l_o_a_t[0] - n_a_t[0]))) = kappaw_a_t[0] * exp(e_n_a_t[0]) * l_o_a_t[0] ^ ψ_a * n_a_t[0]

	lambda_o_b_t[0] * ((1 - tauw_b_t[0]) * (wr_b_t[0] * nP_b_t[0] + (wrG_b_t[0] * nG_b_t[0])) + (UB_b_t * (l_o_b_t[0] - n_b_t[0]))) = kappaw_b_t[0] * exp(e_n_b_t[0]) * l_o_b_t[0] ^ ψ_b * n_b_t[0]

	lambda_r_a_t[0] * ((1 - tauw_a_t[0]) * (wr_a_t[0] * nP_a_t[0] + (wrG_a_t[0] * nG_a_t[0])) + (UB_a_t * (l_r_a_t[0] - n_a_t[0]))) = kappaw_a_t[0] * exp(e_n_a_t[0]) * l_r_a_t[0] ^ ψ_a * n_a_t[0]

	lambda_r_b_t[0] * ((1 - tauw_b_t[0]) * (wr_b_t[0] * nP_b_t[0] + (wrG_b_t[0] * nG_b_t[0])) + (UB_b_t * (l_r_b_t[0] - n_b_t[0]))) = kappaw_b_t[0] * exp(e_n_b_t[0]) * l_r_b_t[0] ^ ψ_b * n_b_t[0]

	l_a_t[0] = μ_a * l_r_a_t[0] + ((1 - μ_a) * l_o_a_t[0])

	l_b_t[0] = μ_b * l_r_b_t[0] + ((1 - μ_b) * l_o_b_t[0])

	kappaw_a_t[0] = kappaw_a_ts * (l_a_t[0] / l_a_ts) ^ ψ_l_a

	kappaw_b_t[0] = kappaw_b_ts * (l_b_t[0] / l_b_ts) ^ ψ_l_b

	ur_a_t[0] = (l_a_t[0] - n_a_t[0]) / l_a_t[0]

	ur_b_t[0] = (l_b_t[0] - n_b_t[0]) / l_b_t[0]

	n_a_t[0] = nP_a_t[0] + nG_a_t[0]

	n_b_t[0] = nP_b_t[0] + nG_b_t[0]

	pi_w_a_t[0] = wr_a_t[0] / wr_a_t[-1] * pi_a_t[0]

	pi_w_b_t[0] = wr_b_t[0] / wr_b_t[-1] * pi_b_t[0]

	(μ_a * lambda_r_a_t[0] + ((1 - μ_a) * lambda_o_a_t[0])) * ((1 - tauw_a_t[0]) * (thetaw_a_t[0] * nP_a_t[0] - nP_a_t[0]) - (UB_a_t * thetaw_a_t[0] * nP_a_t[0] / wr_a_t[0]) + (upsilon_w_a * (pi_w_a_t[0] / (pi_w_a_t[-1] ^ xiw_a * π_ts ^ (1 - xiw_a)) - 1) * pi_w_a_t[0] / (pi_w_a_t[-1] ^ xiw_a * π_ts ^ (1 - xiw_a)))) - ((lambda_o_a_t[0] * omega_o_a_t[0] + (lambda_r_a_t[0] * omega_r_a_t[0])) * ((1 - tauw_a_t[0]) * (thetaw_a_t[0] * nP_a_t[0] - nP_a_t[0]) - (UB_a_t * thetaw_a_t[0] * nP_a_t[0] / wr_a_t[0]))) + (omega_r_a_t[0] * l_r_a_t[0] ^ ψ_a * nP_a_t[0] * thetaw_a_t[0] * kappaw_a_t[0] / wr_a_t[0] * exp(e_n_a_t[0]) * exp(e_b_a_t[0])) + (omega_o_a_t[0] * l_o_a_t[0] ^ ψ_a * nP_a_t[0] * thetaw_a_t[0] * kappaw_a_t[0] / wr_a_t[0] * exp(e_n_a_t[0]) * exp(e_b_a_t[0])) = n_a_t[0] ^ ψ_a * thetaw_a_t[0] * kappaw_a_t[0] * nP_a_t[0] / wr_a_t[0] * exp(e_n_a_t[0]) * exp(e_b_a_t[0]) + (betta_a * (μ_a * lambda_r_a_t[1] + ((1 - μ_a) * lambda_o_a_t[1])) * upsilon_w_a * (pi_w_a_t[1] / (pi_w_a_t[0] ^ xiw_a * π_ts ^ (1 - xiw_a)) - 1) * pi_w_a_t[1] ^ 2 * 1 / (pi_a_t[1] * (pi_w_a_t[-1] ^ xiw_a * π_ts ^ (1 - xiw_a))))

	(μ_b * lambda_r_b_t[0] + ((1 - μ_b) * lambda_o_b_t[0])) * ((1 - tauw_b_t[0]) * (thetaw_b_t[0] * nP_b_t[0] - nP_b_t[0]) - (UB_b_t * thetaw_b_t[0] * nP_b_t[0] / wr_b_t[0]) + (upsilon_w_b * (pi_w_b_t[0] / (pi_w_b_t[-1] ^ xiw_b * π_ts ^ (1 - xiw_b)) - 1) * pi_w_b_t[0] / (pi_w_b_t[-1] ^ xiw_b * π_ts ^ (1 - xiw_b)))) - ((lambda_o_b_t[0] * omega_o_b_t[0] + (lambda_r_b_t[0] * omega_r_b_t[0])) * ((1 - tauw_b_t[0]) * (thetaw_b_t[0] * nP_b_t[0] - nP_b_t[0]) - (UB_b_t * thetaw_b_t[0] * nP_b_t[0] / wr_b_t[0]))) + (omega_r_b_t[0] * l_r_b_t[0] ^ ψ_b * nP_b_t[0] * thetaw_b_t[0] * kappaw_b_t[0] / wr_b_t[0] * exp(e_n_b_t[0]) * exp(e_b_b_t[0])) + (omega_o_b_t[0] * l_o_b_t[0] ^ ψ_b * nP_b_t[0] * thetaw_b_t[0] * kappaw_b_t[0] / wr_b_t[0] * exp(e_n_b_t[0]) * exp(e_b_b_t[0])) = n_b_t[0] ^ ψ_b * thetaw_b_t[0] * kappaw_b_t[0] * nP_b_t[0] / wr_b_t[0] * exp(e_n_b_t[0]) * exp(e_b_b_t[0]) + (betta_b * (μ_b * lambda_r_b_t[1] + ((1 - μ_b) * lambda_o_b_t[1])) * upsilon_w_b * (pi_w_b_t[1] / (pi_w_b_t[0] ^ xiw_b * π_ts ^ (1 - xiw_b)) - 1) * pi_w_b_t[1] ^ 2 * 1 / (pi_b_t[1] * (pi_w_b_t[0] ^ xiw_b * π_ts ^ (1 - xiw_b))))

	μ_a * lambda_r_a_t[0] * UB_a_t = omega_r_a_t[0] * (lambda_r_a_t[0] * UB_a_t - (ψ_a * l_r_a_t[0] ^ (ψ_a - 1) * n_a_t[0] * kappaw_a_t[0]))

	μ_b * lambda_r_b_t[0] * UB_b_t = omega_r_b_t[0] * (lambda_r_b_t[0] * UB_b_t - (ψ_b * l_r_b_t[0] ^ (ψ_b - 1) * n_b_t[0] * kappaw_b_t[0]))

	(1 - μ_a) * lambda_o_a_t[0] * UB_a_t = omega_o_a_t[0] * (lambda_o_a_t[0] * UB_a_t - (ψ_a * l_o_a_t[0] ^ (ψ_a - 1) * n_a_t[0] * kappaw_a_t[0]))

	(1 - μ_b) * lambda_o_b_t[0] * UB_b_t = omega_o_b_t[0] * (lambda_o_b_t[0] * UB_b_t - (ψ_b * l_o_b_t[0] ^ (ψ_b - 1) * n_b_t[0] * kappaw_b_t[0]))

	log(cG_a_t[0] / cG_a_ts) = ρ_eg_a * log(cG_a_t[-1] / cG_a_ts) - (ξ_b_eg_a * log(BG_a_t[-1] / BG_a_ts)) - (ξ_y_eg_a * log(y_a_t[-1] / y_a_ts)) + (ψ_cG_a * nuAGG_ecG) + ((1 - ψ_cG_a) * nuAGG_ecG)

	log(cG_b_t[0] / cG_b_ts) = ρ_eg_b * log(cG_b_t[-1] / cG_b_ts) - (ξ_b_eg_b * log(BG_b_t[-1] / BG_b_ts)) - (ξ_y_eg_b * log(y_b_t[-1] / y_b_ts)) + (ψ_cG_b * nuAGG_ecG) + ((1 - ψ_cG_b) * nuAGG_ecG)

	log(inG_a_t[0] / inG_a_ts) = ρ_einG_a * log(inG_a_t[-1] / inG_a_ts) - (ξ_b_ein_a * log(BG_a_t[-1] / BG_a_ts)) - (ξ_y_ein_a * log(y_a_t[-1] / y_a_ts)) + (ψ_inG_a * (std_nua_einG * nua_einG[x])) + ((1 - ψ_inG_a) * (std_nua_einG * nua_einG[x-1]))

	log(inG_b_t[0] / inG_b_ts) = ρ_einG_b * log(inG_b_t[-1] / inG_b_ts) - (ξ_b_ein_b * log(BG_b_t[-1] / BG_b_ts)) - (ξ_y_ein_b * log(y_b_t[-1] / y_b_ts)) + (ψ_inG_b * (std_nub_einG * nub_einG[x])) + ((1 - ψ_inG_b) * (std_nub_einG * nub_einG[x-1]))

	log(TR_a_t[0] / TR_a_ts) = ρ_eTR_a * log(TR_a_t[-1] / TR_a_ts) - (ξ_b_eTR_a * log(BG_a_t[-1] / BG_a_ts)) - (ξ_y_eTR_a * log(y_a_t[-1] / y_a_ts)) + (ψ_TR_a * (std_nua_eTR * nua_eTR[x])) + ((1 - ψ_TR_a) * (std_nua_eTR * nua_eTR[x-1]))

	log(TR_b_t[0] / TR_b_ts) = ρ_eTR_b * log(TR_b_t[-1] / TR_b_ts) - (ξ_b_eTR_b * log(BG_b_t[-1] / BG_b_ts)) - (ξ_y_eTR_b * log(y_b_t[-1] / y_b_ts)) + (ψ_TR_b * (std_nub_eTR * nub_eTR[x])) + ((1 - ψ_TR_b) * (std_nub_eTR * nub_eTR[x-1]))

	(T_a_t[0] - T_a_ts) / y_a_ts = ρ_eT_a * (T_a_t[-1] - T_a_ts) / y_a_ts + (ξ_b_eT_a * log(BG_a_t[-1] / BG_a_ts)) + (ξ_y_eT_a * log(y_a_t[-1] / y_a_ts)) + (ψ_T_a * (std_nua_eT * nua_eT[x])) + ((1 - ψ_T_a) * (std_nua_eT * nua_eT[x-1]))

	(T_b_t[0] - T_b_ts) / y_b_ts = ρ_eT_b * (T_b_t[-1] - T_b_ts) / y_b_ts + (ξ_b_eT_b * log(BG_b_t[-1] / BG_b_ts)) + (ξ_y_eT_b * log(y_b_t[-1] / y_b_ts)) + (ψ_T_b * (std_nub_eT * nub_eT[x])) + ((1 - ψ_T_b) * (std_nub_eT * nub_eT[x-1]))

	tauw_a_t[0] - tauw_a = ρ_etauw_a * (tauw_a_t[-1] - tauw_a) + (ξ_b_etauw_a * log(BG_a_t[-1] / BG_a_ts)) + (ξ_y_etauw_a * log(y_a_t[-1] / y_a_ts)) + (ψ_tauw_a * (std_nua_etauw * nua_etauw[x])) + ((1 - ψ_tauw_a) * (std_nua_etauw * nua_etauw[x-1]))

	tauw_b_t[0] - tauw_b = ρ_etauw_b * (tauw_b_t[-1] - tauw_b) + (ξ_b_etauw_b * log(BG_b_t[-1] / BG_b_ts)) + (ξ_y_etauw_b * log(y_b_t[-1] / y_b_ts)) + (ψ_tauw_b * (std_nub_etauw * nub_etauw[x])) + ((1 - ψ_tauw_b) * (std_nub_etauw * nub_etauw[x-1]))

	tausc_a_t[0] - tausc_a = ρ_etausc_a * (tausc_a_t[-1] - tausc_a) + (ξ_b_etausc_a * log(BG_a_t[-1] / BG_a_ts)) + (ξ_y_etausc_a * log(y_a_t[-1] / y_a_ts)) + (ψ_tausc_a * (std_nua_etausc * nua_etausc[x])) + ((1 - ψ_tausc_a) * (std_nua_etausc * nua_etausc[x-1]))

	tausc_b_t[0] = tausc_b + (ρ_etausc_b * (tausc_b_t[-1] - tausc_b)) + (ξ_b_etausc_b * log(BG_b_t[-1] / BG_b_ts)) + (ξ_y_etausc_b * log(y_b_t[-1] / y_b_ts)) + (ψ_tausc_b * (std_nub_etausc * nub_etausc[x])) + ((1 - ψ_tausc_b) * (std_nub_etausc * nub_etausc[x-1]))

	tauc_a_t[0] = tauc_a + (ρ_etauc_a * (tauc_a_t[-1] - tauc_a)) + (ξ_b_etauc_a * log(BG_a_t[-1] / BG_a_ts)) + (ξ_y_etauc_a * log(y_a_t[-1] / y_a_ts)) + (ψ_tauc_a * (std_nua_etauc * nua_etauc[x])) + ((1 - ψ_tauc_a) * (std_nua_etauc * nua_etauc[x-1]))

	tauc_b_t[0] = tauc_b + (ρ_etauc_b * (tauc_b_t[-1] - tauc_b)) + (ξ_b_etauc_b * log(BG_b_t[-1] / BG_b_ts)) + (ξ_y_etauc_b * log(y_b_t[-1] / y_b_ts)) + (ψ_tauc_b * (std_nub_etauc * nub_etauc[x])) + ((1 - ψ_tauc_b) * (std_nub_etauc * nub_etauc[x-1]))

	nG_a_t[0] = nG_a_ts + (ρ_enG_a * (nG_a_t[-1] - nG_a_ts)) - (ξ_b_enG_a * log(BG_a_t[-1] / BG_a_ts)) + (ξ_y_enG_a * log(y_a_t[-1] / y_a_ts)) + (ψ_nG_a * (std_nua_enG * nua_enG[x])) + ((1 - ψ_nG_a) * (std_nua_enG * nua_enG[x-1]))

	nG_b_t[0] = nG_b_ts + (ρ_enG_b * (nG_b_t[-1] - nG_b_ts)) - (ξ_b_enG_b * log(BG_b_t[-1] / BG_b_ts)) + (ξ_y_enG_b * log(y_b_t[-1] / y_b_ts)) + (ψ_nG_b * (std_nub_enG * nub_enG[x])) + ((1 - ψ_nG_b) * (std_nub_enG * nub_enG[x-1]))

	TR_a_t[0] = μ_a * TR_r_a_t[0] + ((1 - μ_a) * TR_o_a_t[0])

	TR_b_t[0] = (1 - μ_b) * TR_o_b_t[0] + (μ_b * TR_r_b_t[0])

	μ_bar_a * (TR_o_a_t[0] / TR_o_a_ts - 1) = (1 - μ_bar_a) * (TR_r_a_t[0] / TR_r_a_ts - 1)

	μ_bar_b * (TR_o_b_t[0] / TR_o_b_ts - 1) = (1 - μ_bar_b) * (TR_r_b_t[0] / TR_r_b_ts - 1)

	cG_a_t[0] * pr_aa_t[0] + TR_a_t[0] + (UB_a_t * (μ_a * (l_r_a_t[0] - n_a_t[0]) + ((1 - μ_a) * (l_o_a_t[0] - n_a_t[0])))) + (inG_a_t[0] * pr_aa_t[0]) + ((1 + tausc_a_t[0]) * wrG_a_t[0] * nG_a_t[0]) + ((1 + i_Ga_t[-1]) * BG_a_t[-1] / pi_a_t[0]) = BG_a_t[0] + ((tauw_a_t[0] + tausc_a_t[0]) * (wr_a_t[0] * nP_a_t[0] + (wrG_a_t[0] * nG_a_t[0]))) + (tauk_a_t * (rk_a_t[0] - δ_a) * k_a_t[-1]) + (τ_a * exp(e_tau_a_t[0]) * y_a_t[0] * pr_aa_t[0]) + (tauc_a_t[0] * c_a_t[0]) + ((1 - μ_a) * T_a_t[0])

	cG_b_t[0] * pr_bb_t[0] + TR_b_t[0] + (UB_b_t * (μ_b * (l_r_b_t[0] - n_b_t[0]) + ((1 - μ_b) * (l_o_b_t[0] - n_b_t[0])))) + (inG_b_t[0] * pr_bb_t[0]) + ((1 + tausc_b_t[0]) * wrG_b_t[0] * nG_b_t[0]) + ((1 + i_Gb_t[-1]) * BG_b_t[-1] / pi_b_t[0]) = BG_b_t[0] + ((tauw_b_t[0] + tausc_b_t[0]) * (wr_b_t[0] * nP_b_t[0] + (wrG_b_t[0] * nG_b_t[0]))) + (tauk_b_t * (rk_b_t[0] - δ_b) * k_b_t[-1]) + (τ_b * exp(e_tau_b_t[0]) * y_b_t[0] * pr_bb_t[0]) + (tauc_b_t[0] * c_b_t[0]) + ((1 - μ_b) * T_b_t[0])

	kG_a_t[0] = (1 - δ_a) * kG_a_t[-1] + inG_a_t[0]

	kG_b_t[0] = (1 - δ_b) * kG_b_t[-1] + inG_b_t[0]

	yG_a_t[0] = z_a * kG_a_t[0] ^ η_kG_a * nG_a_t[0] ^ η_nG_a

	yG_b_t[0] = z_b * kG_b_t[0] ^ η_kG_b * nG_b_t[0] ^ η_nG_b

	log(wrG_a_t[0] / wrG_a_ts) = ρ_emg_a * log(wrG_a_t[-1] / wrG_a_ts) - (ξ_b_emg_a * log(BG_a_t[-1] / BG_a_ts)) + (ξ_y_emg_a * log(y_a_t[-1] / y_a_ts)) + (ψ_mg_a * (std_nua_emg * nua_emg[x])) + ((1 - ψ_mg_a) * (std_nua_emg * nua_emg[x-1]))

	log(wrG_b_t[0] / wrG_b_ts) = ρ_emg_b * log(wrG_b_t[-1] / wrG_b_ts) - (ξ_b_emg_b * log(BG_b_t[-1] / BG_b_ts)) + (ξ_y_emg_b * log(y_b_t[-1] / y_b_ts)) + (ψ_mg_b * (std_nub_emg * nub_emg[x])) + ((1 - ψ_mg_b) * (std_nub_emg * nub_emg[x-1]))

	y_a_t[0] = exp(a_a_t[0]) * A_a * exp(z_g_t[0]) * yG_a_t[0] * k_a_t[-1] ^ ρ_a * nP_a_t[0] ^ (1 - ρ_a) - FC_a

	y_b_t[0] = exp(a_b_t[0]) * A_b * exp(z_g_t[0]) * yG_b_t[0] * k_b_t[-1] ^ ρ_b * nP_b_t[0] ^ (1 - ρ_b) - FC_b

	rk_a_t[0] = mcr_a_t[0] * exp(a_a_t[0]) * A_a * exp(z_g_t[0]) * ρ_a * (k_a_t[-1] / nP_a_t[0]) ^ (ρ_a - 1) * yG_a_t[0]

	rk_b_t[0] = mcr_b_t[0] * exp(a_b_t[0]) * A_b * exp(z_g_t[0]) * ρ_b * (k_b_t[-1] / nP_b_t[0]) ^ (ρ_b - 1) * yG_b_t[0]

	wr_a_t[0] * (1 + tausc_a_t[0]) = mcr_a_t[0] * exp(a_a_t[0]) * A_a * exp(z_g_t[0]) * (1 - ρ_a) * (k_a_t[-1] / nP_a_t[0]) ^ ρ_a * yG_a_t[0] - (wr_a_t[0] * (1 + tausc_a_t[0]) * upsilon_n_a * (nP_a_t[0] - nP_a_t[-1])) + (betta_a * upsilon_n_a * (lambda_r_a_t[1] / lambda_r_a_t[0] * wr_a_t[1] * (1 + tausc_a_t[1]) * (nP_a_t[1] - nP_a_t[0])))

	wr_b_t[0] * (1 + tausc_b_t[0]) = mcr_b_t[0] * exp(a_b_t[0]) * A_b * exp(z_g_t[0]) * (1 - ρ_b) * (k_b_t[-1] / nP_b_t[0]) ^ ρ_b * yG_b_t[0] - (wr_b_t[0] * (1 + tausc_b_t[0]) * upsilon_n_b * (nP_b_t[0] - nP_b_t[-1])) + (betta_b * upsilon_n_b * (lambda_r_b_t[1] / lambda_r_b_t[0] * wr_b_t[1] * (1 + tausc_b_t[1]) * (nP_b_t[1] - nP_b_t[0])))

	k_o_a_t[0] = (1 - δ_a) * k_o_a_t[-1] + ((in_o_a_t[0] - (in_o_a_t[0] * (upsilon_a / 2 * (in_o_a_t[0] / in_o_a_t[-1] - 1) ^ 2))) * exp(e_in_a_t[0]))

	k_o_b_t[0] = (1 - δ_b) * k_o_b_t[-1] + ((in_o_b_t[0] - (in_o_b_t[0] * (upsilon_b / 2 * (in_o_b_t[0] / in_o_b_t[-1] - 1) ^ 2))) * exp(e_in_b_t[0]))

	1 = betta_a * (lambda_o_a_t[1] / lambda_o_a_t[0]) / pi_a_t[1] * (1 + Rk_a_t[1])

	1 = betta_b * (lambda_o_b_t[1] / lambda_o_b_t[0]) / pi_b_t[1] * (1 + Rk_b_t[1])

	Rk_a_t[0] = pi_a_t[0] * (q_a_t[0] * (1 - δ_a) + ((1 - tauk_a_t) * rk_a_t[0]) + (tauk_a_t * δ_a)) / q_a_t[-1] - 1

	Rk_b_t[0] = pi_b_t[0] * (q_b_t[0] * (1 - δ_b) + ((1 - tauk_b_t) * rk_b_t[0]) + (tauk_b_t * δ_b)) / q_b_t[-1] - 1

	1 = q_a_t[0] * (1 - (upsilon_a / 2 * (in_o_a_t[0] / in_o_a_t[-1] - 1) ^ 2) - (upsilon_a * (in_o_a_t[0] / in_o_a_t[-1]) * (in_o_a_t[0] / in_o_a_t[-1] - 1))) * exp(e_in_a_t[0]) + (betta_a * (lambda_o_a_t[1] / lambda_o_a_t[0]) * q_a_t[1] * (upsilon_a * (in_o_a_t[1] / in_o_a_t[0]) ^ 2 * (in_o_a_t[1] / in_o_a_t[0] - 1)) * exp(e_in_a_t[1]))

	1 = q_b_t[0] * (1 - (upsilon_b / 2 * (in_o_b_t[0] / in_o_b_t[-1] - 1) ^ 2) - (upsilon_b * (in_o_b_t[0] / in_o_b_t[-1]) * (in_o_b_t[0] / in_o_b_t[-1] - 1))) * exp(e_in_b_t[0]) + (betta_b * (lambda_o_b_t[1] / lambda_o_b_t[0]) * q_b_t[1] * (upsilon_b * (in_o_b_t[1] / in_o_b_t[0]) ^ 2 * (in_o_b_t[1] / in_o_b_t[0] - 1)) * exp(e_in_b_t[1]))

	1 - theta_a_t[0] + (theta_a_t[0] * mcr_a_t[0] * pr_aa_t[0] ^ (-1)) + (betta_a * (lambda_o_a_t[1] / lambda_o_a_t[0] * upsilon_p_a * (pi_aa_t[1] / (pi_aa_t[0] ^ xip_a * π_ts ^ (1 - xip_a)) - 1) * pi_aa_t[1] ^ 2 / pi_a_t[1] * y_a_t[1] / y_a_t[0] * 1 / (pi_aa_t[0] ^ xip_a * π_ts ^ (1 - xip_a)))) = upsilon_p_a * (pi_aa_t[0] / (pi_aa_t[-1] ^ xip_a * π_ts ^ (1 - xip_a)) - 1) * pi_aa_t[0] / (pi_aa_t[-1] ^ xip_a * π_ts ^ (1 - xip_a))

	1 - theta_b_t[0] + (theta_b_t[0] * mcr_b_t[0] * pr_bb_t[0] ^ (-1)) + (betta_b * (lambda_o_b_t[1] / lambda_o_b_t[0] * upsilon_p_b * (pi_bb_t[1] / (pi_bb_t[0] ^ xip_b * π_ts ^ (1 - xip_b)) - 1) * pi_bb_t[1] ^ 2 / pi_b_t[1] * y_b_t[1] / y_b_t[0] * 1 / (pi_bb_t[0] ^ xip_b * π_ts ^ (1 - xip_b)))) = upsilon_p_b * (pi_bb_t[0] / (pi_bb_t[-1] ^ xip_b * π_ts ^ (1 - xip_b)) - 1) * pi_bb_t[0] / (pi_bb_t[-1] ^ xip_b * π_ts ^ (1 - xip_b))

	pr_ba_t[0] = rer_ba_t[0] * pr_aa_t[0]

	pr_ab_t[0] = pr_bb_t[0] * (1 / rer_ba_t[0])

	pr_ca_t[0] = rer_ca_t[0] * pr_aa_t[0]

	pr_cb_t[0] = rer_ca_t[0] / rer_ba_t[0] * pr_bb_t[0]

	1 = n_aa * pr_aa_t[0] ^ (1 - η_a) + (n_ab * pr_ab_t[0] ^ (1 - η_a)) + (n_ac * pr_ac_t[0] ^ (1 - η_a))

	1 = n_bb * pr_bb_t[0] ^ (1 - η_b) + (n_ba * pr_ba_t[0] ^ (1 - η_b)) + (n_bc * pr_bc_t[0] ^ (1 - η_b))

	pi_a_t[0] = (n_aa * (pi_aa_t[0] * pr_aa_t[-1]) ^ (1 - η_a) + (n_ab * (pi_ab_t[0] * pr_ab_t[-1]) ^ (1 - η_a)) + (n_ac * (pi_ac_t[0] * pr_ac_t[-1]) ^ (1 - η_a))) ^ (1 / (1 - η_a))

	pi_b_t[0] = (n_bb * (pi_bb_t[0] * pr_bb_t[-1]) ^ (1 - η_b) + (n_ba * (pi_ba_t[0] * pr_ba_t[-1]) ^ (1 - η_b)) + (n_bc * (pi_bc_t[0] * pr_bc_t[-1]) ^ (1 - η_b))) ^ (1 / (1 - η_b))

	c_aa_t[0] = μ_a * (n_aa * pr_aa_t[0] ^ (-η_a) * c_r_a_t[0]) + ((1 - μ_a) * (n_aa * pr_aa_t[0] ^ (-η_a) * c_o_a_t[0]))

	c_bb_t[0] = μ_b * (n_bb * pr_bb_t[0] ^ (-η_b) * c_r_b_t[0]) + ((1 - μ_b) * (n_bb * pr_bb_t[0] ^ (-η_b) * c_o_b_t[0]))

	in_aa_t[0] = (1 - μ_a) * n_aa * pr_aa_t[0] ^ (-η_a) * in_o_a_t[0]

	in_bb_t[0] = (1 - μ_b) * (n_bb * pr_bb_t[0] ^ (-η_b) * in_o_b_t[0])

	c_ab_t[0] = (μ_a * n_ab * pr_ab_t[0] ^ (-η_a) * c_r_a_t[0] + ((1 - μ_a) * n_ab * pr_ab_t[0] ^ (-η_a) * c_o_a_t[0])) * exp(e_RoE_a_t[0])

	c_ba_t[0] = (μ_b * n_ba * pr_ba_t[0] ^ (-η_b) * c_r_b_t[0] + ((1 - μ_b) * n_ba * pr_ba_t[0] ^ (-η_b) * c_o_b_t[0])) * exp(e_RoE_b_t[0])

	in_ab_t[0] = (1 - μ_a) * n_ab * pr_ab_t[0] ^ (-η_a) * in_o_a_t[0] * exp(e_RoE_a_t[0])

	in_ba_t[0] = (1 - μ_b) * n_ba * pr_ba_t[0] ^ (-η_b) * in_o_b_t[0] * exp(e_RoE_b_t[0])

	c_ac_t[0] = μ_a * n_ac * pr_ac_t[0] ^ (-η_a) * c_r_a_t[0] + ((1 - μ_a) * n_ac * pr_ac_t[0] ^ (-η_a) * c_o_a_t[0])

	c_bc_t[0] = μ_b * n_bc * pr_bc_t[0] ^ (-η_b) * c_r_b_t[0] + ((1 - μ_b) * n_bc * pr_bc_t[0] ^ (-η_b) * c_o_b_t[0])

	in_ac_t[0] = (1 - μ_a) * n_ac * pr_ac_t[0] ^ (-η_a) * in_o_a_t[0]

	in_bc_t[0] = (1 - μ_b) * n_bc * pr_bc_t[0] ^ (-η_b) * in_o_b_t[0]

	(1 + tauc_a_t[0]) * c_r_a_t[0] = (1 - tauw_a_t[0]) * (nP_a_t[0] * wr_a_t[0] + (nG_a_t[0] * wrG_a_t[0])) + (UB_a_t * (l_r_a_t[0] - n_a_t[0])) + TR_r_a_t[0]

	(1 + tauc_b_t[0]) * c_r_b_t[0] = (1 - tauw_b_t[0]) * (nP_b_t[0] * wr_b_t[0] + (nG_b_t[0] * wrG_b_t[0])) + (UB_b_t * (l_r_b_t[0] - n_b_t[0])) + TR_r_b_t[0]

	c_a_t[0] = μ_a * c_r_a_t[0] + ((1 - μ_a) * c_o_a_t[0])

	c_b_t[0] = μ_b * c_r_b_t[0] + ((1 - μ_b) * c_o_b_t[0])

	k_a_t[0] = (1 - μ_a) * k_o_a_t[0]

	k_b_t[0] = (1 - μ_b) * k_o_b_t[0]

	in_a_t[0] = (1 - μ_a) * in_o_a_t[0]

	in_b_t[0] = (1 - μ_b) * in_o_b_t[0]

	y_a_t[0] = c_aa_t[0] + in_aa_t[0] + (pop_b / pop_a * (c_ba_t[0] + in_ba_t[0])) + (pop_c / pop_a * exp(e_RoW_a_t[0]) * (n_ca * pr_ca_t[0] ^ (-η_c) * c_c * y_c_t[0] + (n_ca * pr_ca_t[0] ^ (-η_c) * in_c * y_c_t[0]))) + cG_a_t[0] + inG_a_t[0]

	y_b_t[0] = pop_a / pop_b * (c_ab_t[0] + in_ab_t[0]) + (c_bb_t[0] + in_bb_t[0]) + (pop_c / pop_b * exp(e_RoW_b_t[0]) * (n_cb * pr_cb_t[0] ^ (-η_c) * c_c * y_c_t[0] + (n_cb * pr_cb_t[0] ^ (-η_c) * in_c * y_c_t[0]))) + cG_b_t[0] + inG_b_t[0]

	log((1 + i_policy_t[0]) / (1 + i_policy_ts)) = pop_a / (pop_b + pop_a) * log((1 + i_a_t[0]) / (1 + i_a_ts)) + (pop_b / (pop_b + pop_a) * log((1 + i_b_t[0]) / (1 + i_b_ts)))

	y_c_t[0] = exp(z_g_t[0]) * y_c_aux_t[0]

	y_c_var_t[0] = log(y_c_aux_t[0] / y_c_ts)

	pi_c_var_t[0] = pi_c_t[0] - π_ts

	i_c_var_t[0] = i_c_t[0] - i_c_ts

	y_c_var_t[0] = a11 * y_c_var_t[-1] + (a12 * pi_c_var_t[-1]) + (a13 * i_c_var_t[-1]) + (c11 * (std_eps_y_c * eps_y_c[x]))

	pi_c_var_t[0] = a21 * y_c_var_t[-1] + (a22 * pi_c_var_t[-1]) + (a23 * i_c_var_t[-1]) + (a24 * z_g_t[-1]) + (c21 * (std_eps_y_c * eps_y_c[x])) + (c22 * (std_eps_pi_c * eps_pi_c[x])) + (c24 * (std_eps_z_g * eps_z_g[x]))

	i_c_var_t[0] = a31 * y_c_var_t[-1] + (a32 * pi_c_var_t[-1]) + (a33 * i_c_var_t[-1]) + (a34 * z_g_t[-1]) + (c31 * (std_eps_y_c * eps_y_c[x])) + (c32 * (std_eps_pi_c * eps_pi_c[x])) + (c33 * (std_eps_i_c * eps_i_c[x])) + (c34 * (std_eps_z_g * eps_z_g[x]))

	z_g_t[0] = a44 * z_g_t[-1] + (c44 * (std_eps_z_g * eps_z_g[x]))

	pr_ac_t[0] = 1 / rer_ca_t[0] * 1

	pr_bc_t[0] = rer_ba_t[0] / rer_ca_t[0] * 1

	lambda_o_b_t[0] = betta_b * exp(e_rp_a_t[0]) * (1 + i_ba_t[0]) * lambda_o_b_t[1] / pi_b_t[1]

	lambda_o_a_t[0] = betta_a * exp(e_rp_b_t[0]) * (1 + i_ac_t[0]) * lambda_o_a_t[1] * Del_S_ac_t[1] / pi_a_t[1]

	lambda_o_b_t[0] = betta_b * exp(e_rp_b_t[0]) * (1 + i_bc_t[0]) * lambda_o_b_t[1] * Del_S_bc_t[1] / pi_b_t[1]

	rer_ac_t[0] * B_ac_t[0] + B_a_t[0] = (1 + i_ac_t[-1]) * rer_ac_t[0] * B_ac_t[-1] / pi_c_t[0] + ((1 + i_ba_t[-1]) * B_a_t[-1] / pi_a_t[0]) + (pr_aa_t[0] * y_a_t[0]) - c_a_t[0] - in_a_t[0] - (pr_aa_t[0] * cG_a_t[0]) - (pr_aa_t[0] * inG_a_t[0])

	rer_bc_t[0] * B_bc_t[0] + (rer_ba_t[0] * B_ba_t[0]) = (1 + i_bc_t[-1]) * rer_bc_t[0] * B_bc_t[-1] / pi_c_t[0] + ((1 + i_ba_t[-1]) * rer_ba_t[0] * B_ba_t[-1] / pi_a_t[0]) + (pr_bb_t[0] * y_b_t[0]) - c_b_t[0] - in_b_t[0] - (pr_bb_t[0] * cG_b_t[0]) - (pr_bb_t[0] * inG_b_t[0])

	B_c_t[0] = -(pop_a / pop_c * B_ac_t[0] + (pop_b / pop_c * B_bc_t[0]))

	B_a_t[0] = -pop_b / pop_a * B_ba_t[0]

	nfa_a_t[0] = rer_ac_t[0] * B_ac_t[0] - (pop_b / pop_a * B_ba_t[0])

	nfa_b_t[0] = rer_bc_t[0] * B_bc_t[0] + (rer_ba_t[0] * B_ba_t[0])

	nfa_c_t[0] = B_c_t[0]

	ca_a_t[0] = nfa_a_t[0] - nfa_a_t[-1]

	ca_b_t[0] = nfa_b_t[0] - nfa_b_t[-1]

	ca_c_t[0] = nfa_c_t[0] - nfa_c_t[-1]

	1 + i_bc_t[0] = (1 + i_c_t[0]) * (1 - (ϕ * (exp(rer_bc_t[0] * B_bc_t[0] / (pr_bb_t[0] * y_b_t[0]) - (B_bc_ts / y_b_ts)) - 1)))

	1 + i_ac_t[0] = (1 + i_c_t[0]) * (1 - (ϕ * (exp(rer_ac_t[0] * B_ac_t[0] / (pr_aa_t[0] * y_a_t[0]) - (B_ac_ts / y_a_ts)) - 1)))

	1 + i_ba_t[0] = (1 + i_a_t[0]) * (1 - (ϕ * (exp(rer_ba_t[0] * B_ba_t[0] / (pr_bb_t[0] * y_b_t[0]) - (B_ba_ts / y_b_ts)) - 1)))

	rer_bc_t[0] = rer_ba_t[0] / rer_ca_t[0]

	rer_ac_t[0] = 1 / rer_ca_t[0]

	1 = rer_ba_t[0] / rer_ba_t[-1] * pi_b_t[0] / pi_a_t[0]

	Del_S_bc_t[0] = rer_bc_t[0] / rer_bc_t[-1] * pi_b_t[0] / pi_c_t[0]

	Del_S_ac_t[0] = rer_ac_t[0] / rer_ac_t[-1] * pi_a_t[0] / pi_c_t[0]

	pi_ab_t[0] = 1 / 1 * pi_bb_t[0]

	pi_ba_t[0] = 1 * pi_aa_t[0]

	pi_ac_t[0] = Del_S_ac_t[0] * pi_c_t[0]

	pi_bc_t[0] = Del_S_bc_t[0] * pi_c_t[0]

	a_a_t[0] = ρ_a_a * a_a_t[-1] + (std_nua_a * nua_a[x])

	a_b_t[0] = ρ_a_b * a_b_t[-1] + (std_nub_a * nub_a[x])

	theta_a_t[0] / (theta_a_t[0] - 1) = ρ_etheta_a * theta_a_t[-1] / (theta_a_t[-1] - 1) + ((1 - ρ_etheta_a) * θ_a / (θ_a - 1)) + (std_nua_etheta * nua_etheta[x])

	theta_b_t[0] / (theta_b_t[0] - 1) = ρ_etheta_b * theta_b_t[-1] / (theta_b_t[-1] - 1) + ((1 - ρ_etheta_b) * θ_b / (θ_b - 1)) + (std_nub_etheta * nub_etheta[x])

	thetaw_a_t[0] / (thetaw_a_t[0] - 1) = ρ_ethetaw_a * thetaw_a_t[-1] / (thetaw_a_t[-1] - 1) + ((1 - ρ_ethetaw_a) * thetaw_a / (thetaw_a - 1)) + (std_nua_ethetaw * nua_ethetaw[x])

	thetaw_b_t[0] / (thetaw_b_t[0] - 1) = ρ_ethetaw_b * thetaw_b_t[-1] / (thetaw_b_t[-1] - 1) + ((1 - ρ_ethetaw_b) * thetaw_b / (thetaw_b - 1)) + (std_nub_ethetaw * nub_ethetaw[x])

	e_b_a_t[0] = ρ_eb_a * e_b_a_t[-1] + (std_nua_eb * nua_eb[x])

	e_b_b_t[0] = ρ_eb_b * e_b_b_t[-1] + (std_nub_eb * nub_eb[x])

	e_n_a_t[0] = ρ_en_a * e_n_a_t[-1] + (std_nua_en * nua_en[x])

	e_n_b_t[0] = ρ_en_b * e_n_b_t[-1] + (std_nub_en * nub_en[x])

	e_in_a_t[0] = ρ_ein_a * e_in_a_t[-1] + (std_nua_ein * nua_ein[x])

	e_in_b_t[0] = ρ_ein_b * e_in_b_t[-1] + (std_nub_ein * nub_ein[x])

	e_rp_a_t[0] = ρ_erp_a * e_rp_a_t[-1] + (std_nua_erp * nua_erp[x])

	e_rp_b_t[0] = ρ_erp_b * e_rp_b_t[-1] + (std_nub_erp * nub_erp[x])

	e_RoW_a_t[0] = ρ_eRoW_a * e_RoW_a_t[-1] + (std_nua_RoW * nua_RoW[x])

	e_RoW_b_t[0] = ρ_eRoW_b * e_RoW_b_t[-1] + (std_nub_RoW * nub_RoW[x])

	e_RoE_a_t[0] = ρ_eRoE_a * e_RoE_a_t[-1] + (std_nua_RoE * nua_RoE[x])

	e_RoE_b_t[0] = ρ_eRoE_b * e_RoE_b_t[-1] + (std_nub_RoE * nub_RoE[x])

	e_tau_a_t[0] = ρ_etau_a * e_tau_a_t[-1] + (ξ_b_etau_a * log(BG_a_t[-1] / BG_a_ts))

	e_tau_b_t[0] = ρ_etau_b * e_tau_b_t[-1] + (ξ_b_etau_b * log(BG_b_t[-1] / BG_b_ts))

	ex_a_t[0] = y_a_t[0] - (cG_a_t[0] + c_aa_t[0] + in_aa_t[0] + inG_a_t[0])

	ex_b_t[0] = y_b_t[0] - (cG_b_t[0] + c_bb_t[0] + in_bb_t[0] + inG_b_t[0])

	im_a_t[0] = c_a_t[0] + in_a_t[0] - (pr_aa_t[0] * (c_aa_t[0] + in_aa_t[0]))

	im_b_t[0] = c_b_t[0] + in_b_t[0] - (pr_bb_t[0] * (c_bb_t[0] + in_bb_t[0]))

	GDP_a_t[0] = y_a_t[0] + ((1 + tausc_a_t[0]) * wrG_a_t[0] * nG_a_t[0] / pr_aa_t[0])

	GDP_b_t[0] = y_b_t[0] + ((1 + tausc_b_t[0]) * wrG_b_t[0] * nG_b_t[0] / pr_bb_t[0])

	y_a_obs[0] = log(y_a_t[0]) - log(y_a_ts)

	y_b_obs[0] = log(y_b_t[0]) - log(y_b_ts)

	y_c_obs[0] = log(y_c_t[0]) - log(y_c_ts)

	dgdp_a_t[0] = y_a_ts / GDP_a_ts * y_a_t[0] / y_a_ts + ((1 - (y_a_ts / GDP_a_ts)) * nG_a_t[0] / nG_a_ts) - 1

	dgdp_b_t[0] = y_b_ts / GDP_b_ts * y_b_t[0] / y_b_ts + ((1 - (y_b_ts / GDP_b_ts)) * nG_b_t[0] / nG_b_ts) - 1

	BG_a_obs[0] = log(BG_a_t[0]) - log(BG_a_ts)

	BG_b_obs[0] = log(BG_b_t[0]) - log(BG_b_ts)

	c_a_obs[0] = log(c_a_t[0] / pr_aa_t[0]) - log(c_a_ts)

	c_b_obs[0] = log(c_b_t[0] / pr_bb_t[0]) - log(c_b_ts)

	in_a_obs[0] = log(in_a_t[0] / pr_aa_t[0]) - log(in_a_ts)

	in_b_obs[0] = log(in_b_t[0] / pr_bb_t[0]) - log(in_b_ts)

	n_a_obs[0] = n_a_t[0] - n_a_ts

	n_b_obs[0] = n_b_t[0] - n_b_ts

	wr_a_obs[0] = log(wr_a_t[0] / pr_aa_t[0]) - log(wr_a_ts)

	wr_b_obs[0] = log(wr_b_t[0] / pr_bb_t[0]) - log(wr_b_ts)

	pi_a_obs[0] = pi_aa_t[0] - π_ts

	pi_b_obs[0] = pi_bb_t[0] - π_ts

	pi_c_obs[0] = pi_c_t[0] - π_ts

	rer_ba_obs[0] = rer_ba_t[0] - 1

	ca_a_obs[0] = ca_a_t[0] / pr_aa_t[0] / y_a_t[0]

	ca_b_obs[0] = ca_b_t[0] / pr_bb_t[0] / y_b_t[0]

	ca_c_obs[0] = ca_c_t[0] / 1 / y_c_t[0]

	i_EMU_obs[0] = i_policy_t[0] - i_policy_ts

	i_c_obs[0] = i_c_t[0] - i_c_ts

	l_a_obs[0] = l_a_t[0] - l_a_ts

	l_b_obs[0] = l_b_t[0] - l_b_ts

	ur_a_obs[0] = ur_a_t[0] - ur_a_ts

	ur_b_obs[0] = ur_b_t[0] - ur_b_ts

	ur_a_dif[0] = ur_a_t[0] - ur_a_t[-1]

	ur_b_dif[0] = ur_b_t[0] - ur_b_t[-1]

	def_a_obs[0] = -(BG_a_t[0] - BG_a_t[-1]) / (GDP_a_t[0] * pr_aa_t[0])

	def_b_obs[0] = -(BG_b_t[0] - BG_b_t[-1]) / (GDP_b_t[0] * pr_bb_t[0])
end


@parameters DEREA_GEAR16 begin
	nuAGG_ecG = fispol

	fispol = coffispol * 0

	tauk_b_t = tauk_b

	tauk_a_t = tauk_a

	UB_a_t = UB_a

	UB_b_t = UB_b

	cofintintb1 = 0.87 ^ 3

	cofintinf0 = (1 - 0.87 ^ 3) * 1.93 / 4

	cofintinfb1 = (1 - 0.87 ^ 3) * 1.93 / 4

	cofintinfb2 = (1 - 0.87 ^ 3) * 1.93 / 4

	cofintinfb3 = (1 - 0.87 ^ 3) * 1.93 / 4

	cofintout = (1 - 0.87 ^ 3) * 0.28

	μ_a = 0.282477238710735000

	μ_bar_a = 0.476287322349070000

	hab_a = 0.494308239882487000

	η_a = 0.978798953069214000

	upsilon_a = 4.950940456396190000

	upsilon_p_a = 69.810486611992200000

	upsilon_w_a = 61.801387405490500000

	xip_a = 0.351187547191756000

	xiw_a = 0.507403517488228000

	η_kG_a = 0.083932208714118000

	η_nG_a = 0.074302798757985500

	ρ_etauw_a = 0.825931576173091000

	ρ_etauc_a = 0.920601158040990000

	ρ_etausc_a = 0.924865521659026000

	ρ_eg_a = 0.822356083643030000

	ρ_einG_a = 0.783423484437927000

	ρ_enG_a = 0.951019923133490000

	ρ_eTR_a = 0.843619277379409000

	ρ_eT_a = 0.533263481090525000

	ρ_emg_a = 0.896839087171709000

	ξ_b_etauw_a = -0.004672888129226880

	ξ_b_etausc_a = -0.007226040751017210

	ξ_b_eg_a = 0.096938170950780100

	ξ_b_ein_a = 0.219379534265127000

	ξ_b_eTR_a = 0.165530467096634000

	ξ_b_eT_a = 0.163396391108427000

	ξ_y_etauw_a = 0.073188801245085200

	ξ_y_etausc_a = -0.005810721894570920

	ξ_y_eg_a = 0.166475842825658000

	ξ_y_ein_a = 0.199132812845768000

	ξ_y_eTR_a = 0.197202888715513000

	ξ_y_eT_a = 0.188279768710148000

	ψ_cG_a = 0.776597272114415000

	ψ_inG_a = 0.785480757328960000

	ψ_TR_a = 0.725262270856316000

	ψ_T_a = 0.802347279850517000

	ψ_tauw_a = 0.605289321142294000

	ψ_tausc_a = 0.681118557613049000

	ψ_tauc_a = 0.561299099089667000

	ψ_nG_a = 0.518745682043223000

	ψ_mg_a = 0 * 0.757595

	ρ_a_a = 0.899238331477406000

	ρ_ein_a = 0.757438246499296000

	ρ_eb_a = 0.564543968129862000

	ρ_en_a = 0.970835725680206000

	ρ_erp_a = 0.771845035216218000

	ρ_erp_b = 0.529155487135554000

	ρ_etheta_a = 0.557694014418680000

	ρ_ethetaw_a = 0.709153568277062000

	ρ_eRoE_a = 0.936606103891553000

	ρ_eRoW_a = 0.861180514202767000

	μ_b = 0.208628385317963000

	μ_bar_b = 0.356282857869388000

	hab_b = 0.748045037838636000

	η_b = 0.893052672859960000

	upsilon_b = 4.929755999302440000

	upsilon_p_b = 67.315854957548200000

	upsilon_w_b = 79.885363045336300000

	xip_b = 0.447240087236102000

	xiw_b = 0.300897704295267000

	η_kG_b = 0.069941117409300700

	η_nG_b = 0.091619392655143900

	ρ_etauw_b = 0.842012112212371000

	ρ_etauc_b = 0.928804467566795000

	ρ_etausc_b = 0.869254031381510000

	ρ_eg_b = 0.919707454883866000

	ρ_einG_b = 0.856730081685878000

	ρ_enG_b = 0.982751143611852000

	ρ_eTR_b = 0.940556719212743000

	ρ_eT_b = 0.808108784868906000

	ρ_emg_b = 0.881236728633140000

	ξ_b_etauw_b = 0.021701933365160200

	ξ_b_etausc_b = 0.006961683797481780

	ξ_b_eg_b = 0.160924182266452000

	ξ_b_ein_b = 0.196902075163885000

	ξ_b_eTR_b = 0.127793318575280000

	ξ_b_eT_b = 0.093881033640800000

	ξ_y_etauw_b = 0.035944107701462800

	ξ_y_etausc_b = 0.016376414288795700

	ξ_y_eg_b = 0.184944995830773000

	ξ_y_ein_b = 0.188800575641822000

	ξ_y_eTR_b = 0.219552713235174000

	ξ_y_eT_b = 0.193910514397887000

	ψ_cG_b = 0.822519302825855000

	ψ_inG_b = 0.764103197722301000

	ψ_TR_b = 0.744004703867267000

	ψ_T_b = 0.297703971950222000

	ψ_tauw_b = 0.737950304365973000

	ψ_tausc_b = 0.737798429223208000

	ψ_tauc_b = 0.664352046313142000

	ψ_nG_b = 0.655850748243596000

	ψ_mg_b = 0 * 0.806443

	ρ_a_b = 0.915134443546581000

	ρ_ein_b = 0.720515979553970000

	ρ_eb_b = 0.815139919204029000

	ρ_en_b = 0.970682594671610000

	ρ_etheta_b = 0.582024312094825000

	ρ_ethetaw_b = 0.511860144017268000

	ρ_eRoE_b = 0.929338466342018000

	ρ_eRoW_b = 0.864026540437001000

	η_c = 0.477981757337902000

	a11 = 0.776167606195531000

	a12 = 0.207902765062088000

	a13 = 0.348053579664149000

	a21 = -0.053895843117779000

	a22 = 0.514680362717915000

	a23 = 0.532748186569371000

	a24 = -0.134100575515807000

	c21 = 0.466675489839798000

	c24 = 0.228228380609716000

	a31 = 0.024470606672294800

	a32 = -0.002658659969743450

	a33 = 0.925786973418931000

	a34 = -0.109029422496454000

	c31 = 0.071931190596677100

	c32 = 0.001956462802951850

	c34 = -0.108015662733109000

	a44 = 0.791628592989840000

	c11 = 1

	c22 = 1

	c33 = 1

	c44 = 1

	ξ_y_emg_a = 0

	ξ_y_emg_b = 0

	τ_a = 0

	τ_b = 0

	tauw_a = 0.3039

	tauw_b = 0.2765

	tausc_a = 0.1667

	tausc_b = 0.2459

	tauk_a = 0.2143

	tauk_b = 0.3158

	tauc_a = 0.1831

	tauc_b = 0.1960

	i_a_ts = 0.025 / 4

	i_b_ts = 0.025 / 4

	π_ts = 1.00475

	δ_a = 0.015

	δ_b = 0.015

	σ_a = 1

	σ_b = 1

	ψ_a = 10

	ψ_b = 9

	ψ_l_a = 0

	ψ_l_b = 0

	ρ_a = 0.33

	ρ_b = 0.33

	θ_a = 4

	θ_b = 4

	upsilon_n_a = 0

	upsilon_n_b = 0

	rrs_a = 0.3511

	rrs_b = 0.3511

	l_a_ts = 0.4717

	l_b_ts = 0.4013

	ur_a_ts = 0.0818

	ur_b_ts = 0.0946

	gn_a = 0.1278

	gn_b = 0.1848

	mg_a = 0.03

	mg_b = 0.03

	gc_a = 0.1112

	gc_b = 0.1006

	gTR_a = 0.1900

	gTR_b = 0.1825

	gin_a = 0.0165

	gin_b = 0.0277

	c_c = 0.6

	in_c = 0.2

	yG_a_ts = 1

	yG_b_ts = 1

	B_ba_ts = 0

	ϕ = 0.01

	pop_a = 1

	pop_b = 2.6

	pop_c = 56

	GDP_a_ts = 1

	GDP_b_ts = 0.871 * GDP_a_ts

	ξ_b_emg_a = 0

	ξ_b_emg_b = 0

	ρ_etau_a = 0

	ρ_etau_b = 0

	ξ_b_etau_a = 0 * 0.05

	ξ_b_etau_b = 0 * 0.05

	ξ_b_etauc_a = 0

	ξ_b_etauc_b = 0

	ξ_y_etauc_a = 0

	ξ_y_etauc_b = 0

	ξ_b_enG_a = 0

	ξ_b_enG_b = 0

	ξ_y_enG_a = 0

	ξ_y_enG_b = 0

	betta_a = π_ts / (1 + i_a_ts)

	betta_b = π_ts / (1 + i_b_ts)

	i_c_ts = i_a_ts

	i_Ga_ts = i_a_ts

	i_Gb_ts = i_b_ts

	i_policy_ts = i_a_ts

	Rk_a_ts = i_a_ts

	Rk_b_ts = i_b_ts

	rk_a_ts = ((1 + Rk_a_ts) / π_ts - (tauk_a * δ_a) - (1 - δ_a)) / (1 - tauk_a)

	rk_b_ts = ((1 + Rk_b_ts) / π_ts - (tauk_b * δ_b) - (1 - δ_b)) / (1 - tauk_b)

	mcr_a_ts = (1 - τ_a) * ((θ_a - 1) / θ_a)

	mcr_b_ts = (1 - τ_b) * ((θ_b - 1) / θ_b)

	in_a_ts = 0.172 * GDP_a_ts

	in_b_ts = 0.193 * GDP_b_ts

	k_a_ts = in_a_ts / δ_a

	k_b_ts = in_b_ts / δ_b

	l_o_a_ts = l_a_ts

	l_o_b_ts = l_b_ts

	l_r_a_ts = l_a_ts

	l_r_b_ts = l_b_ts

	n_a_ts = (1 - ur_a_ts) * l_a_ts

	n_b_ts = (1 - ur_b_ts) * l_b_ts

	nG_a_ts = n_a_ts * gn_a

	nG_b_ts = n_b_ts * gn_b

	nP_a_ts = n_a_ts - nG_a_ts

	nP_b_ts = n_b_ts - nG_b_ts

	n_k_a = nP_a_ts / k_a_ts

	n_k_b = nP_b_ts / k_b_ts

	wr_a_ts = rk_a_ts * n_k_a ^ (-1) * (1 - ρ_a) / (ρ_a * (1 + tausc_a))

	wr_b_ts = rk_b_ts * n_k_b ^ (-1) * (1 - ρ_b) / (ρ_b * (1 + tausc_b))

	wrG_a_ts = wr_a_ts * (1 + mg_a)

	wrG_b_ts = wr_b_ts * (1 + mg_b)

	y_a_ts = GDP_a_ts - ((1 + tausc_a) * wrG_a_ts * nG_a_ts)

	y_b_ts = GDP_b_ts - ((1 + tausc_b) * wrG_b_ts * nG_b_ts)

	A_a = wr_a_ts * (1 + tausc_a) * n_k_a ^ ρ_a / (mcr_a_ts * (1 - ρ_a))

	A_b = wr_b_ts * (1 + tausc_b) * n_k_b ^ ρ_b / (mcr_b_ts * (1 - ρ_b))

	FC_a = A_a * k_a_ts ^ ρ_a * nP_a_ts ^ (1 - ρ_a) - y_a_ts

	FC_b = A_b * k_b_ts ^ ρ_b * nP_b_ts ^ (1 - ρ_b) - y_b_ts

	BG_a_ts = 2.4 * GDP_a_ts

	BG_b_ts = 2.4 * GDP_b_ts

	cG_a_ts = GDP_a_ts * gc_a

	cG_b_ts = GDP_b_ts * gc_b

	inG_a_ts = GDP_a_ts * gin_a

	inG_b_ts = GDP_b_ts * gin_b

	kG_a_ts = inG_a_ts / δ_a

	kG_b_ts = inG_b_ts / δ_b

	z_a = yG_a_ts / (kG_a_ts ^ η_kG_a * nG_a_ts ^ η_nG_a)

	z_b = yG_b_ts / (kG_b_ts ^ η_kG_b * nG_b_ts ^ η_nG_b)

	UB_a = rrs_a * wr_a_ts * (1 - tauw_a)

	UB_b = rrs_b * wr_b_ts * (1 - tauw_b)

	c_a_ts = y_a_ts - in_a_ts - cG_a_ts - inG_a_ts

	c_b_ts = y_b_ts - in_b_ts - cG_b_ts - inG_b_ts

	y_c_ts = (y_a_ts + y_b_ts) / 2

	in_c_ts = in_c * y_c_ts

	c_c_ts = c_c * y_c_ts

	n_ab = 0.130 * GDP_a_ts / (c_a_ts + in_a_ts)

	n_ac = 0.229 * GDP_a_ts / (c_a_ts + in_a_ts)

	n_ba = 0.066 * GDP_b_ts / (c_b_ts + in_b_ts)

	n_bc = n_ac

	n_ca = (n_ab * (c_a_ts + in_a_ts) + (n_ac * (c_a_ts + in_a_ts)) - (pop_b / pop_a * n_ba * (c_b_ts + in_b_ts))) / (pop_c / pop_a * (c_c_ts + in_c_ts))

	n_cb = (n_ba * (c_b_ts + in_b_ts) + (n_bc * (c_b_ts + in_b_ts)) - (pop_a / pop_b * n_ab * (c_a_ts + in_a_ts))) / (pop_c / pop_b * (c_c_ts + in_c_ts))

	n_aa = 1 - n_ab - n_ac

	n_bb = 1 - n_ba - n_bc

	B_ac_ts = 0

	B_bc_ts = 0

	c_r_a_ts = c_a_ts

	c_r_b_ts = c_b_ts

	c_o_a_ts = c_a_ts

	c_o_b_ts = c_b_ts

	c_tild_a_ts = c_o_a_ts

	c_tild_b_ts = c_o_b_ts

	λ_o_a_ts = (c_tild_a_ts - (hab_a * c_tild_a_ts)) ^ (-σ_a) / (1 + tauc_a)

	λ_o_b_ts = (c_tild_b_ts - (hab_b * c_tild_b_ts)) ^ (-σ_b) / (1 + tauc_b)

	kappaw_a_ts = λ_o_a_ts * (wr_a_ts * (1 - tauw_a) * nP_a_ts + (wrG_a_ts * (1 - tauw_a) * nG_a_ts) + (UB_a * (l_o_a_ts - n_a_ts))) / (l_o_a_ts ^ ψ_a * n_a_ts)

	ω_o_a_ts = (1 - μ_a) * λ_o_a_ts * UB_a / (λ_o_a_ts * UB_a - (ψ_a * l_o_a_ts ^ (ψ_a - 1) * n_a_ts * kappaw_a_ts))

	ω_r_a_ts = μ_a * λ_o_a_ts * UB_a / (λ_o_a_ts * UB_a - (ψ_a * l_r_a_ts ^ (ψ_a - 1) * n_a_ts * kappaw_a_ts))

	thetaw_a = λ_o_a_ts * wr_a_ts * (1 - tauw_a) * (nP_a_ts - ((ω_o_a_ts + ω_r_a_ts) * nP_a_ts)) / (λ_o_a_ts * nP_a_ts * wr_a_ts * (1 - tauw_a) - (kappaw_a_ts * nP_a_ts * n_a_ts ^ ψ_a) - (UB_a * λ_o_a_ts * nP_a_ts) - ((ω_o_a_ts + ω_r_a_ts) * (λ_o_a_ts * wr_a_ts * (1 - tauw_a) * nP_a_ts - (UB_a * nP_a_ts * λ_o_a_ts) - (kappaw_a_ts * nP_a_ts * l_o_a_ts ^ ψ_a))))

	kappaw_b_ts = λ_o_b_ts * (wr_b_ts * (1 - tauw_b) * nP_b_ts + (wrG_b_ts * (1 - tauw_b) * nG_b_ts) + (UB_b * (l_o_b_ts - n_b_ts))) / (l_o_b_ts ^ ψ_b * n_b_ts)

	ω_o_b_ts = (1 - μ_b) * λ_o_b_ts * UB_b / (λ_o_b_ts * UB_b - (ψ_b * l_o_b_ts ^ (ψ_b - 1) * n_b_ts * kappaw_b_ts))

	ω_r_b_ts = μ_b * λ_o_b_ts * UB_b / (λ_o_b_ts * UB_b - (ψ_b * l_r_b_ts ^ (ψ_b - 1) * n_b_ts * kappaw_b_ts))

	thetaw_b = λ_o_b_ts * wr_b_ts * (1 - tauw_b) * (nP_b_ts - ((ω_o_b_ts + ω_r_b_ts) * nP_b_ts)) / (λ_o_b_ts * nP_b_ts * wr_b_ts * (1 - tauw_b) - (kappaw_b_ts * nP_b_ts * n_b_ts ^ ψ_b) - (UB_b * λ_o_b_ts * nP_b_ts) - ((ω_o_b_ts + ω_r_b_ts) * (λ_o_b_ts * wr_b_ts * (1 - tauw_b) * nP_b_ts - (UB_b * nP_b_ts * λ_o_b_ts) - (kappaw_b_ts * nP_b_ts * l_o_b_ts ^ ψ_b))))

	TR_r_a_ts = (1 + tauc_a) * c_r_a_ts - ((1 - tauw_a) * (nP_a_ts * wr_a_ts + (nG_a_ts * wrG_a_ts))) - (UB_a * (l_r_a_ts - n_a_ts))

	TR_a_ts = gTR_a * y_a_ts - ((l_a_ts - n_a_ts) * UB_a)

	TR_o_a_ts = (TR_a_ts - (μ_a * TR_r_a_ts)) / (1 - μ_a)

	T_a_ts = (cG_a_ts + inG_a_ts + ((1 + tausc_a) * wrG_a_ts * nG_a_ts) + ((l_a_ts - n_a_ts) * UB_a) + TR_a_ts - ((tauw_a + tausc_a) * (nP_a_ts * wr_a_ts + (nG_a_ts * wrG_a_ts))) - (tauk_a * (rk_a_ts - δ_a) * k_a_ts) - (τ_a * y_a_ts) - (tauc_a * c_a_ts) + ((1 + i_Ga_ts) * BG_a_ts / π_ts) - BG_a_ts) / (1 - μ_a)

	TR_r_b_ts = (1 + tauc_b) * c_r_b_ts - ((1 - tauw_b) * (nP_b_ts * wr_b_ts + (nG_b_ts * wrG_b_ts))) - (UB_b * (l_r_b_ts - n_b_ts))

	TR_b_ts = gTR_b * y_b_ts - ((l_b_ts - n_b_ts) * UB_b)

	TR_o_b_ts = (TR_b_ts - (μ_b * TR_r_b_ts)) / (1 - μ_b)

	T_b_ts = (cG_b_ts + inG_b_ts + ((1 + tausc_b) * wrG_b_ts * nG_b_ts) + ((l_b_ts - n_b_ts) * UB_b) + TR_b_ts - ((tauw_b + tausc_b) * (nP_b_ts * wr_b_ts + (nG_b_ts * wrG_b_ts))) - (tauk_b * (rk_b_ts - δ_b) * k_b_ts) - (τ_b * y_b_ts) - (tauc_b * c_b_ts) + ((1 + i_Gb_ts) * BG_b_ts / π_ts) - BG_b_ts) / (1 - μ_b)

	coffispol = 1 / (gc_a * pop_a / (pop_b + pop_a) + (gc_b * pop_b / (pop_b + pop_a)))

	std_nua_a = (0.00753802716440 ^ 2) ^ 0.5

	std_nub_a = (0.00473461040097 ^ 2) ^ 0.5

	std_nua_etheta = (0.07290560125821 ^ 2) ^ 0.5

	std_nub_etheta = (0.05103934639394 ^ 2) ^ 0.5

	std_nua_ethetaw = (0.21101449478709 ^ 2) ^ 0.5

	std_nub_ethetaw = (0.36148852251111 ^ 2) ^ 0.5

	std_nua_eb = (0.02011454200299 ^ 2) ^ 0.5

	std_nub_eb = (0.01126659878350 ^ 2) ^ 0.5

	std_nua_en = (0.02484617620910 ^ 2) ^ 0.5

	std_nub_en = (0.02414766710473 ^ 2) ^ 0.5

	std_nua_ein = (0.04644287574065 ^ 2) ^ 0.5

	std_nub_ein = (0.02432287957686 ^ 2) ^ 0.5

	std_nua_erp = (0.00428121468710 ^ 2) ^ 0.5

	std_nub_erp = (0.00718940475370 ^ 2) ^ 0.5

	std_nua_etauw = (0.00227315527636 ^ 2) ^ 0.5

	std_nub_etauw = (0.00193960315492 ^ 2) ^ 0.5

	std_nua_etausc = (0.00137848984641 ^ 2) ^ 0.5

	std_nub_etausc = (0.00153849138460 ^ 2) ^ 0.5

	std_nua_etauc = (0.00162619256566 ^ 2) ^ 0.5

	std_nub_etauc = (0.00160944093838 ^ 2) ^ 0.5

	std_nua_einG = (0.07503997122508 ^ 2) ^ 0.5

	std_nub_einG = (0.03564545677108 ^ 2) ^ 0.5

	std_nua_enG = (0.00018101663856 ^ 2) ^ 0.5

	std_nub_enG = (0.00018091979448 ^ 2) ^ 0.5

	std_nua_eTR = (0.01301741185614 ^ 2) ^ 0.5

	std_nub_eTR = (0.01013080707864 ^ 2) ^ 0.5

	std_nua_eT = (0.02793296400063 ^ 2) ^ 0.5

	std_nub_eT = (0.01273726556139 ^ 2) ^ 0.5

	std_nua_emg = (0.01084618528462 ^ 2) ^ 0.5

	std_nub_emg = (0.01137572024947 ^ 2) ^ 0.5

	std_nua_RoW = (0.05734678553545 ^ 2) ^ 0.5

	std_nub_RoW = (0.02634508120905 ^ 2) ^ 0.5

	std_nua_RoE = (0.02735018785307 ^ 2) ^ 0.5

	std_nub_RoE = (0.02686540985826 ^ 2) ^ 0.5

	std_eps_y_c = (0.00683460951211 ^ 2) ^ 0.5

	std_eps_i_c = (0.00115265055366 ^ 2) ^ 0.5

	std_eps_pi_c = (0.00532841738948 ^ 2) ^ 0.5

	std_eps_z_g = 0 ^ 0.5
end
