# GPM6 - Global Projection Model with 6 Regions
# Source: Carabenciov et al. (2013), GPM6: The Global Projection Model with 6 Regions, IMF Working Paper 13/87
# https://www.imf.org/external/pubs/ft/wp/2013/wp1387.pdf
# Implementation follows the Macroeconomic Model Data Base (MMB) version. The interest rate
# rule is the common MMB comparison rule (smoothing 0.87^3, inflation 1.93, output gap 0.28),
# not the rule from the paper.
# Output and price levels (LGDP, LGDP_BAR, LCPI, LS) are deviations from their deterministic trends.

@model GPM6_IMF13 begin
	interest[0] = RS_US[0] - (pietar_US_ss + rr_bar_US_ss)

	inflation[0] = PIE4_US[0] - pietar_US_ss

	inflationq[0] = PIE_US[0] - pietar_US_ss

	outputgap[0] = Y_US[0]

	output[0] = LGDP_US[0] - 948.33249637

	interest[0] = cofintintb1 * interest[-1] + (cofintinf0 * inflationq[0]) + (cofintinfb1 * inflationq[-1]) + (cofintinfb2 * inflationq[-2]) + (cofintinfb3 * inflationq[-3]) + (cofintout * outputgap[0])

	GROWTH_EA6[0] = growth_EA6_ss + (4 * (LGDP_EA6[0] - LGDP_EA6[-1]))

	GROWTH4_EA6[0] = growth_EA6_ss + LGDP_EA6[0] - LGDP_EA6[-4]

	GROWTH_BAR_EA6[0] = growth_EA6_ss + (4 * (LGDP_BAR_EA6[0] - LGDP_BAR_EA6[-1]))

	GROWTH4_BAR_EA6[0] = growth_EA6_ss + LGDP_BAR_EA6[0] - LGDP_BAR_EA6[-4]

	RS_EA6[0] = gamma1_EA6 * RS_EA6[-1] + ((1 - gamma1_EA6) * (RR_BAR_EA6[0] + PIE4_EA6[3] + (gamma2_EA6 * (PIE4_EA6[3] - PIETAR_EA6[0])) + (gamma4_EA6 * Y_EA6[0]))) + RESN_RS_EA6[0]

	RESN_RS_EA6[0] = lambda1_RS_EA6 * RESN_RS_EA6[-1] + (0.2396159 * innovation_41[x]) + (0.44653574 * innovation_23[x])

	PIETAR_EA6[0] = pietar_EA6_ss - (0.2396159 * innovation_41[x])

	PIE_EA6[0] = lambda1_EA6 * PIE4_EA6[4] + ((1 - lambda1_EA6) * PIE4_EA6[-1]) + (lambda2_EA6 * Y_EA6[-1]) + (lambda3_EA6 * (REER_M_EA6[0] - REER_M_EA6[-4] - (REER_M_BAR_EA6[0] - REER_M_BAR_EA6[-4])) / 4) - (1.0600479 * innovation_13[x])

	DRS_EA6[0] = RS_EA6[0] - RS_EA6[-1]

	RR_EA6[0] = RS_EA6[0] - PIE_EA6[1]

	RR_BAR_EA6[0] = ρ_EA6 * rr_bar_EA6_ss + ((1 - ρ_EA6) * RR_BAR_EA6[-1]) + (0.18400587 * innovation_46[x])

	PIE4_EA6[0] = (PIE_EA6[0] + PIE_EA6[-1] + PIE_EA6[-2] + PIE_EA6[-3]) / 4

	LGDP_BAR_EA6[0] = LGDP_BAR_EA6[-1] + ((G_EA6[0] - growth_EA6_ss) / 4) + (0.008973165299999999 * innovation_13[x] + (0.08928186744581054 * innovation_61[x])) + LGDP_BAR_EA6_drift

	G_EA6[0] = τ_EA6 * growth_EA6_ss + ((1 - τ_EA6) * G_EA6[-1]) + (0.086979835 * innovation_26[x] + (0.336871452410869 * innovation_33[x]))

	LCPI_EA6[0] = LCPI_EA6[-1] + ((PIE_EA6[0] - pietar_EA6_ss) / 4) + LCPI_EA6_drift

	E4_PIE4_EA6[0] = PIE4_EA6[4]

	E3_PIE4_EA6[0] = PIE4_EA6[3]

	E1_PIE_EA6[0] = PIE_EA6[1]

	E1_Y_EA6[0] = Y_EA6[1]

	E4_Y_EA6[0] = Y_EA6[4]

	E8_Y_EA6[0] = Y_EA6[8]

	REER_T_GAP_EA6[0] = REER_T_EA6[0] - REER_T_BAR_EA6[0]

	DOT_REER_M_EA6[0] = 4 * (REER_M_EA6[0] - REER_M_EA6[-1])

	REER_M_EA6[0] = imp_EA6_EU * (LZ_EA6[0] - LZ_EU[0]) + (imp_EA6_JA * (LZ_EA6[0] - LZ_JA[0])) + (imp_EA6_LA6 * (LZ_EA6[0] - LZ_LA6[0])) + (imp_EA6_RC6 * (LZ_EA6[0] - LZ_RC6[0])) + (imp_EA6_US * LZ_EA6[0])

	REER_M_BAR_EA6[0] = imp_EA6_EU * (LZ_BAR_EA6[0] - LZ_BAR_EU[0]) + (imp_EA6_JA * (LZ_BAR_EA6[0] - LZ_BAR_JA[0])) + (imp_EA6_LA6 * (LZ_BAR_EA6[0] - LZ_BAR_LA6[0])) + (imp_EA6_RC6 * (LZ_BAR_EA6[0] - LZ_BAR_RC6[0])) + (imp_EA6_US * LZ_BAR_EA6[0])

	DOT_REER_M_BAR_EA6[0] = 4 * (REER_M_BAR_EA6[0] - REER_M_BAR_EA6[-1])

	REER_T_EA6[0] = trade_EA6_EU * (LZ_EA6[0] - LZ_EU[0]) + (trade_EA6_JA * (LZ_EA6[0] - LZ_JA[0])) + (trade_EA6_LA6 * (LZ_EA6[0] - LZ_LA6[0])) + (trade_EA6_RC6 * (LZ_EA6[0] - LZ_RC6[0])) + (trade_EA6_US * LZ_EA6[0])

	REER_T_BAR_EA6[0] = trade_EA6_EU * (LZ_BAR_EA6[0] - LZ_BAR_EU[0]) + (trade_EA6_JA * (LZ_BAR_EA6[0] - LZ_BAR_JA[0])) + (trade_EA6_LA6 * (LZ_BAR_EA6[0] - LZ_BAR_LA6[0])) + (trade_EA6_RC6 * (LZ_BAR_EA6[0] - LZ_BAR_RC6[0])) + (trade_EA6_US * LZ_BAR_EA6[0])

	FACT_EA6[0] = spill_US_EA6 * Y_US[-1] + (spill_EU_EA6 * Y_EU[-1]) + (spill_JA_EA6 * Y_JA[-1]) + (spill_LA6_EA6 * Y_LA6[-1]) + (spill_RC6_EA6 * Y_RC6[-1])

	FACT_RES_EA6[0] = spill_EA6_EA6 * RESN_YY_EA6[0] + (spill_US_EA6 * RESN_YY_US[0]) + (spill_EU_EA6 * RESN_YY_EU[0]) + (spill_JA_EA6 * RESN_YY_JA[0]) + (spill_LA6_EA6 * RESN_YY_LA6[0]) + (spill_RC6_EA6 * RESN_YY_RC6[0])

	RESN_YY_EA6[0] = 0.5 * RESN_YY_EA6[-1] + (0.29690676 * innovation_36[x])

	Y_EA6[0] = LGDP_EA6[0] - LGDP_BAR_EA6[0]

	RR_EA6[0] - RR_US[0] = 4 * (LZ_E_EA6[0] - LZ_EA6[0]) + RR_BAR_EA6[0] - RR_BAR_US[0] - DOT_LZ_BAR_EA6[0] + RESN_RR_DIFF_EA6[0]

	RESN_RR_DIFF_EA6[0] = 0.8 * RESN_RR_DIFF_EA6[-1] + (0.3974929 * innovation_30[x])

	LZ_BAR_EA6[0] = LZ_BAR_EA6[-1] + (DOT_LZ_BAR_EA6[0] / 4) + (1.4595744 * innovation_8[x]) + LZ_BAR_EA6_drift

	DOT_LZ_BAR_EA6[0] = χ_EA6 * dot_lz_bar_EA6_ss + ((1 - χ_EA6) * DOT_LZ_BAR_EA6[-1]) + (0.099353643 * innovation_51[x])

	LZ_E_EA6[0] = ϕ_EA6 * LZ_EA6[1] + ((1 - ϕ_EA6) * (LZ_EA6[-1] + (2 * DOT_LZ_BAR_EA6[0] / 4)))

	Y_EA6[0] = beta1_EA6 * Y_EA6[-1] + (beta2_EA6 * Y_EA6[1]) - (beta3m_EA6 * (LRR_EA6[-1] - LRR_BAR_EA6[-1])) + (β_fact * FACT_EA6[0]) + (β_fact_res * FACT_RES_EA6[0]) + (beta4_EA6 * (REER_T_EA6[-1] - REER_T_BAR_EA6[-1] + REER_T_EA6[-2] - REER_T_BAR_EA6[-2] + REER_T_EA6[-3] - REER_T_BAR_EA6[-3] + REER_T_EA6[-4] - REER_T_BAR_EA6[-4]) / 4) - E2_EA6[0] + RESN_Y_EA6[0]

	RESN_Y_EA6[0] = 0.5 * RESN_Y_EA6[-1] + (0.42707092 * innovation_26[x])

	E2_EA6[0] = θ_EA6 * (spill_US_EA6 * E2_US[0] + (spill_EU_EA6 * E2_EU[0]) + (spill_JA_EA6 * E2_JA[0]))

	LZ_GAP_EA6[0] = LZ_EA6[0] - LZ_BAR_EA6[0]

	LS_EA6[0] = LZ_EA6[0] + LCPI_EA6[0] - LCPI_US[0]

	RR4_EA6[0] = (RR_EA6[0] + RR_EA6[1] + RR_EA6[2] + RR_EA6[3]) / 4

	RR4_BAR_EA6[0] = (RR_BAR_EA6[0] + RR_BAR_EA6[1] + RR_BAR_EA6[2] + RR_BAR_EA6[3]) / 4

	LRR_EA6[0] = lrrw01_EA6 * RR_EA6[0] + (lrrw04_EA6 * RR4_EA6[0]) + (lrrw12_EA6 * (RR4_EA6[0] + RR4_EA6[4] + RR4_EA6[8]) / 3) + (lrrw20_EA6 * (RR4_EA6[0] + RR4_EA6[4] + RR4_EA6[8] + RR4_EA6[12] + RR4_EA6[16]) / 5)

	LRR_BAR_EA6[0] = lrrw01_EA6 * RR_BAR_EA6[0] + (lrrw04_EA6 * RR4_BAR_EA6[0]) + (lrrw12_EA6 * (RR4_BAR_EA6[0] + RR4_BAR_EA6[4] + RR4_BAR_EA6[8]) / 3) + (lrrw20_EA6 * (RR4_BAR_EA6[0] + RR4_BAR_EA6[4] + RR4_BAR_EA6[8] + RR4_BAR_EA6[12] + RR4_BAR_EA6[16]) / 5)

	LRR_GAP_EA6[0] = LRR_EA6[0] - LRR_BAR_EA6[0]

	GROWTH_EU[0] = growth_EU_ss + (4 * (LGDP_EU[0] - LGDP_EU[-1]))

	GROWTH4_EU[0] = growth_EU_ss + LGDP_EU[0] - LGDP_EU[-4]

	GROWTH_BAR_EU[0] = growth_EU_ss + (4 * (LGDP_BAR_EU[0] - LGDP_BAR_EU[-1]))

	GROWTH4_BAR_EU[0] = growth_EU_ss + LGDP_BAR_EU[0] - LGDP_BAR_EU[-4]

	RS_EU[0] = gamma1_EU * RS_EU[-1] + ((1 - gamma1_EU) * (RR_BAR_EU[0] + PIE4_EU[3] + (gamma2_EU * (PIE4_EU[3] - PIETAR_EU)) + (gamma4_EU * Y_EU[0]))) + (0.24256049 * innovation_40[x])

	UNR_GAP_EU[0] = alpha1_EU * UNR_GAP_EU[-1] + (alpha2_EU * Y_EU[0]) + (0.050564811 * innovation_64[x])

	UNR_GAP_EU[0] = UNR_BAR_EU[0] - UNR_EU[0]

	UNR_BAR_EU[0] = UNR_BAR_EU[-1] + UNR_G_EU[0] + (0.034568337 * innovation_70[x]) + UNR_BAR_EU_drift

	UNR_G_EU[0] = (1 - alpha3_EU) * UNR_G_EU[-1] + (0.031454555 * innovation_71[x])

	PIE_EU[0] = lambda1_EU * PIE4_EU[4] + ((1 - lambda1_EU) * PIE4_EU[-1]) + (lambda2_EU * Y_EU[-1]) + (lambda3_EU * (REER_M_EU[0] - REER_M_EU[-4] - (REER_M_BAR_EU[0] - REER_M_BAR_EU[-4])) / 4) - (1.2677701 * innovation_11[x])

	DRS_EU[0] = RS_EU[0] - RS_EU[-1]

	RR_EU[0] = RS_EU[0] - PIE_EU[1]

	RR_BAR_EU[0] = ρ_EU * rr_bar_EU_ss + ((1 - ρ_EU) * RR_BAR_EU[-1]) + (0.18906575 * innovation_45[x])

	PIE4_EU[0] = (PIE_EU[0] + PIE_EU[-1] + PIE_EU[-2] + PIE_EU[-3]) / 4

	LGDP_BAR_EU[0] = LGDP_BAR_EU[-1] + ((G_EU[0] - growth_EU_ss) / 4) + (0.019028820582 * innovation_11[x] + (0.19709416434801527 * innovation_43[x])) + LGDP_BAR_EU_drift

	G_EU[0] = τ_EU * growth_EU_ss + ((1 - τ_EU) * G_EU[-1]) + (0.019101559317199996 * innovation_29[x] + (0.07474467495208538 * innovation_62[x]))

	LCPI_EU[0] = LCPI_EU[-1] + ((PIE_EU[0] - pietar_EU_ss) / 4) + LCPI_EU_drift

	E4_PIE4_EU[0] = PIE4_EU[4]

	E3_PIE4_EU[0] = PIE4_EU[3]

	E1_PIE_EU[0] = PIE_EU[1]

	E1_Y_EU[0] = Y_EU[1]

	E4_Y_EU[0] = Y_EU[4]

	E8_Y_EU[0] = Y_EU[8]

	REER_T_GAP_EU[0] = REER_T_EU[0] - REER_T_BAR_EU[0]

	DOT_REER_M_EU[0] = 4 * (REER_M_EU[0] - REER_M_EU[-1])

	REER_M_EU[0] = imp_EU_EA6 * (LZ_EU[0] - LZ_EA6[0]) + (imp_EU_JA * (LZ_EU[0] - LZ_JA[0])) + (imp_EU_LA6 * (LZ_EU[0] - LZ_LA6[0])) + (imp_EU_RC6 * (LZ_EU[0] - LZ_RC6[0])) + (imp_EU_US * LZ_EU[0])

	REER_M_BAR_EU[0] = imp_EU_EA6 * (LZ_BAR_EU[0] - LZ_BAR_EA6[0]) + (imp_EU_JA * (LZ_BAR_EU[0] - LZ_BAR_JA[0])) + (imp_EU_LA6 * (LZ_BAR_EU[0] - LZ_BAR_LA6[0])) + (imp_EU_RC6 * (LZ_BAR_EU[0] - LZ_BAR_RC6[0])) + (imp_EU_US * LZ_BAR_EU[0])

	DOT_REER_M_BAR_EU[0] = 4 * (REER_M_BAR_EU[0] - REER_M_BAR_EU[-1])

	REER_T_EU[0] = trade_EU_EA6 * (LZ_EU[0] - LZ_EA6[0]) + (trade_EU_JA * (LZ_EU[0] - LZ_JA[0])) + (trade_EU_LA6 * (LZ_EU[0] - LZ_LA6[0])) + (trade_EU_RC6 * (LZ_EU[0] - LZ_RC6[0])) + (trade_EU_US * LZ_EU[0])

	REER_T_BAR_EU[0] = trade_EU_EA6 * (LZ_BAR_EU[0] - LZ_BAR_EA6[0]) + (trade_EU_JA * (LZ_BAR_EU[0] - LZ_BAR_JA[0])) + (trade_EU_LA6 * (LZ_BAR_EU[0] - LZ_BAR_LA6[0])) + (trade_EU_RC6 * (LZ_BAR_EU[0] - LZ_BAR_RC6[0])) + (trade_EU_US * LZ_BAR_EU[0])

	FACT_EU[0] = spill_US_EU * Y_US[-1] + (spill_JA_EU * Y_JA[-1]) + (spill_EA6_EU * Y_EA6[-1]) + (spill_LA6_EU * Y_LA6[-1]) + (spill_RC6_EU * Y_RC6[-1])

	FACT_RES_EU[0] = spill_EU_EU * RESN_YY_EU[0] + (spill_US_EU * RESN_YY_US[0]) + (spill_JA_EU * RESN_YY_JA[0]) + (spill_EA6_EU * RESN_YY_EA6[0]) + (spill_LA6_EU * RESN_YY_LA6[0]) + (spill_RC6_EU * RESN_YY_RC6[0])

	RESN_YY_EU[0] = 0.5 * RESN_YY_EU[-1] + (0.28264302 * innovation_38[x])

	Y_EU[0] = LGDP_EU[0] - LGDP_BAR_EU[0]

	RR_EU[0] - RR_US[0] = 4 * (LZ_E_EU[0] - LZ_EU[0]) + RR_BAR_EU[0] - RR_BAR_US[0] + RESN_RR_DIFF_EU[0]

	RESN_RR_DIFF_EU[0] = 0.8 * RESN_RR_DIFF_EU[-1] + (2.6939031 * innovation_4[x])

	LZ_BAR_EU[0] = LZ_BAR_EU[-1] + (5.912451 * innovation_1[x]) + LZ_BAR_EU_drift

	LZ_E_EU[0] = ϕ_EU * LZ_EU[1] + ((1 - ϕ_EU) * LZ_EU[-1])

	Y_EU[0] = beta1_EU * Y_EU[-1] + (beta2_EU * Y_EU[1]) - (beta3m_EU * (LRR_EU[-1] - LRR_BAR_EU[-1])) + (β_fact * FACT_EU[0]) + (β_fact_res * FACT_RES_EU[0]) + (beta4_EU * (REER_T_EU[-1] - REER_T_BAR_EU[-1] + REER_T_EU[-2] - REER_T_BAR_EU[-2] + REER_T_EU[-3] - REER_T_BAR_EU[-3] + REER_T_EU[-4] - REER_T_BAR_EU[-4]) / 4) - E2_EU[0] + RESN_Y_EU[0]

	RESN_Y_EU[0] = 0.5 * RESN_Y_EU[-1] + (0.40701937 * innovation_29[x])

	E_EU[0] = -(0.8582 * innovation_16[x])

	BLT_EU[0] = BLT_BAR_EU[0] - (κ_EU * Y_EU[4]) - (0.8582 * innovation_16[x])

	BLT_BAR_EU[0] = BLT_BAR_EU[-1] + (0.0921 * innovation_58[x]) + BLT_BAR_EU_drift

	E2_EU[0] = θ_EU * (0.04 * (E_EU[-1] + E_EU[-9]) + (0.08 * (E_EU[-2] + E_EU[-8])) + (0.12 * (E_EU[-3] + E_EU[-7])) + (0.16 * (E_EU[-4] + E_EU[-6])) + (0.2 * E_EU[-5]))

	LZ_GAP_EU[0] = LZ_EU[0] - LZ_BAR_EU[0]

	LS_EU[0] = LZ_EU[0] + LCPI_EU[0] - LCPI_US[0]

	RR4_EU[0] = (RR_EU[0] + RR_EU[1] + RR_EU[2] + RR_EU[3]) / 4

	RR4_BAR_EU[0] = (RR_BAR_EU[0] + RR_BAR_EU[1] + RR_BAR_EU[2] + RR_BAR_EU[3]) / 4

	LRR_GAP_EU[0] = LRR_EU[0] - LRR_BAR_EU[0]

	LRR_EU[0] = lrrw01_EU * RR_EU[0] + (lrrw04_EU * RR4_EU[0]) + (lrrw12_EU * (RR4_EU[0] + RR4_EU[4] + RR4_EU[8]) / 3) + (lrrw20_EU * (RR4_EU[0] + RR4_EU[4] + RR4_EU[8] + RR4_EU[12] + RR4_EU[16]) / 5)

	LRR_BAR_EU[0] = lrrw01_EU * RR_BAR_EU[0] + (lrrw04_EU * RR4_BAR_EU[0]) + (lrrw12_EU * (RR4_BAR_EU[0] + RR4_BAR_EU[4] + RR4_BAR_EU[8]) / 3) + (lrrw20_EU * (RR4_BAR_EU[0] + RR4_BAR_EU[4] + RR4_BAR_EU[8] + RR4_BAR_EU[12] + RR4_BAR_EU[16]) / 5)

	GROWTH_JA[0] = growth_JA_ss + (4 * (LGDP_JA[0] - LGDP_JA[-1]))

	GROWTH4_JA[0] = growth_JA_ss + LGDP_JA[0] - LGDP_JA[-4]

	GROWTH_BAR_JA[0] = growth_JA_ss + (4 * (LGDP_BAR_JA[0] - LGDP_BAR_JA[-1]))

	GROWTH4_BAR_JA[0] = growth_JA_ss + LGDP_BAR_JA[0] - LGDP_BAR_JA[-4]

	RS_JA[0] = gamma1_JA * RS_JA[-1] + ((1 - gamma1_JA) * (RR_BAR_JA[0] + PIE4_JA[3] + (gamma2_JA * (PIE4_JA[3] - PIETAR_JA)) + (gamma4_JA * Y_JA[0]))) + (0.15852118 * innovation_49[x])

	UNR_GAP_JA[0] = alpha1_JA * UNR_GAP_JA[-1] + (alpha2_JA * Y_JA[0]) + (0.089843055 * innovation_60[x])

	UNR_GAP_JA[0] = UNR_BAR_JA[0] - UNR_JA[0]

	UNR_BAR_JA[0] = UNR_BAR_JA[-1] + UNR_G_JA[0] + (0.047943025 * innovation_65[x]) + UNR_BAR_JA_drift

	UNR_G_JA[0] = (1 - alpha3_JA) * UNR_G_JA[-1] + (0.045203192 * innovation_68[x])

	PIE_JA[0] = lambda1_JA * PIE4_JA[4] + ((1 - lambda1_JA) * PIE4_JA[-1]) + (lambda2_JA * Y_JA[-1]) + (lambda3_JA * (REER_M_JA[0] - REER_M_JA[-4] - (REER_M_BAR_JA[0] - REER_M_BAR_JA[-4])) / 4) - (0.87417705 * innovation_15[x])

	DRS_JA[0] = RS_JA[0] - RS_JA[-1]

	RR_JA[0] = RS_JA[0] - PIE_JA[1]

	RR_BAR_JA[0] = ρ_JA * rr_bar_JA_ss + ((1 - ρ_JA) * RR_BAR_JA[-1]) + (0.17081903 * innovation_48[x])

	PIE4_JA[0] = (PIE_JA[0] + PIE_JA[-1] + PIE_JA[-2] + PIE_JA[-3]) / 4

	LGDP_BAR_JA[0] = LGDP_BAR_JA[-1] + ((G_JA[0] - growth_JA_ss) / 4) + (0.051097803931999995 * innovation_15[x] + (0.5548801797136823 * innovation_20[x])) + LGDP_BAR_JA_drift

	G_JA[0] = τ_JA * growth_JA_ss + ((1 - τ_JA) * G_JA[-1]) + (0.0151726425928 * innovation_32[x] + (0.06871896493091696 * innovation_63[x]))

	LCPI_JA[0] = LCPI_JA[-1] + ((PIE_JA[0] - pietar_JA_ss) / 4) + LCPI_JA_drift

	E4_PIE4_JA[0] = PIE4_JA[4]

	E3_PIE4_JA[0] = PIE4_JA[3]

	E1_PIE_JA[0] = PIE_JA[1]

	E1_Y_JA[0] = Y_JA[1]

	E4_Y_JA[0] = Y_JA[4]

	E8_Y_JA[0] = Y_JA[8]

	REER_T_GAP_JA[0] = REER_T_JA[0] - REER_T_BAR_JA[0]

	DOT_REER_M_JA[0] = 4 * (REER_M_JA[0] - REER_M_JA[-1])

	REER_M_JA[0] = imp_JA_EA6 * (LZ_JA[0] - LZ_EA6[0]) + (imp_JA_EU * (LZ_JA[0] - LZ_EU[0])) + (imp_JA_LA6 * (LZ_JA[0] - LZ_LA6[0])) + (imp_JA_RC6 * (LZ_JA[0] - LZ_RC6[0])) + (imp_JA_US * LZ_JA[0])

	REER_M_BAR_JA[0] = imp_JA_EA6 * (LZ_BAR_JA[0] - LZ_BAR_EA6[0]) + (imp_JA_EU * (LZ_BAR_JA[0] - LZ_BAR_EU[0])) + (imp_JA_LA6 * (LZ_BAR_JA[0] - LZ_BAR_LA6[0])) + (imp_JA_RC6 * (LZ_BAR_JA[0] - LZ_BAR_RC6[0])) + (imp_JA_US * LZ_BAR_JA[0])

	DOT_REER_M_BAR_JA[0] = 4 * (REER_M_BAR_JA[0] - REER_M_BAR_JA[-1])

	REER_T_JA[0] = trade_JA_EA6 * (LZ_JA[0] - LZ_EA6[0]) + (trade_JA_EU * (LZ_JA[0] - LZ_EU[0])) + (trade_JA_LA6 * (LZ_JA[0] - LZ_LA6[0])) + (trade_JA_RC6 * (LZ_JA[0] - LZ_RC6[0])) + (trade_JA_US * LZ_JA[0])

	REER_T_BAR_JA[0] = trade_JA_EA6 * (LZ_BAR_JA[0] - LZ_BAR_EA6[0]) + (trade_JA_EU * (LZ_BAR_JA[0] - LZ_BAR_EU[0])) + (trade_JA_LA6 * (LZ_BAR_JA[0] - LZ_BAR_LA6[0])) + (trade_JA_RC6 * (LZ_BAR_JA[0] - LZ_BAR_RC6[0])) + (trade_JA_US * LZ_BAR_JA[0])

	FACT_JA[0] = spill_US_JA * Y_US[-1] + (spill_EU_JA * Y_EU[-1]) + (spill_EA6_JA * Y_EA6[-1]) + (spill_LA6_JA * Y_LA6[-1]) + (spill_RC6_JA * Y_RC6[-1])

	FACT_RES_JA[0] = spill_JA_JA * RESN_YY_JA[0] + (spill_US_JA * RESN_YY_US[0]) + (spill_EU_JA * RESN_YY_EU[0]) + (spill_EA6_JA * RESN_YY_EA6[0]) + (spill_LA6_JA * RESN_YY_LA6[0]) + (spill_RC6_JA * RESN_YY_RC6[0])

	RESN_YY_JA[0] = 0.5 * RESN_YY_JA[-1] + (0.26178082 * innovation_39[x])

	Y_JA[0] = LGDP_JA[0] - LGDP_BAR_JA[0]

	RR_JA[0] - RR_US[0] = 4 * (LZ_E_JA[0] - LZ_JA[0]) + RR_BAR_JA[0] - RR_BAR_US[0] + RESN_RR_DIFF_JA[0]

	RESN_RR_DIFF_JA[0] = 0.8 * RESN_RR_DIFF_JA[-1] + (0.23611706 * innovation_42[x])

	LZ_BAR_JA[0] = LZ_BAR_JA[-1] + (4.2366707 * innovation_2[x]) + LZ_BAR_JA_drift

	LZ_E_JA[0] = ϕ_JA * LZ_JA[1] + ((1 - ϕ_JA) * LZ_JA[-1])

	Y_JA[0] = beta1_JA * Y_JA[-1] + (beta2_JA * Y_JA[1]) - (beta3m_JA * (LRR_JA[-1] - LRR_BAR_JA[-1])) + (β_fact * FACT_JA[0]) + (β_fact_res * FACT_RES_JA[0]) + (beta4_JA * (REER_T_JA[-1] - REER_T_BAR_JA[-1] + REER_T_JA[-2] - REER_T_BAR_JA[-2] + REER_T_JA[-3] - REER_T_BAR_JA[-3] + REER_T_JA[-4] - REER_T_BAR_JA[-4]) / 4) - E2_JA[0] + RESN_Y_JA[0]

	RESN_Y_JA[0] = 0.5 * RESN_Y_JA[-1] + (0.3696468 * innovation_32[x])

	E_JA[0] = -(0.8582 * innovation_17[x])

	BLT_JA[0] = BLT_BAR_JA[0] - (κ_JA * Y_JA[4]) - (0.8582 * innovation_17[x])

	BLT_BAR_JA[0] = BLT_BAR_JA[-1] + (0.0921 * innovation_59[x]) + BLT_BAR_JA_drift

	E2_JA[0] = θ_JA * (0.04 * (E_JA[-1] + E_JA[-9]) + (0.08 * (E_JA[-2] + E_JA[-8])) + (0.12 * (E_JA[-3] + E_JA[-7])) + (0.16 * (E_JA[-4] + E_JA[-6])) + (0.2 * E_JA[-5]))

	LZ_GAP_JA[0] = LZ_JA[0] - LZ_BAR_JA[0]

	LS_JA[0] = LZ_JA[0] + LCPI_JA[0] - LCPI_US[0]

	RR4_JA[0] = (RR_JA[0] + RR_JA[1] + RR_JA[2] + RR_JA[3]) / 4

	RR4_BAR_JA[0] = (RR_BAR_JA[0] + RR_BAR_JA[1] + RR_BAR_JA[2] + RR_BAR_JA[3]) / 4

	LRR_GAP_JA[0] = LRR_JA[0] - LRR_BAR_JA[0]

	LRR_JA[0] = lrrw01_JA * RR_JA[0] + (lrrw04_JA * RR4_JA[0]) + (lrrw12_JA * (RR4_JA[0] + RR4_JA[4] + RR4_JA[8]) / 3) + (lrrw20_JA * (RR4_JA[0] + RR4_JA[4] + RR4_JA[8] + RR4_JA[12] + RR4_JA[16]) / 5)

	LRR_BAR_JA[0] = lrrw01_JA * RR_BAR_JA[0] + (lrrw04_JA * RR4_BAR_JA[0]) + (lrrw12_JA * (RR4_BAR_JA[0] + RR4_BAR_JA[4] + RR4_BAR_JA[8]) / 3) + (lrrw20_JA * (RR4_BAR_JA[0] + RR4_BAR_JA[4] + RR4_BAR_JA[8] + RR4_BAR_JA[12] + RR4_BAR_JA[16]) / 5)

	GROWTH_LA6[0] = growth_LA6_ss + (4 * (LGDP_LA6[0] - LGDP_LA6[-1]))

	GROWTH4_LA6[0] = growth_LA6_ss + LGDP_LA6[0] - LGDP_LA6[-4]

	GROWTH_BAR_LA6[0] = growth_LA6_ss + (4 * (LGDP_BAR_LA6[0] - LGDP_BAR_LA6[-1]))

	GROWTH4_BAR_LA6[0] = growth_LA6_ss + LGDP_BAR_LA6[0] - LGDP_BAR_LA6[-4]

	RS_LA6[0] = gamma1_LA6 * RS_LA6[-1] + ((1 - gamma1_LA6) * (RR_BAR_LA6[0] + PIE4_LA6[3] + (gamma2_LA6 * (PIE4_LA6[3] - PIETAR_LA6[0])) + (gamma4_LA6 * Y_LA6[0]))) + RESN_RS_LA6[0]

	RESN_RS_LA6[0] = lambda1_RS_LA6 * RESN_RS_LA6[-1] + (0.77354787 * innovation_18[x]) + (0.38073661 * innovation_31[x])

	PIETAR_LA6[0] = pietar_LA6_ss - (0.77354787 * innovation_18[x])

	PIE_LA6[0] = lambda1_LA6 * PIE4_LA6[4] + ((1 - lambda1_LA6) * PIE4_LA6[-1]) + (lambda2_LA6 * Y_LA6[-1]) + (lambda3_LA6 * (REER_M_LA6[0] - REER_M_LA6[-4] - (REER_M_BAR_LA6[0] - REER_M_BAR_LA6[-4])) / 4) - (2.0863281 * innovation_6[x])

	DRS_LA6[0] = RS_LA6[0] - RS_LA6[-1]

	RR_LA6[0] = RS_LA6[0] - PIE_LA6[1]

	RR_BAR_LA6[0] = ρ_LA6 * rr_bar_LA6_ss + ((1 - ρ_LA6) * RR_BAR_LA6[-1]) + (0.5051091 * innovation_21[x])

	PIE4_LA6[0] = (PIE_LA6[0] + PIE_LA6[-1] + PIE_LA6[-2] + PIE_LA6[-3]) / 4

	LGDP_BAR_LA6[0] = LGDP_BAR_LA6[-1] + ((G_LA6[0] - growth_LA6_ss) / 4) + (0.0096131329 * innovation_6[x] + (0.0956494646673633 * innovation_55[x])) + LGDP_BAR_LA6_drift

	G_LA6[0] = τ_LA6 * growth_LA6_ss + ((1 - τ_LA6) * G_LA6[-1]) + (0.0508496125 * innovation_25[x] + (0.1969397023736005 * innovation_44[x]))

	LCPI_LA6[0] = LCPI_LA6[-1] + ((PIE_LA6[0] - pietar_LA6_ss) / 4) + LCPI_LA6_drift

	E4_PIE4_LA6[0] = PIE4_LA6[4]

	E3_PIE4_LA6[0] = PIE4_LA6[3]

	E1_PIE_LA6[0] = PIE_LA6[1]

	E1_Y_LA6[0] = Y_LA6[1]

	E4_Y_LA6[0] = Y_LA6[4]

	E8_Y_LA6[0] = Y_LA6[8]

	REER_T_GAP_LA6[0] = REER_T_LA6[0] - REER_T_BAR_LA6[0]

	DOT_REER_M_LA6[0] = 4 * (REER_M_LA6[0] - REER_M_LA6[-1])

	REER_M_LA6[0] = imp_LA6_EA6 * (LZ_LA6[0] - LZ_EA6[0]) + (imp_LA6_EU * (LZ_LA6[0] - LZ_EU[0])) + (imp_LA6_JA * (LZ_LA6[0] - LZ_JA[0])) + (imp_LA6_RC6 * (LZ_LA6[0] - LZ_RC6[0])) + (imp_LA6_US * LZ_LA6[0])

	REER_M_BAR_LA6[0] = imp_LA6_EA6 * (LZ_BAR_LA6[0] - LZ_BAR_EA6[0]) + (imp_LA6_EU * (LZ_BAR_LA6[0] - LZ_BAR_EU[0])) + (imp_LA6_JA * (LZ_BAR_LA6[0] - LZ_BAR_JA[0])) + (imp_LA6_RC6 * (LZ_BAR_LA6[0] - LZ_BAR_RC6[0])) + (imp_LA6_US * LZ_BAR_LA6[0])

	DOT_REER_M_BAR_LA6[0] = 4 * (REER_M_BAR_LA6[0] - REER_M_BAR_LA6[-1])

	REER_T_LA6[0] = trade_LA6_EA6 * (LZ_LA6[0] - LZ_EA6[0]) + (trade_LA6_EU * (LZ_LA6[0] - LZ_EU[0])) + (trade_LA6_JA * (LZ_LA6[0] - LZ_JA[0])) + (trade_LA6_RC6 * (LZ_LA6[0] - LZ_RC6[0])) + (trade_LA6_US * LZ_LA6[0])

	REER_T_BAR_LA6[0] = trade_LA6_EA6 * (LZ_BAR_LA6[0] - LZ_BAR_EA6[0]) + (trade_LA6_EU * (LZ_BAR_LA6[0] - LZ_BAR_EU[0])) + (trade_LA6_JA * (LZ_BAR_LA6[0] - LZ_BAR_JA[0])) + (trade_LA6_RC6 * (LZ_BAR_LA6[0] - LZ_BAR_RC6[0])) + (trade_LA6_US * LZ_BAR_LA6[0])

	FACT_LA6[0] = spill_US_LA6 * Y_US[-1] + (spill_EU_LA6 * Y_EU[-1]) + (spill_JA_LA6 * Y_JA[-1]) + (spill_EA6_LA6 * Y_EA6[-1]) + (spill_RC6_LA6 * Y_RC6[-1])

	FACT_RES_LA6[0] = spill_LA6_LA6 * RESN_YY_LA6[0] + (spill_US_LA6 * RESN_YY_US[0]) + (spill_EU_LA6 * RESN_YY_EU[0]) + (spill_JA_LA6 * RESN_YY_JA[0]) + (spill_EA6_LA6 * RESN_YY_EA6[0]) + (spill_RC6_LA6 * RESN_YY_RC6[0])

	RESN_YY_LA6[0] = 0.5 * RESN_YY_LA6[-1] + (0.30749163 * innovation_35[x])

	Y_LA6[0] = LGDP_LA6[0] - LGDP_BAR_LA6[0]

	RR_LA6[0] - RR_US[0] = 4 * (LZ_E_LA6[0] - LZ_LA6[0]) + RR_BAR_LA6[0] - RR_BAR_US[0] - DOT_LZ_BAR_LA6[0] + RESN_RR_DIFF_LA6[0]

	RESN_RR_DIFF_LA6[0] = 0.8 * RESN_RR_DIFF_LA6[-1] + (1.6574864 * innovation_7[x])

	LZ_BAR_LA6[0] = LZ_BAR_LA6[-1] + (DOT_LZ_BAR_LA6[0] / 4) + (3.7339192 * innovation_3[x]) + LZ_BAR_LA6_drift

	DOT_LZ_BAR_LA6[0] = χ_LA6 * dot_lz_bar_LA6_ss + ((1 - χ_LA6) * DOT_LZ_BAR_LA6[-1]) + (0.099273291 * innovation_52[x])

	LZ_E_LA6[0] = ϕ_LA6 * LZ_LA6[1] + ((1 - ϕ_LA6) * (LZ_LA6[-1] + (2 * DOT_LZ_BAR_LA6[0] / 4)))

	Y_LA6[0] = beta1_LA6 * Y_LA6[-1] + (beta2_LA6 * Y_LA6[1]) - (beta3m_LA6 * (LRR_LA6[-1] - LRR_BAR_LA6[-1])) + (β_fact * FACT_LA6[0]) + (β_fact_res * FACT_RES_LA6[0]) + (beta4_LA6 * (REER_T_LA6[-1] - REER_T_BAR_LA6[-1] + REER_T_LA6[-2] - REER_T_BAR_LA6[-2] + REER_T_LA6[-3] - REER_T_BAR_LA6[-3] + REER_T_LA6[-4] - REER_T_BAR_LA6[-4]) / 4) - E2_LA6[0] + RESN_Y_LA6[0]

	RESN_Y_LA6[0] = 0.5 * RESN_Y_LA6[-1] + (0.44125989 * innovation_25[x])

	E2_LA6[0] = θ_LA6 * (spill_US_LA6 * E2_US[0] + (spill_EU_LA6 * E2_EU[0]) + (spill_JA_LA6 * E2_JA[0]))

	LZ_GAP_LA6[0] = LZ_LA6[0] - LZ_BAR_LA6[0]

	LS_LA6[0] = LZ_LA6[0] + LCPI_LA6[0] - LCPI_US[0]

	RR4_LA6[0] = (RR_LA6[0] + RR_LA6[1] + RR_LA6[2] + RR_LA6[3]) / 4

	RR4_BAR_LA6[0] = (RR_BAR_LA6[0] + RR_BAR_LA6[1] + RR_BAR_LA6[2] + RR_BAR_LA6[3]) / 4

	LRR_LA6[0] = lrrw01_LA6 * RR_LA6[0] + (lrrw04_LA6 * RR4_LA6[0]) + (lrrw12_LA6 * (RR4_LA6[0] + RR4_LA6[4] + RR4_LA6[8]) / 3) + (lrrw20_LA6 * (RR4_LA6[0] + RR4_LA6[4] + RR4_LA6[8] + RR4_LA6[12] + RR4_LA6[16]) / 5)

	LRR_BAR_LA6[0] = lrrw01_LA6 * RR_BAR_LA6[0] + (lrrw04_LA6 * RR4_BAR_LA6[0]) + (lrrw12_LA6 * (RR4_BAR_LA6[0] + RR4_BAR_LA6[4] + RR4_BAR_LA6[8]) / 3) + (lrrw20_LA6 * (RR4_BAR_LA6[0] + RR4_BAR_LA6[4] + RR4_BAR_LA6[8] + RR4_BAR_LA6[12] + RR4_BAR_LA6[16]) / 5)

	LRR_GAP_LA6[0] = LRR_LA6[0] - LRR_BAR_LA6[0]

	GROWTH_RC6[0] = growth_RC6_ss + (4 * (LGDP_RC6[0] - LGDP_RC6[-1]))

	GROWTH4_RC6[0] = growth_RC6_ss + LGDP_RC6[0] - LGDP_RC6[-4]

	GROWTH_BAR_RC6[0] = growth_RC6_ss + (4 * (LGDP_BAR_RC6[0] - LGDP_BAR_RC6[-1]))

	GROWTH4_BAR_RC6[0] = growth_RC6_ss + LGDP_BAR_RC6[0] - LGDP_BAR_RC6[-4]

	RS_RC6[0] = gamma1_RC6 * RS_RC6[-1] + ((1 - gamma1_RC6) * (RR_BAR_RC6[0] + PIE4_RC6[3] + (gamma2_RC6 * (PIE4_RC6[3] - PIETAR_RC6[0])) + (gamma4_RC6 * Y_RC6[0]))) + RESN_RS_RC6[0]

	RESN_RS_RC6[0] = lambda1_RS_RC6 * RESN_RS_RC6[-1] + (0.41540098 * innovation_27[x]) + (0.44647719 * innovation_24[x])

	PIETAR_RC6[0] = pietar_RC6_ss - (0.41540098 * innovation_27[x])

	PIE_RC6[0] = lambda1_RC6 * PIE4_RC6[4] + ((1 - lambda1_RC6) * PIE4_RC6[-1]) + (lambda2_RC6 * Y_RC6[-1]) + (lambda3_RC6 * (REER_M_RC6[0] - REER_M_RC6[-4] - (REER_M_BAR_RC6[0] - REER_M_BAR_RC6[-4])) / 4) - (1.3712129 * innovation_10[x])

	DRS_RC6[0] = RS_RC6[0] - RS_RC6[-1]

	RR_RC6[0] = RS_RC6[0] - PIE_RC6[1]

	RR_BAR_RC6[0] = ρ_RC6 * rr_bar_RC6_ss + ((1 - ρ_RC6) * RR_BAR_RC6[-1]) + (0.18099423 * innovation_47[x])

	PIE4_RC6[0] = (PIE_RC6[0] + PIE_RC6[-1] + PIE_RC6[-2] + PIE_RC6[-3]) / 4

	LGDP_BAR_RC6[0] = LGDP_BAR_RC6[-1] + ((G_RC6[0] - growth_RC6_ss) / 4) + (0.0094672238 * innovation_10[x] + (0.09419768745276796 * innovation_56[x])) + LGDP_BAR_RC6_drift

	G_RC6[0] = τ_RC6 * growth_RC6_ss + ((1 - τ_RC6) * G_RC6[-1]) + (0.0121264215 * innovation_22[x] + (0.04696542851859156 * innovation_66[x]))

	LCPI_RC6[0] = LCPI_RC6[-1] + ((PIE_RC6[0] - pietar_RC6_ss) / 4) + LCPI_RC6_drift

	E4_PIE4_RC6[0] = PIE4_RC6[4]

	E3_PIE4_RC6[0] = PIE4_RC6[3]

	E1_PIE_RC6[0] = PIE_RC6[1]

	E1_Y_RC6[0] = Y_RC6[1]

	E4_Y_RC6[0] = Y_RC6[4]

	E8_Y_RC6[0] = Y_RC6[8]

	REER_T_GAP_RC6[0] = REER_T_RC6[0] - REER_T_BAR_RC6[0]

	DOT_REER_M_RC6[0] = 4 * (REER_M_RC6[0] - REER_M_RC6[-1])

	REER_M_RC6[0] = imp_RC6_EA6 * (LZ_RC6[0] - LZ_EA6[0]) + (imp_RC6_EU * (LZ_RC6[0] - LZ_EU[0])) + (imp_RC6_JA * (LZ_RC6[0] - LZ_JA[0])) + (imp_RC6_LA6 * (LZ_RC6[0] - LZ_LA6[0])) + (imp_RC6_US * LZ_RC6[0])

	REER_M_BAR_RC6[0] = imp_RC6_EA6 * (LZ_BAR_RC6[0] - LZ_BAR_EA6[0]) + (imp_RC6_EU * (LZ_BAR_RC6[0] - LZ_BAR_EU[0])) + (imp_RC6_JA * (LZ_BAR_RC6[0] - LZ_BAR_JA[0])) + (imp_RC6_LA6 * (LZ_BAR_RC6[0] - LZ_BAR_LA6[0])) + (imp_RC6_US * LZ_BAR_RC6[0])

	DOT_REER_M_BAR_RC6[0] = 4 * (REER_M_BAR_RC6[0] - REER_M_BAR_RC6[-1])

	REER_T_RC6[0] = trade_RC6_EA6 * (LZ_RC6[0] - LZ_EA6[0]) + (trade_RC6_EU * (LZ_RC6[0] - LZ_EU[0])) + (trade_RC6_JA * (LZ_RC6[0] - LZ_JA[0])) + (trade_RC6_LA6 * (LZ_RC6[0] - LZ_LA6[0])) + (trade_RC6_US * LZ_RC6[0])

	REER_T_BAR_RC6[0] = trade_RC6_EA6 * (LZ_BAR_RC6[0] - LZ_BAR_EA6[0]) + (trade_RC6_EU * (LZ_BAR_RC6[0] - LZ_BAR_EU[0])) + (trade_RC6_JA * (LZ_BAR_RC6[0] - LZ_BAR_JA[0])) + (trade_RC6_LA6 * (LZ_BAR_RC6[0] - LZ_BAR_LA6[0])) + (trade_RC6_US * LZ_BAR_RC6[0])

	FACT_RC6[0] = spill_US_RC6 * Y_US[-1] + (spill_EU_RC6 * Y_EU[-1]) + (spill_JA_RC6 * Y_JA[-1]) + (spill_EA6_RC6 * Y_EA6[-1]) + (spill_LA6_RC6 * Y_LA6[-1])

	FACT_RES_RC6[0] = spill_RC6_RC6 * RESN_YY_RC6[0] + (spill_US_RC6 * RESN_YY_US[0]) + (spill_EU_RC6 * RESN_YY_EU[0]) + (spill_JA_RC6 * RESN_YY_JA[0]) + (spill_EA6_RC6 * RESN_YY_EA6[0]) + (spill_LA6_RC6 * RESN_YY_LA6[0])

	RESN_YY_RC6[0] = 0.5 * RESN_YY_RC6[-1] + (0.32534853 * innovation_34[x])

	Y_RC6[0] = LGDP_RC6[0] - LGDP_BAR_RC6[0]

	RR_RC6[0] - RR_US[0] = 4 * (LZ_E_RC6[0] - LZ_RC6[0]) + RR_BAR_RC6[0] - RR_BAR_US[0] - DOT_LZ_BAR_RC6[0] + RESN_RR_DIFF_RC6[0]

	RESN_RR_DIFF_RC6[0] = 0.8 * RESN_RR_DIFF_RC6[-1] + (0.67695256 * innovation_19[x])

	LZ_BAR_RC6[0] = LZ_BAR_RC6[-1] + (DOT_LZ_BAR_RC6[0] / 4) + (2.6651443 * innovation_5[x]) + LZ_BAR_RC6_drift

	DOT_LZ_BAR_RC6[0] = χ_RC6 * dot_lz_bar_RC6_ss + ((1 - χ_RC6) * DOT_LZ_BAR_RC6[-1]) + (0.099196996 * innovation_53[x])

	LZ_E_RC6[0] = ϕ_RC6 * LZ_RC6[1] + ((1 - ϕ_RC6) * (LZ_RC6[-1] + (2 * DOT_LZ_BAR_RC6[0] / 4)))

	Y_RC6[0] = beta1_RC6 * Y_RC6[-1] + (beta2_RC6 * Y_RC6[1]) - (beta3m_RC6 * (LRR_RC6[-1] - LRR_BAR_RC6[-1])) + (β_fact * FACT_RC6[0]) + (β_fact_res * FACT_RES_RC6[0]) + (beta4_RC6 * (REER_T_RC6[-1] - REER_T_BAR_RC6[-1] + REER_T_RC6[-2] - REER_T_BAR_RC6[-2] + REER_T_RC6[-3] - REER_T_BAR_RC6[-3] + REER_T_RC6[-4] - REER_T_BAR_RC6[-4]) / 4) - E2_RC6[0] + RESN_Y_RC6[0]

	RESN_Y_RC6[0] = 0.5 * RESN_Y_RC6[-1] + (0.48555677 * innovation_22[x])

	E2_RC6[0] = θ_RC6 * (spill_US_RC6 * E2_US[0] + (spill_EU_RC6 * E2_EU[0]) + (spill_JA_RC6 * E2_JA[0]))

	LZ_GAP_RC6[0] = LZ_RC6[0] - LZ_BAR_RC6[0]

	LS_RC6[0] = LZ_RC6[0] + LCPI_RC6[0] - LCPI_US[0]

	RR4_RC6[0] = (RR_RC6[0] + RR_RC6[1] + RR_RC6[2] + RR_RC6[3]) / 4

	RR4_BAR_RC6[0] = (RR_BAR_RC6[0] + RR_BAR_RC6[1] + RR_BAR_RC6[2] + RR_BAR_RC6[3]) / 4

	LRR_RC6[0] = lrrw01_RC6 * RR_RC6[0] + (lrrw04_RC6 * RR4_RC6[0]) + (lrrw12_RC6 * (RR4_RC6[0] + RR4_RC6[4] + RR4_RC6[8]) / 3) + (lrrw20_RC6 * (RR4_RC6[0] + RR4_RC6[4] + RR4_RC6[8] + RR4_RC6[12] + RR4_RC6[16]) / 5)

	LRR_BAR_RC6[0] = lrrw01_RC6 * RR_BAR_RC6[0] + (lrrw04_RC6 * RR4_BAR_RC6[0]) + (lrrw12_RC6 * (RR4_BAR_RC6[0] + RR4_BAR_RC6[4] + RR4_BAR_RC6[8]) / 3) + (lrrw20_RC6 * (RR4_BAR_RC6[0] + RR4_BAR_RC6[4] + RR4_BAR_RC6[8] + RR4_BAR_RC6[12] + RR4_BAR_RC6[16]) / 5)

	LRR_GAP_RC6[0] = LRR_RC6[0] - LRR_BAR_RC6[0]

	GROWTH_US[0] = growth_US_ss + (4 * (LGDP_US[0] - LGDP_US[-1]))

	GROWTH4_US[0] = growth_US_ss + LGDP_US[0] - LGDP_US[-4]

	GROWTH_BAR_US[0] = growth_US_ss + (4 * (LGDP_BAR_US[0] - LGDP_BAR_US[-1]))

	GROWTH4_BAR_US[0] = growth_US_ss + LGDP_BAR_US[0] - LGDP_BAR_US[-4]

	UNR_GAP_US[0] = alpha1_US * UNR_GAP_US[-1] + (alpha2_US * Y_US[0]) + (0.09887428 * innovation_54[x])

	UNR_GAP_US[0] = UNR_BAR_US[0] - UNR_US[0]

	UNR_BAR_US[0] = UNR_BAR_US[-1] + UNR_G_US[0] + (0.04628641 * innovation_67[x]) + UNR_BAR_US_drift

	UNR_G_US[0] = (1 - alpha3_US) * UNR_G_US[-1] + (0.043001755 * innovation_69[x])

	PIE_US[0] = lambda1_US * PIE4_US[4] + ((1 - lambda1_US) * PIE4_US[-1]) + (lambda2_US * Y_US[-1]) + (lambda3_US * (REER_M_US[0] - REER_M_US[-4] - (REER_M_BAR_US[0] - REER_M_BAR_US[-4])) / 4) - (1.3831225 * innovation_9[x])

	DRS_US[0] = RS_US[0] - RS_US[-1]

	RR_US[0] = RS_US[0] - PIE_US[1]

	RR_BAR_US[0] = ρ_US * rr_bar_US_ss + ((1 - ρ_US) * RR_BAR_US[-1]) + (1.1771827 * innovation_12[x])

	PIE4_US[0] = (PIE_US[0] + PIE_US[-1] + PIE_US[-2] + PIE_US[-3]) / 4

	LGDP_BAR_US[0] = LGDP_BAR_US[-1] + ((G_US[0] - growth_US_ss) / 4) + (0.00266265 * innovation_9[x] + (0.02897792772055138 * innovation_72[x])) + LGDP_BAR_US_drift

	G_US[0] = τ_US * growth_US_ss + ((1 - τ_US) * G_US[-1]) + (0.25672629 * innovation_14[x] + (0.1414186056459188 * innovation_50[x]))

	LCPI_US[0] = LCPI_US[-1] + ((PIE_US[0] - pietar_US_ss) / 4) + LCPI_US_drift

	E4_PIE4_US[0] = PIE4_US[4]

	E3_PIE4_US[0] = PIE4_US[3]

	E1_PIE_US[0] = PIE_US[1]

	E1_Y_US[0] = Y_US[1]

	E4_Y_US[0] = Y_US[4]

	E8_Y_US[0] = Y_US[8]

	REER_T_GAP_US[0] = REER_T_US[0] - REER_T_BAR_US[0]

	DOT_REER_M_US[0] = 4 * (REER_M_US[0] - REER_M_US[-1])

	REER_M_US[0] = imp_US_EA6 * -LZ_EA6[0] + (imp_US_EU * -LZ_EU[0]) + (imp_US_JA * -LZ_JA[0]) + (imp_US_LA6 * -LZ_LA6[0]) + (imp_US_RC6 * -LZ_RC6[0])

	REER_M_BAR_US[0] = imp_US_EA6 * -LZ_BAR_EA6[0] + (imp_US_EU * -LZ_BAR_EU[0]) + (imp_US_JA * -LZ_BAR_JA[0]) + (imp_US_LA6 * -LZ_BAR_LA6[0]) + (imp_US_RC6 * -LZ_BAR_RC6[0])

	DOT_REER_M_BAR_US[0] = 4 * (REER_M_BAR_US[0] - REER_M_BAR_US[-1])

	REER_T_US[0] = trade_US_EA6 * -LZ_EA6[0] + (trade_US_EU * -LZ_EU[0]) + (trade_US_JA * -LZ_JA[0]) + (trade_US_LA6 * -LZ_LA6[0]) + (trade_US_RC6 * -LZ_RC6[0])

	REER_T_BAR_US[0] = trade_US_EA6 * -LZ_BAR_EA6[0] + (trade_US_EU * -LZ_BAR_EU[0]) + (trade_US_JA * -LZ_BAR_JA[0]) + (trade_US_LA6 * -LZ_BAR_LA6[0]) + (trade_US_RC6 * -LZ_BAR_RC6[0])

	FACT_US[0] = spill_EU_US * Y_EU[-1] + (spill_JA_US * Y_JA[-1]) + (spill_EA6_US * Y_EA6[-1]) + (spill_LA6_US * Y_LA6[-1]) + (spill_RC6_US * Y_RC6[-1])

	FACT_RES_US[0] = spill_US_US * RESN_YY_US[0] + (spill_EU_US * RESN_YY_EU[0]) + (spill_JA_US * RESN_YY_JA[0]) + (spill_EA6_US * RESN_YY_EA6[0]) + (spill_LA6_US * RESN_YY_LA6[0]) + (spill_RC6_US * RESN_YY_RC6[0])

	RESN_YY_US[0] = 0.5 * RESN_YY_US[-1] + (0.28915748 * innovation_37[x])

	Y_US[0] = LGDP_US[0] - LGDP_BAR_US[0]

	Y_US[0] = beta1_US * Y_US[-1] + (beta2_US * Y_US[1]) - (beta3m_US * (LRR_US[-1] - LRR_BAR_US[-1])) + (β_fact * FACT_US[0]) + (β_fact_res * FACT_RES_US[0]) + (beta4_US * (REER_T_US[-1] - REER_T_BAR_US[-1] + REER_T_US[-2] - REER_T_BAR_US[-2] + REER_T_US[-3] - REER_T_BAR_US[-3] + REER_T_US[-4] - REER_T_BAR_US[-4]) / 4) - E2_US[0] + RESN_Y_US[0]

	RESN_Y_US[0] = 0.5 * RESN_Y_US[-1] + (0.41456413 * innovation_28[x])

	E_US[0] = -(0.9487 * innovation_14[x])

	BLT_US[0] = BLT_BAR_US[0] - (κ_US * Y_US[4]) - (0.9487 * innovation_14[x])

	BLT_BAR_US[0] = BLT_BAR_US[-1] + (0.0922 * innovation_57[x]) + BLT_BAR_US_drift

	E2_US[0] = θ_US * (0.04 * (E_US[-1] + E_US[-9]) + (0.08 * (E_US[-2] + E_US[-8])) + (0.12 * (E_US[-3] + E_US[-7])) + (0.16 * (E_US[-4] + E_US[-6])) + (0.2 * E_US[-5]))

	RR4_US[0] = (RR_US[0] + RR_US[1] + RR_US[2] + RR_US[3]) / 4

	RR4_BAR_US[0] = (RR_BAR_US[0] + RR_BAR_US[1] + RR_BAR_US[2] + RR_BAR_US[3]) / 4

	LRR_GAP_US[0] = LRR_US[0] - LRR_BAR_US[0]

	LRR_US[0] = lrrw01_US * RR_US[0] + (lrrw04_US * RR4_US[0]) + (lrrw12_US * (RR4_US[0] + RR4_US[4] + RR4_US[8]) / 3) + (lrrw20_US * (RR4_US[0] + RR4_US[4] + RR4_US[8] + RR4_US[12] + RR4_US[16]) / 5)

	LRR_BAR_US[0] = lrrw01_US * RR_BAR_US[0] + (lrrw04_US * RR4_BAR_US[0]) + (lrrw12_US * (RR4_BAR_US[0] + RR4_BAR_US[4] + RR4_BAR_US[8]) / 3) + (lrrw20_US * (RR4_BAR_US[0] + RR4_BAR_US[4] + RR4_BAR_US[8] + RR4_BAR_US[12] + RR4_BAR_US[16]) / 5)
end


@parameters GPM6_IMF13 begin
	LGDP_BAR_EA6[ss] = 92.8659522 | LGDP_BAR_EA6_drift

	LGDP_BAR_EU[ss] = 753.7285114 | LGDP_BAR_EU_drift

	LGDP_BAR_JA[ss] = 1319.88943261 | LGDP_BAR_JA_drift

	LGDP_BAR_LA6[ss] = 48.63118002 | LGDP_BAR_LA6_drift

	LGDP_BAR_RC6[ss] = 11.93027692 | LGDP_BAR_RC6_drift

	LGDP_BAR_US[ss] = 948.33249637 | LGDP_BAR_US_drift

	LCPI_EA6[ss] = 58.19478381 | LCPI_EA6_drift

	LCPI_EU[ss] = 29.01755959 | LCPI_EU_drift

	LCPI_JA[ss] = -1.10100714 | LCPI_JA_drift

	LCPI_LA6[ss] = 119.54175735 | LCPI_LA6_drift

	LCPI_RC6[ss] = 132.45203912 | LCPI_RC6_drift

	LCPI_US[ss] = 36.64229893 | LCPI_US_drift

	PIETAR_EU = pietar_EU_ss

	PIETAR_JA = pietar_JA_ss

	cofintintb1 = 0.87 ^ 3

	cofintinf0 = (1 - 0.87 ^ 3) * 1.93 / 4

	cofintinfb1 = (1 - 0.87 ^ 3) * 1.93 / 4

	cofintinfb2 = (1 - 0.87 ^ 3) * 1.93 / 4

	cofintinfb3 = (1 - 0.87 ^ 3) * 1.93 / 4

	cofintout = (1 - 0.87 ^ 3) * 0.28

	exp_US_EU = 0.16820

	exp_US_JA = 0.0770

	exp_US_EA6 = 0.1902

	exp_US_LA6 = 0.1776

	exp_US_RC6 = 0.3862

	exp_EU_US = 0.2021

	exp_EU_JA = 0.0381

	exp_EU_EA6 = 0.1330

	exp_EU_LA6 = 0.0385

	exp_EU_RC6 = 0.5884

	exp_JA_US = 0.2844

	exp_JA_EU = 0.1312

	exp_JA_EA6 = 0.4570

	exp_JA_LA6 = 0.0210

	exp_JA_RC6 = 0.1064

	exp_EA6_US = 0.3663

	exp_EA6_EU = 0.2275

	exp_EA6_JA = 0.1963

	exp_EA6_LA6 = 0.0309

	exp_EA6_RC6 = 0.1790

	exp_LA6_US = 0.6868

	exp_LA6_EU = 0.1109

	exp_LA6_JA = 0.0287

	exp_LA6_EA6 = 0.0619

	exp_LA6_RC6 = 0.1117

	exp_RC6_US = 0.3687

	exp_RC6_EU = 0.4524

	exp_RC6_JA = 0.0439

	exp_RC6_EA6 = 0.1080

	exp_RC6_LA6 = 0.0270

	imp_US_EU = 0.154200

	imp_US_JA = 0.083500

	imp_US_EA6 = 0.314700

	imp_US_LA6 = 0.148400

	imp_US_RC6 = 0.299200

	imp_EU_US = 0.113200

	imp_EU_JA = 0.050800

	imp_EU_EA6 = 0.258900

	imp_EU_LA6 = 0.047900

	imp_EU_RC6 = 0.529200

	imp_JA_US = 0.148900

	imp_JA_EU = 0.105900

	imp_JA_EA6 = 0.532000

	imp_JA_LA6 = 0.040600

	imp_JA_RC6 = 0.172700

	imp_EA6_US = 0.205500

	imp_EA6_EU = 0.212200

	imp_EA6_JA = 0.307400

	imp_EA6_LA6 = 0.053400

	imp_EA6_RC6 = 0.222100

	imp_LA6_US = 0.422100

	imp_LA6_EU = 0.145100

	imp_LA6_JA = 0.057600

	imp_LA6_EA6 = 0.243200

	imp_LA6_RC6 = 0.131700

	imp_RC6_US = 0.207500

	imp_RC6_EU = 0.489000

	imp_RC6_JA = 0.048600

	imp_RC6_EA6 = 0.208000

	imp_RC6_LA6 = 0.046900

	trade_US_EU = (exp_US_EU + imp_US_EU) / 2

	trade_US_JA = (exp_US_JA + imp_US_JA) / 2

	trade_US_EA6 = (exp_US_EA6 + imp_US_EA6) / 2

	trade_US_LA6 = (exp_US_LA6 + imp_US_LA6) / 2

	trade_US_RC6 = (exp_US_RC6 + imp_US_RC6) / 2

	trade_EU_US = (exp_EU_US + imp_EU_US) / 2

	trade_EU_JA = (exp_EU_JA + imp_EU_JA) / 2

	trade_EU_EA6 = (exp_EU_EA6 + imp_EU_EA6) / 2

	trade_EU_LA6 = (exp_EU_LA6 + imp_EU_LA6) / 2

	trade_EU_RC6 = (exp_EU_RC6 + imp_EU_RC6) / 2

	trade_JA_US = (exp_JA_US + imp_JA_US) / 2

	trade_JA_EU = (exp_JA_EU + imp_JA_EU) / 2

	trade_JA_EA6 = (exp_JA_EA6 + imp_JA_EA6) / 2

	trade_JA_LA6 = (exp_JA_LA6 + imp_JA_LA6) / 2

	trade_JA_RC6 = (exp_JA_RC6 + imp_JA_RC6) / 2

	trade_EA6_US = (exp_EA6_US + imp_EA6_US) / 2

	trade_EA6_EU = (exp_EA6_EU + imp_EA6_EU) / 2

	trade_EA6_JA = (exp_EA6_JA + imp_EA6_JA) / 2

	trade_EA6_LA6 = (exp_EA6_LA6 + imp_EA6_LA6) / 2

	trade_EA6_RC6 = (exp_EA6_RC6 + imp_EA6_RC6) / 2

	trade_LA6_US = (exp_LA6_US + imp_LA6_US) / 2

	trade_LA6_EU = (exp_LA6_EU + imp_LA6_EU) / 2

	trade_LA6_JA = (exp_LA6_JA + imp_LA6_JA) / 2

	trade_LA6_EA6 = (exp_LA6_EA6 + imp_LA6_EA6) / 2

	trade_LA6_RC6 = (exp_LA6_RC6 + imp_LA6_RC6) / 2

	trade_RC6_US = (exp_RC6_US + imp_RC6_US) / 2

	trade_RC6_EU = (exp_RC6_EU + imp_RC6_EU) / 2

	trade_RC6_JA = (exp_RC6_JA + imp_RC6_JA) / 2

	trade_RC6_EA6 = (exp_RC6_EA6 + imp_RC6_EA6) / 2

	trade_RC6_LA6 = (exp_RC6_LA6 + imp_RC6_LA6) / 2

	mrat_US = 0.01 * 12.710000

	mrat_EU = 0.01 * 12.910000

	mrat_JA = 0.01 * 11.080000

	mrat_EA6 = 0.01 * 16.080000

	mrat_LA6 = 0.01 * 16.080000

	mrat_RC6 = 0.01 * 18.220000

	rsize_US_EU = 1.230000

	rsize_US_JA = 2.830000

	rsize_US_EA6 = 2.350000

	rsize_US_LA6 = 6.050000

	rsize_US_RC6 = 1.640000

	rsize_EU_US = 0.810000

	rsize_EU_JA = 2.310000

	rsize_EU_EA6 = 1.910000

	rsize_EU_LA6 = 4.920000

	rsize_EU_RC6 = 1.330000

	rsize_JA_US = 0.350000

	rsize_JA_EU = 0.430000

	rsize_JA_EA6 = 0.830000

	rsize_JA_LA6 = 2.130000

	rsize_JA_RC6 = 0.580000

	rsize_EA6_US = 0.430000

	rsize_EA6_EU = 0.520000

	rsize_EA6_JA = 1.210000

	rsize_EA6_LA6 = 2.570000

	rsize_EA6_RC6 = 0.700000

	rsize_LA6_US = 0.170000

	rsize_LA6_EU = 0.200000

	rsize_LA6_JA = 0.470000

	rsize_LA6_EA6 = 0.390000

	rsize_LA6_RC6 = 0.270000

	rsize_RC6_US = 0.610000

	rsize_RC6_EU = 0.750000

	rsize_RC6_JA = 1.730000

	rsize_RC6_EA6 = 1.440000

	rsize_RC6_LA6 = 3.700000

	dY_dVA_US = 1.5

	dY_dVA_EU = 1.4

	dY_dVA_JA = 1.4

	dY_dVA_EA6 = 1.3

	dY_dVA_LA6 = 1.2

	dY_dVA_RC6 = 1.3

	dVA_dX_US = 0.88

	dVA_dX_EU = 0.89

	dVA_dX_JA = 0.89

	dVA_dX_EA6 = 0.79

	dVA_dX_LA6 = 0.69

	dVA_dX_RC6 = 0.80

	spill_US_US = 1

	spill_US_EU = dY_dVA_EU * dVA_dX_EU * imp_US_EU * mrat_US * rsize_US_EU

	spill_US_JA = dY_dVA_JA * dVA_dX_JA * imp_US_JA * mrat_US * rsize_US_JA

	spill_US_EA6 = dY_dVA_EA6 * dVA_dX_EA6 * imp_US_EA6 * mrat_US * rsize_US_EA6

	spill_US_LA6 = dY_dVA_LA6 * dVA_dX_LA6 * imp_US_LA6 * mrat_US * rsize_US_LA6

	spill_US_RC6 = dY_dVA_RC6 * dVA_dX_RC6 * imp_US_RC6 * mrat_US * rsize_US_RC6

	spill_EU_US = dY_dVA_US * dVA_dX_US * imp_EU_US * mrat_EU * rsize_EU_US

	spill_EU_EU = 1

	spill_EU_JA = dY_dVA_JA * dVA_dX_JA * imp_EU_JA * mrat_EU * rsize_EU_JA

	spill_EU_EA6 = dY_dVA_EA6 * dVA_dX_EA6 * imp_EU_EA6 * mrat_EU * rsize_EU_EA6

	spill_EU_LA6 = dY_dVA_LA6 * dVA_dX_LA6 * imp_EU_LA6 * mrat_EU * rsize_EU_LA6

	spill_EU_RC6 = dY_dVA_RC6 * dVA_dX_RC6 * imp_EU_RC6 * mrat_EU * rsize_EU_RC6

	spill_JA_US = dY_dVA_US * dVA_dX_US * imp_JA_US * mrat_JA * rsize_JA_US

	spill_JA_EU = dY_dVA_EU * dVA_dX_EU * imp_JA_EU * mrat_JA * rsize_JA_EU

	spill_JA_JA = 1

	spill_JA_EA6 = dY_dVA_EA6 * dVA_dX_EA6 * imp_JA_EA6 * mrat_JA * rsize_JA_EA6

	spill_JA_LA6 = dY_dVA_LA6 * dVA_dX_LA6 * imp_JA_LA6 * mrat_JA * rsize_JA_LA6

	spill_JA_RC6 = dY_dVA_RC6 * dVA_dX_RC6 * imp_JA_RC6 * mrat_JA * rsize_JA_RC6

	spill_EA6_US = dY_dVA_US * dVA_dX_US * imp_EA6_US * mrat_EA6 * rsize_EA6_US

	spill_EA6_EU = dY_dVA_EU * dVA_dX_EU * imp_EA6_EU * mrat_EA6 * rsize_EA6_EU

	spill_EA6_JA = dY_dVA_JA * dVA_dX_JA * imp_EA6_JA * mrat_EA6 * rsize_EA6_JA

	spill_EA6_EA6 = 1

	spill_EA6_LA6 = dY_dVA_LA6 * dVA_dX_LA6 * imp_EA6_LA6 * mrat_EA6 * rsize_EA6_LA6

	spill_EA6_RC6 = dY_dVA_RC6 * dVA_dX_RC6 * imp_EA6_RC6 * mrat_EA6 * rsize_EA6_RC6

	spill_LA6_US = dY_dVA_US * dVA_dX_US * imp_LA6_US * mrat_LA6 * rsize_LA6_US

	spill_LA6_EU = dY_dVA_EU * dVA_dX_EU * imp_LA6_EU * mrat_LA6 * rsize_LA6_EU

	spill_LA6_JA = dY_dVA_JA * dVA_dX_JA * imp_LA6_JA * mrat_LA6 * rsize_LA6_JA

	spill_LA6_EA6 = dY_dVA_EA6 * dVA_dX_EA6 * imp_LA6_EA6 * mrat_LA6 * rsize_LA6_EA6

	spill_LA6_LA6 = 1

	spill_LA6_RC6 = dY_dVA_RC6 * dVA_dX_RC6 * imp_LA6_RC6 * mrat_LA6 * rsize_LA6_RC6

	spill_RC6_US = dY_dVA_US * dVA_dX_US * imp_RC6_US * mrat_RC6 * rsize_RC6_US

	spill_RC6_EU = dY_dVA_EU * dVA_dX_EU * imp_RC6_EU * mrat_RC6 * rsize_RC6_EU

	spill_RC6_JA = dY_dVA_JA * dVA_dX_JA * imp_RC6_JA * mrat_RC6 * rsize_RC6_JA

	spill_RC6_EA6 = dY_dVA_EA6 * dVA_dX_EA6 * imp_RC6_EA6 * mrat_RC6 * rsize_RC6_EA6

	spill_RC6_LA6 = dY_dVA_LA6 * dVA_dX_LA6 * imp_RC6_LA6 * mrat_RC6 * rsize_RC6_LA6

	spill_RC6_RC6 = 1

	β_fact = 0.89111689

	β_fact_res = 1

	alpha1_EU = 0.717

	alpha1_JA = 0.7589

	alpha1_US = 0.8235

	alpha2_EU = 0.1401

	alpha2_JA = 0.0599

	alpha2_US = 0.1823

	alpha3_EU = 0.101

	alpha3_JA = 0.2214

	alpha3_US = 0.3649

	beta1_EA6 = 0.4707

	beta1_EU = 0.7563491

	beta1_JA = 0.77917613

	beta1_LA6 = 0.544

	beta1_RC6 = 0.441

	beta1_US = 0.56878783

	beta2_EA6 = 0.2146

	beta2_EU = 0.043650904

	beta2_JA = 0.020823872

	beta2_LA6 = 0.1782

	beta2_RC6 = 0.4085

	beta2_US = 0.23121217

	beta4_EA6 = 0.1714932

	beta4_EU = 0.066516696

	beta4_JA = 0.036270321

	beta4_LA6 = 0.147744

	beta4_RC6 = 0.06967935

	beta4_US = 0.050839915

	beta3_EA6 = 0.2

	beta3_EU = 0.2009

	beta3_JA = 0.1478

	beta3_LA6 = 0.2

	beta3_RC6 = 0.2

	beta3_US = 0.1866

	χ_EA6 = 0.05

	χ_LA6 = 0.05

	χ_RC6 = 0.05

	dot_lz_bar_EA6_ss = 0

	dot_lz_bar_LA6_ss = 0

	dot_lz_bar_RC6_ss = 0

	gamma1_EA6 = 0.6666

	gamma1_EU = 0.6859

	gamma1_JA = 0.7497

	gamma1_LA6 = 0.6448

	gamma1_RC6 = 0.725

	gamma2_EA6 = 1.114

	gamma2_EU = 1.3061

	gamma2_JA = 1.0579

	gamma2_LA6 = 0.911

	gamma2_RC6 = 0.8983

	gamma4_EA6 = 0.1691

	gamma4_EU = 0.2012

	gamma4_JA = 0.1693

	gamma4_LA6 = 0.2023

	gamma4_RC6 = 0.1621

	growth_EA6_ss = 6

	growth_EU_ss = 2.2614

	growth_JA_ss = 1.4444

	growth_LA6_ss = 6

	growth_RC6_ss = 6

	growth_US_ss = 2.2729

	κ_EU = 20.0773

	κ_JA = 20.0773

	κ_US = 20.0773

	lambda1_EA6 = 0.7199

	lambda1_EU = 0.7

	lambda1_JA = 0.75

	lambda1_LA6 = 0.5935

	lambda1_RC6 = 0.5452

	lambda1_RS_EA6 = 0

	lambda1_RS_LA6 = 0

	lambda1_RS_RC6 = 0

	lambda1_US = 0.75

	lambda2_EA6 = 0.1967

	lambda2_EU = 0.2223

	lambda2_JA = 0.1836

	lambda2_LA6 = 0.228

	lambda2_RC6 = 0.1491

	lambda2_US = 0.1801

	lambda3_EA6 = 0.081206475

	lambda3_EU = 0.24622977

	lambda3_JA = 0.15164018

	lambda3_LA6 = 0.1612529

	lambda3_RC6 = 0.098080652

	lambda3_US = 0.099648427

	ϕ_EA6 = 0.8

	ϕ_EU = 0.8342

	ϕ_JA = 0.8562

	ϕ_LA6 = 0.8

	ϕ_RC6 = 0.8

	pietar_EU_ss = 1.9

	pietar_JA_ss = 1

	pietar_US_ss = 2.5

	pietar_LA6_ss = 3.5

	pietar_EA6_ss = 4

	pietar_RC6_ss = 4.5

	ρ_EA6 = 0.2

	ρ_EU = 0.4673

	ρ_JA = 0.03

	ρ_LA6 = 0.2

	ρ_RC6 = 0.2

	ρ_US = 0.2901

	rr_bar_EA6_ss = 2

	rr_bar_EU_ss = 1.9837

	rr_bar_JA_ss = 1.3791

	rr_bar_LA6_ss = 2

	rr_bar_RC6_ss = 2

	rr_bar_US_ss = 1.7285

	τ_EA6 = 0.03

	τ_EU = 0.0289

	τ_JA = 0.0375

	τ_LA6 = 0.03

	τ_RC6 = 0.03

	τ_US = 0.0274

	θ_EU = 0.3

	θ_JA = 0.3

	θ_US = 1.0708

	θ_EA6 = 0.99637665

	θ_LA6 = 0.99214079

	θ_RC6 = 0.99605992

	lrrw01_US = 0.10

	lrrw04_US = 0.35

	lrrw12_US = 0.35

	lrrw20_US = 0.20

	lrrw01_EU = 0.10

	lrrw04_EU = 0.35

	lrrw12_EU = 0.35

	lrrw20_EU = 0.20

	lrrw01_JA = 0.10

	lrrw04_JA = 0.35

	lrrw12_JA = 0.35

	lrrw20_JA = 0.20

	lrrw01_EA6 = 0.10

	lrrw04_EA6 = 0.35

	lrrw12_EA6 = 0.35

	lrrw20_EA6 = 0.20

	lrrw01_LA6 = 0.10

	lrrw04_LA6 = 0.35

	lrrw12_LA6 = 0.35

	lrrw20_LA6 = 0.20

	lrrw01_RC6 = 0.10

	lrrw04_RC6 = 0.35

	lrrw12_RC6 = 0.35

	lrrw20_RC6 = 0.20

	beta3m_US = 1 * beta3_US

	beta3m_EU = 1 * beta3_EU

	beta3m_JA = 1 * beta3_JA

	beta3m_EA6 = 1 * beta3_EA6

	beta3m_LA6 = 1 * beta3_LA6

	beta3m_RC6 = 1 * beta3_RC6

	BLT_BAR_US[ss] = 10.65 | BLT_BAR_US_drift

	BLT_BAR_EU[ss] = 3.0 | BLT_BAR_EU_drift

	BLT_BAR_JA[ss] = 4.0 | BLT_BAR_JA_drift

	UNR_BAR_US[ss] = 9.7 | UNR_BAR_US_drift

	UNR_BAR_EU[ss] = 9.9 | UNR_BAR_EU_drift

	UNR_BAR_JA[ss] = 4.93444444 | UNR_BAR_JA_drift

	LZ_BAR_EA6[ss] = 118.08077106 | LZ_BAR_EA6_drift

	LZ_BAR_EU[ss] = -24.93730574 | LZ_BAR_EU_drift

	LZ_BAR_JA[ss] = 488.4476835 | LZ_BAR_JA_drift

	LZ_BAR_LA6[ss] = 1679.09098923 | LZ_BAR_LA6_drift

	LZ_BAR_RC6[ss] = -1.2969293 | LZ_BAR_RC6_drift
end
