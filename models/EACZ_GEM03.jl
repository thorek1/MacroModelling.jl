# GEM - euro area and Czech Republic
# Source: Laxton and Pesenti (2003), Monetary rules for small, open, emerging economies, Journal of Monetary Economics 50(5)
# https://doi.org/10.1016/S0304-3932(03)00057-6
# Implementation follows the Macroeconomic Model Data Base (MMB) version. The interest rate
# rule is the common MMB comparison rule (smoothing 0.87^3, inflation 1.93, output gap 0.28),
# not the rule from the paper.

@model EACZ_GEM03 begin
	interest[0] = (RNOMF[0] ^ 4 - interest_EXOG ^ 4) / interest_EXOG ^ 4

	inflation[0] = (PIE4F[0] - PIE4F_EXOG) / PIE4F_EXOG

	inflationq[0] = (PIEF[0] ^ 4 - PIE4F_EXOG) / PIE4F_EXOG

	outputgap[0] = GDPGAPF[0]

	output[0] = GDPF[0]

	fispol[0] = E_GAF[0]

	interest[0] = cofintintb1 * interest[-1] + (cofintinf0 * inflationq[0]) + (cofintinfb1 * inflationq[-1]) + (cofintinfb2 * inflationq[-2]) + (cofintinfb3 * inflationq[-3]) + (cofintout * outputgap[0]) + (std_r_ * (std_interest_ * interest_[x]))

	fispol[0] = coffispol * (std_fiscal_ * fiscal_[x])

	100 * (RNOMH[0] ^ 4 - 1) = (1 - cofintintb1) * (100 * ((1 / BET * PIE4H[0] ^ 0.25) ^ 4 - 1)) + (cofintintb1 * 100 * (RNOMH[-1] ^ 4 - 1)) + (cofintinf0 * (100 * (PIEH[0] ^ 4 - 1) - (100 * (PIE4TARH[0] - 1)))) + (cofintinfb1 * (100 * (PIEH[-1] ^ 4 - 1) - (100 * (PIE4TARH[0] - 1)))) + (cofintinfb2 * (100 * (PIEH[-2] ^ 4 - 1) - (100 * (PIE4TARH[0] - 1)))) + (cofintinfb3 * (100 * (PIEH[-3] ^ 4 - 1) - (100 * (PIE4TARH[0] - 1)))) + (cofintout * GDPGAPH[0])

	ZZ_UTILITYH[0] = (ZUH[0] * (CH[0] - HH[0]) ^ (1 - SIGMAH) - 1) / (1 - SIGMAH) - (CAPAH[0] * LH[0] ^ (1 + ZEDH) / (1 + ZEDH))

	ZZ_GH[0] = 100 * log(GH_NAT[0])

	ZZ_CURBALH_RAT[0] = CURBALH_RAT[0] * 100

	ZZ_M_SHARH[0] = REALPBARMH[0] * MH[0] / AH[0]

	ZZ_M_O_SHARH[0] = (REALP_MOH[0] * M_ONH[0] + (REALP_MOH[0] * M_OTH[0])) / AH[0]

	ZZ_M_ON_SHARH[0] = REALP_MOH[0] * M_ONH[0] / AH[0]

	ZZ_M_OT_SHARH[0] = REALP_MOH[0] * M_OTH[0] / AH[0]

	ZZ_N_SHARH[0] = NH[0] * REALPNH[0] / AH[0]

	ZZ_EYE_SHARH[0] = EYEH[0] / GDPH[0]

	ZZ_C_SHARH[0] = CH[0] / GDPH[0]

	ZZ_GDPH[0] = 100 * log(GDPH_NAT[0])

	ZZ_CH[0] = 100 * log(CH_NAT[0])

	ZZ_EYEH[0] = 100 * log(EYEH[0])

	ZZ_EXPORTSH[0] = 100 * log(EXPORTSH_NAT[0])

	ZZ_IMPORTSH[0] = 100 * log(IMPORTSH_NAT[0])

	ZZ_XBALH_TOT_RAT[0] = 100 * (EXPORTSH_NAT[0] - IMPORTSH_NAT[0]) / GDPH_NAT[0]

	ZZ_PIE4H[0] = 100 * (PIE4H[0] - 1)

	ZZ_DPIE4H[0] = ZZ_PIE4H[0] - ZZ_PIE4H[-1]

	ZZ_RNOMH[0] = 100 * (RNOMH[0] ^ 4 - 1)

	ZZ_DRNOMH[0] = ZZ_RNOMH[0] - ZZ_RNOMH[-1]

	100 * (PIE4TARH[0] - 1) = 1 * 100 * (PIE4TARH_SS - 1) + ((1 - 1) * 100 * (PIE4TARH[-1] - 1)) + E_PIE4TARH

	log(ZUH[0]) = 0.3 * log(ZUH_SS) + (0.7 * log(ZUH[-1])) + (std_E_ZUH * E_ZUH[x])

	ZBH[0] = 0.3 * ZBH_SS + (0.7 * ZBH[-1]) + (std_E_ZBH * E_ZBH[x])

	log(LANDH[0]) = 0.05 * log(LANDH_SS) + (0.95 * log(LANDH[-1])) + (std_E_LANDH * E_LANDH[x])

	log(ZTH[0]) = 0.05 * log(ZTH_SS) + (0.95 * log(ZTH[-1])) + (std_E_LANDH * E_LANDH[x])

	log(ZNH[0]) = 0.05 * log(ZNH_SS) + (0.95 * log(ZNH[-1])) + (std_E_LANDH * E_LANDH[x])

	log(Z_OH[0]) = 0.05 * log(Z_OH_SS) + (0.95 * log(Z_OH[-1])) + (std_E_LANDH * E_LANDH[x])

	ZEYEH[0] = 0.05 * ZEYEH_SS + (0.95 * ZEYEH[-1]) + (std_E_ZEYEH * E_ZEYEH[x])

	CAPAH[0] = 0.05 * CAPAH_SS + (0.95 * CAPAH[-1]) + (std_E_CAPAH * E_CAPAH[x])

	log(GAMMAH[0]) = 0.05 * log(GAMMAH_SS) + (0.95 * log(GAMMAH[-1])) + (std_E_GAMMAH * E_GAMMAH[x])

	BIGGAM_O_NH[0] = 1 - (COST_O_NH / 2 * (O_NH[0] / NH[0] / (O_NH[-1] / NH[-1]) - 1) ^ 2)

	BIGGAM_O_TH[0] = 1 - (COST_O_TH / 2 * (O_TH[0] / TH[0] / (O_TH[-1] / TH[-1]) - 1) ^ 2)

	O_NH[0] = GAMA_NH * NH[0] / ZNH[0] * (REALP_ONH[0] / (REALMCNH[0] * ZNH[0])) ^ (-XIXI_NH) * (BIGGAM_O_NH[0] - (COST_O_NH * (O_NH[0] / NH[0] / (O_NH[-1] / NH[-1]) - 1) * O_NH[0] / NH[0] / (O_NH[-1] / NH[-1]))) ^ XIXI_NH / BIGGAM_O_NH[0]

	O_TH[0] = GAMA_TH * TH[0] / ZTH[0] * (REALP_OTH[0] / (REALMCTH[0] * ZTH[0])) ^ (-XIXI_TH) * (BIGGAM_O_TH[0] - (COST_O_TH * (O_TH[0] / TH[0] / (O_TH[-1] / TH[-1]) - 1) * O_TH[0] / TH[0] / (O_TH[-1] / TH[-1]))) ^ XIXI_NH / BIGGAM_O_TH[0]

	NH[0] = ZNH[0] * ((1 - ALPHANH - GAMA_NH) ^ (1 / XIXI_NH) * LNH[0] ^ (1 - (1 / XIXI_NH)) + (ALPHANH ^ (1 / XIXI_NH) * KNH[0] ^ (1 - (1 / XIXI_NH))) + (GAMA_NH ^ (1 / XIXI_NH) * (BIGGAM_O_NH[0] * O_NH[0]) ^ (1 - (1 / XIXI_NH)))) ^ (XIXI_NH / (XIXI_NH - 1))

	TH[0] = ZTH[0] * ((1 - ALPHATH - GAMA_TH) ^ (1 / XIXI_TH) * LTH[0] ^ (1 - (1 / XIXI_TH)) + (ALPHATH ^ (1 / XIXI_TH) * KTH[0] ^ (1 - (1 / XIXI_TH))) + (GAMA_TH ^ (1 / XIXI_TH) * (BIGGAM_O_TH[0] * O_TH[0]) ^ (1 - (1 / XIXI_TH)))) ^ (XIXI_TH / (XIXI_TH - 1))

	REALMCNH[0] = 1 / ZNH[0] * ((1 - ALPHANH - GAMA_NH) * REALWH[0] ^ (1 - XIXI_NH) + (ALPHANH * REALRH[0] ^ (1 - XIXI_NH)) + (GAMA_NH * REALP_ONH[0] ^ (1 - XIXI_NH) * (BIGGAM_O_NH[0] - (COST_O_NH * (O_NH[0] / NH[0] / (O_NH[-1] / NH[-1]) - 1) * O_NH[0] / NH[0] / (O_NH[-1] / NH[-1]))) ^ (XIXI_NH - 1))) ^ (1 / (1 - XIXI_NH))

	REALMCTH[0] = 1 / ZTH[0] * ((1 - ALPHATH - GAMA_TH) * REALWH[0] ^ (1 - XIXI_TH) + (ALPHATH * REALRH[0] ^ (1 - XIXI_TH)) + (GAMA_TH * REALP_OTH[0] ^ (1 - XIXI_TH) * (BIGGAM_O_TH[0] - (COST_O_TH * (O_TH[0] / TH[0] / (O_TH[-1] / TH[-1]) - 1) * O_TH[0] / TH[0] / (O_TH[-1] / TH[-1]))) ^ (XIXI_TH - 1))) ^ (1 / (1 - XIXI_TH))

	MARGUTH[0] = (CH[0] - (B2H * HH[0])) ^ (-SIGMAH) * ZUH[0]

	HH[0] = (1 - B0H) * HH[-1] + (B0H * B1H * CH[-1])

	VPRIMEH[0] = CAPAH[0] * LH[0] ^ ZEDH

	AH[0] ^ (1 - (1 / EPSH)) = GAMMAH[0] ^ (1 / EPSH) * (NYH ^ (1 / EPSQMH) * QH[0] ^ (1 - (1 / EPSQMH)) + ((1 - NYH) ^ (1 / EPSQMH) * (MH[0] * BIGGAMIMPH[0]) ^ (1 - (1 / EPSQMH)))) ^ (EPSQMH / (EPSQMH - 1) * (1 - (1 / EPSH))) + ((1 - GAMMAH[0]) ^ (1 / EPSH) * NNH[0] ^ (1 - (1 / EPSH)))

	QH[0] = GAMMAH[0] * NYH * REALPQH[0] ^ (-EPSQMH) * AH[0] * REALPXH[0] ^ (EPSQMH - EPSH)

	MH[0] = GAMMAH[0] * (1 - NYH) * REALPMH[0] ^ (-EPSQMH) * AH[0] * REALPXH[0] ^ (EPSQMH - EPSH) * 1 / BIGGAMIMPH[0] * (BIGGAMIMPH[0] - (COSTH * (MH[0] / AH[0] / (MH[-1] / AH[-1]) - 1) * MH[0] / AH[0] / (MH[-1] / AH[-1]))) ^ EPSQMH

	REALPXH[0] = (NYH * REALPQH[0] ^ (1 - EPSQMH) + ((1 - NYH) * REALPMH[0] ^ (1 - EPSQMH) * (BIGGAMIMPH[0] - (COSTH * (MH[0] / AH[0] / (MH[-1] / AH[-1]) - 1) * MH[0] / AH[0] / (MH[-1] / AH[-1]))) ^ (EPSQMH - 1))) ^ (1 / (1 - EPSQMH))

	BIGGAMIMPH[0] = 1 - (COSTH / 2 * (MH[0] / AH[0] / (MH[-1] / AH[-1]) - 1) ^ 2)

	NNH[0] = (1 - GAMMAH[0]) * REALPNH[0] ^ (-EPSH) * AH[0]

	NH[0] = NNH[0] + (ETAH * MH[0]) + (ETAH * QH[0]) + GNH[0]

	PIENH[0] = REALPNH[0] / REALPNH[-1] * PIEH[0]

	BIGGAMNH[0] = LILCAPPA3H / 2 * (PIENH[0] / PIE4TARH[0] ^ 0.25 - 1) ^ 2 + (LILCAPPA4H / 2 * (PIENH[0] / PIENH[-1] - 1) ^ 2)

	-(1 - BIGGAMNH[0]) * (REALPNH[0] * (1 - THETAH) + (THETAH * REALMCNH[0])) = -(REALPNH[0] - REALMCNH[0]) * (LILCAPPA3H * PIENH[0] / PIE4TARH[0] ^ 0.25 * (PIENH[0] / PIE4TARH[0] ^ 0.25 - 1) + (LILCAPPA4H * PIENH[0] / PIENH[-1] * (PIENH[0] / PIENH[-1] - 1))) + (DEEH[0] * PIEH[1] * (REALPNH[1] - REALMCNH[1]) * NH[1] / NH[0] * (LILCAPPA3H * PIENH[1] / PIE4TARH[0] ^ 0.25 * (PIENH[1] / PIE4TARH[0] ^ 0.25 - 1) + (LILCAPPA4H * PIENH[1] / PIENH[0] * (PIENH[1] / PIENH[0] - 1))))

	PIEBARQH[0] = PIEH[0] * REALPBARQH[0] / REALPBARQH[-1]

	BIGGAMQH[0] = LILCAPPA5H / 2 * (PIEBARQH[0] / PIE4TARH[0] ^ 0.25 - 1) ^ 2 + (LILCAPPA6H / 2 * (PIEBARQH[0] / PIEBARQH[-1] - 1) ^ 2)

	-(1 - BIGGAMQH[0]) * REALPBARQH[0] / REALPQH[0] * (REALPBARQH[0] * (1 - THETAH) + (ETAH * REALPNH[0]) + (THETAH * REALMCTH[0])) = -(REALPBARQH[0] - REALMCTH[0]) * (LILCAPPA5H * PIEBARQH[0] / PIE4TARH[0] ^ 0.25 * (PIEBARQH[0] / PIE4TARH[0] ^ 0.25 - 1) + (LILCAPPA6H * PIEBARQH[0] / PIEBARQH[-1] * (PIEBARQH[0] / PIEBARQH[-1] - 1))) + (DEEH[0] * PIEH[1] * (REALPBARQH[1] - REALMCTH[1]) * QH[1] / QH[0] * (LILCAPPA5H * PIEBARQH[1] / PIE4TARH[0] ^ 0.25 * (PIEBARQH[1] / PIE4TARH[0] ^ 0.25 - 1) + (LILCAPPA6H * PIEBARQH[1] / PIEBARQH[0] * (PIEBARQH[1] / PIEBARQH[0] - 1))))

	REALPQH[0] = REALPBARQH[0] + (ETAH * REALPNH[0])

	KH[0] = KH[-1] * (1 - DELTAH) + (PSIH[-1] * KH[-1])

	PSIH[0] = EYEH[0] / KH[0] - (OMEGAH / 2 * (EYEH[0] / KH[0] - (DELTAH * (1 + ZEYEH[0]))) ^ 2) - (OMEGA0H / 2 * (EYEH[0] / KH[0] - (EYEH[-1] / KH[-1])) ^ 2)

	PSIPRIMEH[0] = 1 - (OMEGAH * (EYEH[0] / KH[0] - (DELTAH * (1 + ZEYEH[0])))) - (OMEGA0H * (EYEH[0] / KH[0] - (EYEH[-1] / KH[-1])))

	1 / PSIPRIMEH[0] = DEEH[0] * PIEH[1] * (REALRH[1] + (1 / PSIPRIMEH[1] * (1 - DELTAH + (PSIH[1] * (1 - (PSIPRIMEH[1] * EYEH[1] / (PSIH[1] * KH[1])))))))

	BIGGAMH[0] = LILCAPPA1H / 2 * (PIEWH[0] / PIE4TARH[0] ^ 0.25 - 1) ^ 2 + (LILCAPPA2H / 2 * (PIEWH[0] / PIEWH[-1] - 1) ^ 2)

	PIEH[0] * REALWH[0] / REALWH[-1] = PIEWH[0]

	REALWH[0] = PHIH * VPRIMEH[0] / MARGUTH[0] * ((PHIH - 1) * (1 - BIGGAMH[0]) + (PIEWH[0] * LILCAPPA1H / PIE4TARH[0] ^ 0.25 * (PIEWH[0] / PIE4TARH[0] ^ 0.25 - 1)) + (PIEWH[0] / PIEWH[-1] * LILCAPPA2H * (PIEWH[0] / PIEWH[-1] - 1)) - (DEEH[0] * PIEWH[1] * LH[1] / LH[0] * LILCAPPA1H * PIEWH[1] / PIE4TARH[0] ^ 0.25 * (PIEWH[1] / PIE4TARH[0] ^ 0.25 - 1)) - (DEEH[0] * PIEWH[1] * LH[1] / LH[0] * LILCAPPA2H * PIEWH[1] / (REALWH[0] / REALWH[-1]) * (PIEWH[1] / PIEWH[0] - 1))) ^ (-1)

	DEEH[0] = BET * MARGUTH[1] / PIEH[1] / MARGUTH[0] * (1 + SHOPH[0] + (SHOPPRIMEH[0] * VELOH[0])) / (1 + SHOPH[1] + (SHOPPRIMEH[1] * VELOH[1]))

	SHOPH[0] = A_ZEROH * VELOH[0] + (A_ONEH / VELOH[0]) - (2 * (A_ZEROH * A_ONEH) ^ 0.5)

	SHOPPRIMEH[0] = A_ZEROH - (A_ONEH * VELOH[0] ^ (-2))

	VELOH[0] = CH[0] / REALMONEYH[0]

	DEEH[0] = 1 - (SHOPPRIMEH[0] * VELOH[0] ^ 2)

	1 = RNOMH[0] * DEEH[0]

	GDPGAPH[0] = 100 * (GDPH_NAT[0] - GDPH_EXOG) / GDPH_EXOG

	PIE4H[0] = PIEH[0] * PIEH[-1] * PIEH[-2] * PIEH[-3]

	AH[0] = CH[0] * (1 + SHOPH[0]) + EYEH[0] + GAH[0]

	GAH[0] = .05 * (GA_RATH * (GLAMBDAH * GDPH_NAT[0] + ((1 - GLAMBDAH) * GDPH_EXOG))) + (.95 * GAH[-1]) + (std_E_GAH * E_GAH[x])

	GNH[0] = GN_RATH * (GLAMBDAH * GDPH_NAT[0] + ((1 - GLAMBDAH) * GDPH_EXOG)) / REALPNH_EXOG

	PIEBARMH[0] = PIEH[0] * REALPBARMH[0] / REALPBARMH[-1]

	BIGGAMMH[0] = LILCAPPA7H / 2 * (PIEBARMH[0] / PIE4TARH[0] ^ 0.25 - 1) ^ 2 + (LILCAPPA8H / 2 * (PIEBARMH[0] / PIEBARMH[-1] - 1) ^ 2)

	REALPMH[0] = REALPBARMH[0] + (ETAH * REALPNH[0])

	KNH_RAT[0] = ALPHANH / (1 - ALPHANH - GAMA_NH) * (REALWH[0] / REALRH[0]) ^ XIXI_NH

	KTH_RAT[0] = ALPHATH / (1 - ALPHATH - GAMA_TH) * (REALWH[0] / REALRH[0]) ^ XIXI_TH

	KNH_RAT[0] = KNH[0] / LNH[0]

	KTH_RAT[0] = KTH[0] / LTH[0]

	KH[0] = KTH[0] + KNH[0] + K_OH[0]

	LH[0] = (LNH[0] + LTH[0] + L_OH[0]) * (1 - (COSTLH / 2 * (LNH[0] / (LTH[0] + L_OH[0]) / (LNH[-1] / (LTH[-1] + L_OH[-1])) - 1) ^ 2))

	T_OH[0] = Z_OH[0] * ((1 - ALPHA_OH - GAMMA_LANDH) ^ (1 / XIXI_OH) * L_OH[0] ^ (1 - (1 / XIXI_OH)) + (ALPHA_OH ^ (1 / XIXI_OH) * K_OH[0] ^ (1 - (1 / XIXI_OH))) + (GAMMA_LANDH ^ (1 / XIXI_OH) * LANDH[0] ^ (1 - (1 / XIXI_OH)))) ^ (XIXI_OH / (XIXI_OH - 1))

	Q_ONH[0] = NY_NH * (REALP_QOH[0] / REALP_ONH[0]) ^ (-EPS_ONH) * O_NH[0]

	Q_OTH[0] = NY_TH * (REALP_QOH[0] / REALP_OTH[0]) ^ (-EPS_OTH) * O_TH[0]

	M_ONH[0] = (1 - NY_NH) * (REALP_MOH[0] / REALP_ONH[0]) ^ (-EPS_ONH) * O_NH[0] * (BIGGAM_MONH[0] - (COST_MONH * (M_ONH[0] / O_NH[0] / (M_ONH[-1] / O_NH[-1]) - 1) * M_ONH[0] / O_NH[0] / (M_ONH[-1] / O_NH[-1]))) ^ EPS_ONH / BIGGAM_MONH[0]

	M_OTH[0] = (1 - NY_TH) * (REALP_MOH[0] / REALP_OTH[0]) ^ (-EPS_OTH) * O_TH[0] * (BIGGAM_MOTH[0] - (COST_MOTH * (M_OTH[0] / O_TH[0] / (M_OTH[-1] / O_TH[-1]) - 1) * M_OTH[0] / O_TH[0] / (M_OTH[-1] / O_TH[-1]))) ^ EPS_OTH / BIGGAM_MOTH[0]

	BIGGAM_MONH[0] = 1 - (COST_MONH / 2 * (M_ONH[0] / O_NH[0] / (M_ONH[-1] / O_NH[-1]) - 1) ^ 2)

	BIGGAM_MOTH[0] = 1 - (COST_MOTH / 2 * (M_OTH[0] / O_TH[0] / (M_OTH[-1] / O_TH[-1]) - 1) ^ 2)

	K_OH_RAT[0] = ALPHA_OH / (1 - ALPHA_OH - GAMMA_LANDH) * (REALWH[0] / REALRH[0]) ^ XIXI_OH

	K_OH_RAT[0] = K_OH[0] / L_OH[0]

	REALP_QOH[0] = 1 / Z_OH[0] * ((1 - ALPHA_OH - GAMMA_LANDH) * REALWH[0] ^ (1 - XIXI_OH) + (ALPHA_OH * REALRH[0] ^ (1 - XIXI_OH)) + (GAMMA_LANDH * REALPLANDH[0] ^ (1 - XIXI_OH))) ^ (1 / (1 - XIXI_OH))

	LANDH[0] = GAMMA_LANDH * (REALPLANDH[0] / (REALP_QOH[0] * Z_OH[0])) ^ (-XIXI_OH) * T_OH[0] / Z_OH[0]

	REALP_ONH[0] = (NY_NH * REALP_QOH[0] ^ (1 - EPS_ONH) + ((1 - NY_NH) * REALP_MOH[0] ^ (1 - EPS_ONH) * (BIGGAM_MONH[0] - (COST_MONH * (M_ONH[0] / O_NH[0] / (M_ONH[-1] / O_NH[-1]) - 1) * M_ONH[0] / O_NH[0] / (M_ONH[-1] / O_NH[-1]))) ^ (EPS_ONH - 1))) ^ (1 / (1 - EPS_ONH))

	REALP_OTH[0] = (NY_TH * REALP_QOH[0] ^ (1 - EPS_OTH) + ((1 - NY_TH) * REALP_MOH[0] ^ (1 - EPS_OTH) * (BIGGAM_MOTH[0] - (COST_MOTH * (M_OTH[0] / O_TH[0] / (M_OTH[-1] / O_TH[-1]) - 1) * M_OTH[0] / O_TH[0] / (M_OTH[-1] / O_TH[-1]))) ^ (EPS_OTH - 1))) ^ (1 / (1 - EPS_OTH))

	SSH * TH[0] = SSH * QH[0] + (SSF * MF[0])

	SSH * T_OH[0] = SSH * Q_ONH[0] + (SSH * Q_OTH[0]) + (SSF * M_ONF[0]) + (SSF * M_OTF[0])

	REALP_MOH[0] = REALP_QOF[0] * REALEXH[0]

	ZZ_GDP_PPP_RATH[0] = GDPH[0] / REALEX[0] / GDPF[0]

	XI[0] = CHI0 * (exp(CHI1 * REALEX[0] * REALBH[0]) + (CHI2 * (REALEX[0] * (REALBH[0] - (REALBH[-1] / PIEF[0])) / GDPH[0]) ^ 2) + (CHI3 * (REALEX[0] * (REALBH[0] - (REALBH[-1] / PIEF[0])) / GDPH[0] - (REALEX[-1] * (REALBH[-1] - (REALBH[-2] / PIEF[-1])) / GDPH[-1])) ^ 2) - 1) / (exp(CHI1 * REALEX[0] * REALBH[0]) + (CHI2 * (REALEX[0] * (REALBH[0] - (REALBH[-1] / PIEF[0])) / GDPH[0]) ^ 2) + (CHI3 * (REALEX[0] * (REALBH[0] - (REALBH[-1] / PIEF[0])) / GDPH[0] - (REALEX[-1] * (REALBH[-1] - (REALBH[-2] / PIEF[-1])) / GDPH[-1])) ^ 2) + 1) + ZBH[0]

	1 = RNOMF[0] * (1 - XI[0]) * DEEH[0] * DEPEX[1]

	DEPEX[0] = PIEH[0] / PIEF[0] * REALEX[0] / REALEX[-1]

	REALFINH[0] = RNOMF[-1] * (1 - XI[-1]) * REALEX[0] * REALBH[-1] / PIEF[0]

	SSH * DEEH[0] * PIEH[1] * REALFINH[1] = SSH * REALFINH[0] + (SSH * RNOMF[-1] * XI[-1] * REALEX[0] * REALBH[-1] / PIEF[0]) + REALTBALH[0]

	REALEXH[0] = REALEX[0]

	REALEXF[0] = 1 / REALEXH[0]

	ZZ_REALEX[0] = 100 * log(REALEX[0])

	-(1 - BIGGAMMH[0]) * REALPBARMH[0] / REALPMH[0] * (REALPBARMH[0] / REALEX[0] * (1 - THETAF) + (ETAH * REALPNH[0] / REALEX[0]) + (THETAF * REALMCTF[0])) = -(REALPBARMH[0] / REALEX[0] - REALMCTF[0]) * (LILCAPPA7H * PIEBARMH[0] / PIE4TARH[0] ^ 0.25 * (PIEBARMH[0] / PIE4TARH[0] ^ 0.25 - 1) + (LILCAPPA8H * PIEBARMH[0] / PIEBARMH[-1] * (PIEBARMH[0] / PIEBARMH[-1] - 1))) + (DEEF[0] * PIEF[1] * (REALPBARMH[1] / REALEX[1] - REALMCTF[1]) * MH[1] / MH[0] * (LILCAPPA7H * PIEBARMH[1] / PIE4TARH[0] ^ 0.25 * (PIEBARMH[1] / PIE4TARH[0] ^ 0.25 - 1) + (LILCAPPA8H * PIEBARMH[1] / PIEBARMH[0] * (PIEBARMH[1] / PIEBARMH[0] - 1))))

	GDPH[0] = AH[0] + (REALPNH[0] * GNH[0]) + EXPORTSH[0] - IMPORTSH[0] + ((RNOMF[-1] - 1) * REALEX[0] * REALBH[-1] / PIEF[0])

	GDPH_NAT[0] = AH[0] + (REALPNH_EXOG * GNH[0]) + EXPORTSH_NAT[0] - IMPORTSH_NAT[0]

	CH_NAT[0] = CH[0] * (1 + SHOPH[0])

	GH_NAT[0] = GAH[0] + (REALPNH_EXOG * GNH[0])

	XH_NAT[0] = SSF / SSH * REALEX_EXOG * REALPBARMF_EXOG * MF[0]

	MH_NAT[0] = REALPBARMH_EXOG * MH[0]

	CURBALH_RAT[0] = REALEX[0] * (REALBH[0] - (REALBH[-1] / PIEF[0])) / GDPH[0]

	REALTBALH[0] = SSF * (REALPBARMF[0] * MF[0] + (REALP_MOF[0] * M_ONF[0]) + (REALP_MOF[0] * M_OTF[0])) * REALEX[0] - (SSH * (REALPBARMH[0] * MH[0] + (REALP_MOH[0] * M_ONH[0]) + (REALP_MOH[0] * M_OTH[0])))

	EXPORTSH[0] = SSF / SSH * (REALPBARMF[0] * MF[0] + (REALP_MOF[0] * M_ONF[0]) + (REALP_MOF[0] * M_OTF[0])) * REALEX[0]

	IMPORTSH[0] = REALPBARMH[0] * MH[0] + (REALP_MOH[0] * M_ONH[0]) + (REALP_MOH[0] * M_OTH[0])

	EXPORTSH_NAT[0] = SSF / SSH * (REALPBARMF_EXOG * MF[0] + (REALP_MOF_EXOG * M_ONF[0]) + (REALP_MOF_EXOG * M_OTF[0])) * REALEX_EXOG

	IMPORTSH_NAT[0] = REALPBARMH_EXOG * MH[0] + (REALP_MOH_EXOG * M_ONH[0]) + (REALP_MOH_EXOG * M_OTH[0])

	ZZ_UTILITYF[0] = (ZUF[0] * (CF[0] - HF[0]) ^ (1 - SIGMAF) - 1) / (1 - SIGMAF) - (CAPAF[0] * LF[0] ^ (1 + ZEDF) / (1 + ZEDF))

	ZZ_GF[0] = 100 * log(GF_NAT[0])

	ZZ_CURBALF_RAT[0] = CURBALF_RAT[0] * 100

	ZZ_M_SHARF[0] = REALPBARMF[0] * MF[0] / AF[0]

	ZZ_M_O_SHARF[0] = (REALP_MOF[0] * M_ONF[0] + (REALP_MOF[0] * M_OTF[0])) / AF[0]

	ZZ_M_ON_SHARF[0] = REALP_MOF[0] * M_ONF[0] / AF[0]

	ZZ_M_OT_SHARF[0] = REALP_MOF[0] * M_OTF[0] / AF[0]

	ZZ_N_SHARF[0] = NF[0] * REALPNF[0] / AF[0]

	ZZ_EYE_SHARF[0] = EYEF[0] / GDPF[0]

	ZZ_C_SHARF[0] = CF[0] / GDPF[0]

	ZZ_GDPF[0] = 100 * log(GDPF_NAT[0])

	ZZ_CF[0] = 100 * log(CF_NAT[0])

	ZZ_EYEF[0] = 100 * log(EYEF[0])

	ZZ_EXPORTSF[0] = 100 * log(EXPORTSF_NAT[0])

	ZZ_IMPORTSF[0] = 100 * log(IMPORTSF_NAT[0])

	ZZ_XBALF_TOT_RAT[0] = 100 * (EXPORTSF_NAT[0] - IMPORTSF_NAT[0]) / GDPF_NAT[0]

	ZZ_PIE4F[0] = 100 * (PIE4F[0] - 1)

	ZZ_DPIE4F[0] = ZZ_PIE4F[0] - ZZ_PIE4F[-1]

	ZZ_RNOMF[0] = 100 * (RNOMF[0] ^ 4 - 1)

	ZZ_DRNOMF[0] = ZZ_RNOMF[0] - ZZ_RNOMF[-1]

	100 * (PIE4TARF[0] - 1) = 1 * 100 * (PIE4TARF_SS - 1) + ((1 - 1) * 100 * (PIE4TARF[-1] - 1)) + E_PIE4TARF

	log(ZUF[0]) = 0.3 * log(ZUF_SS) + (0.7 * log(ZUF[-1])) + (std_E_ZUF * E_ZUF[x])

	ZBF[0] = 0.3 * ZBF_SS + (0.7 * ZBF[-1]) + E_ZBF

	log(LANDF[0]) = 0.05 * log(LANDF_SS) + (0.95 * log(LANDF[-1])) + (std_E_LANDF * E_LANDF[x])

	log(ZTF[0]) = 0.05 * log(ZTF_SS) + (0.95 * log(ZTF[-1])) + (std_E_LANDF * E_LANDF[x])

	log(ZNF[0]) = 0.05 * log(ZNF_SS) + (0.95 * log(ZNF[-1])) + (std_E_LANDF * E_LANDF[x])

	log(Z_OF[0]) = 0.05 * log(Z_OF_SS) + (0.95 * log(Z_OF[-1])) + (std_E_LANDF * E_LANDF[x])

	ZEYEF[0] = 0.05 * ZEYEF_SS + (0.95 * ZEYEF[-1]) + (std_E_ZEYEF * E_ZEYEF[x])

	CAPAF[0] = 0.05 * CAPAF_SS + (0.95 * CAPAF[-1]) + (std_E_CAPAF * E_CAPAF[x])

	log(GAMMAF[0]) = 0.05 * log(GAMMAF_SS) + (0.95 * log(GAMMAF[-1])) + (std_E_GAMMAF * E_GAMMAF[x])

	BIGGAM_O_NF[0] = 1 - (COST_O_NF / 2 * (O_NF[0] / NF[0] / (O_NF[-1] / NF[-1]) - 1) ^ 2)

	BIGGAM_O_TF[0] = 1 - (COST_O_TF / 2 * (O_TF[0] / TF[0] / (O_TF[-1] / TF[-1]) - 1) ^ 2)

	O_NF[0] = GAMA_NF * NF[0] / ZNF[0] * (REALP_ONF[0] / (REALMCNF[0] * ZNF[0])) ^ (-XIXI_NF) * (BIGGAM_O_NF[0] - (COST_O_NF * (O_NF[0] / NF[0] / (O_NF[-1] / NF[-1]) - 1) * O_NF[0] / NF[0] / (O_NF[-1] / NF[-1]))) ^ XIXI_NF / BIGGAM_O_NF[0]

	O_TF[0] = GAMA_TF * TF[0] / ZTF[0] * (REALP_OTF[0] / (REALMCTF[0] * ZTF[0])) ^ (-XIXI_TF) * (BIGGAM_O_TF[0] - (COST_O_TF * (O_TF[0] / TF[0] / (O_TF[-1] / TF[-1]) - 1) * O_TF[0] / TF[0] / (O_TF[-1] / TF[-1]))) ^ XIXI_NF / BIGGAM_O_TF[0]

	NF[0] = ZNF[0] * ((1 - ALPHANF - GAMA_NF) ^ (1 / XIXI_NF) * LNF[0] ^ (1 - (1 / XIXI_NF)) + (ALPHANF ^ (1 / XIXI_NF) * KNF[0] ^ (1 - (1 / XIXI_NF))) + (GAMA_NF ^ (1 / XIXI_NF) * (BIGGAM_O_NF[0] * O_NF[0]) ^ (1 - (1 / XIXI_NF)))) ^ (XIXI_NF / (XIXI_NF - 1))

	TF[0] = ZTF[0] * ((1 - ALPHATF - GAMA_TF) ^ (1 / XIXI_TF) * LTF[0] ^ (1 - (1 / XIXI_TF)) + (ALPHATF ^ (1 / XIXI_TF) * KTF[0] ^ (1 - (1 / XIXI_TF))) + (GAMA_TF ^ (1 / XIXI_TF) * (BIGGAM_O_TF[0] * O_TF[0]) ^ (1 - (1 / XIXI_TF)))) ^ (XIXI_TF / (XIXI_TF - 1))

	REALMCNF[0] = 1 / ZNF[0] * ((1 - ALPHANF - GAMA_NF) * REALWF[0] ^ (1 - XIXI_NF) + (ALPHANF * REALRF[0] ^ (1 - XIXI_NF)) + (GAMA_NF * REALP_ONF[0] ^ (1 - XIXI_NF) * (BIGGAM_O_NF[0] - (COST_O_NF * (O_NF[0] / NF[0] / (O_NF[-1] / NF[-1]) - 1) * O_NF[0] / NF[0] / (O_NF[-1] / NF[-1]))) ^ (XIXI_NF - 1))) ^ (1 / (1 - XIXI_NF))

	REALMCTF[0] = 1 / ZTF[0] * ((1 - ALPHATF - GAMA_TF) * REALWF[0] ^ (1 - XIXI_TF) + (ALPHATF * REALRF[0] ^ (1 - XIXI_TF)) + (GAMA_TF * REALP_OTF[0] ^ (1 - XIXI_TF) * (BIGGAM_O_TF[0] - (COST_O_TF * (O_TF[0] / TF[0] / (O_TF[-1] / TF[-1]) - 1) * O_TF[0] / TF[0] / (O_TF[-1] / TF[-1]))) ^ (XIXI_TF - 1))) ^ (1 / (1 - XIXI_TF))

	MARGUTF[0] = (CF[0] - (B2F * HF[0])) ^ (-SIGMAF) * ZUF[0]

	HF[0] = (1 - B0F) * HF[-1] + (B0F * B1F * CF[-1])

	VPRIMEF[0] = CAPAF[0] * LF[0] ^ ZEDF

	AF[0] ^ (1 - (1 / EPSF)) = GAMMAF[0] ^ (1 / EPSF) * (NYF ^ (1 / EPSQMF) * QF[0] ^ (1 - (1 / EPSQMF)) + ((1 - NYF) ^ (1 / EPSQMF) * (MF[0] * BIGGAMIMPF[0]) ^ (1 - (1 / EPSQMF)))) ^ (EPSQMF / (EPSQMF - 1) * (1 - (1 / EPSF))) + ((1 - GAMMAF[0]) ^ (1 / EPSF) * NNF[0] ^ (1 - (1 / EPSF)))

	QF[0] = GAMMAF[0] * NYF * REALPQF[0] ^ (-EPSQMF) * AF[0] * REALPXF[0] ^ (EPSQMF - EPSF)

	MF[0] = GAMMAF[0] * (1 - NYF) * REALPMF[0] ^ (-EPSQMF) * AF[0] * REALPXF[0] ^ (EPSQMF - EPSF) * 1 / BIGGAMIMPF[0] * (BIGGAMIMPF[0] - (COSTF * (MF[0] / AF[0] / (MF[-1] / AF[-1]) - 1) * MF[0] / AF[0] / (MF[-1] / AF[-1]))) ^ EPSQMF

	REALPXF[0] = (NYF * REALPQF[0] ^ (1 - EPSQMF) + ((1 - NYF) * REALPMF[0] ^ (1 - EPSQMF) * (BIGGAMIMPF[0] - (COSTF * (MF[0] / AF[0] / (MF[-1] / AF[-1]) - 1) * MF[0] / AF[0] / (MF[-1] / AF[-1]))) ^ (EPSQMF - 1))) ^ (1 / (1 - EPSQMF))

	BIGGAMIMPF[0] = 1 - (COSTF / 2 * (MF[0] / AF[0] / (MF[-1] / AF[-1]) - 1) ^ 2)

	NNF[0] = (1 - GAMMAF[0]) * REALPNF[0] ^ (-EPSF) * AF[0]

	NF[0] = NNF[0] + (ETAF * MF[0]) + (ETAF * QF[0]) + GNF[0]

	PIENF[0] = REALPNF[0] / REALPNF[-1] * PIEF[0]

	BIGGAMNF[0] = LILCAPPA3F / 2 * (PIENF[0] / PIE4TARF[0] ^ 0.25 - 1) ^ 2 + (LILCAPPA4F / 2 * (PIENF[0] / PIENF[-1] - 1) ^ 2)

	-(1 - BIGGAMNF[0]) * (REALPNF[0] * (1 - THETAF) + (THETAF * REALMCNF[0])) = -(REALPNF[0] - REALMCNF[0]) * (LILCAPPA3F * PIENF[0] / PIE4TARF[0] ^ 0.25 * (PIENF[0] / PIE4TARF[0] ^ 0.25 - 1) + (LILCAPPA4F * PIENF[0] / PIENF[-1] * (PIENF[0] / PIENF[-1] - 1))) + (DEEF[0] * PIEF[1] * (REALPNF[1] - REALMCNF[1]) * NF[1] / NF[0] * (LILCAPPA3F * PIENF[1] / PIE4TARF[0] ^ 0.25 * (PIENF[1] / PIE4TARF[0] ^ 0.25 - 1) + (LILCAPPA4F * PIENF[1] / PIENF[0] * (PIENF[1] / PIENF[0] - 1))))

	PIEBARQF[0] = PIEF[0] * REALPBARQF[0] / REALPBARQF[-1]

	BIGGAMQF[0] = LILCAPPA5F / 2 * (PIEBARQF[0] / PIE4TARF[0] ^ 0.25 - 1) ^ 2 + (LILCAPPA6F / 2 * (PIEBARQF[0] / PIEBARQF[-1] - 1) ^ 2)

	-(1 - BIGGAMQF[0]) * REALPBARQF[0] / REALPQF[0] * (REALPBARQF[0] * (1 - THETAF) + (ETAF * REALPNF[0]) + (THETAF * REALMCTF[0])) = -(REALPBARQF[0] - REALMCTF[0]) * (LILCAPPA5F * PIEBARQF[0] / PIE4TARF[0] ^ 0.25 * (PIEBARQF[0] / PIE4TARF[0] ^ 0.25 - 1) + (LILCAPPA6F * PIEBARQF[0] / PIEBARQF[-1] * (PIEBARQF[0] / PIEBARQF[-1] - 1))) + (DEEF[0] * PIEF[1] * (REALPBARQF[1] - REALMCTF[1]) * QF[1] / QF[0] * (LILCAPPA5F * PIEBARQF[1] / PIE4TARF[0] ^ 0.25 * (PIEBARQF[1] / PIE4TARF[0] ^ 0.25 - 1) + (LILCAPPA6F * PIEBARQF[1] / PIEBARQF[0] * (PIEBARQF[1] / PIEBARQF[0] - 1))))

	REALPQF[0] = REALPBARQF[0] + (ETAF * REALPNF[0])

	KF[0] = KF[-1] * (1 - DELTAF) + (PSIF[-1] * KF[-1])

	PSIF[0] = EYEF[0] / KF[0] - (OMEGAF / 2 * (EYEF[0] / KF[0] - (DELTAF * (1 + ZEYEF[0]))) ^ 2) - (OMEGA0F / 2 * (EYEF[0] / KF[0] - (EYEF[-1] / KF[-1])) ^ 2)

	PSIPRIMEF[0] = 1 - (OMEGAF * (EYEF[0] / KF[0] - (DELTAF * (1 + ZEYEF[0])))) - (OMEGA0F * (EYEF[0] / KF[0] - (EYEF[-1] / KF[-1])))

	1 / PSIPRIMEF[0] = DEEF[0] * PIEF[1] * (REALRF[1] + (1 / PSIPRIMEF[1] * (1 - DELTAF + (PSIF[1] * (1 - (PSIPRIMEF[1] * EYEF[1] / (PSIF[1] * KF[1])))))))

	BIGGAMF[0] = LILCAPPA1F / 2 * (PIEWF[0] / PIE4TARF[0] ^ 0.25 - 1) ^ 2 + (LILCAPPA2F / 2 * (PIEWF[0] / PIEWF[-1] - 1) ^ 2)

	PIEF[0] * REALWF[0] / REALWF[-1] = PIEWF[0]

	REALWF[0] = PHIF * VPRIMEF[0] / MARGUTF[0] * ((PHIF - 1) * (1 - BIGGAMF[0]) + (PIEWF[0] * LILCAPPA1F / PIE4TARF[0] ^ 0.25 * (PIEWF[0] / PIE4TARF[0] ^ 0.25 - 1)) + (PIEWF[0] / PIEWF[-1] * LILCAPPA2F * (PIEWF[0] / PIEWF[-1] - 1)) - (DEEF[0] * PIEWF[1] * LF[1] / LF[0] * LILCAPPA1F * PIEWF[1] / PIE4TARF[0] ^ 0.25 * (PIEWF[1] / PIE4TARF[0] ^ 0.25 - 1)) - (DEEF[0] * PIEWF[1] * LF[1] / LF[0] * LILCAPPA2F * PIEWF[1] / (REALWF[0] / REALWF[-1]) * (PIEWF[1] / PIEWF[0] - 1))) ^ (-1)

	DEEF[0] = BET * MARGUTF[1] / PIEF[1] / MARGUTF[0] * (1 + SHOPF[0] + (SHOPPRIMEF[0] * VELOF[0])) / (1 + SHOPF[1] + (SHOPPRIMEF[1] * VELOF[1]))

	SHOPF[0] = A_ZEROF * VELOF[0] + (A_ONEF / VELOF[0]) - (2 * (A_ZEROF * A_ONEF) ^ 0.5)

	SHOPPRIMEF[0] = A_ZEROF - (A_ONEF * VELOF[0] ^ (-2))

	VELOF[0] = CF[0] / REALMONEYF[0]

	DEEF[0] = 1 - (SHOPPRIMEF[0] * VELOF[0] ^ 2)

	1 = RNOMF[0] * DEEF[0]

	GDPGAPF[0] = (GDPF_NAT[0] - GDPF_EXOG) / GDPF_EXOG

	PIE4F[0] = PIEF[0] * PIEF[-1] * PIEF[-2] * PIEF[-3]

	AF[0] = CF[0] * (1 + SHOPF[0]) + EYEF[0] + GAF[0]

	GAF[0] = .05 * (GA_RATF * (GLAMBDAF * GDPF_NAT[0] + ((1 - GLAMBDAF) * GDPF_EXOG))) + (.95 * GAF[-1]) + E_GAF[0]

	GNF[0] = GN_RATF * (GLAMBDAF * GDPF_NAT[0] + ((1 - GLAMBDAF) * GDPF_EXOG)) / REALPNF_EXOG

	PIEBARMF[0] = PIEF[0] * REALPBARMF[0] / REALPBARMF[-1]

	BIGGAMMF[0] = LILCAPPA7F / 2 * (PIEBARMF[0] / PIE4TARF[0] ^ 0.25 - 1) ^ 2 + (LILCAPPA8F / 2 * (PIEBARMF[0] / PIEBARMF[-1] - 1) ^ 2)

	REALPMF[0] = REALPBARMF[0] + (ETAF * REALPNF[0])

	KNF_RAT[0] = ALPHANF / (1 - ALPHANF - GAMA_NF) * (REALWF[0] / REALRF[0]) ^ XIXI_NF

	KTF_RAT[0] = ALPHATF / (1 - ALPHATF - GAMA_TF) * (REALWF[0] / REALRF[0]) ^ XIXI_TF

	KNF_RAT[0] = KNF[0] / LNF[0]

	KTF_RAT[0] = KTF[0] / LTF[0]

	KF[0] = KTF[0] + KNF[0] + K_OF[0]

	LF[0] = (LNF[0] + LTF[0] + L_OF[0]) * (1 - (COSTLF / 2 * (LNF[0] / (LTF[0] + L_OF[0]) / (LNF[-1] / (LTF[-1] + L_OF[-1])) - 1) ^ 2))

	T_OF[0] = Z_OF[0] * ((1 - ALPHA_OF - GAMMA_LANDF) ^ (1 / XIXI_OF) * L_OF[0] ^ (1 - (1 / XIXI_OF)) + (ALPHA_OF ^ (1 / XIXI_OF) * K_OF[0] ^ (1 - (1 / XIXI_OF))) + (GAMMA_LANDF ^ (1 / XIXI_OF) * LANDF[0] ^ (1 - (1 / XIXI_OF)))) ^ (XIXI_OF / (XIXI_OF - 1))

	Q_ONF[0] = NY_NF * (REALP_QOF[0] / REALP_ONF[0]) ^ (-EPS_ONF) * O_NF[0]

	Q_OTF[0] = NY_TF * (REALP_QOF[0] / REALP_OTF[0]) ^ (-EPS_OTF) * O_TF[0]

	M_ONF[0] = (1 - NY_NF) * (REALP_MOF[0] / REALP_ONF[0]) ^ (-EPS_ONF) * O_NF[0] * (BIGGAM_MONF[0] - (COST_MONF * (M_ONF[0] / O_NF[0] / (M_ONF[-1] / O_NF[-1]) - 1) * M_ONF[0] / O_NF[0] / (M_ONF[-1] / O_NF[-1]))) ^ EPS_ONF / BIGGAM_MONF[0]

	M_OTF[0] = (1 - NY_TF) * (REALP_MOF[0] / REALP_OTF[0]) ^ (-EPS_OTF) * O_TF[0] * (BIGGAM_MOTF[0] - (COST_MOTF * (M_OTF[0] / O_TF[0] / (M_OTF[-1] / O_TF[-1]) - 1) * M_OTF[0] / O_TF[0] / (M_OTF[-1] / O_TF[-1]))) ^ EPS_OTF / BIGGAM_MOTF[0]

	BIGGAM_MONF[0] = 1 - (COST_MONF / 2 * (M_ONF[0] / O_NF[0] / (M_ONF[-1] / O_NF[-1]) - 1) ^ 2)

	BIGGAM_MOTF[0] = 1 - (COST_MOTF / 2 * (M_OTF[0] / O_TF[0] / (M_OTF[-1] / O_TF[-1]) - 1) ^ 2)

	K_OF_RAT[0] = ALPHA_OF / (1 - ALPHA_OF - GAMMA_LANDF) * (REALWF[0] / REALRF[0]) ^ XIXI_OF

	K_OF_RAT[0] = K_OF[0] / L_OF[0]

	REALP_QOF[0] = 1 / Z_OF[0] * ((1 - ALPHA_OF - GAMMA_LANDF) * REALWF[0] ^ (1 - XIXI_OF) + (ALPHA_OF * REALRF[0] ^ (1 - XIXI_OF)) + (GAMMA_LANDF * REALPLANDF[0] ^ (1 - XIXI_OF))) ^ (1 / (1 - XIXI_OF))

	LANDF[0] = GAMMA_LANDF * (REALPLANDF[0] / (REALP_QOF[0] * Z_OF[0])) ^ (-XIXI_OF) * T_OF[0] / Z_OF[0]

	REALP_ONF[0] = (NY_NF * REALP_QOF[0] ^ (1 - EPS_ONF) + ((1 - NY_NF) * REALP_MOF[0] ^ (1 - EPS_ONF) * (BIGGAM_MONF[0] - (COST_MONF * (M_ONF[0] / O_NF[0] / (M_ONF[-1] / O_NF[-1]) - 1) * M_ONF[0] / O_NF[0] / (M_ONF[-1] / O_NF[-1]))) ^ (EPS_ONF - 1))) ^ (1 / (1 - EPS_ONF))

	REALP_OTF[0] = (NY_TF * REALP_QOF[0] ^ (1 - EPS_OTF) + ((1 - NY_TF) * REALP_MOF[0] ^ (1 - EPS_OTF) * (BIGGAM_MOTF[0] - (COST_MOTF * (M_OTF[0] / O_TF[0] / (M_OTF[-1] / O_TF[-1]) - 1) * M_OTF[0] / O_TF[0] / (M_OTF[-1] / O_TF[-1]))) ^ (EPS_OTF - 1))) ^ (1 / (1 - EPS_OTF))

	SSF * TF[0] = SSF * QF[0] + (SSH * MH[0])

	SSF * T_OF[0] = SSF * Q_ONF[0] + (SSF * Q_OTF[0]) + (SSH * M_ONH[0]) + (SSH * M_OTH[0])

	REALP_MOF[0] = REALP_QOH[0] * REALEXF[0]

	SSH * REALBH[0] + (SSF * REALBF[0]) = 0

	REALTBALF[0] = SSF * (REALPBARMF[0] * MF[0] + (REALP_MOF[0] * M_ONF[0]) + (REALP_MOF[0] * M_OTF[0])) - (SSH * (REALPBARMH[0] * MH[0] + (REALP_MOH[0] * M_ONH[0]) + (REALP_MOH[0] * M_OTH[0])) * 1 / REALEX[0])

	EXPORTSF[0] = SSH / SSF * (REALPBARMH[0] * MH[0] + (REALP_MOH[0] * M_ONH[0]) + (REALP_MOH[0] * M_OTH[0])) * 1 / REALEX[0]

	IMPORTSF[0] = REALPBARMF[0] * MF[0] + (REALP_MOF[0] * M_ONF[0]) + (REALP_MOF[0] * M_OTF[0])

	EXPORTSF_NAT[0] = SSH / SSF * (REALPBARMH_EXOG * MH[0] + (REALP_MOH_EXOG * M_ONH[0]) + (REALP_MOH_EXOG * M_OTH[0])) * 1 / REALEX_EXOG

	IMPORTSF_NAT[0] = REALPBARMF_EXOG * MF[0] + (REALP_MOF_EXOG * M_ONF[0]) + (REALP_MOF_EXOG * M_OTF[0])

	-(1 - BIGGAMMF[0]) * REALPBARMF[0] / REALPMF[0] * (REALPBARMF[0] * REALEX[0] * (1 - THETAH) + (ETAF * REALPNF[0] * REALEX[0]) + (THETAH * REALMCTH[0])) = -(REALPBARMF[0] * REALEX[0] - REALMCTH[0]) * (LILCAPPA7F * PIEBARMF[0] / PIE4TARF[0] ^ 0.25 * (PIEBARMF[0] / PIE4TARF[0] ^ 0.25 - 1) + (LILCAPPA8F * PIEBARMF[0] / PIEBARMF[-1] * (PIEBARMF[0] / PIEBARMF[-1] - 1))) + (DEEH[0] * PIEH[1] * (REALPBARMF[1] * REALEX[1] - REALMCTH[1]) * MF[1] / MF[0] * (LILCAPPA7F * PIEBARMF[1] / PIE4TARF[0] ^ 0.25 * (PIEBARMF[1] / PIE4TARF[0] ^ 0.25 - 1) + (LILCAPPA8F * PIEBARMF[1] / PIEBARMF[0] * (PIEBARMF[1] / PIEBARMF[0] - 1))))

	GDPF[0] = AF[0] + (REALPNF[0] * GNF[0]) + EXPORTSF[0] - IMPORTSF[0] + ((RNOMF[-1] - 1) * REALBF[-1] / PIEF[0])

	GDPF_NAT[0] = AF[0] + (REALPNF_EXOG * GNF[0]) + EXPORTSF_NAT[0] - IMPORTSF_NAT[0]

	CF_NAT[0] = CF[0] * (1 + SHOPF[0])

	GF_NAT[0] = GAF[0] + (REALPNF_EXOG * GNF[0])

	XF_NAT[0] = SSH / SSF * 1 / REALEX_EXOG * REALPBARMH_EXOG * MH[0]

	MF_NAT[0] = REALPBARMF_EXOG * MF[0]

	CURBALF_RAT[0] = -(REALTBALH[0] / REALEX[0] / SSF / GDPF[0]) + ((RNOMF[-1] - 1) * REALBF[-1] / PIEF[0] / GDPF[0])
end


@parameters EACZ_GEM03 begin
	cofintintb1 = 0.87 ^ 3

	cofintinf0 = (1 - 0.87 ^ 3) * 1.93 / 4

	cofintinfb1 = (1 - 0.87 ^ 3) * 1.93 / 4

	cofintinfb2 = (1 - 0.87 ^ 3) * 1.93 / 4

	cofintinfb3 = (1 - 0.87 ^ 3) * 1.93 / 4

	cofintout = (1 - 0.87 ^ 3) * 0.28

	std_r_ = 1

	COSTLF = 5

	COSTLH = 5

	EPSF = 1.1

	EPSH = 1.1

	EPSQMF = 4

	EPSQMH = 1.1

	GLAMBDAF = 0

	GLAMBDAH = 0

	SIGMAF = 0.333333333333333

	SIGMAH = 0.333333333333333

	SSF = 0.95

	SSH = 0.05

	ALPHANF = 0.33

	ALPHANH = 0.4

	ALPHATF = 0.33

	ALPHATH = 0.4

	ALPHA_OF = 0.2

	ALPHA_OH = 0.2

	A_ONEF = 0.075

	A_ONEH = 0.075

	A_ZEROF = 0.011

	A_ZEROH = 0.011

	B0F = 1

	B0H = 1

	B1F = 0.95

	B1H = 0.95

	B2F = 1

	B2H = 1

	BET = 0.99263753614514

	CAPAF_SS = 11

	CAPAH_SS = 11

	CHI0 = 0.05

	CHI1 = .1

	CHI2 = 0

	CHI3 = 0

	COSTF = 5

	COSTH = 5

	COST_MONF = 5

	COST_MONH = 5

	COST_MOTF = 5

	COST_MOTH = 5

	COST_O_NF = 5

	COST_O_NH = 5

	COST_O_TF = 5

	COST_O_TH = 5

	DELTAF = 0.025

	DELTAH = 0.025

	EPS_ONF = 3

	EPS_ONH = 3

	EPS_OTF = 3

	EPS_OTH = 3

	ETAF = 0.35

	ETAH = 0.2

	E_PIE4TARF = 0

	E_PIE4TARH = 0

	E_ZBF = 0

	GAMA_NF = 0.3

	GAMA_NH = 0.1

	GAMA_TF = 0.3

	GAMA_TH = 0.5

	GAMMAF_SS = 0.5

	GAMMAH_SS = 0.25

	GAMMA_LANDF = 0.1

	GAMMA_LANDH = 0.1

	GA_RATF = 0.05

	GA_RATH = 0.05

	GDPF_EXOG = 2.41500497257461

	GDPH_EXOG = 2.90512477822209

	GN_RATF = 0.1

	GN_RATH = 0.1

	LANDF_SS = 0.1

	LANDH_SS = 0.1

	LILCAPPA1F = 0

	LILCAPPA1H = 0

	LILCAPPA2F = 800

	LILCAPPA2H = 400

	LILCAPPA3F = 0

	LILCAPPA3H = 0

	LILCAPPA4F = 800

	LILCAPPA4H = 400

	LILCAPPA5F = 0

	LILCAPPA5H = 0

	LILCAPPA6F = 800

	LILCAPPA6H = 400

	LILCAPPA7F = 0

	LILCAPPA7H = 0

	LILCAPPA8F = 0

	LILCAPPA8H = 0

	NYF = 0.98

	NYH = 0.0499999999999999

	NY_NF = 0.98

	NY_NH = 0.0499999999999999

	NY_TF = 0.98

	NY_TH = 0.02

	OMEGA0F = 60

	OMEGA0H = 60

	OMEGAF = 5

	OMEGAH = 5

	PHIF = 3

	PHIH = 3

	PIE4TARF_SS = 1.125

	PIE4TARH_SS = 1.125

	REALEX_EXOG = 1.3734519289908

	REALPBARMF_EXOG = 0.87146958398196

	REALPBARMH_EXOG = 1.19072687148694

	REALPNF_EXOG = 0.840675522925242

	REALPNH_EXOG = 0.902486321747893

	REALP_MOF_EXOG = 0.966533486000563

	REALP_MOH_EXOG = 1.63690883121281

	THETAF = 6

	THETAH = 6

	XIXI_NF = 0.75

	XIXI_NH = 0.75

	XIXI_OF = 0.75

	XIXI_OH = 0.75

	XIXI_TF = 0.75

	XIXI_TH = 0.75

	ZBF_SS = 0

	ZBH_SS = 0

	ZEDF = 2.5

	ZEDH = 2.5

	ZEYEF_SS = 0

	ZEYEH_SS = 0

	ZNF_SS = 1

	ZNH_SS = 1

	ZTF_SS = 1

	ZTH_SS = 0.6

	ZUF_SS = 1

	ZUH_SS = 1

	Z_OF_SS = 1

	Z_OH_SS = 1

	PIE4F_EXOG = 1.125

	interest_EXOG = PIE4F_EXOG ^ 0.25 / BET

	coffispol = 1

	std_E_ZBH = 0.017

	std_E_ZUH = 0.004

	std_E_ZUF = .001

	std_E_ZEYEH = 0.07

	std_E_ZEYEF = .005

	std_E_GAMMAH = 0.02

	std_E_GAMMAF = 0.018

	std_E_LANDH = 0.0020

	std_E_LANDF = 0.0001

	std_E_GAH = .0035

	std_E_CAPAH = .1

	std_E_CAPAF = .01

	std_interest_ = 0

	std_fiscal_ = .00075

	1e-6 >= GDPGAPF >= -1e-6

	1e-6 >= GDPGAPH >= -1e-6
end
