# Risk shocks
# Source: Christiano, Motto, and Rostagno (2014), Risk Shocks, American Economic Review 104(1)
# https://doi.org/10.1257/aer.104.1.27
# Implementation follows the Macroeconomic Model Data Base (MMB) version.

@model US_CMR14 begin
	interest[0] = 100 * ((1 + Re[0]) ^ 4 - (1 + Re_p) ^ 4) / (1 + Re_p) ^ 4

	inflationq[0] = 100 * (pi[0] ^ 4 - π_p ^ 4) / π_p ^ 4

	inflation[0] = 1 / 4 * (inflationq[0] + inflationq[-1] + inflationq[-2] + inflationq[-3])

	output[0] = (log(y[0]) - log(y[ss])) * 100

	outputgap[0] = (log(y[0]) - log(g[0] + cf[0] + (i_f[0] / muup[0]))) * 100

	fispol[0] = e_g[0]

	interest[0] = cofintintb1 * interest[-1] + (cofintinff1 * inflationq[1]) + (cofintoutp * output[0]) + (cofintoutpb1 * output[-1]) + (std_r_ * (std_interest_ * interest_[x]))

	fispol[0] = coffispol * (std_fiscal_ * fiscal_[x])

	Fpf[0] = zetac[0] * lambdazf[0] * (epsil[0] * (uf[0] * kbarf[-1] / (muzstar[0] * upsil_p)) ^ α_p * hf[0] ^ (1 - α_p) - phif_ss)

	Fpf[0] = zetac[0] * lambdaf[0] * lambdazf[0] * (epsil[0] * (uf[0] * kbarf[-1] / (muzstar[0] * upsil_p)) ^ α_p * hf[0] ^ (1 - α_p) - phif_ss) * sf[0]

	Fwf[0] = zetac[0] * lambdazf[0] * hf[0] * (1 - taul_p) / lambdaw_p

	wtildef[0] * Fwf[0] / psiL_p = zetac[0] * hf[0] ^ (1 + sigmaL_p) * ζ_p

	rkf[0] = α_p * epsil[0] * (upsil_p * muzstar[0] * hf[0] / (uf[0] * kbarf[-1])) ^ (1 - α_p) * sf[0]

	rkf[0] = tauo_p * rk[ss] * exp(sigmaa_p * (uf[0] - 1))

	sf[0] = (rkf[0] / α_p) ^ α_p * (wtildef[0] / (1 - α_p)) ^ (1 - α_p) / epsil[0]

	epsil[0] * (uf[0] * kbarf[-1] / (muzstar[0] * upsil_p)) ^ α_p * hf[0] ^ (1 - α_p) - phif_ss = g[0] + cf[0] + (i_f[0] / muup[0]) + (tauo_p * (rk[ss] * (exp(sigmaa_p * (uf[0] - 1)) - 1) / sigmaa_p) * kbarf[-1] / (muzstar[0] * upsil_p)) + ((normcdf((log(omegabarf[0]) + (sigma[-1] ^ 2 / 2)) / sigma[-1] - sigma[-1]) + (omegabarf[0] * (1 - normcdf((log(omegabarf[0]) + (sigma[-1] ^ 2 / 2)) / sigma[-1]))) - ((1 - μ_p) * normcdf((log(omegabarf[0]) + (sigma[-1] ^ 2 / 2)) / sigma[-1] - sigma[-1]) + (omegabarf[0] * (1 - normcdf((log(omegabarf[0]) + (sigma[-1] ^ 2 / 2)) / sigma[-1]))))) * (1 + Rkf[0]) * qf[-1] * kbarf[-1] / (muzstar[0] * pibar_p)) + (bigtheta_p * (1 - gamma_var[0]) * (nf[0] - we_p) / gamma_var[0])

	kbarf[0] = (1 - δ_p) * kbarf[-1] / (muzstar[0] * upsil_p) + ((1 - (exp(sqrt(Sdoupr_p / 2) * (zetai[0] * muzstar[0] * upsil_p * i_f[0] / i_f[-1] - (muzstar_p * upsil_p))) + exp(-sqrt(Sdoupr_p / 2) * (zetai[0] * muzstar[0] * upsil_p * i_f[0] / i_f[-1] - (muzstar_p * upsil_p))) - 2)) * i_f[0])

	0 = β_p * zetac[1] * lambdazf[1] / (muzstar[1] * pibar_p) * (1 + ((1 - taud_p) * Ref[0])) - (zetac[0] * lambdazf[0])

	(1 + tauc_p) * zetac[0] * lambdazf[0] = muzstar[0] * zetac[0] / (cf[0] * muzstar[0] - (b_p * cf[-1])) - (b_p * β_p * zetac[1] / (cf[1] * muzstar[1] - (b_p * cf[0])))

	0 = (1 - (omegabarf[1] * (1 - normcdf((log(omegabarf[1]) + (sigma[0] ^ 2 / 2)) / sigma[0])) + normcdf((log(omegabarf[1]) + (sigma[0] ^ 2 / 2)) / sigma[0] - sigma[0]))) * (1 + Rkf[1]) / (1 + Ref[0]) + ((1 - normcdf((log(omegabarf[1]) + (sigma[0] ^ 2 / 2)) / sigma[0])) / (1 - normcdf((log(omegabarf[1]) + (sigma[0] ^ 2 / 2)) / sigma[0]) - (μ_p * (omegabarf[1] * normpdf((log(omegabarf[1]) + (sigma[0] ^ 2 / 2)) / sigma[0]) / omegabarf[1] / sigma[0]))) * ((1 + Rkf[1]) / (1 + Ref[0]) * (omegabarf[1] * (1 - normcdf((log(omegabarf[1]) + (sigma[0] ^ 2 / 2)) / sigma[0])) + normcdf((log(omegabarf[1]) + (sigma[0] ^ 2 / 2)) / sigma[0] - sigma[0]) - (μ_p * normcdf((log(omegabarf[1]) + (sigma[0] ^ 2 / 2)) / sigma[0] - sigma[0]))) - 1))

	1 + Rkf[0] = ((1 - tauk_p) * (uf[0] * rkf[0] - (tauo_p * (rk[ss] * (exp(sigmaa_p * (uf[0] - 1)) - 1) / sigmaa_p))) + ((1 - δ_p) * qf[0])) * pibar_p / (upsil_p * qf[-1]) + (tauk_p * δ_p)

	0 = -zetac[0] * lambdazf[0] / muup[0] + (lambdazf[0] * zetac[0] * qf[0] * (-(sqrt(Sdoupr_p / 2) * (exp(sqrt(Sdoupr_p / 2) * (zetai[0] * muzstar[0] * upsil_p * i_f[0] / i_f[-1] - (muzstar_p * upsil_p))) - exp(-sqrt(Sdoupr_p / 2) * (zetai[0] * muzstar[0] * upsil_p * i_f[0] / i_f[-1] - (muzstar_p * upsil_p))))) * zetai[0] * i_f[0] * muzstar[0] * upsil_p / i_f[-1] + 1 - (exp(sqrt(Sdoupr_p / 2) * (zetai[0] * muzstar[0] * upsil_p * i_f[0] / i_f[-1] - (muzstar_p * upsil_p))) + exp(-sqrt(Sdoupr_p / 2) * (zetai[0] * muzstar[0] * upsil_p * i_f[0] / i_f[-1] - (muzstar_p * upsil_p))) - 2))) + (β_p * zetac[1] * lambdazf[1] * qf[1] * (sqrt(Sdoupr_p / 2) * (exp(sqrt(Sdoupr_p / 2) * (zetai[1] * muzstar[1] * upsil_p * i_f[1] / i_f[0] - (muzstar_p * upsil_p))) - exp(-sqrt(Sdoupr_p / 2) * (zetai[1] * muzstar[1] * upsil_p * i_f[1] / i_f[0] - (muzstar_p * upsil_p))))) * (zetai[1] * i_f[1] * muzstar[1] * upsil_p / i_f[0]) ^ 2 / (muzstar[1] * upsil_p))

	nf[0] = gamma_var[0] / (pibar_p * muzstar[0]) * (Rkf[0] - Ref[-1] - ((normcdf((log(omegabarf[0]) + (sigma[-1] ^ 2 / 2)) / sigma[-1] - sigma[-1]) + (omegabarf[0] * (1 - normcdf((log(omegabarf[0]) + (sigma[-1] ^ 2 / 2)) / sigma[-1]))) - ((1 - μ_p) * normcdf((log(omegabarf[0]) + (sigma[-1] ^ 2 / 2)) / sigma[-1] - sigma[-1]) + (omegabarf[0] * (1 - normcdf((log(omegabarf[0]) + (sigma[-1] ^ 2 / 2)) / sigma[-1]))))) * (1 + Rkf[0]))) * kbarf[-1] * qf[-1] + we_p + (gamma_var[0] * (1 + Ref[-1]) * nf[-1] / (pibar_p * muzstar[0]))

	qf[-1] * kbarf[-1] * (1 + Rkf[0]) * ((1 - μ_p) * normcdf((log(omegabarf[0]) + (sigma[-1] ^ 2 / 2)) / sigma[-1] - sigma[-1]) + (omegabarf[0] * (1 - normcdf((log(omegabarf[0]) + (sigma[-1] ^ 2 / 2)) / sigma[-1])))) / (nf[-1] * (1 + Ref[-1])) - (qf[-1] * kbarf[-1] / nf[-1]) + 1

	volEquityf[0] = (1 + Rkf[0]) * qf[-1] * kbarf[-1] / nf[-1] * sqrt(exp(sigma[-1] ^ 2) / (1 - normcdf((log(omegabarf[0]) + (sigma[-1] ^ 2 / 2)) / sigma[-1])) * (1 - normcdf((log(omegabarf[0]) + (sigma[-1] ^ 2 / 2)) / sigma[-1] - (2 * sigma[-1]))) - ((1 - normcdf((log(omegabarf[0]) + (sigma[-1] ^ 2 / 2)) / sigma[-1] - sigma[-1])) / (1 - normcdf((log(omegabarf[0]) + (sigma[-1] ^ 2 / 2)) / sigma[-1]))) ^ 2)

	log_zetac[0] + log_lambdazf[0] = 40 * (log(1 + RLf[0]) + log(β_p)) + log_zetac[40] + log_lambdazf[40] + (log_term[1] - (log(pibar_p) + log_muzstar[1])) + (log_term[2] - (log(pibar_p) + log_muzstar[2])) + (log_term[3] - (log(pibar_p) + log_muzstar[3])) + (log_term[4] - (log(pibar_p) + log_muzstar[4])) + (log_term[5] - (log(pibar_p) + log_muzstar[5])) + (log_term[6] - (log(pibar_p) + log_muzstar[6])) + (log_term[7] - (log(pibar_p) + log_muzstar[7])) + (log_term[8] - (log(pibar_p) + log_muzstar[8])) + (log_term[9] - (log(pibar_p) + log_muzstar[9])) + (log_term[10] - (log(pibar_p) + log_muzstar[10])) + (log_term[11] - (log(pibar_p) + log_muzstar[11])) + (log_term[12] - (log(pibar_p) + log_muzstar[12])) + (log_term[13] - (log(pibar_p) + log_muzstar[13])) + (log_term[14] - (log(pibar_p) + log_muzstar[14])) + (log_term[15] - (log(pibar_p) + log_muzstar[15])) + (log_term[16] - (log(pibar_p) + log_muzstar[16])) + (log_term[17] - (log(pibar_p) + log_muzstar[17])) + (log_term[18] - (log(pibar_p) + log_muzstar[18])) + (log_term[19] - (log(pibar_p) + log_muzstar[19])) + (log_term[20] - (log(pibar_p) + log_muzstar[20])) + (log_term[21] - (log(pibar_p) + log_muzstar[21])) + (log_term[22] - (log(pibar_p) + log_muzstar[22])) + (log_term[23] - (log(pibar_p) + log_muzstar[23])) + (log_term[24] - (log(pibar_p) + log_muzstar[24])) + (log_term[25] - (log(pibar_p) + log_muzstar[25])) + (log_term[26] - (log(pibar_p) + log_muzstar[26])) + (log_term[27] - (log(pibar_p) + log_muzstar[27])) + (log_term[28] - (log(pibar_p) + log_muzstar[28])) + (log_term[29] - (log(pibar_p) + log_muzstar[29])) + (log_term[30] - (log(pibar_p) + log_muzstar[30])) + (log_term[31] - (log(pibar_p) + log_muzstar[31])) + (log_term[32] - (log(pibar_p) + log_muzstar[32])) + (log_term[33] - (log(pibar_p) + log_muzstar[33])) + (log_term[34] - (log(pibar_p) + log_muzstar[34])) + (log_term[35] - (log(pibar_p) + log_muzstar[35])) + (log_term[36] - (log(pibar_p) + log_muzstar[36])) + (log_term[37] - (log(pibar_p) + log_muzstar[37])) + (log_term[38] - (log(pibar_p) + log_muzstar[38])) + (log_term[39] - (log(pibar_p) + log_muzstar[39])) + (log_term[40] - (log(pibar_p) + log_muzstar[40]))

	log_zetac[0] + log_lambdazf[0] = 40 * log(rLf[0] * β_p) + log_zetac[40] + log_lambdazf[40] - log_muzstar[1] - log_muzstar[2] - log_muzstar[3] - log_muzstar[4] - log_muzstar[5] - log_muzstar[6] - log_muzstar[7] - log_muzstar[8] - log_muzstar[9] - log_muzstar[10] - log_muzstar[11] - log_muzstar[12] - log_muzstar[13] - log_muzstar[14] - log_muzstar[15] - log_muzstar[16] - log_muzstar[17] - log_muzstar[18] - log_muzstar[19] - log_muzstar[20] - log_muzstar[21] - log_muzstar[22] - log_muzstar[23] - log_muzstar[24] - log_muzstar[25] - log_muzstar[26] - log_muzstar[27] - log_muzstar[28] - log_muzstar[29] - log_muzstar[30] - log_muzstar[31] - log_muzstar[32] - log_muzstar[33] - log_muzstar[34] - log_muzstar[35] - log_muzstar[36] - log_muzstar[37] - log_muzstar[38] - log_muzstar[39] - log_muzstar[40]

	lambdazf[0] = exp(log_lambdazf[0])

	pstar[0] = ((1 - xip_p) * (Fp[0] * ((1 - (xip_p * (pitarget[0] ^ iota_p * pi[-1] ^ (1 - iota_p) * pibar_p ^ (1 - iota_p - (1 - iota_p)) / pi[0]) ^ (1 / (1 - lambdaf[0])))) / (1 - xip_p)) ^ (1 - lambdaf[0]) / Fp[0]) ^ (lambdaf[0] / (1 - lambdaf[0])) + (xip_p * (pitarget[0] ^ iota_p * pi[-1] ^ (1 - iota_p) * pibar_p ^ (1 - iota_p - (1 - iota_p)) / pi[0] * pstar[-1]) ^ (lambdaf[0] / (1 - lambdaf[0])))) ^ ((1 - lambdaf[0]) / lambdaf[0])

	Fp[0] = zetac[0] * lambdaz[0] * (pstar[0] ^ (lambdaf[0] / (lambdaf[0] - 1)) * (epsil[0] * (u[0] * kbar[-1] / (muzstar[0] * upsil_p)) ^ α_p * (h[0] * wstar[0] ^ (lambdaw_p / (lambdaw_p - 1))) ^ (1 - α_p) - ϕ_ss)) + ((pitarget[1] ^ iota_p * pi[0] ^ (1 - iota_p) * pibar_p ^ (1 - iota_p - (1 - iota_p)) / pi[1]) ^ (1 / (1 - lambdaf[1])) * β_p * xip_p * Fp[1])

	Fp[0] * ((1 - (xip_p * (pitarget[0] ^ iota_p * pi[-1] ^ (1 - iota_p) * pibar_p ^ (1 - iota_p - (1 - iota_p)) / pi[0]) ^ (1 / (1 - lambdaf[0])))) / (1 - xip_p)) ^ (1 - lambdaf[0]) = zetac[0] * lambdaf[0] * lambdaz[0] * (pstar[0] ^ (lambdaf[0] / (lambdaf[0] - 1)) * (epsil[0] * (u[0] * kbar[-1] / (muzstar[0] * upsil_p)) ^ α_p * (h[0] * wstar[0] ^ (lambdaw_p / (lambdaw_p - 1))) ^ (1 - α_p) - ϕ_ss)) * s[0] + (β_p * xip_p * (pitarget[1] ^ iota_p * pi[0] ^ (1 - iota_p) * pibar_p ^ (1 - iota_p - (1 - iota_p)) / pi[1]) ^ (lambdaf[1] / (1 - lambdaf[1])) * (Fp[1] * ((1 - (xip_p * (pitarget[1] ^ iota_p * pi[0] ^ (1 - iota_p) * pibar_p ^ (1 - iota_p - (1 - iota_p)) / pi[1]) ^ (1 / (1 - lambdaf[1])))) / (1 - xip_p)) ^ (1 - lambdaf[1])))

	Fw[0] = zetac[0] * lambdaz[0] * wstar[0] ^ (lambdaw_p / (lambdaw_p - 1)) * h[0] * (1 - taul_p) / lambdaw_p + (β_p * xiw_p * muzstar_p ^ ((1 - iotamu_p) / (1 - lambdaw_p)) * muzstar[1] ^ (iotamu_p / (1 - lambdaw_p) - 1) * (pitarget[1] ^ iotaw_p * pi[0] ^ (1 - iotaw_p) * pibar_p ^ (1 - iotaw_p - (1 - iotaw_p))) ^ (1 / (1 - lambdaw_p)) / pi[1] * (1 / (pi[1] * muzstar[1] * wtilde[1] / wtilde[0])) ^ (lambdaw_p / (1 - lambdaw_p)) * Fw[1])

	((1 - (xiw_p * (pitarget[0] ^ iotaw_p * pi[-1] ^ (1 - iotaw_p) * pibar_p ^ (1 - iotaw_p - (1 - iotaw_p)) / (pi[0] * muzstar[0] * wtilde[0] / wtilde[-1]) * muzstar_p ^ (1 - iotamu_p) * muzstar[0] ^ iotamu_p) ^ (1 / (1 - lambdaw_p)))) / (1 - xiw_p)) ^ (1 - (lambdaw_p * (1 + sigmaL_p))) * wtilde[0] * Fw[0] / psiL_p = zetac[0] * (wstar[0] ^ (lambdaw_p / (lambdaw_p - 1)) * h[0]) ^ (1 + sigmaL_p) * ζ_p + (β_p * xiw_p * (pitarget[1] ^ iotaw_p * pi[0] ^ (1 - iotaw_p) * pibar_p ^ (1 - iotaw_p - (1 - iotaw_p)) / (pi[1] * muzstar[1] * wtilde[1] / wtilde[0]) * muzstar_p ^ (1 - iotamu_p) * muzstar[1] ^ iotamu_p) ^ (lambdaw_p * (1 + sigmaL_p) / (1 - lambdaw_p)) * (((1 - (xiw_p * (pitarget[1] ^ iotaw_p * pi[0] ^ (1 - iotaw_p) * pibar_p ^ (1 - iotaw_p - (1 - iotaw_p)) / (pi[1] * muzstar[1] * wtilde[1] / wtilde[0]) * muzstar_p ^ (1 - iotamu_p) * muzstar[1] ^ iotamu_p) ^ (1 / (1 - lambdaw_p)))) / (1 - xiw_p)) ^ (1 - (lambdaw_p * (1 + sigmaL_p))) * wtilde[1] * Fw[1] / psiL_p))

	wstar[0] = ((1 - xiw_p) * ((1 - (xiw_p * (pitarget[0] ^ iotaw_p * pi[-1] ^ (1 - iotaw_p) * pibar_p ^ (1 - iotaw_p - (1 - iotaw_p)) / (pi[0] * muzstar[0] * wtilde[0] / wtilde[-1]) * muzstar_p ^ (1 - iotamu_p) * muzstar[0] ^ iotamu_p) ^ (1 / (1 - lambdaw_p)))) / (1 - xiw_p)) ^ lambdaw_p + (xiw_p * (pitarget[0] ^ iotaw_p * pi[-1] ^ (1 - iotaw_p) * pibar_p ^ (1 - iotaw_p - (1 - iotaw_p)) / (pi[0] * muzstar[0] * wtilde[0] / wtilde[-1]) * muzstar_p ^ (1 - iotamu_p) * muzstar[0] ^ iotamu_p * wstar[-1]) ^ (lambdaw_p / (1 - lambdaw_p)))) ^ (1 / (lambdaw_p / (1 - lambdaw_p)))

	rk[0] = tauo_p * rk[ss] * exp(sigmaa_p * (u[0] - 1))

	rk[0] = α_p * epsil[0] * (upsil_p * muzstar[0] * h[0] * wstar[0] ^ (lambdaw_p / (lambdaw_p - 1)) / (u[0] * kbar[-1])) ^ (1 - α_p) * s[0]

	s[0] = (rk[0] / α_p) ^ α_p * (wtilde[0] / (1 - α_p)) ^ (1 - α_p) / epsil[0]

	pstar[0] ^ (lambdaf[0] / (lambdaf[0] - 1)) * (epsil[0] * (u[0] * kbar[-1] / (muzstar[0] * upsil_p)) ^ α_p * (h[0] * wstar[0] ^ (lambdaw_p / (lambdaw_p - 1))) ^ (1 - α_p) - ϕ_ss) = g[0] + c[0] + (i[0] / muup[0]) + (tauo_p * (rk[ss] * (exp(sigmaa_p * (u[0] - 1)) - 1) / sigmaa_p) * kbar[-1] / (muzstar[0] * upsil_p)) + ((normcdf((log(omegabar[0]) + (sigma[-1] ^ 2 / 2)) / sigma[-1] - sigma[-1]) + (omegabar[0] * (1 - normcdf((log(omegabar[0]) + (sigma[-1] ^ 2 / 2)) / sigma[-1]))) - ((1 - μ_p) * normcdf((log(omegabar[0]) + (sigma[-1] ^ 2 / 2)) / sigma[-1] - sigma[-1]) + (omegabar[0] * (1 - normcdf((log(omegabar[0]) + (sigma[-1] ^ 2 / 2)) / sigma[-1]))))) * (1 + Rk[0]) * q[-1] * kbar[-1] / (muzstar[0] * pi[0])) + (bigtheta_p * (1 - gamma_var[0]) * (n[0] - we_p) / gamma_var[0])

	kbar[0] = (1 - δ_p) * kbar[-1] / (muzstar[0] * upsil_p) + ((1 - (exp(sqrt(Sdoupr_p / 2) * (zetai[0] * muzstar[0] * upsil_p * i[0] / i[-1] - (muzstar_p * upsil_p))) + exp(-sqrt(Sdoupr_p / 2) * (zetai[0] * muzstar[0] * upsil_p * i[0] / i[-1] - (muzstar_p * upsil_p))) - 2)) * i[0])

	0 = β_p * zetac[1] * lambdaz[1] / (muzstar[1] * pi[1]) * (1 + ((1 - taud_p) * Re[0])) - (zetac[0] * lambdaz[0])

	(1 + tauc_p) * zetac[0] * lambdaz[0] = muzstar[0] * zetac[0] / (c[0] * muzstar[0] - (b_p * c[-1])) - (b_p * β_p * zetac[1] / (c[1] * muzstar[1] - (b_p * c[0])))

	0 = (1 - (omegabar[1] * (1 - normcdf((log(omegabar[1]) + (sigma[0] ^ 2 / 2)) / sigma[0])) + normcdf((log(omegabar[1]) + (sigma[0] ^ 2 / 2)) / sigma[0] - sigma[0]))) * (1 + Rk[1]) / (1 + Re[0]) + ((1 - normcdf((log(omegabar[1]) + (sigma[0] ^ 2 / 2)) / sigma[0])) / (1 - normcdf((log(omegabar[1]) + (sigma[0] ^ 2 / 2)) / sigma[0]) - (μ_p * (omegabar[1] * normpdf((log(omegabar[1]) + (sigma[0] ^ 2 / 2)) / sigma[0]) / omegabar[1] / sigma[0]))) * ((1 + Rk[1]) / (1 + Re[0]) * (omegabar[1] * (1 - normcdf((log(omegabar[1]) + (sigma[0] ^ 2 / 2)) / sigma[0])) + normcdf((log(omegabar[1]) + (sigma[0] ^ 2 / 2)) / sigma[0] - sigma[0]) - (μ_p * normcdf((log(omegabar[1]) + (sigma[0] ^ 2 / 2)) / sigma[0] - sigma[0]))) - 1))

	1 + Rk[0] = ((1 - tauk_p) * (u[0] * rk[0] - (tauo_p * (rk[ss] * (exp(sigmaa_p * (u[0] - 1)) - 1) / sigmaa_p))) + ((1 - δ_p) * q[0])) * pi[0] / (upsil_p * q[-1]) + (tauk_p * δ_p)

	0 = -zetac[0] * lambdaz[0] / muup[0] + (lambdaz[0] * zetac[0] * q[0] * (-(sqrt(Sdoupr_p / 2) * (exp(sqrt(Sdoupr_p / 2) * (zetai[0] * muzstar[0] * upsil_p * i[0] / i[-1] - (muzstar_p * upsil_p))) - exp(-sqrt(Sdoupr_p / 2) * (zetai[0] * muzstar[0] * upsil_p * i[0] / i[-1] - (muzstar_p * upsil_p))))) * zetai[0] * i[0] * muzstar[0] * upsil_p / i[-1] + 1 - (exp(sqrt(Sdoupr_p / 2) * (zetai[0] * muzstar[0] * upsil_p * i[0] / i[-1] - (muzstar_p * upsil_p))) + exp(-sqrt(Sdoupr_p / 2) * (zetai[0] * muzstar[0] * upsil_p * i[0] / i[-1] - (muzstar_p * upsil_p))) - 2))) + (β_p * zetac[1] * lambdaz[1] * q[1] * (sqrt(Sdoupr_p / 2) * (exp(sqrt(Sdoupr_p / 2) * (zetai[1] * muzstar[1] * upsil_p * i[1] / i[0] - (muzstar_p * upsil_p))) - exp(-sqrt(Sdoupr_p / 2) * (zetai[1] * muzstar[1] * upsil_p * i[1] / i[0] - (muzstar_p * upsil_p))))) * (zetai[1] * i[1] * muzstar[1] * upsil_p / i[0]) ^ 2 / (muzstar[1] * upsil_p))

	q[-1] * kbar[-1] * (1 + Rk[0]) * ((1 - μ_p) * normcdf((log(omegabar[0]) + (sigma[-1] ^ 2 / 2)) / sigma[-1] - sigma[-1]) + (omegabar[0] * (1 - normcdf((log(omegabar[0]) + (sigma[-1] ^ 2 / 2)) / sigma[-1])))) / (n[-1] * (1 + Re[-1])) - (q[-1] * kbar[-1] / n[-1]) + 1

	n[0] = gamma_var[0] / (pi[0] * muzstar[0]) * (Rk[0] - Re[-1] - ((normcdf((log(omegabar[0]) + (sigma[-1] ^ 2 / 2)) / sigma[-1] - sigma[-1]) + (omegabar[0] * (1 - normcdf((log(omegabar[0]) + (sigma[-1] ^ 2 / 2)) / sigma[-1]))) - ((1 - μ_p) * normcdf((log(omegabar[0]) + (sigma[-1] ^ 2 / 2)) / sigma[-1] - sigma[-1]) + (omegabar[0] * (1 - normcdf((log(omegabar[0]) + (sigma[-1] ^ 2 / 2)) / sigma[-1]))))) * (1 + Rk[0]))) * kbar[-1] * q[-1] + we_p + (gamma_var[0] * (1 + Re[-1]) * n[-1] / (pi[0] * muzstar[0]))

	volEquity[0] = (1 + Rk[0]) * q[-1] * kbar[-1] / n[-1] * sqrt(exp(sigma[-1] ^ 2) / (1 - normcdf((log(omegabar[0]) + (sigma[-1] ^ 2 / 2)) / sigma[-1])) * (1 - normcdf((log(omegabar[0]) + (sigma[-1] ^ 2 / 2)) / sigma[-1] - (2 * sigma[-1]))) - ((1 - normcdf((log(omegabar[0]) + (sigma[-1] ^ 2 / 2)) / sigma[-1] - sigma[-1])) / (1 - normcdf((log(omegabar[0]) + (sigma[-1] ^ 2 / 2)) / sigma[-1]))) ^ 2)

	log_zetac[0] + log_lambdaz[0] = 40 * (log(1 + RL[0]) + log(β_p)) + log_zetac[40] + log_lambdaz[40] + (log_term[1] - (log_pi[1] + log_muzstar[1])) + (log_term[2] - (log_pi[2] + log_muzstar[2])) + (log_term[3] - (log_pi[3] + log_muzstar[3])) + (log_term[4] - (log_pi[4] + log_muzstar[4])) + (log_term[5] - (log_pi[5] + log_muzstar[5])) + (log_term[6] - (log_pi[6] + log_muzstar[6])) + (log_term[7] - (log_pi[7] + log_muzstar[7])) + (log_term[8] - (log_pi[8] + log_muzstar[8])) + (log_term[9] - (log_pi[9] + log_muzstar[9])) + (log_term[10] - (log_pi[10] + log_muzstar[10])) + (log_term[11] - (log_pi[11] + log_muzstar[11])) + (log_term[12] - (log_pi[12] + log_muzstar[12])) + (log_term[13] - (log_pi[13] + log_muzstar[13])) + (log_term[14] - (log_pi[14] + log_muzstar[14])) + (log_term[15] - (log_pi[15] + log_muzstar[15])) + (log_term[16] - (log_pi[16] + log_muzstar[16])) + (log_term[17] - (log_pi[17] + log_muzstar[17])) + (log_term[18] - (log_pi[18] + log_muzstar[18])) + (log_term[19] - (log_pi[19] + log_muzstar[19])) + (log_term[20] - (log_pi[20] + log_muzstar[20])) + (log_term[21] - (log_pi[21] + log_muzstar[21])) + (log_term[22] - (log_pi[22] + log_muzstar[22])) + (log_term[23] - (log_pi[23] + log_muzstar[23])) + (log_term[24] - (log_pi[24] + log_muzstar[24])) + (log_term[25] - (log_pi[25] + log_muzstar[25])) + (log_term[26] - (log_pi[26] + log_muzstar[26])) + (log_term[27] - (log_pi[27] + log_muzstar[27])) + (log_term[28] - (log_pi[28] + log_muzstar[28])) + (log_term[29] - (log_pi[29] + log_muzstar[29])) + (log_term[30] - (log_pi[30] + log_muzstar[30])) + (log_term[31] - (log_pi[31] + log_muzstar[31])) + (log_term[32] - (log_pi[32] + log_muzstar[32])) + (log_term[33] - (log_pi[33] + log_muzstar[33])) + (log_term[34] - (log_pi[34] + log_muzstar[34])) + (log_term[35] - (log_pi[35] + log_muzstar[35])) + (log_term[36] - (log_pi[36] + log_muzstar[36])) + (log_term[37] - (log_pi[37] + log_muzstar[37])) + (log_term[38] - (log_pi[38] + log_muzstar[38])) + (log_term[39] - (log_pi[39] + log_muzstar[39])) + (log_term[40] - (log_pi[40] + log_muzstar[40]))

	zetac[0] = exp(log_zetac[0])

	lambdaz[0] = exp(log_lambdaz[0])

	term[0] = exp(log_term[0])

	pi[0] = exp(log_pi[0])

	muzstar[0] = exp(log_muzstar[0])

	log_zetac[0] + log_lambdaz[0] = 40 * log(rL[0] * β_p) + log_zetac[40] + log_lambdaz[40] - log_muzstar[1] - log_muzstar[2] - log_muzstar[3] - log_muzstar[4] - log_muzstar[5] - log_muzstar[6] - log_muzstar[7] - log_muzstar[8] - log_muzstar[9] - log_muzstar[10] - log_muzstar[11] - log_muzstar[12] - log_muzstar[13] - log_muzstar[14] - log_muzstar[15] - log_muzstar[16] - log_muzstar[17] - log_muzstar[18] - log_muzstar[19] - log_muzstar[20] - log_muzstar[21] - log_muzstar[22] - log_muzstar[23] - log_muzstar[24] - log_muzstar[25] - log_muzstar[26] - log_muzstar[27] - log_muzstar[28] - log_muzstar[29] - log_muzstar[30] - log_muzstar[31] - log_muzstar[32] - log_muzstar[33] - log_muzstar[34] - log_muzstar[35] - log_muzstar[36] - log_muzstar[37] - log_muzstar[38] - log_muzstar[39] - log_muzstar[40]

	consumption_obs[0] = c[0] / c[-1] * muzstar[0] / muzstar_p

	credit_obs[0] = (q[0] * kbar[0] - n[0]) / (q[-1] * kbar[-1] - n[-1]) * muzstar[0] / muzstar_p

	gdp_obs[0] = (c[0] + (i[0] / muup[0]) + g[0]) / (c[-1] + (i[-1] / muup[-1]) + g[-1]) * muzstar[0] / muzstar_p

	hours_obs[0] = h[0] / h[ss]

	inflation_obs[0] = pi[0] / π_p

	investment_obs[0] = i[0] / i[-1] * muzstar[0] / muzstar_p

	networth_obs[0] = n[0] / n[-1] * muzstar[0] / muzstar_p

	premium_obs[0] = exp((normcdf((log(omegabar[0]) + (sigma[-1] ^ 2 / 2)) / sigma[-1] - sigma[-1]) + (omegabar[0] * (1 - normcdf((log(omegabar[0]) + (sigma[-1] ^ 2 / 2)) / sigma[-1]))) - ((1 - μ_p) * normcdf((log(omegabar[0]) + (sigma[-1] ^ 2 / 2)) / sigma[-1] - sigma[-1]) + (omegabar[0] * (1 - normcdf((log(omegabar[0]) + (sigma[-1] ^ 2 / 2)) / sigma[-1]))))) * (1 + Rk[0]) * q[-1] * kbar[-1] / (q[-1] * kbar[-1] - n[-1]) - (μ_p * normcdf(((log(omegabar[ss]) + (σ_ss ^ 2 / 2)) / σ_ss - σ_ss) / 1) * (1 + Rk[ss]) * kbar[ss] / (kbar[ss] - n[ss])))

	pinvest_obs[0] = muup[-1] / muup[0]

	Re_obs[0] = exp(Re[0] - Re_p)

	RealRe_obs[0] = (1 + Re[0]) / pi[1] / ((1 + Re_p) / π_p)

	Spread1_obs[0] = 1 + RL[0] - Re[0]

	wage_obs[0] = wtilde[0] / wtilde[-1] * muzstar[0] / muzstar_p

	y[0] = g[0] + c[0] + (i[0] / muup[0])

	ly[0] = (log(y[0]) - log(y[ss])) * 100

	lc[0] = (log(c[0]) - log(c[ss])) * 100

	linv[0] = (log(i[0] / muup[0]) - log(i[ss]) + log(muup[ss])) * 100

	lwage[0] = (log(wtilde[0]) - log(wtilde[ss])) * 100

	lhours[0] = (log(h[0]) - log(h[ss])) * 100

	lrealRe[0] = (log((1 + Re[0]) / pi[1]) - log((1 + Re_p) / π_p)) * 400

	lrk[0] = (log(rk[0]) - log(rk[ss])) * 100

	lu[0] = log(u[0]) * 100

	lkbar[0] = (log(kbar[0]) - log(kbar[ss])) * 100

	lq[0] = log(q[0])

	lnw[0] = (log(n[0]) - log(n[ss])) * 100

	lrborr[0] = (log(q[0] * kbar[0] - n[0]) - log(kbar[ss] - n[ss])) * 100

	EFP[0] = (log((1 + Rk[1]) / (1 + Re[0])) - log((1 + Rk[ss]) / (1 + Re_p))) * 400

	log(epsil[0] / epsil_p) = rhoepsil_p * log(epsil[-1] / epsil_p) + (1 * (std_e_epsil * e_epsil[x]))

	log(g[0] / (etag_p * (c[ss] + i[ss]) / (1 - etag_p))) = rhog_p * log(g[-1] / (etag_p * (c[ss] + i[ss]) / (1 - etag_p))) + (1 * e_g[0])

	log(gamma_var[0] / γ_p) = rhogamma_p * log(gamma_var[-1] / γ_p) + (1 * (std_e_gamma * e_gamma[x]))

	log(lambdaf[0] / lambdaf_p) = rholambdaf_p * log(lambdaf[-1] / lambdaf_p) + (1 * (std_e_lambdaf * e_lambdaf[x]))

	log(muup[0] / muup_p) = rhomuup_p * log(muup[-1] / muup_p) + (1 * (std_e_muup * e_muup[x]))

	log(muzstar[0] / muzstar_p) = rhomuzstar_p * log(muzstar[-1] / muzstar_p) + (1 * (std_e_muzstar * e_muzstar[x]))

	log(pitarget[0] / pitarget_p) = rhopitarget_p * log(pitarget[-1] / pitarget_p)

	log(term[0] / term_p) = rhoterm_p * log(term[-1] / term_p) + (1 * (std_e_term * e_term[x]))

	log(zetac[0] / zetac_p) = rhozetac_p * log(zetac[-1] / zetac_p) + (1 * (std_e_zetac * e_zetac[x]))

	log(zetai[0] / zetai_p) = rhozetai_p * log(zetai[-1] / zetai_p) + (1 * (std_e_zetai * e_zetai[x]))

	log(sigma[0] / σ_ss) = rhosigma_p * log(sigma[-1] / σ_ss) + log(xi0[0]) + log_xi1[-1] + log_xi2[-2] + log_xi3[-3] + log_xi4[-4] + log_xi5[-5] + log_xi6[-6] + log_xi7[-7] + log_xi8[-8]

	log_xi0[0] = log(xi0[0])

	log_xi1[0] = log(xi1[0])

	log_xi2[0] = log(xi2[0])

	log_xi3[0] = log(xi3[0])

	log_xi4[0] = log(xi4[0])

	log_xi5[0] = log(xi5[0])

	log_xi6[0] = log(xi6[0])

	log_xi7[0] = log(xi7[0])

	log_xi8[0] = log(xi8[0])

	log(xi8[0]) = stdsigma2_p * (std_e_xi8 * e_xi8[x])

	log(xi7[0]) = signal_corr_p * stdsigma2_p * (std_e_xi8 * e_xi8[x]) + (sqrt(1 - signal_corr_p ^ 2) * stdsigma2_p * (std_e_xi7 * e_xi7[x]))

	log(xi6[0]) = signal_corr_p ^ 2 * stdsigma2_p * (std_e_xi8 * e_xi8[x]) + (sqrt(1 - signal_corr_p ^ 2) * signal_corr_p ^ (7 - 6) * stdsigma2_p * (std_e_xi7 * e_xi7[x])) + (sqrt(1 - signal_corr_p ^ 2) * signal_corr_p ^ (6 - 6) * stdsigma2_p * (std_e_xi6 * e_xi6[x]))

	log(xi5[0]) = signal_corr_p ^ 3 * stdsigma2_p * (std_e_xi8 * e_xi8[x]) + (sqrt(1 - signal_corr_p ^ 2) * signal_corr_p ^ (7 - 5) * stdsigma2_p * (std_e_xi7 * e_xi7[x])) + (sqrt(1 - signal_corr_p ^ 2) * signal_corr_p ^ (6 - 5) * stdsigma2_p * (std_e_xi6 * e_xi6[x])) + (sqrt(1 - signal_corr_p ^ 2) * signal_corr_p ^ (5 - 5) * stdsigma2_p * (std_e_xi5 * e_xi5[x]))

	log(xi4[0]) = signal_corr_p ^ 4 * stdsigma2_p * (std_e_xi8 * e_xi8[x]) + (sqrt(1 - signal_corr_p ^ 2) * signal_corr_p ^ (7 - 4) * stdsigma2_p * (std_e_xi7 * e_xi7[x])) + (sqrt(1 - signal_corr_p ^ 2) * signal_corr_p ^ (6 - 4) * stdsigma2_p * (std_e_xi6 * e_xi6[x])) + (sqrt(1 - signal_corr_p ^ 2) * signal_corr_p ^ (5 - 4) * stdsigma2_p * (std_e_xi5 * e_xi5[x])) + (sqrt(1 - signal_corr_p ^ 2) * signal_corr_p ^ (4 - 4) * stdsigma2_p * (std_e_xi4 * e_xi4[x]))

	log(xi3[0]) = signal_corr_p ^ 5 * stdsigma2_p * (std_e_xi8 * e_xi8[x]) + (sqrt(1 - signal_corr_p ^ 2) * signal_corr_p ^ (7 - 3) * stdsigma2_p * (std_e_xi7 * e_xi7[x])) + (sqrt(1 - signal_corr_p ^ 2) * signal_corr_p ^ (6 - 3) * stdsigma2_p * (std_e_xi6 * e_xi6[x])) + (sqrt(1 - signal_corr_p ^ 2) * signal_corr_p ^ (5 - 3) * stdsigma2_p * (std_e_xi5 * e_xi5[x])) + (sqrt(1 - signal_corr_p ^ 2) * signal_corr_p ^ (4 - 3) * stdsigma2_p * (std_e_xi4 * e_xi4[x])) + (sqrt(1 - signal_corr_p ^ 2) * signal_corr_p ^ (3 - 3) * stdsigma2_p * (std_e_xi3 * e_xi3[x]))

	log(xi2[0]) = signal_corr_p ^ 6 * stdsigma2_p * (std_e_xi8 * e_xi8[x]) + (sqrt(1 - signal_corr_p ^ 2) * signal_corr_p ^ (7 - 2) * stdsigma2_p * (std_e_xi7 * e_xi7[x])) + (sqrt(1 - signal_corr_p ^ 2) * signal_corr_p ^ (6 - 2) * stdsigma2_p * (std_e_xi6 * e_xi6[x])) + (sqrt(1 - signal_corr_p ^ 2) * signal_corr_p ^ (5 - 2) * stdsigma2_p * (std_e_xi5 * e_xi5[x])) + (sqrt(1 - signal_corr_p ^ 2) * signal_corr_p ^ (4 - 2) * stdsigma2_p * (std_e_xi4 * e_xi4[x])) + (sqrt(1 - signal_corr_p ^ 2) * signal_corr_p ^ (3 - 2) * stdsigma2_p * (std_e_xi3 * e_xi3[x])) + (sqrt(1 - signal_corr_p ^ 2) * signal_corr_p ^ (2 - 2) * stdsigma2_p * (std_e_xi2 * e_xi2[x]))

	log(xi1[0]) = signal_corr_p ^ 7 * stdsigma2_p * (std_e_xi8 * e_xi8[x]) + (sqrt(1 - signal_corr_p ^ 2) * signal_corr_p ^ (7 - 1) * stdsigma2_p * (std_e_xi7 * e_xi7[x])) + (sqrt(1 - signal_corr_p ^ 2) * signal_corr_p ^ (6 - 1) * stdsigma2_p * (std_e_xi6 * e_xi6[x])) + (sqrt(1 - signal_corr_p ^ 2) * signal_corr_p ^ (5 - 1) * stdsigma2_p * (std_e_xi5 * e_xi5[x])) + (sqrt(1 - signal_corr_p ^ 2) * signal_corr_p ^ (4 - 1) * stdsigma2_p * (std_e_xi4 * e_xi4[x])) + (sqrt(1 - signal_corr_p ^ 2) * signal_corr_p ^ (3 - 1) * stdsigma2_p * (std_e_xi3 * e_xi3[x])) + (sqrt(1 - signal_corr_p ^ 2) * signal_corr_p ^ (2 - 1) * stdsigma2_p * (std_e_xi2 * e_xi2[x])) + (sqrt(1 - signal_corr_p ^ 2) * signal_corr_p ^ (1 - 1) * stdsigma2_p * (std_e_xi1 * e_xi1[x]))

	log(xi0[0]) = signal_corr_p ^ 8 * stdsigma1_p * (std_e_xi8 * e_xi8[x]) + (sqrt(1 - signal_corr_p ^ 2) * signal_corr_p ^ 7 * stdsigma1_p * (std_e_xi7 * e_xi7[x])) + (sqrt(1 - signal_corr_p ^ 2) * signal_corr_p ^ 6 * stdsigma1_p * (std_e_xi6 * e_xi6[x])) + (sqrt(1 - signal_corr_p ^ 2) * signal_corr_p ^ 5 * stdsigma1_p * (std_e_xi5 * e_xi5[x])) + (sqrt(1 - signal_corr_p ^ 2) * signal_corr_p ^ 4 * stdsigma1_p * (std_e_xi4 * e_xi4[x])) + (sqrt(1 - signal_corr_p ^ 2) * signal_corr_p ^ 3 * stdsigma1_p * (std_e_xi3 * e_xi3[x])) + (sqrt(1 - signal_corr_p ^ 2) * signal_corr_p ^ 2 * stdsigma1_p * (std_e_xi2 * e_xi2[x])) + (sqrt(1 - signal_corr_p ^ 2) * signal_corr_p ^ 1 * stdsigma1_p * (std_e_xi1 * e_xi1[x])) + (sqrt(1 - signal_corr_p ^ 2) * stdsigma1_p * (std_e_sigma * e_sigma[x]))
end


@parameters US_CMR14 begin
	ϕ_ss = (kbar[ss] / (muzstar[ss] * upsil_p)) ^ α_p * h[ss] ^ (1 - α_p) * (1 - 1 / lambdaf_p) | ϕ_ss

	phif_ss = (kbarf[ss] / (muzstar[ss] * upsil_p)) ^ α_p * hf[ss] ^ (1 - α_p) * (1 - 1 / lambdaf_p) | phif_ss

	normcdf((log(omegabar[ss]) + sigma[ss] ^ 2 / 2) / sigma[ss]) = Fomegabar_p | σ_ss

	Fomegabar_p = 0.0055885693

	cofintintb1 = 0.850296450300000

	cofintinff1 = (1 - 0.850296450300000) * 2.396495942700000 * 1.006010795406775

	cofintoutp = (1 - 0.850296450300000) * 0.364943654300000 * 1.004124413586981

	cofintoutpb1 = -(1 - 0.850296450300000) * 0.364943654300000 * 1.004124413586981

	std_r_ = 100

	stdlambdaf_p = 0.010955960700000

	stdmuup_p = 0.003985791800000

	stdg_p = 0.022812723300000

	stdmuzstar_p = 0.007148784800000

	stdgamma_p = 0.008103540300000

	stdepsil_p = 0.004633811900000

	stdzetac_p = 0.023325355100000

	stdzetai_p = 0.054964824400000

	stdterm_p = 0.001603753000000

	xiw_p = 0.812796311400000

	b_p = 0.735843822700000

	μ_p = 0.214894511100000

	sigmaa_p = 2.535553419500000

	Sdoupr_p = 10.780000003400000

	xip_p = 0.741218603400000

	iota_p = 0.897367052100000

	iotaw_p = 0.489073535900000

	iotamu_p = 0.936565280700000

	signal_corr_p = 0.3861343781103740

	rholambdaf_p = 0.9108528528580380

	rhomuup_p = 0.9870257396836700

	rhog_p = 0.9427215849959780

	rhomuzstar_p = 0.1459051086113400

	rhoepsil_p = 0.8089285617540170

	rhosigma_p = 0.9706370265612010

	rhozetac_p = 0.8968400853887450

	rhozetai_p = 0.9086616567125290

	rhoterm_p = 0.9743991813961140

	stdsigma2_p = 0.0282985295279650

	stdsigma1_p = 0.0700061676650730

	α_p = 0.4

	β_p = 0.998704208591811

	bigtheta_p = 0.005

	δ_p = 0.025

	epsil_p = 1

	etag_p = 0.2043

	γ_p = 0.985

	lambdaf_p = 1.2

	lambdaw_p = 1.05

	muup_p = 1

	muzstar_p = 1.004124413586981

	π_p = 1.006010795406775

	pibar_p = 1.006010795406775

	pitarget_p = 1.006010795406775

	psiL_p = 0.7705

	Re_p = 0.011470654984364

	rhogamma_p = 0

	rhopitarget_p = 0.975

	sigmaL_p = 1

	tauc_p = 0.047

	taud_p = 0

	tauk_p = 0.32

	taul_p = 0.241

	tauo_p = 1

	term_p = 1

	upsil_p = 1.004223171829000

	we_p = 0.005

	ζ_p = 1

	zetac_p = 1

	zetai_p = 1

	coffispol = 1 / etag_p

	std_e_epsil = stdepsil_p

	std_e_gamma = stdgamma_p

	std_e_lambdaf = stdlambdaf_p

	std_e_muup = stdmuup_p

	std_e_muzstar = stdmuzstar_p

	std_e_sigma = 1 - 0

	std_e_xi1 = 1 - 0

	std_e_xi2 = 1 - 0

	std_e_xi3 = 1 - 0

	std_e_xi4 = 1 - 0

	std_e_xi5 = 1 - 0

	std_e_xi6 = 1 - 0

	std_e_xi7 = 1 - 0

	std_e_xi8 = 1 - 0

	std_e_term = stdterm_p

	std_e_zetac = stdzetac_p

	std_e_zetai = stdzetai_p

	std_interest_ = 0

	std_fiscal_ = stdg_p
end
