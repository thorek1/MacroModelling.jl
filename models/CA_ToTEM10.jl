# ToTEM (2010 specification)
# Source: Murchison and Rennison (2006), ToTEM: The Bank of Canada's New Quarterly Projection Model, Bank of Canada Technical Report 97
# https://www.oar-rao.bank-banque-canada.ca/record/1151/files/tr97.pdf
# Implementation follows the Macroeconomic Model Data Base (MMB) version. The interest rate
# rule is the common MMB comparison rule (smoothing 0.87^3, inflation 1.93, output gap 0.28),
# not the rule from the paper.

@model CA_ToTEM10 begin
	interest[0] = 4 * (r1n[0] - r1n_ss_ss)

	inflationq[0] = 4 * (infq[0] - infq_ss)

	inflation[0] = 1 * (infq[0] + infq[-1] + infq[-2] + infq[-3] - (4 * infq_ss))

	outputgap[0] = 1 * (ly_gap[0] - ly_gap_ss)

	output[0] = ly[0] - ly_ss

	interest[0] = cofintintb1 * interest[-1] + (cofintinf0 * inflationq[0]) + (cofintinfb1 * inflationq[-1]) + (cofintinfb2 * inflationq[-2]) + (cofintinfb3 * inflationq[-3]) + (cofintout * outputgap[0])

	exp(lckl[0]) = (δ ^ (1 / σ) * (exp(la_tot[0]) * exp(llc[0])) ^ ((σ - 1) / σ) + ((1 - δ) ^ (1 / σ) * (u[0] * exp(lk[0])) ^ ((σ - 1) / σ))) ^ (σ / (σ - 1))

	exp(lcklc[0]) = (δ_c ^ (1 / σ_com) * exp(lckl[0]) ^ ((σ_com - 1) / σ_com) + ((1 - δ_c) ^ (1 / σ_com) * exp(lcomdc[0]) ^ ((σ_com - 1) / σ_com))) ^ (σ_com / (σ_com - 1))

	exp(lcklcm[0]) = (α_c ^ (1 / θ) * exp(la_c + lcklc[0]) ^ ((θ - 1) / θ) + ((1 - α_c) ^ (1 / θ) * exp(lcm[0] - lm_cor_tot[0]) ^ ((θ - 1) / θ))) ^ (θ / (θ - 1))

	exp(lcx8[0]) = exp(lcklcm[0]) - (χ / 2 * (exp(linvc[0] - linvc[-1]) - exp(ladot)) ^ 2 * exp(linvc[0])) - (ψ * (1 - exp(ρ * (u[0] - 1))) * exp(lk[0]) * exp(lpinv_r[0])) - (totvarpi / 2 * (exp(lhawc[0]) / exp(lhawc[-1]) - 1) ^ 2 * exp(la_tot[0])) - (χ_k / 2 * (exp(linvc[0] - lk[0]) - (4 * (exp(ladot) + deprk[0] - 1))) ^ 2 * exp(lk[0]))

	lpcomd_r[0] = lmc_r[0] + (1 / σ_com * (log(1 - δ_c) + lcklc[0] - lcomdc[0])) + (1 / θ * (log(α_c) + lcklcm[0] - lcklc[0])) + ((θ - 1) / θ * la_c)

	lpm_fit_r[0] = lmc_r[0] + (1 / θ * (log(1 - α_c) + lcklcm[0] - lcm[0] + lm_cor_tot[0]))

	lmpl[0] = 1 / θ * (log(α_c) + lcklcm[0] - lcklc[0]) + ((θ - 1) / θ * la_c) + (1 / σ * (log(δ) + lckl[0] - llc[0])) + ((σ - 1) / σ * la_tot[0]) + (1 / σ_com * (log(δ_c) + lcklc[0] - lckl[0]))

	lmc_r[0] = lwn_r[0] - lmpl[0]

	llc[0] = leec[0] + lhawc[0]

	exp(lmc_r[0]) * (exp(log(α_c) + lcklcm[0] - lcklc[0]) ^ (1 / θ) * exp(la_c) ^ ((θ - 1) / θ) * (δ_c * exp(lcklc[0] - lckl[0])) ^ (1 / σ_com) * (exp(lckl[0] + log(δ)) / (exp(la_tot[0]) * exp(llc[0]))) ^ (1 / σ) * exp(la_tot[0] + leec[0]) - (totvarpi / exp(lhawc[0]) * exp(la_tot[0]) * (exp(h_alpha * (lhawc[0] - lhawc[-1]) + ((1 - h_alpha) * (lhawc[-1] - lhawc[-2]))) - 1) * exp(h_alpha * (lhawc[0] - lhawc[-1]) + ((1 - h_alpha) * (lhawc[-1] - lhawc[-2]))) * h_alpha)) - (totvarpi / exp(lhawc[0]) * exp(lmc_r[1] + infq[1]) / (1 + rfn[1]) * exp(la_tot[1]) * (exp(h_alpha * (lhawc[1] - lhawc[0]) + ((1 - h_alpha) * (lhawc[0] - lhawc[-1]))) - 1) * exp(h_alpha * (lhawc[1] - lhawc[0]) + ((1 - h_alpha) * (lhawc[0] - lhawc[-1]))) * (1 - (2 * h_alpha))) - (totvarpi / exp(lhawc[0]) * exp(lmc_r[2] + infq[2] + infq[1]) / ((1 + rfn[1]) * (1 + rfn[0])) * exp(la_tot[2]) * (exp(h_alpha * (lhawc[2] - lhawc[1]) + ((1 - h_alpha) * (lhawc[1] - lhawc[0]))) - 1) * exp(h_alpha * (lhawc[2] - lhawc[1]) + ((1 - h_alpha) * (lhawc[1] - lhawc[0]))) * (h_alpha - 1)) = exp(lwn_r[0])

	lmpk[0] = log(-ψ * ρ) + (ρ * (u[0] - 1)) + lpinv_r[0]

	exp(lk[0]) = ((1 - deprk[-1]) * exp(lk[-1]) + (exp(linvc[-1]) / 4)) * (1 + lk_cor[0])

	exp(lq_r[0]) = (exp(lmc_r[1] + infq[1]) * (u[1] * exp(lmpk[1]) + (χ_k / 2 * (exp(linvc[0] - lk[0]) ^ 2 - (4 * (exp(ladot) + deprk[0] - 1)) ^ 2)) - (ψ * (1 - exp(ρ * (u[1] - 1))) * exp(lpinv_r[1]))) + ((1 - deprk[1]) * exp(lq_r[1] + infq[1]))) / (1 + rkn[0])

	lmpk[0] = 1 / θ * (log(α_c) + lcklcm[0] - lcklc[0]) + ((θ - 1) / θ * la_c) + (1 / σ * (log(1 - δ) + lckl[0] - lk[0] - log(u[0]))) + (1 / σ_com * (log(δ_c) + lcklc[0] - lckl[0]))

	exp(lq_r[0]) - exp(lpinv_r[0]) = exp(lmc_r[0]) * (χ_k * (exp(linvc[0] - lk[0]) - (4 * (exp(ladot) + deprk[0] - 1))) + (χ / 2 * (exp(linvc[0] - linv_cor[0] - linvc[-1]) - exp(ladot)) ^ 2) + (exp(linvc[0] - linv_cor[0] - linvc[-1]) * χ * (exp(linvc[0] - linv_cor[0] - linvc[-1]) - exp(ladot)))) - (1 / (1 + rkn[0]) * exp(lmc_r[1] + infq[1]) * exp(linvc[1] - linvc[0] - linv_cor[0]) ^ 2 * χ * (exp(linvc[1] - linvc[0] - linv_cor[0]) - exp(ladot)))

	infq[0] = dyn_pcpix / (1 + (β * dyn_pcpix)) * infq[-1] + (β / (1 + (β * dyn_pcpix)) * infq[1]) + ((1 - dyn_pcpix) * (1 - β) / (1 + (β * dyn_pcpix)) * pertarget[0]) + (ξ * (1 - calvo_pcpix) * (1 - (β * calvo_pcpix)) / ((1 + (β * dyn_pcpix)) * calvo_pcpix) * lmc_r[0]) + lxdc_cor_tot[0]

	exp(linvkl[0]) = (δ ^ (1 / σ) * (exp(la_tot[0]) * exp(llinv[0])) ^ ((σ - 1) / σ) + ((1 - δ) ^ (1 / σ) * (uinv[0] * exp(lkinv[0])) ^ ((σ - 1) / σ))) ^ (σ / (σ - 1))

	exp(linvklc[0]) = (δ_c ^ (1 / σ_com) * exp(linvkl[0]) ^ ((σ_com - 1) / σ_com) + ((1 - δ_c) ^ (1 / σ_com) * exp(lcomdinv[0]) ^ ((σ_com - 1) / σ_com))) ^ (σ_com / (σ_com - 1))

	exp(linvklcm[0]) = (α_inv ^ (1 / θ) * exp(la_inv[0] + linvklc[0]) ^ ((θ - 1) / θ) + ((1 - α_inv) ^ (1 / θ) * exp(linvm[0] - lm_cor_tot[0]) ^ ((θ - 1) / θ))) ^ (θ / (θ - 1))

	exp(linv[0]) = exp(linvklcm[0]) - (χ / 2 * (exp(linvinv[0] - linvinv[-1]) - exp(ladot)) ^ 2 * exp(linvinv[0])) - (psiinv * (1 - exp(ρ * (uinv[0] - 1))) * exp(lkinv[0])) - (totvarpi / 2 * (exp(lhawinv[0]) / exp(lhawinv[-1]) - 1) ^ 2 * exp(la_tot[0])) - (χ_k / 2 * (exp(linvinv[0] - lkinv[0]) - (4 * (exp(ladot) + deprk[0] - 1))) ^ 2 * exp(lkinv[0]))

	lpcomd_r[0] = lmcinv_r[0] + (1 / σ_com * (log(1 - δ_c) + linvklc[0] - lcomdinv[0])) + (1 / θ * (log(α_inv) + linvklcm[0] - linvklc[0])) + ((θ - 1) / θ * la_inv[0])

	lpm_fit_r[0] = lmcinv_r[0] + (1 / θ * (log(1 - α_inv) + linvklcm[0] - linvm[0] + lm_cor_tot[0]))

	lmcinv_r[0] = lwn_r[0] - (1 / θ * (log(α_inv) + linvklcm[0] - linvklc[0]) + ((θ - 1) / θ * la_inv[0]) + (1 / σ * (log(δ) + linvkl[0] - llinv[0])) + ((σ - 1) / σ * la_tot[0]) + (1 / σ_com * (log(δ_c) + linvklc[0] - linvkl[0])))

	llinv[0] = leeinv[0] + lhawinv[0]

	exp(lmcinv_r[0]) * (exp(log(α_inv) + linvklcm[0] - linvklc[0]) ^ (1 / θ) * exp(la_inv[0]) ^ ((θ - 1) / θ) * (δ_c * exp(linvklc[0] - linvkl[0])) ^ (1 / σ_com) * (exp(linvkl[0] + log(δ)) / (exp(la_tot[0]) * exp(llinv[0]))) ^ (1 / σ) * exp(la_tot[0] + leeinv[0]) - (totvarpi / exp(lhawinv[0]) * exp(la_tot[0]) * (exp(h_alpha * (lhawinv[0] - lhawinv[-1]) + ((1 - h_alpha) * (lhawinv[-1] - lhawinv[-2]))) - 1) * exp(h_alpha * (lhawinv[0] - lhawinv[-1]) + ((1 - h_alpha) * (lhawinv[-1] - lhawinv[-2]))) * h_alpha)) - (totvarpi / exp(lhawinv[0]) * exp(lmcinv_r[1] + infq[1]) / (1 + rfn[1]) * exp(la_tot[1]) * (exp(h_alpha * (lhawinv[1] - lhawinv[0]) + ((1 - h_alpha) * (lhawinv[0] - lhawinv[-1]))) - 1) * exp(h_alpha * (lhawinv[1] - lhawinv[0]) + ((1 - h_alpha) * (lhawinv[0] - lhawinv[-1]))) * (1 - (2 * h_alpha))) - (totvarpi / exp(lhawinv[0]) * exp(lmcinv_r[2] + infq[2] + infq[1]) / ((1 + rfn[1]) * (1 + rfn[0])) * exp(la_tot[2]) * (exp(h_alpha * (lhawinv[2] - lhawinv[1]) + ((1 - h_alpha) * (lhawinv[1] - lhawinv[0]))) - 1) * exp(h_alpha * (lhawinv[2] - lhawinv[1]) + ((1 - h_alpha) * (lhawinv[1] - lhawinv[0]))) * (h_alpha - 1)) = exp(lwn_r[0])

	lmpkinv[0] = log(-psiinv * ρ) + (ρ * (uinv[0] - 1))

	exp(lkinv[0]) = ((1 - deprk[-1]) * exp(lkinv[-1]) + (exp(linvinv[-1]) / 4)) * (1 + lk_cor[0])

	exp(lqinv_r[0]) = (exp(lmcinv_r[1] + infq[1]) * (uinv[1] * exp(lmpkinv[1]) + (χ_k / 2 * (exp(linvinv[0] - lkinv[0]) ^ 2 - (4 * (exp(ladot) + deprk[0] - 1)) ^ 2)) - (psiinv * (1 - exp(ρ * (uinv[1] - 1))))) + ((1 - deprk[1]) * exp(lqinv_r[1] + infq[1]))) / (1 + rkn[0])

	lmpkinv[0] = 1 / θ * (log(α_inv) + linvklcm[0] - linvklc[0]) + ((θ - 1) / θ * la_inv[0]) + (1 / σ * (log(1 - δ) + linvkl[0] - lkinv[0] - log(uinv[0]))) + (1 / σ_com * (log(δ_c) + linvklc[0] - linvkl[0]))

	exp(lqinv_r[0]) - exp(lpinv_r[0]) = exp(lmcinv_r[0]) * (χ_k * (exp(linvinv[0] - lkinv[0]) - (4 * (exp(ladot) + deprk[0] - 1))) + (χ / 2 * (exp(linvinv[0] - linv_cor[0] - linvinv[-1]) - exp(ladot)) ^ 2) + (exp(linvinv[0] - linv_cor[0] - linvinv[-1]) * χ * (exp(linvinv[0] - linv_cor[0] - linvinv[-1]) - exp(ladot)))) - (1 / (1 + rkn[0]) * exp(lmcinv_r[1] + infq[1]) * exp(linvinv[1] - linvinv[0] - linv_cor[0]) ^ 2 * χ * (exp(linvinv[1] - linvinv[0] - linv_cor[0]) - exp(ladot)))

	lpinv_r[0] - lpinv_r[-1] + infq[0] = dyn_pinv / (1 + (β * dyn_pinv)) * (lpinv_r[-1] + infq[-1] - lpinv_r[-2]) + (β / (1 + (β * dyn_pinv)) * (lpinv_r[1] + infq[1] - lpinv_r[0])) + ((1 - dyn_pinv) * (1 - β) / (1 + (β * dyn_pinv)) * pertarget[0]) + (ξ * (1 - calvo_pinv) * (1 - (β * calvo_pinv)) / ((1 + (β * dyn_pinv)) * calvo_pinv) * (lmcinv_r[0] - lpinv_r[0])) + lxdinv_cor[0]

	exp(lgkl[0]) = (δ ^ (1 / σ) * (exp(la_tot[0]) * exp(llg[0])) ^ ((σ - 1) / σ) + ((1 - δ) ^ (1 / σ) * (ug[0] * exp(lkg[0])) ^ ((σ - 1) / σ))) ^ (σ / (σ - 1))

	exp(lgklc[0]) = (δ_c ^ (1 / σ_com) * exp(lgkl[0]) ^ ((σ_com - 1) / σ_com) + ((1 - δ_c) ^ (1 / σ_com) * exp(lcomdg[0]) ^ ((σ_com - 1) / σ_com))) ^ (σ_com / (σ_com - 1))

	exp(lgklcm[0]) = (α_g ^ (1 / θ) * exp(la_g + lgklc[0]) ^ ((θ - 1) / θ) + ((1 - α_g) ^ (1 / θ) * exp(lgm[0] - lm_cor_tot[0]) ^ ((θ - 1) / θ))) ^ (θ / (θ - 1))

	exp(lg[0]) = exp(lgklcm[0]) - (χ / 2 * (exp(linvg[0] - linvg[-1]) - exp(ladot)) ^ 2 * exp(linvg[0])) - (psig * (1 - exp(ρ * (ug[0] - 1))) * exp(lkg[0]) * exp(lpinv_r[0] - lpg_r[0])) - (totvarpi / 2 * (exp(lhawg[0]) / exp(lhawg[-1]) - 1) ^ 2 * exp(la_tot[0])) - (χ_k / 2 * (exp(linvg[0] - lkg[0]) - (4 * (exp(ladot) + deprk[0] - 1))) ^ 2 * exp(lkg[0]))

	lpcomd_r[0] = lmcg_r[0] + (1 / σ_com * (log(1 - δ_c) + lgklc[0] - lcomdg[0])) + (1 / θ * (log(α_g) + lgklcm[0] - lgklc[0])) + ((θ - 1) / θ * la_g)

	lpm_fit_r[0] = lmcg_r[0] + (1 / θ * (log(1 - α_g) + lgklcm[0] - lgm[0] + lm_cor_tot[0]))

	lmcg_r[0] = lwn_r[0] - (1 / θ * (log(α_g) + lgklcm[0] - lgklc[0]) + ((θ - 1) / θ * la_g) + (1 / σ * (log(δ) + lgkl[0] - llg[0])) + ((σ - 1) / σ * la_tot[0]) + (1 / σ_com * (log(δ_c) + lgklc[0] - lgkl[0])))

	llg[0] = leeg[0] + lhawg[0]

	exp(lmcg_r[0]) * (exp(log(α_g) + lgklcm[0] - lgklc[0]) ^ (1 / θ) * exp(la_g) ^ ((θ - 1) / θ) * (δ_c * exp(lgklc[0] - lgkl[0])) ^ (1 / σ_com) * (exp(lgkl[0] + log(δ)) / (exp(la_tot[0]) * exp(llg[0]))) ^ (1 / σ) * exp(la_tot[0] + leeg[0]) - (totvarpi / exp(lhawg[0]) * exp(la_tot[0]) * (exp(h_alpha * (lhawg[0] - lhawg[-1]) + ((1 - h_alpha) * (lhawg[-1] - lhawg[-2]))) - 1) * exp(h_alpha * (lhawg[0] - lhawg[-1]) + ((1 - h_alpha) * (lhawg[-1] - lhawg[-2]))) * h_alpha)) - (totvarpi / exp(lhawg[0]) * exp(lmcg_r[1] + infq[1]) / (1 + rfn[1]) * exp(la_tot[1]) * (exp(h_alpha * (lhawg[1] - lhawg[0]) + ((1 - h_alpha) * (lhawg[0] - lhawg[-1]))) - 1) * exp(h_alpha * (lhawg[1] - lhawg[0]) + ((1 - h_alpha) * (lhawg[0] - lhawg[-1]))) * (1 - (2 * h_alpha))) - (totvarpi / exp(lhawg[0]) * exp(lmcg_r[2] + infq[2] + infq[1]) / ((1 + rfn[1]) * (1 + rfn[0])) * exp(la_tot[2]) * (exp(h_alpha * (lhawg[2] - lhawg[1]) + ((1 - h_alpha) * (lhawg[1] - lhawg[0]))) - 1) * exp(h_alpha * (lhawg[2] - lhawg[1]) + ((1 - h_alpha) * (lhawg[1] - lhawg[0]))) * (h_alpha - 1)) = exp(lwn_r[0])

	lmpkg[0] = log(-psig * ρ) + (ρ * (ug[0] - 1)) - lpg_r[0] + lpinv_r[0]

	exp(lkg[0]) = ((1 - deprk[-1]) * exp(lkg[-1]) + (exp(linvg[-1]) / 4)) * (1 + lk_cor[0])

	exp(lqg_r[0]) = (exp(lmcg_r[1] + infq[1]) * (ug[1] * exp(lmpkg[1]) + (χ_k / 2 * (exp(linvg[0] - lkg[0]) ^ 2 - (4 * (exp(ladot) + deprk[0] - 1)) ^ 2)) - (psig * (1 - exp(ρ * (ug[1] - 1))) * exp(lpinv_r[1] - lpg_r[1]))) + ((1 - deprk[1]) * exp(lqg_r[1] + infq[1]))) / (1 + rkn[0])

	lmpkg[0] = 1 / θ * (log(α_g) + lgklcm[0] - lgklc[0]) + ((θ - 1) / θ * la_g) + (1 / σ * (log(1 - δ) + lgkl[0] - lkg[0] - log(ug[0]))) + (1 / σ_com * (log(δ_c) + lgklc[0] - lgkl[0]))

	exp(lqg_r[0]) - exp(lpinv_r[0]) = exp(lmcg_r[0]) * (χ_k * (exp(linvg[0] - lkg[0]) - (4 * (exp(ladot) + deprk[0] - 1))) + (χ / 2 * (exp(linvg[0] - linv_cor[0] - linvg[-1]) - exp(ladot)) ^ 2) + (exp(linvg[0] - linv_cor[0] - linvg[-1]) * χ * (exp(linvg[0] - linv_cor[0] - linvg[-1]) - exp(ladot)))) - (1 / (1 + rkn[0]) * exp(lmcg_r[1] + infq[1]) * exp(linvg[1] - linvg[0] - linv_cor[0]) ^ 2 * χ * (exp(linvg[1] - linvg[0] - linv_cor[0]) - exp(ladot)))

	infq_pg[0] = dyn_pg / (1 + (β * dyn_pg)) * infq_pg[-1] + (β / (1 + (β * dyn_pg)) * infq_pg[1]) + ((1 - dyn_pg) * (1 - β) / (1 + (β * dyn_pg)) * pertarget[0]) + (ξ * (1 - calvo_pg) * (1 - (β * calvo_pg)) / ((1 + (β * dyn_pg)) * calvo_pg) * (lmcg_r[0] - lpg_r[0])) + lxdg_cor[0]

	exp(lxkl[0]) = (δ ^ (1 / σ) * (exp(la_tot[0]) * exp(llx[0])) ^ ((σ - 1) / σ) + ((1 - δ) ^ (1 / σ) * (ux[0] * exp(lkx[0])) ^ ((σ - 1) / σ))) ^ (σ / (σ - 1))

	exp(lxklc[0]) = (δ_c ^ (1 / σ_com) * exp(lxkl[0]) ^ ((σ_com - 1) / σ_com) + ((1 - δ_c) ^ (1 / σ_com) * exp(lcomdx[0]) ^ ((σ_com - 1) / σ_com))) ^ (σ_com / (σ_com - 1))

	exp(lxklcm[0]) = (α_x ^ (1 / θ) * exp(la_x + lxklc[0]) ^ ((θ - 1) / θ) + ((1 - α_x) ^ (1 / θ) * exp(lxm[0] - lm_cor_tot[0]) ^ ((θ - 1) / θ))) ^ (θ / (θ - 1))

	exp(lmanx[0]) = exp(lxklcm[0]) - (χ / 2 * (exp(linvx[0] - linvx[-1]) - exp(ladot)) ^ 2 * exp(linvx[0])) - (psix * (1 - exp(ρ * (ux[0] - 1))) * exp(lkx[0]) * exp(lpinv_r[0] - lpmanx_r[0])) - (totvarpi / 2 * (exp(lhawx[0]) / exp(lhawx[-1]) - 1) ^ 2 * exp(la_tot[0])) - (χ_k / 2 * (exp(linvx[0] - lkx[0]) - (4 * (exp(ladot) + deprk[0] - 1))) ^ 2 * exp(lkx[0]))

	lpcomd_r[0] = lmcx_r[0] + (1 / σ_com * (log(1 - δ_c) + lxklc[0] - lcomdx[0])) + (1 / θ * (log(α_x) + lxklcm[0] - lxklc[0])) + ((θ - 1) / θ * la_x)

	lpm_fit_r[0] = lmcx_r[0] + (1 / θ * (log(1 - α_x) + lxklcm[0] - lxm[0] + lm_cor_tot[0]))

	lmcx_r[0] = lwn_r[0] - (1 / θ * (log(α_x) + lxklcm[0] - lxklc[0]) + ((θ - 1) / θ * la_x) + (1 / σ * (log(δ) + lxkl[0] - llx[0])) + ((σ - 1) / σ * la_tot[0]) + (1 / σ_com * (log(δ_c) + lxklc[0] - lxkl[0])))

	llx[0] = leex[0] + lhawx[0]

	exp(lmcx_r[0]) * (exp(log(α_x) + lxklcm[0] - lxklc[0]) ^ (1 / θ) * exp(la_x) ^ ((θ - 1) / θ) * (δ_c * exp(lxklc[0] - lxkl[0])) ^ (1 / σ_com) * (exp(lxkl[0] + log(δ)) / (exp(la_tot[0]) * exp(llx[0]))) ^ (1 / σ) * exp(la_tot[0] + leex[0]) - (totvarpi / exp(lhawx[0]) * exp(la_tot[0]) * (exp(h_alpha * (lhawx[0] - lhawx[-1]) + ((1 - h_alpha) * (lhawx[-1] - lhawx[-2]))) - 1) * exp(h_alpha * (lhawx[0] - lhawx[-1]) + ((1 - h_alpha) * (lhawx[-1] - lhawx[-2]))) * h_alpha)) - (totvarpi / exp(lhawx[0]) * exp(lmcx_r[1] + infq[1]) / (1 + rfn[1]) * exp(la_tot[1]) * (exp(h_alpha * (lhawx[1] - lhawx[0]) + ((1 - h_alpha) * (lhawx[0] - lhawx[-1]))) - 1) * exp(h_alpha * (lhawx[1] - lhawx[0]) + ((1 - h_alpha) * (lhawx[0] - lhawx[-1]))) * (1 - (2 * h_alpha))) - (totvarpi / exp(lhawx[0]) * exp(lmcx_r[2] + infq[2] + infq[1]) / ((1 + rfn[1]) * (1 + rfn[0])) * exp(la_tot[2]) * (exp(h_alpha * (lhawx[2] - lhawx[1]) + ((1 - h_alpha) * (lhawx[1] - lhawx[0]))) - 1) * exp(h_alpha * (lhawx[2] - lhawx[1]) + ((1 - h_alpha) * (lhawx[1] - lhawx[0]))) * (h_alpha - 1)) = exp(lwn_r[0])

	lmpkx[0] = log(-psix * ρ) + (ρ * (ux[0] - 1)) - lpmanx_r[0] + lpinv_r[0]

	exp(lkx[0]) = ((1 - deprk[-1]) * exp(lkx[-1]) + (exp(linvx[-1]) / 4)) * (1 + lk_cor[0])

	exp(lqx_r[0]) = (exp(lmcx_r[1] + infq[1]) * (ux[1] * exp(lmpkx[1]) + (χ_k / 2 * (exp(linvx[0] - lkx[0]) ^ 2 - (4 * (exp(ladot) + deprk[0] - 1)) ^ 2)) - (psix * (1 - exp(ρ * (ux[1] - 1))) * exp(lpinv_r[1] - lpmanx_r[1]))) + ((1 - deprk[1]) * exp(lqx_r[1] + infq[1]))) / (1 + rkn[0])

	lmpkx[0] = 1 / θ * (log(α_x) + lxklcm[0] - lxklc[0]) + ((θ - 1) / θ * la_x) + (1 / σ * (log(1 - δ) + lxkl[0] - lkx[0] - log(ux[0]))) + (1 / σ_com * (log(δ_c) + lxklc[0] - lxkl[0]))

	exp(lqx_r[0]) - exp(lpinv_r[0]) = exp(lmcx_r[0]) * (χ_k * (exp(linvx[0] - lkx[0]) - (4 * (exp(ladot) + deprk[0] - 1))) + (χ / 2 * (exp(linvx[0] - linv_cor[0] - linvx[-1]) - exp(ladot)) ^ 2) + (exp(linvx[0] - linv_cor[0] - linvx[-1]) * χ * (exp(linvx[0] - linv_cor[0] - linvx[-1]) - exp(ladot)))) - (1 / (1 + rkn[0]) * exp(lmcx_r[1] + infq[1]) * exp(linvx[1] - linvx[0] - linv_cor[0]) ^ 2 * χ * (exp(linvx[1] - linvx[0] - linv_cor[0]) - exp(ladot)))

	lpmanx_r[0] + infq[0] - lpmanx_r[-1] = dyn_px / (1 + (β * dyn_px)) * (lpmanx_r[-1] + infq[-1] - lpmanx_r[-2]) + (β / (1 + (β * dyn_px)) * (lpmanx_r[1] + infq[1] - lpmanx_r[0])) + ((1 - dyn_px) * (1 - β) / (1 + (β * dyn_px)) * pertarget[0]) + (ξ * (1 - calvo_px) * (1 - (β * calvo_px)) / ((1 + (β * dyn_px)) * calvo_px) * (lmcx_r[0] - lpmanx_r[0])) + lxdx_cor[0]

	lmanx[0] = log(ω) + (gf * (lprow2_r[0] - lpfx_r[0])) + lyrow[0] + (gf2 * lyrow_gap[0]) + lx_cor[0]

	exp(lykl[0]) = (δ ^ (1 / σ) * (exp(la_tot[0]) * exp(llcom[0])) ^ ((σ - 1) / σ) + ((1 - δ) ^ (1 / σ) * exp(log(ucom[0]) + lkcom[0]) ^ ((σ - 1) / σ))) ^ (σ / (σ - 1))

	exp(lcomy[0]) ^ ((θ_com - 1) / θ_com) = α_com ^ (1 / θ_com) * exp(lykl[0]) ^ ((θ_com - 1) / θ_com) + ((1 - α_com) ^ (1 / θ_com) * (exp(la_tot[0]) * land) ^ ((θ_com - 1) / θ_com))

	exp(lcom[0]) = exp(lcomy[0]) - (χ / 2 * (exp(linvcom[0] - linvcom[-1]) - exp(ladot)) ^ 2 * exp(linvcom[0])) - (chi2 / 2 * (exp(llcom[0] - llcom[-1]) - 1) ^ 2 * exp(la_tot[0])) - (psicom * (1 - exp(ρ * (ucom[0] - 1))) * exp(lkcom[0]) * exp(lpinv_r[0] - lpcom_r[0])) - (χ_k / 2 * (exp(linvcom[0] - lkcom[0]) - (4 * (exp(ladot) + deprk[0] - 1))) ^ 2 * exp(lkcom[0]))

	lpcom_r[0] = lp_r[0] + lpcomrow_prow[0] + lforex[0]

	exp(lwn_r[0]) = exp(lpcom_r[0]) * exp(log(α_com) + lcomy[0] - lykl[0]) ^ (1 / θ_com) * exp(log(δ) + lykl[0] - llcom[0]) ^ (1 / σ) * exp(la_tot[0]) ^ (1 - (1 / σ)) - (exp(lpcom_r[0]) * chi2 * (exp(llcom[0] - llcom[-1]) - 1) / exp(la_tot[0] + llcom[-1])) + (exp(lpcom_r[1] + infq[1]) / (1 + rfn[0]) * chi2 / 2 * (exp(llcom[1] - llcom[0]) - 1) * exp(llcom[1] - llcom[0]) / exp(llcom[0]) * exp(la_tot[1]))

	exp(llcom[0]) = exp(lhawcom[0])

	lmpkcom[0] = log(-psicom * ρ) + (ρ * (ucom[0] - 1)) - lpcom_r[0] + lpinv_r[0]

	exp(lkcom[0]) = ((1 - deprk[-1]) * exp(lkcom[-1]) + (exp(linvcom[-1]) / 4)) * (1 + lk_cor[0])

	exp(lqcom_r[0]) = (exp(lpcom_r[1] + infq[1]) * (exp(log(ucom[1]) + lmpkcom[1]) + (χ_k / 2 * (exp(linvcom[0] - lkcom[0]) ^ 2 - (4 * (exp(ladot) + deprk[0] - 1)) ^ 2)) - (exp(lpinv_r[1] - lpcom_r[1]) * psicom * (1 - exp(ρ * (ucom[1] - 1))))) + ((1 - deprk[1]) * exp(lqcom_r[1] + infq[1]))) / (1 + rkn[0])

	exp(lmpkcom[0]) = exp(log(α_com) + lcomy[0] - lykl[0]) ^ (1 / θ_com) * exp(log(1 - δ) + lykl[0] - lkcom[0] - log(ucom[0])) ^ (1 / σ)

	exp(lqcom_r[0]) - exp(lpinv_r[0]) = exp(lpcom_r[0]) * (χ_k * (exp(linvcom[0] - lkcom[0]) - (4 * (exp(ladot) + deprk[0] - 1))) + (χ / 2 * (exp(linvcom[0] - linv_cor[0] - linvcom[-1]) - exp(ladot)) ^ 2) + (exp(linvcom[0] - linv_cor[0] - linvcom[-1]) * χ * (exp(linvcom[0] - linv_cor[0] - linvcom[-1]) - exp(ladot)))) - (1 / (1 + rkn[0]) * exp(lpcom_r[1] + infq[1]) * exp(linvcom[1] - linvcom[0] - linv_cor[0]) * χ * (exp(linvcom[1] - linvcom[0] - linv_cor[0]) - exp(ladot)))

	lpcomd_r[0] + infq[0] - lpcomd_r[-1] = dyn_pcomd / (1 + (β * dyn_pcomd)) * (lpcomd_r[-1] + infq[-1] - lpcomd_r[-2]) + (β / (1 + (β * dyn_pcomd)) * (lpcomd_r[1] + infq[1] - lpcomd_r[0])) + ((1 - dyn_pcomd) * (1 - β) / (1 + (β * dyn_pcomd)) * pertarget[0]) + ((1 - calvo_pcomd) * (1 - (β * calvo_pcomd)) / ((1 + (β * dyn_pcomd)) * calvo_pcomd) * (lpcom_r[0] - lpcomd_r[0]))

	lpm_fit_r[0] + infq[0] - lpm_fit_r[-1] = dyn_pm / (1 + (β * dyn_pm)) * (lpm_fit_r[-1] + infq[-1] - lpm_fit_r[-2]) + (β / (1 + (β * dyn_pm)) * (lpm_fit_r[1] - lpm_fit_r[0] + infq[1])) + ((1 - dyn_pm) * (1 - β) / (1 + (β * dyn_pm)) * pertarget[0]) + ((1 - calvo_pm) * (1 - (β * calvo_pm)) / ((1 + (β * dyn_pm)) * calvo_pm) * (lmcm_r[0] - lpm_fit_r[0]))

	exp(lmcm_r[0]) = exp(lpm_r[0])

	lpm_r[0] = lpxrow_r[0] + lp_r[0] + lforex[0] + lxf_cor[0]

	lpfx_r[0] + infq_row[0] - lpfx_r[-1] = dyn_pfx / (1 + (β * dyn_pfx)) * (lpfx_r[-1] + infq_row[-1] - lpfx_r[-2]) + (β / (1 + (β * dyn_pfx)) * (lpfx_r[1] + infq_row[1] - lpfx_r[0])) + ((1 - calvo_pfx) * (1 - (β * calvo_pfx)) / ((1 + (β * dyn_pfx)) * calvo_pfx) * (lpmanx_r[0] - lforex[0] - lp_r[0] - lpfx_r[0]))

	lforex[0] = z_lag * (lforex[-1] + infq_row[0] + lp_r[-1] - lp_r[0] - infq[0] + (2 * (pertarget[0] - infrow_ss[0]))) + ((1 - z_lag) * (lforex[1] - infq_row[1] + lp_r[1] - lp_r[0] + infq[1])) + log(1 + r1rown[0]) + log(1 + risk[0]) - log(1 + r1n[0]) - log(1 + r1row_ss[0]) - log(1 + risk_ss[0]) + log(1 + r1_ss) + lforex_drift

	lxw_r[0] - lwn_r[0] = sub2 / (e_w + sub2) * (log(sub3 * e_w / (e_w - 1)) + num_w[0] - den_w[0])

	exp(lwn_r[0]) = ((1 - calvo_w) * exp(lxw_r[0]) ^ (1 - e_w) + (calvo_w * exp(lwn_r[-1] - infq[0] + lindex_w[0]) ^ (1 - e_w))) ^ (1 / (1 - e_w)) * exp(lxw_cor_tot[0])

	lindex_w[0] = dyn_w * (lwn_r[-1] + infq[-1] - lwn_r[-2]) + ((1 - dyn_w) * (ladot + pertarget[0]))

	exp(num_w[0]) = exp(ll[0]) ^ (1 + (1 / sub2)) * exp(lpc_r[0]) * (exp(lcfl[0]) - (habit * exp(lcfl[-1]))) * (1 + tinc[0]) / exp(lwn_r[0]) + (1 / (β * exp(lc_cor_tot[0])) * calvo_w * exp(lwn_r[1] + infq[1] - lwn_r[0] - lindex_w[0]) ^ (e_w * (1 + (1 / sub2))) * exp(lwn_r[1] + infq[1] - lwn_r[0]) * exp(llagrlpc[1] - lpc_r[1] - infq[1] - llagrlpc[0] + lpc_r[0]) * exp(num_w[1]))

	exp(den_w[0]) = exp(lhaw[0]) * (1 - tdn[0]) * (1 - hmshar) + (1 / (β * exp(lc_cor_tot[0])) * calvo_w * exp(lwn_r[1] + infq[1] - lwn_r[0] - lindex_w[0]) * exp(lindex_w[0]) * exp(llagrlpc[1] - llagrlpc[0] - infq[1] - lpc_r[1] + lpc_r[0]) * exp(den_w[1]))

	llagrlpc[0] + log(1 + tinc[0]) = -1 / sub * log(exp(lcfl[0]) - (habit * exp(lcfl[-1]))) + ((1 / sub - 1) / (1 + (1 / sub2)) * sub3 * exp(ll[0]) ^ (1 + (1 / sub2)))

	log(β * exp(lc_cor_tot[0]) * (1 + rhn[0])) = llagrlpc[0] - lpc_r[0] - llagrlpc[1] + lpc_r[1] + infq[1]

	lcx8[0] = log(α_c2) - (θ_c2 * -lpc_r[0]) + lc[0] + ((1 - θ_c2) * lpc_cor[0])

	lcomc[0] = log(1 - α_c2) - (θ_c2 * (lpcomd_r[0] - lpc_r[0])) + lc[0]

	exp(lpc_r[0]) = (α_c2 * exp(lpc_cor[0]) ^ (1 - θ_c2) + ((1 - α_c2) * exp(lpcomd_r[0]) ^ (1 - θ_c2))) ^ (1 / (1 - θ_c2))

	cbal[0] = exp(lforex[1] - infq_row[1] + lp_r[1] + infq[1] - lforex[0] - lp_r[0]) * (1 + risk[0]) * (r1rown[0] * nfa[-1] * 4 * exp(lp_r[-1] - infq[0] + ly[-1]) / exp(lp_r[0] + ly[0]) + ((1 + r1rown[0]) * (exp(lpx_r[0] + lx[0]) - exp(lpm_r[0] + lm[0])) / exp(lp_r[0] + ly[0]))) + cbal_cor[0]

	nfa[0] = exp(lforex[1] - infq_row[1] + infq[1] + lp_r[1] - lforex[0] - lp_r[0]) * (1 + risk[0]) * nfa[-1] * exp(lp_r[-1] - infq[0] + ly[-1]) / exp(lp_r[0] + ly[0]) + (0.25 * cbal[0]) + nfa_shk + nfa_drift

	risk[0] = risk_ss[0] + risk_dyn[0]

	risk_dyn[0] = tau2 * (exp(-(nfa[0] - nfa_ss[0])) - 1) + lforexn_cor_tot[0] + risk_cor[0]

	risk_ss[0] = τ * (exp(-nfa_ss[0]) - 1)

	lg[0] = fiscal4 * (ladot + lg[-1]) + ((1 - fiscal4) * (log(gn_yn_ss[0]) - lpg_r[0] + lp_r[0] + ly[0])) + gn_yn_cor

	lgbn_r[0] = log((1 + rgbn[0]) ^ 0.25 * exp(lgbn_r[-1] - infq[0]) + ((exp(lg[0] + lpg_r[0]) + exp(ltransf_r[0]) - exp(ltdnr_r[0]) - exp(ltincr_r[0])) / 4)) + gbn_cor[0]

	gbn_yn[0] = exp(lgbn_r[0]) / exp(ly[0] + lp_r[0])

	defn_yn[0] = (exp(lg[0] + lpg_r[0]) + exp(ltransf_r[0]) - exp(ltdnr_r[0]) - exp(ltincr_r[0])) / exp(ly[0] + lp_r[0])

	defn_yn_ss[0] = 4 * (1 - ((1 + rgbn_ss[0]) ^ 0.25 / exp(ladot + pertarget[0]))) * gbn_yn_ss[0]

	transf_yn[0] = transf_yn_ss[0] + transf_r_cor[0] + (fiscal3 * ly_gap[0])

	exp(ltransf_r[0]) = transf_yn[0] * exp(ly[0] + lp_r[0])

	tdn[0] = fiscal1 * tdn[-1] + ((1 - fiscal1) * (tdn_ss[0] + (fiscal2 * (gbn_yn[1] - gbn_yn_ss[1])))) + tdn_cor[0]

	tdn_ss[0] = (defn_yn_ss[0] - gn_yn_ss[0] - transf_yn_ss[0] + tincr_yn_ss[0]) * -1 / llabshare_sreq[0]

	exp(ltdnr_r[0]) = tdn[0] * exp(lwn_r[0] + lhaw[0])

	tinc[0] = tinc_ss[0] + tinc_cor[0]

	tinc_ss[0] = tincr_yn_ss[0] / lcshare_sreq[0]

	exp(ltincr_r[0]) = tinc[0] * exp(lpc_r[0] + lc[0])

	lcshare[0] = exp(lc[0] + lpc_r[0]) / exp(ly[0] + lp_r[0])

	lcshare_sreq[0] = lcshare_sreq[-1] + lcshare_add[0] + lcshare_sreq_drift

	lcshare_add[0] = lrelc_pcom * lpcomrow_prow_shk + (lrelc_a * (std_la_shk * la_shk[x])) + (lrelc_yrow * lyrow_sreq_shk) + (lrelc_lyres * ly_res_shk) + (lrelc_lk * lk_shk) + (lrelc_nfa * nfa_shk) + (lrelc_nfa_ss * nfa_ss_shk) + (lrelc_gbn_yn_ss * gbn_yn_ss_shk)

	llabshare[0] = exp(lhaw[0] + lwn_r[0]) / exp(ly[0] + lp_r[0])

	llabshare_sreq[0] = llabshare_sreq[-1] + llabshare_add[0] + llabshare_sreq_drift

	llabshare_add[0] = lrellab_pcom * lpcomrow_prow_shk + (lrellab_a * (std_la_shk * la_shk[x])) + (lrellab_yrow * lyrow_sreq_shk) + (lrellab_lyres * ly_res_shk) + (lrellab_lk * lk_shk) + (lrellab_nfa * nfa_shk) + (lrellab_nfa_ss * nfa_ss_shk) + (lrellab_gbn_yn_ss * gbn_yn_ss_shk)

	exp(lchm[0]) = hmshar * (exp(lwn_r[0] + lhaw[0]) - exp(ltdnr_r[0]) + exp(ltransf_r[0])) / ((1 + tinc[0]) * exp(lpc_r[0]))

	infq2[0] = infq[2]

	ly_gap[0] = 0.126 * log(u[0]) + (0.017 * log(uinv[0])) + (0.06 * log(ug[0])) + (0.04 * log(ux[0])) + (0.3 * (llc[0] - lhawc_sreq[0])) + (0.04 * (llinv[0] - lhawinv_sreq[0])) + (0.14 * (llg[0] - lhawg_sreq[0])) + (0.09 * (llx[0] - lhawx_sreq[0])) + (0.01 * (llcom[0] - lhawcom_sreq[0]))

	lhawc_sreq[0] = α_hawc * lhawc_sreq[-1] + (β_hawc * lhawc_sreq[1]) + ((1 - α_hawc - β_hawc) * lhawc[0])

	lhawinv_sreq[0] = α_hawinv * lhawinv_sreq[-1] + (β_hawinv * lhawinv_sreq[1]) + ((1 - α_hawinv - β_hawinv) * lhawinv[0])

	lhawg_sreq[0] = α_hawg * lhawg_sreq[-1] + (β_hawg * lhawg_sreq[1]) + ((1 - α_hawg - β_hawg) * lhawg[0])

	lhawx_sreq[0] = α_hawx * lhawx_sreq[-1] + (β_hawx * lhawx_sreq[1]) + ((1 - α_hawx - β_hawx) * lhawx[0])

	lhawcom_sreq[0] = α_hawcom * lhawcom_sreq[-1] + (β_hawcom * lhawcom_sreq[1]) + ((1 - α_hawcom - β_hawcom) * lhawcom[0])

	lmcsum_r[0] = lmc_r[0] + (β * lmcsum_r[1])

	lpm_fitsum_r[0] = lpm_fit_r[0] + (β * lpm_fitsum_r[1])

	lpinvsum_r[0] = lpinv_r[0] + (β * lpinvsum_r[1])

	lpcomdsum_r[0] = lpcomd_r[0] + (β * lpcomdsum_r[1])

	lwsum_r[0] = lwn_r[0] - la[0] + (β * lwsum_r[1])

	usum[0] = u[0] + (β * usum[1])

	log(1 + r1n[0]) = log(1 + r1[0]) + lpc_r[1] + infq[1] - lpc_r[0]

	1 + r1n_ss[0] = (1 + r1_ss) * exp(pertarget[0])

	1 + rkn[0] = (1 + rfn[0]) * (1 + rk_prem)

	1 + rhn[0] = (1 + r1n[0]) * (1 + rh_prem[0])

	1 + rfn[0] = (1 + r1n[0]) * (1 + rf_prem[0])

	1 + rgb[0] = (1 + rgbn[0]) / exp(pertarget[0]) ^ 4

	1 + rgbn[0] = (1 + r1n[0] + 0.01) ^ 4 + rgbn_cor[0]

	1 + rgb_ss[0] = (1 + rgbn_ss[0]) / exp(pertarget[0]) ^ 4

	1 + rgbn_ss[0] = (1 + r1n_ss[0] + 0.01) ^ 4

	inff[0] = 4 * infq[0]

	infq_pg[0] = lpg_r[0] + infq[0] - lpg_r[-1]

	w_inf[0] = 4 * (lwn_r[0] + infq[0] - lwn_r[-1])

	lw[0] = lwn_r[0] - lp_r[0]

	profit[0] = 1 - exp(lwn_r[0] + lhaw[0] - lp_r[0] - ly[0])

	exp(ly[0] + lp_r[0]) = exp(lpc_r[0] + lc[0]) + exp(lpinv_r[0] + linv[0]) + exp(lpx_r[0] + lx[0]) - exp(lpm_r[0] + lm[0]) + exp(lpg_r[0] + lg[0]) - lp_res_shk

	exp(ly[0]) = exp(ly[-1] + ly_drift) * ((exp(lpc_r[-1]) * exp(lc[0]) + (exp(lpinv_r[-1]) * exp(linv[0])) + (exp(lpx_r[-1]) * exp(lx[0])) - (exp(lpm_r[-1]) * exp(lm[0])) + (exp(lpg_r[-1]) * exp(lg[0]))) / (exp(lpc_r[-1]) * exp(lc[-1]) + (exp(lpinv_r[-1]) * exp(linv[-1])) + (exp(lpx_r[-1]) * exp(lx[-1])) - (exp(lpm_r[-1]) * exp(lm[-1])) + (exp(lpg_r[-1]) * exp(lg[-1]))) * (exp(lpc_r[0]) * exp(lc[0]) + (exp(lpinv_r[0]) * exp(linv[0])) + (exp(lpx_r[0]) * exp(lx[0])) - (exp(lpm_r[0]) * exp(lm[0])) + (exp(lpg_r[0]) * exp(lg[0]))) / (exp(lpc_r[0]) * exp(lc[-1]) + (exp(lpinv_r[0]) * exp(linv[-1])) + (exp(lpx_r[0]) * exp(lx[-1])) - (exp(lpm_r[0]) * exp(lm[-1])) + (exp(lpg_r[0]) * exp(lg[-1])))) ^ 0.5 * exp(ly_res_shk)

	exp(lc[0]) = exp(lcfl[0]) + exp(lchm[0])

	exp(linv[0]) = exp(linvc[0]) + exp(linvcom[0]) + exp(linvx[0]) + exp(linvg[0]) + exp(linvinv[0])

	exp(lpx_r[0] + lx[0]) = exp(lpmanx_r[0] + lmanx[0]) + exp(lcomx[0] + lpcom_r[0])

	exp(lx[0]) = exp(lcomx[0]) + exp(lmanx[0])

	exp(lm[0]) = exp(lcm[0]) + exp(lxm[0]) + exp(lgm[0]) + exp(linvm[0])

	exp(lcom[0]) = exp(lcomd[0]) + exp(lcomx[0])

	exp(lcomd[0]) = exp(lcomdc[0]) + exp(lcomc[0]) + exp(lcomdx[0]) + exp(lcomdg[0]) + exp(lcomdinv[0])

	exp(ll[0]) = exp(llcom[0]) + exp(llc[0]) + exp(llx[0]) + exp(llg[0]) + exp(llinv[0])

	exp(lhaw[0]) = exp(lhawc[0]) + exp(lhawcom[0]) + exp(lhawx[0]) + exp(lhawg[0]) + exp(lhawinv[0])

	exp(lhaw_sreq[0]) = exp(lhawc_sreq[0]) + exp(lhawcom_sreq[0]) + exp(lhawx_sreq[0]) + exp(lhawg_sreq[0]) + exp(lhawinv_sreq[0])

	exp(lktotal[0] + log(utotal[0])) = exp(lk[0] + log(u[0])) + exp(lkinv[0] + log(uinv[0])) + exp(lkg[0] + log(ug[0])) + exp(lkx[0] + log(ux[0])) + exp(lkcom[0] + log(ucom[0]))

	exp(lktotal[0]) = exp(lk[0]) + exp(lkinv[0]) + exp(lkg[0]) + exp(lkx[0]) + exp(lkcom[0])

	la[0] = la[-1] + ladot + (std_la_shk * la_shk[x]) + (a_ladotus * lyrow_sreq_shk) + la_drift

	la_tot[0] = la[0] + la0_cor + la5_cor[0] + la9_cor[0]

	la5_cor[0] = 0.5 * la5_cor[-1] + la5_shk

	la9_cor[0] = 0.9 * la9_cor[-1] + la9_shk

	la_inv[0] = la_inv[-1] + la_inv_shk + la_inv_drift

	lpc_cor[0] = a_pc * lpc_cor[-1] + lpc_shk

	lxdc_cor_tot[0] = lxdc_cor[0] + lxdc0_cor

	lxdc_cor[0] = a_xdc * lxdc_cor[-1] + (std_lxdc_shk * lxdc_shk[x])

	lxdinv_cor[0] = a_xdinv * lxdinv_cor[-1] + lxdinv_shk

	lxdx_cor[0] = a_xdx * lxdx_cor[-1] + lxdx_shk

	lxdg_cor[0] = a_xdg * lxdg_cor[-1] + lxdg_shk

	lxf_cor[0] = a_xf * lxf_cor[-1] + lxf_shk

	lxw_cor_tot[0] = lxw_cor[0] + lxw0_cor

	lxw_cor[0] = a_xw * lxw_cor[-1] + lxw_shk

	pertarget[0] = pertarget[-1] - pertarget_shk + pertarget_drift

	pertran[0] = a_r1n * pertran[-1] + pertran_shk

	r1n_tran[0] = a_r1n * r1n_tran[-1] + r1n_tran_shk

	rh_prem[0] = a_rh_prem * rh_prem[-1] + rh_prem_shk

	rf_prem[0] = a_rf_prem * rf_prem[-1] + rf_prem_shk

	lc_cor_tot[0] = lc_cor[0] + lc0_cor + lc995_cor[0]

	lc_cor[0] = a_lc * lc_cor[-1] - (std_lc_shk * lc_shk[x]) + (a_lc2 * (lyrow_gap[0] - (a_lc * lyrow_gap[-1])))

	lc995_cor[0] = 0.995 * lc995_cor[-1] + lc995_shk

	linv_cor[0] = linv_cor1[0] + linv_add[0]

	linv_add[0] = chi3 * lmc_r[0]

	linv_cor1[0] = a_linv * linv_cor1[-1] + linv_shk

	gn_yn_ss[0] = 1 * gn_yn_ss[-1] + gn_yn_ss_shk + gn_yn_ss_drift

	lx_cor[0] = 0.89 * lx_cor[-1] + lx_shk

	lm_cor_tot[0] = lm_cor[0] + lm0_cor[0]

	lm_cor[0] = a_lm * lm_cor[-1] + lm_shk

	lm0_cor[0] = lm0_cor[-1] + lm0_shk + lm0_cor_drift

	lforexn_cor_tot[0] = lforexn_cor[0] + lforexn0_cor

	lforexn_cor[0] = a_lforexn * lforexn_cor[-1] + (std_lforexn_shk * lforexn_shk[x])

	cbal_cor[0] = a_cbal * cbal_cor[-1] + cbal_shk

	nfa_ss[0] = 1.8 * nfa_ss[-1] - (0.8 * nfa_ss[-2]) + nfa_ss_shk + nfa_ss_drift

	risk_cor[0] = 1.925 * risk_cor[-1] - (0.925 * risk_cor[-2]) + risk_shk + risk_cor_drift

	gbn_cor[0] = a_gbn * gbn_cor[-1] + gbn_shk

	gbn_yn_ss[0] = 1 * gbn_yn_ss[-1] + gbn_yn_ss_shk + gbn_yn_ss_drift

	rgbn_cor[0] = a_rgbn * rgbn_cor[-1] + rgbn_shk

	transf_r_cor[0] = a_transf_r * transf_r_cor[-1] + transf_r_shk

	transf_yn_ss[0] = transf_yn_ss[-1] + transf_r_ss_shk + transf_yn_ss_drift

	tdn_cor[0] = a_tdn * tdn_cor[-1] + tdn_shk

	tinc_cor[0] = a_tinc * tinc_cor[-1] + tinc_shk

	tincr_yn_ss[0] = tincr_yn_ss[-1] + tinc_ss_shk + tincr_yn_ss_drift

	lk_cor[0] = a_k * lk_cor[-1] + lk_shk

	deprk[0] = deprk[-1] + deprk_shk + deprk_drift

	lpcomrow_prow[0] - log(pcomrow_prow_ss[0]) = a_lpcomrow * (lpcomrow_prow[-1] - log(pcomrow_prow_ss[0])) + (std_lpcomrow_shk * lpcomrow_shk[x]) + exog_lpcomrow_prow1_shk

	log(pcomrow_prow_ss[0]) = 1.29832 * log(pcomrow_prow_ss[-1]) - (0.29832 * log(pcomrow_prow_ss[-2])) + lpcomrow_prow_shk + pcomrow_prow_ss_drift

	lyrow[0] = lyrow_sreq[0] + lyrow_gap[0]

	lyrow_sreq[0] = ladotrow + (1.2 * lyrow_sreq[-1]) - (0.2 * lyrow_sreq[-2]) + lyrow_sreq_shk - (0.006 * sreqswitch * (lpcomrow_prow[0] - lpcomrow_prow[-1])) + lyrow_sreq_drift

	lyrow_gap[0] = habitrow / (1 + habitrow) * (lyrow_gap[-1] - (lyrow_sreq[0] - lyrow_sreq[-1])) + (1 / (1 + habitrow) * lyrow_gap[1]) - ((1 - habitrow) / ((1 + habitrow) * subrow) * (r1row[0] - r1row_ss[0])) + lyrow_cor[0]

	r1rown_des[0] = (1 + r1row_ss[0]) ^ 4 * exp(infrow_ss[0]) ^ 4 - 1 + (0.7 * lyrow_gap[0]) + (4 * (4 * infrow[4] - (4 * infrow_ss[4])))

	dr1rown[0] = (1 - 0.66) * (r1rown_des[0] - r1rown_des[-1]) + ((1 - 0.66) * (1 - 0.67) * (r1rown_des[-1] - ((1 + r1rown[-1]) ^ 4 - 1))) + (0.66 * 0.67 * dr1rown[-1]) + r1rown_shk

	(1 + r1rown[0]) ^ 4 - 1 = (1 + r1rown[-1]) ^ 4 - 1 + dr1rown[0]

	r1rown[0] = (1 + r1row[0]) * exp(infrow[1]) - 1

	infq_row[0] = infprow[0]

	4 * infprow[0] = (1 - 0.644) * 4 * infprow[-1] + (0.644 * 4 * infrow[0]) + (0.114 * lyrow_gap[0]) + (0.021 * (lpcomrow_prow[0] - lpcomrow_prow[-1]))

	infrow[0] = dyn_pcrow / (1 + (β * dyn_pcrow)) * infrow[-1] + (β / (1 + (β * dyn_pcrow)) * infrow[1]) + ((1 - dyn_pcrow) * (1 - β) / (1 + (β * dyn_pcrow)) * infrow_ss[0]) + ((1 - calvo_pcrow) * (1 - (β * calvo_pcrow)) / ((1 + (β * dyn_pcrow)) * calvo_pcrow) * 0.06 * (lyrow_gap[0])) + lprow_cor[0]

	infrow2[0] = dyn_pcrow / (1 + (β * dyn_pcrow)) * infrow2[-1] + (β / (1 + (β * dyn_pcrow)) * infrow2[1]) + ((1 - dyn_pcrow) * (1 - β) / (1 + (β * dyn_pcrow)) * infrow_ss[0]) + ((1 - calvo_pcrow) * (1 - (β * calvo_pcrow)) / ((1 + (β * dyn_pcrow)) * calvo_pcrow) * 0.06 * lyrow_gap[0]) + lprow2_cor[0]

	lprow2_r[0] - lprow2_r[-1] = infrow2[0] - infq_row[0] + lprow2_r_drift

	lpxrow_prow[0] = 0.85 * lpxrow_prow[-1] + lpxrow_prow_shk

	lpxrow_r[0] = lpxrow_prow[0]

	lyrow_cor[0] = a_lyrow * lyrow_cor[-1] + (std_lyrow_shk * lyrow_shk[x])

	lprow_cor[0] = a_lprow * lprow_cor[-1] + lprow_shk

	lprow2_cor[0] = a_lprow * lprow2_cor[-1] + lprow2_shk

	r1row_ss[0] = r1row_ss[-1] + r1_ss_shk + r1row_ss_drift

	infrow_ss[0] = infrow_ss[-1] + infrow_shk + infrow_ss_drift
end


@parameters CA_ToTEM10 guess = Dict(:r1rown => 0.03) begin
	gn_yn_cor = fispol

	fispol = coffispol * 0

	la0_cor = la0_shk

	lxdc0_cor = lxdc0_shk

	lxw0_cor = lxw0_shk

	lc0_cor = lc0_shk

	lforexn0_cor = lforexn0_shk

	ladotrow = ladot

	cofintintb1 = 0.87 ^ 3

	cofintinf0 = (1 - 0.87 ^ 3) * 1.93 / 4

	cofintinfb1 = (1 - 0.87 ^ 3) * 1.93 / 4

	cofintinfb2 = (1 - 0.87 ^ 3) * 1.93 / 4

	cofintinfb3 = (1 - 0.87 ^ 3) * 1.93 / 4

	cofintout = (1 - 0.87 ^ 3) * 0.28

	r1n_ss_ss = 1.25599099e-02

	infq_ss = 4.95065682e-03

	ly_gap_ss = 0.00000000

	ly_ss = 4.71663730e-01

	α_c = 7.76262151e-01

	α_c2 = 9.56185291e-01

	α_com = 2.60000000e-01

	α_g = 9.09840353e-01

	α_hawc = 8.00000000e-01

	α_hawcom = 8.00000000e-01

	α_hawg = 8.00000000e-01

	α_hawinv = 8.00000000e-01

	α_hawx = 8.00000000e-01

	α_inv = 5.80161502e-01

	α_x = 6.08246440e-01

	a_cbal = 9.00000000e-01

	a_gbn = 9.00000000e-01

	a_k = 0.00000000e+00

	a_ladotus = 0.00000000e+00

	a_lc = 6.70000000e-01

	a_lc2 = -2.50000000e-01

	a_lforexn = 6.57033000e-01

	a_linv = 9.00000000e-01

	a_lm = 8.49927000e-01

	a_lpcomrow = 0.00000000e+00

	a_lprow = -1.00000000e-01

	a_lyrow = 7.00000000e-01

	a_pc = 8.50000000e-01

	a_r1n = 0.00000000e+00

	a_rf_prem = 0.00000000e+00

	a_rgbn = 6.00000000e-01

	a_rh_prem = 0.00000000e+00

	a_tdn = 8.00000000e-01

	a_tinc = 9.50000000e-01

	a_transf_r = 9.50000000e-01

	a_xdc = 7.29816000e-01

	a_xdg = 5.00000000e-01

	a_xdinv = 2.75003000e-01

	a_xdx = -1.30854000e-01

	a_xf = 8.00000000e-01

	a_xw = 0.00000000e+00

	β = 9.92497256e-01

	β_hawc = 1.00000000e-01

	β_hawcom = 1.00000000e-01

	β_hawg = 1.00000000e-01

	β_hawinv = 1.00000000e-01

	β_hawx = 1.00000000e-01

	calvo_pcomd = 7.89856000e-01

	calvo_pcpix = 7.00000000e-01

	calvo_pcrow = 7.00000000e-01

	calvo_pfx = 8.50000000e-01

	calvo_pg = 7.00000000e-01

	calvo_pinv = 7.00000000e-01

	calvo_pm = 9.20000000e-01

	calvo_px = 7.00000000e-01

	calvo_w = 8.50000000e-01

	χ = 3.00000000e+01

	chi2 = 5.00373300e+00

	chi3 = 0.00000000e+00

	χ_k = 1.00000000e+01

	δ = 5.00000000e-01

	δ_c = 9.18332451e-01

	deprk_shk = 0.00000000e+00

	dyn_pcomd = 2.03979000e-01

	dyn_pcpix = 1.80000000e-01

	dyn_pcrow = 6.00000000e-01

	dyn_pfx = 9.00000000e-01

	dyn_pg = 1.80000000e-01

	dyn_pinv = 1.80000000e-01

	dyn_pm = 9.00000000e-01

	dyn_px = 1.80000000e-01

	dyn_w = 1.80000000e-01

	exog_lpcomrow_prow1_shk = 0.00000000e+00

	e_w = 4.00000000e+01

	fiscal1 = 6.99999990e-01

	fiscal2 = 1.00000000e+00

	fiscal3 = 0.00000000e+00

	fiscal4 = 9.40000000e-01

	gbn_shk = 0.00000000e+00

	gbn_yn_ss_shk = 0.00000000e+00

	gf = 1.20000000e+00

	gf2 = 5.00000000e-01

	gn_yn_ss_shk = 0.00000000e+00

	habit = 7.50000000e-01

	habitrow = 7.00000000e-01

	hmshar = 2.00000000e-01

	h_alpha = 5.00000000e-01

	infrow_shk = 0.00000000e+00

	la0_shk = 0.00000000e+00

	la5_shk = 0.00000000e+00

	la9_shk = 0.00000000e+00

	ladot = 0.00000000e+00

	land = 1.90589716e-01

	la_c = -1.60155516e-01

	la_g = -1.66835398e-01

	la_inv_shk = 0.00000000e+00

	la_x = -2.36117826e-01

	lc0_shk = 0.00000000e+00

	lc995_shk = 0.00000000e+00

	lforexn0_shk = 0.00000000e+00

	lm0_shk = 0.00000000e+00

	lpcomrow_prow_shk = 0.00000000e+00

	lprow2_shk = 0.00000000e+00

	lprow_shk = 0.00000000e+00

	lpxrow_prow_shk = 0.035521

	lrelc_a = 2.06587440e-03

	lrelc_gbn_yn_ss = 1.56537880e-03

	lrelc_lk = 5.27127110e-08

	lrelc_lyres = -0.00000000e+00

	lrelc_nfa = 3.94573480e-08

	lrelc_nfa_ss = 3.27733850e-01

	lrelc_pcom = 3.31821890e-02

	lrelc_yrow = -2.58232400e-03

	lrellab_a = -1.13717560e-01

	lrellab_gbn_yn_ss = 1.26247010e-02

	lrellab_lk = 4.84368800e-09

	lrellab_lyres = 0.00000000e+00

	lrellab_nfa = 1.04659200e-09

	lrellab_nfa_ss = 2.27663420e-01

	lrellab_pcom = -1.95730590e-02

	lrellab_yrow = 1.42146930e-01

	lxdc0_shk = 0.00000000e+00

	lxw0_shk = 0.00000000e+00

	lyrow_sreq_shk = 0.00000000e+00

	nfa_ss_shk = 0.00000000e+00

	ω = 4.70368217e-01

	pertran_shk = 0.00000000e+00

	pertarget_shk = 0.00000000e+00

	ψ = -5.44250407e-02

	psicom = -5.44250407e-02

	psig = -5.44250407e-02

	psiinv = -5.44250407e-02

	psix = -5.44250407e-02

	r1rown_shk = 0.00000000e+00

	r1_ss = 7.55946120e-03

	r1_ss_shk = 0.00000000e+00

	ρ = 5.00000000e+00

	risk_shk = 0.00000000e+00

	rk_prem = 2.31324936e-01

	σ = 5.00000000e-01

	σ_com = 4.00000000e-01

	sreqswitch = 1.00000000e+00

	sub = 9.00000000e-01

	sub2 = 6.00000000e-01

	sub3 = 6.41258730e+00

	subrow = 1.80000000e+00

	τ = 8.26484240e-03

	tau2 = 8.26484240e-03

	θ = 5.00000000e-01

	θ_c2 = 4.00000000e-01

	θ_com = 2.04262000e-01

	tinc_ss_shk = 0.00000000e+00

	totvarpi = 7.50000000e-01

	transf_r_ss_shk = 0.00000000e+00

	ξ = 2.30000000e-01

	z_lag = 4.75000000e-01

	lp_res_shk = 0.00000000e+00

	lpc_shk = 0.00000000e+00

	lxdinv_shk = 0.00000000e+00

	lxdg_shk = 0.00000000e+00

	lxdx_shk = 0.00000000e+00

	lxf_shk = 0.00000000e+00

	lxw_shk = 0.00000000e+00

	ly_res_shk = 0.00000000e+00

	linv_shk = 0.00000000e+00

	lx_shk = 0.00000000e+00

	lm_shk = 0.00000000e+00

	r1n_tran_shk = 0.00000000e+00

	rh_prem_shk = 0.00000000e+00

	rf_prem_shk = 0.00000000e+00

	lk_shk = 0.00000000e+00

	transf_r_shk = 0.00000000e+00

	tdn_shk = 0.00000000e+00

	rgbn_shk = 0.00000000e+00

	tinc_shk = 0.00000000e+00

	cbal_shk = 0.00000000e+00

	nfa_shk = 0.00000000e+00

	coffispol = 1

	std_lyrow_shk = 0.002 * 100

	std_lpcomrow_shk = 0.6 * 100

	std_lxdc_shk = 0.002 * 100

	std_lforexn_shk = 0.012 * 100

	std_lc_shk = 0.0125 * 100

	std_la_shk = 0.01 * 100

	pertarget[ss] = infq_ss | pertarget_drift

	deprk[ss] = 0.0314921145 | deprk_drift

	lm0_cor[ss] = 0 | lm0_cor_drift

	transf_yn_ss[ss] = 0.10063071 | transf_yn_ss_drift

	tincr_yn_ss[ss] = 0.175061524 | tincr_yn_ss_drift

	r1row_ss[ss] = 0.0070594612 | r1row_ss_drift

	infrow_ss[ss] = 0.017991807 | infrow_ss_drift

	la_inv[ss] = -0.461468359 | la_inv_drift

	la[ss] = 0.03990033 | la_drift

	lcshare_sreq[ss] = 0.620029014 | lcshare_sreq_drift

	llabshare_sreq[ss] = 0.565983645 | llabshare_sreq_drift

	gn_yn_ss[ss] = 0.238346847 | gn_yn_ss_drift

	gbn_yn_ss[ss] = 0.25 | gbn_yn_ss_drift

	nfa_ss[ss] = -0.419049428 | nfa_ss_drift

	risk_cor[ss] = 0 | risk_cor_drift

	pcomrow_prow_ss[ss] = 1.5268341 | pcomrow_prow_ss_drift

	lyrow_sreq[ss] = 0.04488787 | lyrow_sreq_drift

	nfa[ss] = -0.419049428 | nfa_drift

	output[ss] = 0 | ly_drift

	lprow2_r[ss] = -1.15367822e-05 | lprow2_r_drift

	lforex[ss] = -0.238973246 | lforex_drift
end
