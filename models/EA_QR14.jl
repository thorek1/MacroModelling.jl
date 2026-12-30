# Two-country euro area model with macroprudential policy
# Source: Quint and Rabanal (2014), Monetary and Macroprudential Policy in an Estimated DSGE Model of the Euro Area, International Journal of Central Banking 10(2)
# https://www.ijcb.org/journal/ijcb14q2a8.htm
# Implementation follows the Macroeconomic Model Data Base (MMB) version. The interest rate
# rule is the common MMB comparison rule (smoothing 0.87^3, inflation 1.93, output gap 0.28),
# not the rule from the paper.

@model EA_QR14 begin
	interest[0] = 4 * (r[0] - log(RR_bar))

	inflation[0] = dpemu[0] + dpemu[-1] + dpemu[-2] + dpemu[-3]

	inflationq[0] = dpemu[0] * 4

	outputgap[0] = y_emu[0] - y_emuf[0]

	output[0] = y_emu[0] - log(L_total_bar)

	interest[0] = cofintintb1 * interest[-1] + (cofintinf0 * inflationq[0]) + (cofintinfb1 * inflationq[-1]) + (cofintinfb2 * inflationq[-2]) + (cofintinfb3 * inflationq[-3]) + (cofintout * outputgap[0])

	γ_var * exp(prefc[0]) / (exp(cff_borr[0]) - (ϵ_borr * exp(cff_borr[-1]) / exp(std_e_tech * e_tech[x]))) * exp(qf[0]) = β_borr * exp(varrhof_borr[1]) * (1 - (ψ / 2 * (exp(invf_borr[0]) * exp(std_e_tech * e_tech[x]) / exp(invf_borr[-1]) - 1) ^ 2) - (ψ * (exp(invf_borr[0]) * exp(std_e_tech * e_tech[x]) / exp(invf_borr[-1]) - 1) * exp(invf_borr[0]) * exp(std_e_tech * e_tech[x]) / exp(invf_borr[-1]))) + (β_borr ^ 2 * exp(varrhof_borr[2]) * ψ * (exp(invf_borr[1]) / exp(invf_borr[0]) - 1) * (exp(invf_borr[1]) / exp(invf_borr[0])) ^ 2)

	γ_s * exp(prefc_s[0]) / (exp(cff_s_borr[0]) - (ϵ_borr * exp(cff_s_borr[-1]) / exp(std_e_tech * e_tech[x]))) * exp(qf_s[0]) = β_borr * exp(varrhof_s_borr[1]) * (1 - (ψ / 2 * (exp(invf_s_borr[0]) * exp(std_e_tech * e_tech[x]) / exp(invf_s_borr[-1]) - 1) ^ 2) - (ψ * (exp(invf_s_borr[0]) * exp(std_e_tech * e_tech[x]) / exp(invf_s_borr[-1]) - 1) * exp(invf_s_borr[0]) * exp(std_e_tech * e_tech[x]) / exp(invf_s_borr[-1]))) + (β_borr ^ 2 * exp(varrhof_s_borr[2]) * ψ * (exp(invf_s_borr[1]) / exp(invf_s_borr[0]) - 1) * (exp(invf_s_borr[1]) / exp(invf_s_borr[0])) ^ 2)

	(1 - γ_var) * exp(prefd[0]) / exp(df_borr[0]) = exp(varrhof_borr[0]) - (β_borr * (1 - δ) * exp(varrhof_borr[1]))

	(1 - γ_s) * exp(prefd_s[0]) / exp(df_s_borr[0]) = exp(varrhof_s_borr[0]) - (β_borr * (1 - δ) * exp(varrhof_s_borr[1]))

	1 = β_borr * ((1 - exp(Faf[0])) * exp(rlf[0]) + exp(rdf[1])) * exp(prefc[1]) / exp(prefc[0]) * (exp(cff_borr[0]) - (ϵ_borr * exp(cff_borr[-1]) / exp(std_e_tech * e_tech[x]))) / (exp(cff_borr[1]) - (ϵ_borr * exp(cff_borr[0])))

	1 = β_borr * ((1 - exp(Faf_s[0])) * exp(rlf_s[0]) + exp(rdf_s[1])) * exp(prefc_s[1]) / exp(prefc_s[0]) * (exp(cff_s_borr[0]) - (ϵ_borr * exp(cff_s_borr[-1]) / exp(std_e_tech * e_tech[x]))) / (exp(cff_s_borr[1]) - (ϵ_borr * exp(cff_s_borr[0])))

	α ^ (-iota_L) * exp(lf_borr[0]) ^ (ϕ - iota_L) * exp(lcf_borr[0]) ^ iota_L = γ_var * exp(prefc[0]) / (exp(cff_borr[0]) - (ϵ_borr * exp(cff_borr[-1]) / exp(std_e_tech * e_tech[x]))) * exp(wcf[0])

	α_s ^ (-iota_L) * exp(lf_s_borr[0]) ^ (ϕ - iota_L) * exp(lcf_s_borr[0]) ^ iota_L = γ_s * exp(prefc_s[0]) / (exp(cff_s_borr[0]) - (ϵ_borr * exp(cff_s_borr[-1]) / exp(std_e_tech * e_tech[x]))) * exp(wcf_s[0])

	(1 - α) ^ (-iota_L) * exp(lf_borr[0]) ^ (ϕ - iota_L) * exp(ldf_borr[0]) ^ iota_L = γ_var * exp(prefc[0]) / (exp(cff_borr[0]) - (ϵ_borr * exp(cff_borr[-1]) / exp(std_e_tech * e_tech[x]))) * exp(wdf[0])

	(1 - α_s) ^ (-iota_L) * exp(lf_s_borr[0]) ^ (ϕ - iota_L) * exp(ldf_s_borr[0]) ^ iota_L = γ_s * exp(prefc_s[0]) / (exp(cff_s_borr[0]) - (ϵ_borr * exp(cff_s_borr[-1]) / exp(std_e_tech * e_tech[x]))) * exp(wdf_s[0])

	exp(eta[0]) * exp(rf[0]) = exp(return_defaultf[1]) + exp(return_nondefaultf[1])

	exp(eta_s[0]) * exp(rf_s[0]) = exp(return_defaultf_s[1]) + exp(return_nondefaultf_s[1])

	exp(return_defaultf[0]) = (1 - μ) * exp(Gpf[0]) * exp(qf[0]) * exp(df_borr[0]) * exp(std_e_tech * e_tech[x]) / exp(sf_borr[-1])

	exp(return_defaultf_s[0]) = (1 - μ) * exp(Gpf_s[0]) * exp(qf_s[0]) * exp(df_s_borr[0]) * exp(std_e_tech * e_tech[x]) / exp(sf_s_borr[-1])

	exp(return_nondefaultf[0]) = (1 - exp(Fpf[0])) * exp(rlf[-1])

	exp(return_nondefaultf_s[0]) = (1 - exp(Fpf_s[0])) * exp(rlf_s[-1])

	exp(rdf[0]) = exp(Gpf[0]) * exp(qf[0]) * exp(df_borr[0]) * exp(std_e_tech * e_tech[x]) / exp(sf_borr[-1])

	exp(rdf_s[0]) = exp(Gpf_s[0]) * exp(qf_s[0]) * exp(df_s_borr[0]) * exp(std_e_tech * e_tech[x]) / exp(sf_s_borr[-1])

	exp(omegaaf[0]) = exp(rlf[0]) * exp(sf_borr[0]) / (exp(qf[1]) * exp(df_borr[1]))

	exp(omegaaf_s[0]) = exp(rlf_s[0]) * exp(sf_s_borr[0]) / (exp(qf_s[1]) * exp(df_s_borr[1]))

	exp(omegapf[0]) = exp(rlf[-1]) * exp(sf_borr[-1]) / (exp(qf[0]) * exp(df_borr[0]) * exp(std_e_tech * e_tech[x]))

	exp(omegapf_s[0]) = exp(rlf_s[-1]) * exp(sf_s_borr[-1]) / (exp(qf_s[0]) * exp(df_s_borr[0]) * exp(std_e_tech * e_tech[x]))

	exp(Faf[0]) = normcdf((omegaaf[0] - (-0.5 * exp(risk[0]) ^ 2)) / exp(risk[0]))

	exp(Fpf[0]) = normcdf((omegapf[0] - (-0.5 * exp(risk[-1]) ^ 2)) / exp(risk[-1]))

	exp(Faf_s[0]) = normcdf((omegaaf_s[0] - (-0.5 * exp(risk_s[0]) ^ 2)) / exp(risk_s[0]))

	exp(Fpf_s[0]) = normcdf((omegapf_s[0] - (-0.5 * exp(risk_s[-1]) ^ 2)) / exp(risk_s[-1]))

	exp(Gaf[0]) = 1 - normcdf(((0.5 * exp(risk[0]) ^ 2 - omegaaf[0]) / exp(risk[0])) / 1)

	exp(Gpf[0]) = 1 - normcdf(((0.5 * exp(risk[-1]) ^ 2 - omegapf[0]) / exp(risk[-1])) / 1)

	exp(Gaf_s[0]) = 1 - normcdf(((0.5 * exp(risk_s[0]) ^ 2 - omegaaf_s[0]) / exp(risk_s[0])) / 1)

	exp(Gpf_s[0]) = 1 - normcdf(((0.5 * exp(risk_s[-1]) ^ 2 - omegapf_s[0]) / exp(risk_s[-1])) / 1)

	exp(cff_borr[0]) + (exp(qf[0]) * exp(invf_borr[0])) + ((exp(rdf[0]) + ((1 - exp(Fpf[0])) * exp(rlf[-1]))) * exp(sf_borr[-1]) / exp(std_e_tech * e_tech[x])) = exp(sf_borr[0]) + (exp(wcf[0]) * exp(lcf_borr[0])) + (exp(wdf[0]) * exp(ldf_borr[0]))

	exp(cff_s_borr[0]) + (exp(qf_s[0]) * exp(invf_s_borr[0])) + ((exp(rdf_s[0]) + ((1 - exp(Fpf_s[0])) * exp(rlf_s[-1]))) * exp(sf_s_borr[-1]) / exp(std_e_tech * e_tech[x])) = exp(sf_s_borr[0]) + (exp(wcf_s[0]) * exp(lcf_s_borr[0])) + (exp(wdf_s[0]) * exp(ldf_s_borr[0]))

	γ_var * exp(prefc[0]) / (exp(cff[0]) - (ϵ * exp(cff[-1]) / exp(std_e_tech * e_tech[x]))) * exp(qf[0]) = β * exp(varrhof[1]) * (1 - (ψ / 2 * (exp(invf[0]) * exp(std_e_tech * e_tech[x]) / exp(invf[-1]) - 1) ^ 2) - (ψ * (exp(invf[0]) * exp(std_e_tech * e_tech[x]) / exp(invf[-1]) - 1) * exp(invf[0]) * exp(std_e_tech * e_tech[x]) / exp(invf[-1]))) + (β ^ 2 * exp(varrhof[2]) * ψ * (exp(invf[1]) / exp(invf[0]) - 1) * (exp(invf[1]) / exp(invf[0])) ^ 2)

	γ_s * exp(prefc_s[0]) / (exp(cff_s[0]) - (ϵ * exp(cff_s[-1]) / exp(std_e_tech * e_tech[x]))) * exp(qf_s[0]) = β * exp(varrhof_s[1]) * (1 - (ψ / 2 * (exp(invf_s[0]) * exp(std_e_tech * e_tech[x]) / exp(invf_s[-1]) - 1) ^ 2) - (ψ * (exp(invf_s[0]) * exp(std_e_tech * e_tech[x]) / exp(invf_s[-1]) - 1) * exp(invf_s[0]) * exp(std_e_tech * e_tech[x]) / exp(invf_s[-1]))) + (β ^ 2 * exp(varrhof_s[2]) * ψ * (exp(invf_s[1]) / exp(invf_s[0]) - 1) * (exp(invf_s[1]) / exp(invf_s[0])) ^ 2)

	(1 - γ_var) * exp(prefd[0]) / exp(df[0]) = exp(varrhof[0]) - (β * (1 - δ) * exp(varrhof[1]))

	(1 - γ_s) * exp(prefd_s[0]) / exp(df_s[0]) = exp(varrhof_s[0]) - (β * (1 - δ) * exp(varrhof_s[1]))

	1 = β * exp(rf[0]) * exp(prefc[1]) / exp(prefc[0]) * (exp(cff[0]) - (ϵ * exp(cff[-1]) / exp(std_e_tech * e_tech[x]))) / (exp(cff[1]) - (ϵ * exp(cff[0])))

	1 = β * exp(rf_s[0]) * exp(prefc_s[1]) / exp(prefc_s[0]) * (exp(cff_s[0]) - (ϵ * exp(cff_s[-1]) / exp(std_e_tech * e_tech[x]))) / (exp(cff_s[1]) - (ϵ * exp(cff_s[0])))

	α ^ (-iota_L) * exp(lf[0]) ^ (ϕ - iota_L) * exp(lcf[0]) ^ iota_L = γ_var * exp(prefc[0]) / (exp(cff[0]) - (ϵ * exp(cff[-1]) / exp(std_e_tech * e_tech[x]))) * exp(wcf[0])

	α_s ^ (-iota_L) * exp(lf_s[0]) ^ (ϕ - iota_L) * exp(lcf_s[0]) ^ iota_L = γ_s * exp(prefc_s[0]) / (exp(cff_s[0]) - (ϵ * exp(cff_s[-1]) / exp(std_e_tech * e_tech[x]))) * exp(wcf_s[0])

	(1 - α) ^ (-iota_L) * exp(lf[0]) ^ (ϕ - iota_L) * exp(ldf[0]) ^ iota_L = γ_var * exp(prefc[0]) / (exp(cff[0]) - (ϵ * exp(cff[-1]) / exp(std_e_tech * e_tech[x]))) * exp(wdf[0])

	(1 - α_s) ^ (-iota_L) * exp(lf_s[0]) ^ (ϕ - iota_L) * exp(ldf_s[0]) ^ iota_L = γ_s * exp(prefc_s[0]) / (exp(cff_s[0]) - (ϵ * exp(cff_s[-1]) / exp(std_e_tech * e_tech[x]))) * exp(wdf_s[0])

	exp(ycf[0]) = exp(techc[0]) * exp(lcf_tot[0])

	exp(ycf_s[0]) = exp(techc_s[0]) * exp(lcf_s_tot[0])

	exp(ydf[0]) = exp(techd[0]) * exp(ldf_tot[0])

	exp(ydf_s[0]) = exp(techd_s[0]) * exp(ldf_s_tot[0])

	exp(cff_tot[0]) = λ * exp(cff[0]) + ((1 - λ) * exp(cff_borr[0]))

	exp(cff_s_tot[0]) = λ * exp(cff_s[0]) + ((1 - λ) * exp(cff_s_borr[0]))

	exp(wcf[0]) / exp(techc[0]) = (σ - 1) / σ

	exp(wcf_s[0]) / exp(techc_s[0]) = (σ - 1) / σ

	exp(wdf[0]) / exp(techd[0]) / exp(qf[0]) = (σ - 1) / σ

	exp(wdf_s[0]) / exp(techd_s[0]) / exp(qf_s[0]) = (σ - 1) / σ

	n * exp(ycf[0]) = n * τ * exp(cff_tot[0]) + ((1 - n) * (1 - τ_s) * exp(cff_s_tot[0]))

	(1 - n) * exp(ycf_s[0]) = n * (1 - τ) * exp(cff_tot[0]) + ((1 - n) * τ_s * exp(cff_s_tot[0]))

	exp(ydf[0]) = λ * exp(invf[0]) + ((1 - λ) * exp(invf_borr[0]))

	exp(ydf_s[0]) = λ * exp(invf_s[0]) + ((1 - λ) * exp(invf_s_borr[0]))

	exp(df_borr[0]) * exp(std_e_tech * e_tech[x]) = (1 - δ) * exp(df_borr[-1]) + exp(invf_borr[-1]) - (ψ / 2 * (exp(invf_borr[-1]) * exp(std_e_tech * e_tech[x-1]) / exp(invf_borr[-2]) - 1) ^ 2 * exp(invf_borr[-1]))

	exp(df_s_borr[0]) * exp(std_e_tech * e_tech[x]) = (1 - δ) * exp(df_s_borr[-1]) + exp(invf_s_borr[-1]) - (ψ / 2 * (exp(invf_s_borr[-1]) * exp(std_e_tech * e_tech[x-1]) / exp(invf_s_borr[-2]) - 1) ^ 2 * exp(invf_s_borr[-1]))

	exp(df[0]) * exp(std_e_tech * e_tech[x]) = (1 - δ) * exp(df[-1]) + exp(invf[-1]) - (ψ / 2 * (exp(invf[-1]) * exp(std_e_tech * e_tech[x-1]) / exp(invf[-2]) - 1) ^ 2 * exp(invf[-1]))

	exp(df_s[0]) * exp(std_e_tech * e_tech[x]) = (1 - δ) * exp(df_s[-1]) + exp(invf_s[-1]) - (ψ / 2 * (exp(invf_s[-1]) * exp(std_e_tech * e_tech[x-1]) / exp(invf_s[-2]) - 1) ^ 2 * exp(invf_s[-1]))

	exp(lf_borr[0]) = (α ^ (-iota_L) * exp(lcf_borr[0]) ^ (1 + iota_L) + ((1 - α) ^ (-iota_L) * exp(ldf_borr[0]) ^ (1 + iota_L))) ^ (1 / (1 + iota_L))

	exp(lf_s_borr[0]) = (α_s ^ (-iota_L) * exp(lcf_s_borr[0]) ^ (1 + iota_L) + ((1 - α_s) ^ (-iota_L) * exp(ldf_s_borr[0]) ^ (1 + iota_L))) ^ (1 / (1 + iota_L))

	exp(lf[0]) = (α ^ (-iota_L) * exp(lcf[0]) ^ (1 + iota_L) + ((1 - α) ^ (-iota_L) * exp(ldf[0]) ^ (1 + iota_L))) ^ (1 / (1 + iota_L))

	exp(lf_s[0]) = (α_s ^ (-iota_L) * exp(lcf_s[0]) ^ (1 + iota_L) + ((1 - α_s) ^ (-iota_L) * exp(ldf_s[0]) ^ (1 + iota_L))) ^ (1 / (1 + iota_L))

	exp(lcf_tot[0]) = λ * exp(lcf[0]) + ((1 - λ) * exp(lcf_borr[0]))

	exp(lcf_s_tot[0]) = λ * exp(lcf_s[0]) + ((1 - λ) * exp(lcf_s_borr[0]))

	exp(ldf_tot[0]) = λ * exp(ldf[0]) + ((1 - λ) * exp(ldf_borr[0]))

	exp(ldf_s_tot[0]) = λ * exp(ldf_s[0]) + ((1 - λ) * exp(ldf_s_borr[0]))

	exp(yf[0]) = exp(ycf[0]) + (exp(ydf[0]) * exp(qf[0]))

	exp(yf_s[0]) = exp(ycf_s[0]) + (exp(ydf_s[0]) * exp(qf_s[0]))

	exp(y_emuf[0]) = n * exp(yf[0]) + ((1 - n) * exp(yf_s[0]))

	γ_var * exp(prefc[0]) / (exp(c_borr[0]) - (ϵ_borr * exp(c_borr[-1]) / exp(std_e_tech * e_tech[x]))) * exp(q[0]) = β_borr * exp(varrho_borr[1]) * (1 - (ψ / 2 * (exp(inv_borr[0]) * exp(std_e_tech * e_tech[x]) / exp(inv_borr[-1]) - 1) ^ 2) - (ψ * (exp(inv_borr[0]) * exp(std_e_tech * e_tech[x]) / exp(inv_borr[-1]) - 1) * exp(inv_borr[0]) * exp(std_e_tech * e_tech[x]) / exp(inv_borr[-1]))) + (β_borr ^ 2 * exp(varrho_borr[2]) * ψ * (exp(inv_borr[1]) / exp(inv_borr[0]) - 1) * (exp(inv_borr[1]) / exp(inv_borr[0])) ^ 2)

	γ_s * exp(prefc_s[0]) / (exp(c_s_borr[0]) - (ϵ_borr * exp(c_s_borr[-1]) / exp(std_e_tech * e_tech[x]))) * exp(q_s[0]) = β_borr * exp(varrho_s_borr[1]) * (1 - (ψ / 2 * (exp(inv_s_borr[0]) * exp(std_e_tech * e_tech[x]) / exp(inv_s_borr[-1]) - 1) ^ 2) - (ψ * (exp(inv_s_borr[0]) * exp(std_e_tech * e_tech[x]) / exp(inv_s_borr[-1]) - 1) * exp(inv_s_borr[0]) * exp(std_e_tech * e_tech[x]) / exp(inv_s_borr[-1]))) + (β_borr ^ 2 * exp(varrho_s_borr[2]) * ψ * (exp(inv_s_borr[1]) / exp(inv_s_borr[0]) - 1) * (exp(inv_s_borr[1]) / exp(inv_s_borr[0])) ^ 2)

	(1 - γ_var) * exp(prefd[0]) / exp(d_borr[0]) = exp(varrho_borr[0]) - (β_borr * (1 - δ) * exp(varrho_borr[1]))

	(1 - γ_s) * exp(prefd_s[0]) / exp(d_s_borr[0]) = exp(varrho_s_borr[0]) - (β_borr * (1 - δ) * exp(varrho_s_borr[1]))

	exp(q[0]) / exp(q[-1]) = exp(dpd[0]) / exp(dpc[0])

	exp(q_s[0]) / exp(q_s[-1]) = exp(dpd_s[0]) / exp(dpc_s[0])

	1 = β_borr * ((1 - exp(Fa[0])) * exp(rl[0]) + exp(rd[1])) * exp(dpc[1]) ^ (-1) * exp(prefc[1]) / exp(prefc[0]) * (exp(c_borr[0]) - (ϵ_borr * exp(c_borr[-1]) / exp(std_e_tech * e_tech[x]))) / (exp(c_borr[1]) - (ϵ_borr * exp(c_borr[0])))

	1 = β_borr * ((1 - exp(Fa_s[0])) * exp(rl_s[0]) + exp(rd_s[1])) * exp(dpc_s[1]) ^ (-1) * exp(prefc_s[1]) / exp(prefc_s[0]) * (exp(c_s_borr[0]) - (ϵ_borr * exp(c_s_borr[-1]) / exp(std_e_tech * e_tech[x]))) / (exp(c_s_borr[1]) - (ϵ_borr * exp(c_s_borr[0])))

	α ^ (-iota_L) * exp(l_borr[0]) ^ (ϕ - iota_L) * exp(lc_borr[0]) ^ iota_L = γ_var * exp(prefc[0]) / (exp(c_borr[0]) - (ϵ_borr * exp(c_borr[-1]) / exp(std_e_tech * e_tech[x]))) * exp(wc[0])

	α_s ^ (-iota_L) * exp(l_s_borr[0]) ^ (ϕ - iota_L) * exp(lc_s_borr[0]) ^ iota_L = γ_s * exp(prefc_s[0]) / (exp(c_s_borr[0]) - (ϵ_borr * exp(c_s_borr[-1]) / exp(std_e_tech * e_tech[x]))) * exp(wc_s[0])

	(1 - α) ^ (-iota_L) * exp(l_borr[0]) ^ (ϕ - iota_L) * exp(ld_borr[0]) ^ iota_L = γ_var * exp(prefc[0]) / (exp(c_borr[0]) - (ϵ_borr * exp(c_borr[-1]) / exp(std_e_tech * e_tech[x]))) * exp(wd[0])

	(1 - α_s) ^ (-iota_L) * exp(l_s_borr[0]) ^ (ϕ - iota_L) * exp(ld_s_borr[0]) ^ iota_L = γ_s * exp(prefc_s[0]) / (exp(c_s_borr[0]) - (ϵ_borr * exp(c_s_borr[-1]) / exp(std_e_tech * e_tech[x]))) * exp(wd_s[0])

	exp(eta[0]) * exp(r[0]) = exp(return_default[1]) + exp(return_nondefault[1])

	exp(eta_s[0]) * exp(r_s[0]) = exp(return_default_s[1]) + exp(return_nondefault_s[1])

	exp(return_default[0]) = (1 - μ) * exp(Gp[0]) * exp(q[0]) * exp(d_borr[0]) * exp(dpc[0]) * exp(std_e_tech * e_tech[x]) / exp(s_borr[-1])

	exp(return_default_s[0]) = (1 - μ) * exp(Gp_s[0]) * exp(q_s[0]) * exp(d_s_borr[0]) * exp(dpc_s[0]) * exp(std_e_tech * e_tech[x]) / exp(s_s_borr[-1])

	exp(return_nondefault[0]) = (1 - exp(Fp[0])) * exp(rl[-1])

	exp(return_nondefault_s[0]) = (1 - exp(Fp_s[0])) * exp(rl_s[-1])

	exp(rd[0]) = exp(Gp[0]) * exp(q[0]) * exp(d_borr[0]) * exp(dpc[0]) * exp(std_e_tech * e_tech[x]) / exp(s_borr[-1])

	exp(rd_s[0]) = exp(Gp_s[0]) * exp(q_s[0]) * exp(d_s_borr[0]) * exp(dpc_s[0]) * exp(std_e_tech * e_tech[x]) / exp(s_s_borr[-1])

	exp(omegaa[0]) = exp(rl[0]) * exp(s_borr[0]) / (exp(q[1]) * exp(d_borr[1]) * exp(dpc[1]))

	exp(omegaa_s[0]) = exp(rl_s[0]) * exp(s_s_borr[0]) / (exp(q_s[1]) * exp(d_s_borr[1]) * exp(dpc_s[1]))

	exp(omegap[0]) = exp(rl[-1]) * exp(s_borr[-1]) / (exp(q[0]) * exp(d_borr[0]) * exp(dpc[0]) * exp(std_e_tech * e_tech[x]))

	exp(omegap_s[0]) = exp(rl_s[-1]) * exp(s_s_borr[-1]) / (exp(q_s[0]) * exp(d_s_borr[0]) * exp(dpc_s[0]) * exp(std_e_tech * e_tech[x]))

	exp(Fa[0]) = normcdf((omegaa[0] - (-0.5 * exp(risk[0]) ^ 2)) / exp(risk[0]))

	exp(Fp[0]) = normcdf((omegap[0] - (-0.5 * exp(risk[-1]) ^ 2)) / exp(risk[-1]))

	exp(Fa_s[0]) = normcdf((omegaa_s[0] - (-0.5 * exp(risk_s[0]) ^ 2)) / exp(risk_s[0]))

	exp(Fp_s[0]) = normcdf((omegap_s[0] - (-0.5 * exp(risk_s[-1]) ^ 2)) / exp(risk_s[-1]))

	exp(Ga[0]) = 1 - normcdf(((0.5 * exp(risk[0]) ^ 2 - omegaa[0]) / exp(risk[0])) / 1)

	exp(Gp[0]) = 1 - normcdf(((0.5 * exp(risk[-1]) ^ 2 - omegap[0]) / exp(risk[-1])) / 1)

	exp(Ga_s[0]) = 1 - normcdf(((0.5 * exp(risk_s[0]) ^ 2 - omegaa_s[0]) / exp(risk_s[0])) / 1)

	exp(Gp_s[0]) = 1 - normcdf(((0.5 * exp(risk_s[-1]) ^ 2 - omegap_s[0]) / exp(risk_s[-1])) / 1)

	exp(c_borr[0]) + (exp(q[0]) * exp(inv_borr[0])) + ((exp(rd[0]) + ((1 - exp(Fp[0])) * exp(rl[-1]))) * exp(s_borr[-1]) / exp(dpc[0]) / exp(std_e_tech * e_tech[x])) = exp(s_borr[0]) + (exp(wc[0]) * exp(lc_borr[0])) + (exp(wd[0]) * exp(ld_borr[0]))

	exp(c_s_borr[0]) + (exp(q_s[0]) * exp(inv_s_borr[0])) + ((exp(rd_s[0]) + ((1 - exp(Fp_s[0])) * exp(rl_s[-1]))) * exp(s_s_borr[-1]) / exp(dpc_s[0]) / exp(std_e_tech * e_tech[x])) = exp(s_s_borr[0]) + (exp(wc_s[0]) * exp(lc_s_borr[0])) + (exp(wd_s[0]) * exp(ld_s_borr[0]))

	γ_var * exp(prefc[0]) / (exp(c[0]) - (ϵ * exp(c[-1]) / exp(std_e_tech * e_tech[x]))) * exp(q[0]) = β * exp(varrho[1]) * (1 - (ψ / 2 * (exp(inv[0]) * exp(std_e_tech * e_tech[x]) / exp(inv[-1]) - 1) ^ 2) - (ψ * (exp(inv[0]) * exp(std_e_tech * e_tech[x]) / exp(inv[-1]) - 1) * exp(inv[0]) * exp(std_e_tech * e_tech[x]) / exp(inv[-1]))) + (β ^ 2 * exp(varrho[2]) * ψ * (exp(inv[1]) / exp(inv[0]) - 1) * (exp(inv[1]) / exp(inv[0])) ^ 2)

	γ_s * exp(prefc_s[0]) / (exp(c_s[0]) - (ϵ * exp(c_s[-1]) / exp(std_e_tech * e_tech[x]))) * exp(q_s[0]) = β * exp(varrho_s[1]) * (1 - (ψ / 2 * (exp(inv_s[0]) * exp(std_e_tech * e_tech[x]) / exp(inv_s[-1]) - 1) ^ 2) - (ψ * (exp(inv_s[0]) * exp(std_e_tech * e_tech[x]) / exp(inv_s[-1]) - 1) * exp(inv_s[0]) * exp(std_e_tech * e_tech[x]) / exp(inv_s[-1]))) + (β ^ 2 * exp(varrho_s[2]) * ψ * (exp(inv_s[1]) / exp(inv_s[0]) - 1) * (exp(inv_s[1]) / exp(inv_s[0])) ^ 2)

	(1 - γ_var) * exp(prefd[0]) / exp(d[0]) = exp(varrho[0]) - (β * (1 - δ) * exp(varrho[1]))

	(1 - γ_s) * exp(prefd_s[0]) / exp(d_s[0]) = exp(varrho_s[0]) - (β * (1 - δ) * exp(varrho_s[1]))

	1 = β * exp(r[0]) * exp(dpc[1]) ^ (-1) * exp(prefc[1]) / exp(prefc[0]) * (exp(c[0]) - (ϵ * exp(c[-1]) / exp(std_e_tech * e_tech[x]))) / (exp(c[1]) - (ϵ * exp(c[0])))

	1 = β * exp(r_s[0]) * exp(dpc_s[1]) ^ (-1) * exp(prefc_s[1]) / exp(prefc_s[0]) * (exp(c_s[0]) - (ϵ * exp(c_s[-1]) / exp(std_e_tech * e_tech[x]))) / (exp(c_s[1]) - (ϵ * exp(c_s[0])))

	α ^ (-iota_L) * exp(l[0]) ^ (ϕ - iota_L) * exp(lc[0]) ^ iota_L = γ_var * exp(prefc[0]) / (exp(c[0]) - (ϵ * exp(c[-1]) / exp(std_e_tech * e_tech[x]))) * exp(wc[0])

	α_s ^ (-iota_L) * exp(l_s[0]) ^ (ϕ - iota_L) * exp(lc_s[0]) ^ iota_L = γ_s * exp(prefc_s[0]) / (exp(c_s[0]) - (ϵ * exp(c_s[-1]) / exp(std_e_tech * e_tech[x]))) * exp(wc_s[0])

	(1 - α) ^ (-iota_L) * exp(l[0]) ^ (ϕ - iota_L) * exp(ld[0]) ^ iota_L = γ_var * exp(prefc[0]) / (exp(c[0]) - (ϵ * exp(c[-1]) / exp(std_e_tech * e_tech[x]))) * exp(wd[0])

	(1 - α_s) ^ (-iota_L) * exp(l_s[0]) ^ (ϕ - iota_L) * exp(ld_s[0]) ^ iota_L = γ_s * exp(prefc_s[0]) / (exp(c_s[0]) - (ϵ * exp(c_s[-1]) / exp(std_e_tech * e_tech[x]))) * exp(wd_s[0])

	exp(yctilde[0]) = exp(techc[0]) * exp(lc_tot[0])

	exp(yctilde_s[0]) = exp(techc_s[0]) * exp(lc_s_tot[0])

	exp(ydtilde[0]) = exp(techd[0]) * exp(ld_tot[0])

	exp(ydtilde_s[0]) = exp(techd_s[0]) * exp(ld_s_tot[0])

	exp(ch[0]) = τ * (1 / (τ + ((1 - τ) * exp(terms[0]) ^ (1 - iota_C)))) ^ (-iota_C / (1 - iota_C)) * exp(c_tot[0])

	exp(cf[0]) = (1 - τ) * (1 / (τ * exp(terms[0]) ^ (-(1 - iota_C)) + (1 - τ))) ^ (-iota_C / (1 - iota_C)) * exp(c_tot[0])

	exp(cf_s[0]) = τ_s * (1 / (τ_s + ((1 - τ_s) * exp(terms[0]) ^ (-(1 - iota_C))))) ^ (-iota_C / (1 - iota_C)) * exp(c_s_tot[0])

	exp(ch_s[0]) = (1 - τ_s) * (1 / (τ_s * exp(terms[0]) ^ (1 - iota_C) + (1 - τ_s))) ^ (-iota_C / (1 - iota_C)) * exp(c_s_tot[0])

	exp(c_tot[0]) = λ * exp(c[0]) + ((1 - λ) * exp(c_borr[0]))

	exp(c_s_tot[0]) = λ * exp(c_s[0]) + ((1 - λ) * exp(c_s_borr[0]))

	σ / (σ - 1) * exp(XC1[0]) = exp(XC2[0])

	exp(XC1[0]) = exp(mautil[0]) * exp(mcc[0]) * exp(yc[0]) + (β * θ_c * (exp(dph[0]) ^ ϕ_c / exp(dph[1])) ^ (-σ) * exp(XC1[1]))

	exp(XC2[0]) = exp(mautil[0]) * exp(phtilde[0]) * exp(yc[0]) + (β * θ_c * (exp(dph[0]) ^ ϕ_c / exp(dph[1])) ^ (1 - σ) * exp(phtilde[0]) / exp(phtilde[1]) * exp(XC2[1]))

	σ / (σ - 1) * exp(XC1_s[0]) = exp(XC2_s[0])

	exp(XC1_s[0]) = exp(mautil_s[0]) * exp(mcc_s[0]) * exp(yc_s[0]) + (β * θ_c_s * (exp(dpf[0]) ^ ϕ_c_s / exp(dpf[1])) ^ (-σ) * exp(XC1_s[1]))

	exp(XC2_s[0]) = exp(mautil_s[0]) * exp(pftilde[0]) * exp(yc_s[0]) + (β * θ_c_s * (exp(dpf[0]) ^ ϕ_c_s / exp(dpf[1])) ^ (1 - σ) * exp(pftilde[0]) / exp(pftilde[1]) * exp(XC2_s[1]))

	exp(mautil[0]) = exp(prefc[0]) / (exp(c[0]) - (ϵ * exp(c[-1]) / exp(std_e_tech * e_tech[x])))

	exp(mautil_s[0]) = exp(prefc_s[0]) / (exp(c_s[0]) - (ϵ * exp(c_s[-1]) / exp(std_e_tech * e_tech[x])))

	exp(mcc[0]) = exp(wc[0]) / exp(techc[0]) * (τ + ((1 - τ) * exp(terms[0]) ^ (1 - iota_C))) ^ (1 / (1 - iota_C))

	exp(mcc_s[0]) = exp(wc_s[0]) / exp(techc_s[0]) * (τ_s + ((1 - τ_s) * exp(terms[0]) ^ (-(1 - iota_C)))) ^ (1 / (1 - iota_C))

	1 = θ_c * (exp(dph[-1]) ^ ϕ_c / exp(dph[0])) ^ (1 - σ) + ((1 - θ_c) * exp(phtilde[0]) ^ (1 - σ))

	1 = θ_c_s * (exp(dpf[-1]) ^ ϕ_c_s / exp(dpf[0])) ^ (1 - σ) + ((1 - θ_c_s) * exp(pftilde[0]) ^ (1 - σ))

	exp(vc[0]) = θ_c * (exp(dph[-1]) ^ ϕ_c / exp(dph[0])) ^ (-σ) * exp(vc[-1]) + ((1 - θ_c) * exp(phtilde[0]) ^ (-σ))

	exp(vc_s[0]) = θ_c_s * (exp(dpf[-1]) ^ ϕ_c_s / exp(dpf[0])) ^ (-σ) * exp(vc_s[-1]) + ((1 - θ_c_s) * exp(pftilde[0]) ^ (-σ))

	σ / (σ - 1) * exp(XD1[0]) = exp(XD2[0])

	exp(XD1[0]) = exp(mautil[0]) * exp(mcd[0]) * exp(yd[0]) + (β * θ_d * (exp(dpd[0]) ^ ϕ_d / exp(dpd[1])) ^ (-σ) * exp(XD1[1]))

	exp(XD2[0]) = exp(mautil[0]) * exp(pdtilde[0]) * exp(yd[0]) + (β * θ_d * (exp(dpd[0]) ^ ϕ_d / exp(dpd[1])) ^ (1 - σ) * exp(pdtilde[0]) / exp(pdtilde[1]) * exp(XD2[1]))

	σ / (σ - 1) * exp(XD1_s[0]) = exp(XD2_s[0])

	exp(XD1_s[0]) = exp(mautil_s[0]) * exp(mcd_s[0]) * exp(yd_s[0]) + (β * θ_d_s * (exp(dpd_s[0]) ^ ϕ_d_s / exp(dpd_s[1])) ^ (-σ) * exp(XD1_s[1]))

	exp(XD2_s[0]) = exp(mautil_s[0]) * exp(pdtilde_s[0]) * exp(yd_s[0]) + (β * θ_d_s * (exp(dpd_s[0]) ^ ϕ_d_s / exp(dpd_s[1])) ^ (1 - σ) * exp(pdtilde_s[0]) / exp(pdtilde_s[1]) * exp(XD2_s[1]))

	exp(mcd[0]) = exp(wd[0]) / exp(techd[0]) / exp(q[0])

	exp(mcd_s[0]) = exp(wd_s[0]) / exp(techd_s[0]) / exp(q_s[0])

	1 = θ_d * (exp(dpd[-1]) ^ ϕ_d / exp(dpd[0])) ^ (1 - σ) + ((1 - θ_d) * exp(pdtilde[0]) ^ (1 - σ))

	1 = θ_d_s * (exp(dpd_s[-1]) ^ ϕ_d_s / exp(dpd_s[0])) ^ (1 - σ) + ((1 - θ_d_s) * exp(pdtilde_s[0]) ^ (1 - σ))

	exp(vd[0]) = θ_d * (exp(dpd[-1]) ^ ϕ_d / exp(dpd[0])) ^ (-σ) * exp(vd[-1]) + ((1 - θ_d) * exp(pdtilde[0]) ^ (-σ))

	exp(vd_s[0]) = θ_d_s * (exp(dpd_s[-1]) ^ ϕ_d_s / exp(dpd_s[0])) ^ (-σ) * exp(vd_s[-1]) + ((1 - θ_d_s) * exp(pdtilde_s[0]) ^ (-σ))

	exp(yc[0]) = exp(yctilde[0]) / exp(vc[0])

	exp(yc_s[0]) = exp(yctilde_s[0]) / exp(vc_s[0])

	exp(yd[0]) = exp(ydtilde[0]) / exp(vd[0])

	exp(yd_s[0]) = exp(ydtilde_s[0]) / exp(vd_s[0])

	exp(dpc[0]) ^ (1 - iota_C) = exp(dph[0]) ^ (1 - iota_C) * (τ + ((1 - τ) * exp(terms[0]) ^ (1 - iota_C))) / (τ + ((1 - τ) * exp(terms[-1]) ^ (1 - iota_C)))

	exp(dpc_s[0]) ^ (1 - iota_C) = exp(dpf[0]) ^ (1 - iota_C) * (τ_s + ((1 - τ_s) * exp(terms[0]) ^ (-(1 - iota_C)))) / (τ_s + ((1 - τ_s) * exp(terms[-1]) ^ (-(1 - iota_C))))

	n * exp(yc[0]) = n * exp(ch[0]) + ((1 - n) * exp(ch_s[0]))

	(1 - n) * exp(yc_s[0]) = n * exp(cf[0]) + ((1 - n) * exp(cf_s[0]))

	exp(yd[0]) = λ * exp(inv[0]) + ((1 - λ) * exp(inv_borr[0]))

	exp(yd_s[0]) = λ * exp(inv_s[0]) + ((1 - λ) * exp(inv_s_borr[0]))

	exp(d_borr[0]) * exp(std_e_tech * e_tech[x]) = (1 - δ) * exp(d_borr[-1]) + exp(inv_borr[-1]) - (ψ / 2 * (exp(inv_borr[-1]) * exp(std_e_tech * e_tech[x-1]) / exp(inv_borr[-2]) - 1) ^ 2 * exp(inv_borr[-1]))

	exp(d_s_borr[0]) * exp(std_e_tech * e_tech[x]) = (1 - δ) * exp(d_s_borr[-1]) + exp(inv_s_borr[-1]) - (ψ / 2 * (exp(inv_s_borr[-1]) * exp(std_e_tech * e_tech[x-1]) / exp(inv_s_borr[-2]) - 1) ^ 2 * exp(inv_s_borr[-1]))

	exp(d[0]) * exp(std_e_tech * e_tech[x]) = (1 - δ) * exp(d[-1]) + exp(inv[-1]) - (ψ / 2 * (exp(inv[-1]) * exp(std_e_tech * e_tech[x-1]) / exp(inv[-2]) - 1) ^ 2 * exp(inv[-1]))

	exp(d_s[0]) * exp(std_e_tech * e_tech[x]) = (1 - δ) * exp(d_s[-1]) + exp(inv_s[-1]) - (ψ / 2 * (exp(inv_s[-1]) * exp(std_e_tech * e_tech[x-1]) / exp(inv_s[-2]) - 1) ^ 2 * exp(inv_s[-1]))

	exp(l_borr[0]) = (α ^ (-iota_L) * exp(lc_borr[0]) ^ (1 + iota_L) + ((1 - α) ^ (-iota_L) * exp(ld_borr[0]) ^ (1 + iota_L))) ^ (1 / (1 + iota_L))

	exp(l_s_borr[0]) = (α_s ^ (-iota_L) * exp(lc_s_borr[0]) ^ (1 + iota_L) + ((1 - α_s) ^ (-iota_L) * exp(ld_s_borr[0]) ^ (1 + iota_L))) ^ (1 / (1 + iota_L))

	exp(l[0]) = (α ^ (-iota_L) * exp(lc[0]) ^ (1 + iota_L) + ((1 - α) ^ (-iota_L) * exp(ld[0]) ^ (1 + iota_L))) ^ (1 / (1 + iota_L))

	exp(l_s[0]) = (α_s ^ (-iota_L) * exp(lc_s[0]) ^ (1 + iota_L) + ((1 - α_s) ^ (-iota_L) * exp(ld_s[0]) ^ (1 + iota_L))) ^ (1 / (1 + iota_L))

	exp(lc_tot[0]) = λ * exp(lc[0]) + ((1 - λ) * exp(lc_borr[0]))

	exp(lc_s_tot[0]) = λ * exp(lc_s[0]) + ((1 - λ) * exp(lc_s_borr[0]))

	exp(ld_tot[0]) = λ * exp(ld[0]) + ((1 - λ) * exp(ld_borr[0]))

	exp(ld_s_tot[0]) = λ * exp(ld_s[0]) + ((1 - λ) * exp(ld_s_borr[0]))

	exp(y[0]) = exp(yc[0]) + (exp(yd[0]) * exp(q[0]))

	exp(y_s[0]) = exp(yc_s[0]) + (exp(yd_s[0]) * exp(q_s[0]))

	exp(y_emu[0]) = n * exp(y[0]) + ((1 - n) * exp(y_s[0]))

	exp(terms[0]) / exp(terms[-1]) = exp(dpf[0]) / exp(dph[0])

	exp(dpemu[0]) = exp(dpc[0]) ^ n * exp(dpc_s[0]) ^ (1 - n)

	exp(eta[0]) = (exp(dpc[0]) * exp(s_borr[0]) * exp(std_e_tech * e_tech[x]) / exp(s_borr[-1])) ^ γ_eta

	exp(eta_s[0]) = (exp(dpc_s[0]) * exp(s_s_borr[0]) * exp(std_e_tech * e_tech[x]) / exp(s_s_borr[-1])) ^ γ_eta_s

	exp(r_s[0]) = exp(r[0]) + (exp(premium[0]) * exp(κ_b * b[0])) - 1

	n * λ * b[0] = n * λ * exp(r[-1]) * b[-1] / exp(dpc[0]) + ((1 - n) * (1 / (τ + ((1 - τ) * exp(terms[0]) ^ (1 - iota_C)))) ^ (1 / (1 - iota_C)) * exp(ch_s[0]) / (α * L_total_bar)) - (n * (1 / (τ * exp(terms[0]) ^ (-(1 - iota_C)) + (1 - τ))) ^ (1 / (1 - iota_C)) * exp(cf[0]) / (α * L_total_bar))

	util_borr[0] = γ_var * exp(prefc[0]) * log(exp(c_borr[0]) - (ϵ_borr * exp(c_borr[-1]))) + ((1 - γ_var) * exp(prefd[0]) * d_borr[0]) - (exp(l_borr[0]) ^ (1 + ϕ) / (1 + ϕ))

	util_s_borr[0] = γ_s * exp(prefc_s[0]) * log(exp(c_s_borr[0]) - (ϵ_borr * exp(c_s_borr[-1]))) + ((1 - γ_s) * exp(prefd_s[0]) * d_s_borr[0]) - (exp(l_s_borr[0]) ^ (1 + ϕ) / (1 + ϕ))

	util[0] = γ_var * exp(prefc[0]) * log(exp(c[0]) - (ϵ * exp(c[-1]))) + ((1 - γ_var) * exp(prefd[0]) * d[0]) - (exp(l[0]) ^ (1 + ϕ) / (1 + ϕ))

	util_s[0] = γ_s * exp(prefc_s[0]) * log(exp(c_s[0]) - (ϵ * exp(c_s[-1]))) + ((1 - γ_s) * exp(prefd_s[0]) * d_s[0]) - (exp(l_s[0]) ^ (1 + ϕ) / (1 + ϕ))

	welf_borr[0] = util_borr[0] + (β_borr * welf_borr[1])

	welf_s_borr[0] = util_s_borr[0] + (β_borr * welf_s_borr[1])

	welf[0] = util[0] + (β * welf[1])

	welf_s[0] = util_s[0] + (β * welf_s[1])

	welf_cor[0] = λ * welf[0] + ((1 - λ) * welf_borr[0])

	welf_per[0] = λ * welf_s[0] + ((1 - λ) * welf_s_borr[0])

	welf_emu[0] = n * welf_cor[0] + ((1 - n) * welf_per[0])

	premium[0] = ρ_premium * premium[-1] + (std_e_premium * e_premium[x])

	risk[0] = (1 - ρ_risk) * log(σ_bar) + (ρ_risk * risk[-1]) + (std_e_risk * e_risk[x])

	risk_s[0] = (1 - ρ_risk) * log(σ_bar) + (ρ_risk * risk_s[-1]) - (std_e_risk_s * e_risk_s[x])

	prefd[0] = ρ_prefd * prefd[-1] + (std_e_prefd * e_prefd[x]) + (std_e_prefd_com * e_prefd_com[x])

	prefd_s[0] = ρ_prefd * prefd_s[-1] + (std_e_prefd_s * e_prefd_s[x]) + (std_e_prefd_com * e_prefd_com[x])

	prefc[0] = ρ_prefc * prefc[-1] + (std_e_prefc * e_prefc[x])

	prefc_s[0] = ρ_prefc * prefc_s[-1] + (std_e_prefc_s * e_prefc_s[x])

	techc[0] = ρ_techc * techc[-1] + (std_e_techc * e_techc[x]) + (std_e_techc_com * e_techc_com[x])

	techd[0] = ρ_techd * techd[-1] + (std_e_techd * e_techd[x])

	techc_s[0] = ρ_techc * techc_s[-1] + (std_e_techc_s * e_techc_s[x]) + (std_e_techc_com * e_techc_com[x])

	techd_s[0] = ρ_techd * techd_s[-1] + (std_e_techd_s * e_techd_s[x])
end


@parameters EA_QR14 begin
	cofintintb1 = 0.87 ^ 3

	cofintinf0 = (1 - 0.87 ^ 3) * 1.93 / 4

	cofintinfb1 = (1 - 0.87 ^ 3) * 1.93 / 4

	cofintinfb2 = (1 - 0.87 ^ 3) * 1.93 / 4

	cofintinfb3 = (1 - 0.87 ^ 3) * 1.93 / 4

	cofintout = (1 - 0.87 ^ 3) * 0.28

	β = 0.99

	δ = .015

	λ = 0.6085

	χ = 0.3

	σ = 10

	κ_b = 0.0043

	n = .6

	iota_L = 0.7174

	iota_C = 1.9003

	ϵ = 0.7187

	ϵ_borr = 0.4550

	ϕ = 0.3702

	ψ = 1.7490

	F_bar = 0.025

	μ = 0.2

	α = 0.94

	τ = .94

	α_s = 0.94

	τ_s = 1 - (n * (1 - τ) / (1 - n))

	θ_c = 0.6252

	θ_d = 0.6449

	ϕ_c = 0.1510

	ϕ_d = 0.2515

	θ_c_s = 0.7241

	θ_d_s = 0.5935

	ϕ_c_s = 0.1276

	ϕ_d_s = 0.4335

	γ_eta = 0

	γ_eta_s = 0

	ρ_premium = 0.7846

	ρ_risk = 0.8431

	ρ_prefd = 0.9836

	ρ_prefc = 0.6649

	ρ_techc = 0.7936

	ρ_techd = 0.8624

	α = (λ * exp(c[ss]) + (1 - λ) * exp(c_borr[ss])) / (λ * (exp(c[ss]) + δ * exp(d[ss])) + (1 - λ) * (exp(c_borr[ss]) + δ * exp(d_borr[ss]))) | γ_var

	α_s = (λ * exp(c_s[ss]) + (1 - λ) * exp(c_s_borr[ss])) / (λ * (exp(c_s[ss]) + δ * exp(d_s[ss])) + (1 - λ) * (exp(c_s_borr[ss]) + δ * exp(d_s_borr[ss]))) | γ_s

	RR_bar = 1 / β

	ω_bar = 1 - χ

	F_bar = exp(Fa[ss]) | σ_bar

	G_bar = exp(Ga[ss]) | G_bar

	RL_bar = exp(rl[ss]) | RL_bar

	RL_s_bar = exp(rl_s[ss]) | RL_s_bar

	β_borr = (exp(rl[ss]) * (1 - F_bar + (exp(Ga[ss]) / ω_bar))) ^ (-1) | β_borr

	upsilon_borr = exp(c_borr[ss] - d_borr[ss]) | upsilon_borr

	upsilon = exp(c[ss] - d[ss]) | upsilon

	upsilon_borr_s = exp(c_s_borr[ss] - d_s_borr[ss]) | upsilon_borr_s

	upsilon_s = exp(c_s[ss] - d_s[ss]) | upsilon_s

	L_borr_bar = exp(l_borr[ss]) | L_borr_bar

	C_borr_bar = exp(c_borr[ss]) | C_borr_bar

	D_borr_bar = exp(d_borr[ss]) | D_borr_bar

	S_borr_bar = exp(s_borr[ss]) | S_borr_bar

	L_s_borr_bar = exp(l_s_borr[ss]) | L_s_borr_bar

	C_s_borr_bar = exp(c_s_borr[ss]) | C_s_borr_bar

	D_s_borr_bar = exp(d_s_borr[ss]) | D_s_borr_bar

	S_s_borr_bar = exp(s_s_borr[ss]) | S_s_borr_bar

	Z_bar = (1 - λ) / λ * ((1 - ((σ - 1) / σ)) * exp(l_borr[ss]) + ((RR_bar - 1) * exp(s_borr[ss])) + (μ * exp(Ga[ss]) * exp(d_borr[ss]))) | Z_bar

	L_bar = exp(l[ss]) | L_bar

	C_bar = exp(c[ss]) | C_bar

	D_bar = exp(d[ss]) | D_bar

	Z_s_bar = (1 - λ) / λ * ((1 - ((σ - 1) / σ)) * exp(l_s_borr[ss]) + ((RR_bar - 1) * exp(s_s_borr[ss])) + (μ * exp(Ga[ss]) * exp(d_s_borr[ss]))) | Z_s_bar

	L_s_bar = exp(l_s[ss]) | L_s_bar

	C_s_bar = exp(c_s[ss]) | C_s_bar

	D_s_bar = exp(d_s[ss]) | D_s_bar

	L_total_bar = λ * exp(l[ss]) + ((1 - λ) * exp(l_borr[ss])) | L_total_bar

	std_e_premium = 0.0020

	std_e_risk = 0.1179

	std_e_risk_s = 0.2306

	std_e_prefd = 0.0309

	std_e_prefd_s = 0.0325

	std_e_prefc = 0.0187

	std_e_prefc_s = 0.0141

	std_e_techc = 0.0062

	std_e_techd = 0.0162

	std_e_techc_s = 0.0066

	std_e_techd_s = 0.0143

	std_e_tech = 0.0083

	std_e_prefd_com = 0.0146

	std_e_techc_com = 0.0074
end
