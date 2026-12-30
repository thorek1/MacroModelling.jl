# QUEST with cross-border bond holdings and quantitative easing
# Source: Priftis and Vogel (2017), The macroeconomic effects of the ECB's evolving QE programme: a model-based analysis, Open Economies Review 28(5)
# https://doi.org/10.1007/s11079-017-9460-1
# Implementation follows the Macroeconomic Model Data Base (MMB) version. The interest rate
# rule is the common MMB comparison rule (smoothing 0.87^3, inflation 1.93, output gap 0.28),
# not the rule from the paper.
# The model has more than one steady state. The guess selects the one that Dynare reports.

@model EA_PV17 begin
	interest[0] = 4 * (ea_inom[0] - r_inom[0])

	inflation[0] = 1 / 4 * (inflationq[0] + inflationq[-1] + inflationq[-2] + inflationq[-3])

	inflationq[0] = 4 * (ea_infc[0] - r_infc[0])

	output[0] = 1 * log(ea_y[0])

	outputgap[0] = 1 * ea_ygap[0]

	interest[0] = cofintintb1 * interest[-1] + (cofintinf0 * inflationq[0]) + (cofintinfb1 * inflationq[-1]) + (cofintinfb2 * inflationq[-2]) + (cofintinfb3 * inflationq[-3]) + (cofintout * outputgap[0]) + (std_r_ * (std_interest_ * interest_[x]))

	fispol[0] = coffispol * (std_fiscal_ * fiscal_[x])

	fispol[0] = ea_g[0] - 0.18

	1 / (1 + ea_theta + ea_rho) * (lev * ea_lamnlc[1] + ((1 - lev) * (ea_lamnlc[0] + ea_dlamnlc[1]))) / ea_lamnlc[0] = 1 / (1 + ea_inom[0]) * (1 + ea_infy[1]) + (EA_gamb * EA_pbl[0] * EA_kbl * (EA_kbl * EA_bs[0] / EA_blnlc[0] - 1) * (1 + ea_infy[1]))

	ea_f[0] = ea_b[0] / ea_py[0] + (ea_e[0] * ea_bw[0] / ea_py[0]) + (ea_v[0])

	ea_lamnlc[0] = ea_ucnlc[0] / ((1 + ea_tvat) * ea_pc[0] / ea_py[0])

	ea_ucnlc[0] = (1 - ea_hab) ^ ea_sigc * (ea_cnlc[0] - (ea_hab * (ea_cnlc[0] - ea_dcnlc[0]))) ^ (-ea_sigc)

	ea_clc[0] = (1 - ea_tl[0]) * ea_wr[0] * ea_py[0] / (ea_pc[0] * (1 + ea_tvat)) * ea_l[0] + (ea_ben[0] / (ea_pc[0] * (1 + ea_tvat)) * (1 - ea_npart - ea_l[0])) + (ea_trlc[0] / (ea_pc[0] * (1 + ea_tvat))) - (ea_tax[0] / (ea_pc[0] * (1 + ea_tvat)))

	ea_lamlc[0] = (1 - ea_hab) ^ ea_sigc * (ea_clc[0] - (ea_hab * ea_clc[-1])) ^ (-ea_sigc) / ((1 + ea_tvat) * ea_pc[0] / ea_py[0])

	ea_c[0] = (1 - ea_slc) * ea_cnlc[0] + (ea_slc * ea_clc[0])

	ea_vl[0] = ea_omeg * (1 - ea_l[0] - (ea_habl * ea_l[0]) + (ea_habl * (ea_l[0] - ea_dl[0]))) ^ ea_kappa

	ea_vl[0] = ((1 - ea_slc) * ea_lamnlc[0] + (ea_slc * ea_lamlc[0])) * ((1 - ea_thetanlc) / -ea_thetanlc * (ea_wr[0] * (1 - ea_tl[0]) - (ea_ben[0] / ea_py[0])) - (1 / ea_thetanlc * (1 - ea_npart) / ea_l[0] * ea_ben[0] / ea_py[0]) + (ea_gamw / ea_thetanlc * ea_wr[0] * ea_winf[0])) - ((lev * ((1 - ea_slc) * ea_lamnlc[1] + (ea_slc * ea_lamlc[1])) + ((1 - lev) * ((1 - ea_slc) * (ea_lamnlc[0] + ea_dlamnlc[1]) + (ea_slc * (ea_lamlc[0] + ea_dlamlc[1]))))) * 1 / (1 + ea_theta + ea_rho) * ea_gamw / ea_thetanlc * ea_wr[0] / (1 + ea_infy[0] + ea_dinfy[1]) * (ea_l[0] + ea_dl[1]) / ea_l[0] * (ea_sfw * (lev * ea_winf[1] + ((1 - lev) * (ea_winf[0] + ea_dwinf[1]))) + ((1 - ea_sfw) * (ea_winf[0] - ea_dwinf[0]))))

	ea_ben[0] = ea_benex * ea_ex_ben * ea_pc[0] * ((1 + ea_tvat) / (1 + ea_ex_tvat)) ^ ea_bentvat / ea_py[0] + ((1 - ea_benex) * ea_benrr * ea_wr[0] * ((1 - ea_tl[0]) / (1 - ea_ex_tl)) ^ ea_bentl * ea_py[0] * (ea_pc[0] * ((1 + ea_tvat) / (1 + ea_ex_tvat)) ^ ea_bentvat / ea_py[0]) ^ ea_benpc)

	ea_tr[0] = ea_trnom * ea_trshare * ea_y[0] * ea_py[0] + ((1 - ea_trnom) * ea_tryshare * ea_py[0])

	ea_trlc[0] = ea_dumtrlc * ea_tr[0] + ((1 - ea_dumtrlc) * ea_ex_trlc)

	ea_g[0] = ea_gs[0] * ea_y[0] * ea_py[0] / ea_pc[0] + ea_eps_gs[0]

	ea_gs[0] = (1 - ea_gslag) * ea_ex_gs + (ea_gslag * (ea_gs[0] - ea_dgs[0]))

	ea_ig = ea_igs[0] * ea_y[0] * ea_py[0] / ea_pc[0] + ea_eps_igs[0]

	ea_igs[0] = (1 - ea_igslag) * ea_ex_igs + (ea_igslag * (ea_igs[0] - ea_digs[0]))

	ea_gami * (ea_i[0] / (ea_k[0] - ea_dk[0]) - (ea_delta + w_gtfp + w_gpop)) + (ea_gami2 * ea_di[0]) - (ea_gami2 * 1 / (1 + ea_theta + ea_rho) * (lev * ea_lamnlc[1] + ((1 - lev) * (ea_lamnlc[0] + ea_dlamnlc[1]))) / ea_lamnlc[0] * (1 + ea_infc[0] + ea_dinfc[1]) / (1 + ea_infy[0] + ea_dinfy[1]) * (lev * (ea_i[1] - ea_i[0]) + ((1 - lev) * ea_di[1]))) = ea_q[0] - 1

	ea_eta[0] * ea_py[0] / (ea_pc[0]) * (1 - ea_tc) * (1 - ea_alpha) * (ea_y[0] + (ea_fcy * ea_tfp[0])) / ea_k[0] + (ea_tc * ea_delta) = ea_q[0] - ((1 - ea_delta) / (1 + ea_theta + ea_rho) / (1 + ea_rpremk) * (lev * ea_lamnlc[1] + ((1 - lev) * (ea_lamnlc[0] + ea_dlamnlc[1]))) / ea_lamnlc[0] * (lev * ea_q[1] + ((1 - lev) * (ea_q[0] + ea_dq[1])))) + (dyn * (ea_a1 * (ea_ucap[0] - 1) + (ea_a2 * (ea_ucap[0] - 1) ^ 2)))

	ea_wr[0] * (1 + ea_ssc) = (ea_eta[0] * ea_alpha * (ea_y[0] + (ea_fcy * ea_tfp[0])) / (ea_l[0] - ea_fcl) - (ea_gaml * ea_wr[0] * ea_dl[0]) + (ea_gaml * (lev * ea_wr[1] + ((1 - lev) * (ea_wr[0] + ea_dwr[1]))) / (1 + ea_theta + ea_rho) * (lev * ea_lamnlc[1] + ((1 - lev) * (ea_lamnlc[0] + ea_dlamnlc[1]))) / ea_lamnlc[0] * (lev * (ea_l[1] - ea_l[0]) + ((1 - lev) * ea_dl[1]))))

	ea_k[0] = ea_i[0] + ((1 - (ea_delta + w_gtfp + w_gpop)) * (ea_k[0] - ea_dk[0]))

	ea_eta[0] * (1 - ea_alpha) * (ea_y[0] + (ea_fcy * ea_tfp[0])) / ea_k[0] = ea_pc[0] / ea_py[0] * (ea_a1 + (2 * ea_a2 * (ea_ucap[0] - 1))) * ea_ucap[0]

	ea_eta[0] = 1 - ea_tau - (ea_gamp * (1 / (1 + ea_theta + ea_rho) * ea_sfp * (lev * ea_infy[1] + ((1 - lev) * (ea_infy[0] + ea_dinfy[1]))) + ((1 - ea_sfp) * (ea_infy[0] - ea_dinfy[0])) - ea_infy[0]))

	ea_y[0] = ea_s * (ea_pcy[0] / ea_py[0]) ^ ea_sig * (1 - ea_soil) * (ea_pc[0] / ea_pcy[0]) ^ ea_sigmaoil * (ea_c[0] + (ea_i[0]) + ea_g[0] + ea_ig) + ea_ex[0] + (ea_gami / 2 * (ea_i[0] / (ea_k[0] - ea_dk[0]) - (ea_delta + w_gtfp + w_gpop)) ^ 2 * (ea_k[0] - ea_dk[0])) + (ea_gami2 / 2 * ea_di[0] ^ 2) + (ea_gamp / 2 * ea_infy[0] ^ 2 * ea_y[0]) + (ea_gamw / 2 * ea_winf[0] ^ 2 * ea_l[0]) + (ea_gaml / 2 * ea_dl[0] ^ 2 * ea_wr[0]) + (EA_gamb / 2 * (EA_kbl * EA_bs[0] / EA_blnlc[0] - 1) ^ 2) + (EA_gambd / 2 * (EA_kblf * EA_blnlcd[0] / (ea_e[0] ^ EA_gamxr * r_size / ea_size * EA_blnlcf[0]) - 1) ^ 2)

	ea_kg[0] = ea_ig + ((1 - (ea_deltag + w_gtfp + w_gpop)) * (ea_kg[0] - ea_dkg[0]))

	ea_y[0] = ea_a * (ea_ucap[0] * ea_k[0]) ^ (1 - ea_alpha) * ((ea_l[0] - ea_fcl) * ea_tfp[0]) ^ ea_alpha * ea_kg[0] ^ (1 - ea_alphag) - (ea_fcy * ea_tfp[0])

	ea_tfp[0] = exp(ea_ltfp[0])

	ea_ltfp[0] = (1 - ea_rhotfp) * 0 + (ea_rhotfp * (ea_ltfp[0] - ea_dltfp[0]))

	ea_o[0] = 1 / ea_po[0] * (ea_py[0] * ea_y[0] + (ea_poil[0] * ea_oil[0]))

	ea_oil[0] = ea_soil * (ea_c[0] + ea_i[0] + ea_g[0] + ea_ig) * (ea_poil[0] / ea_pc[0]) ^ (-ea_sigmaoil) - (ea_gamoil * ea_doil[0]) + (ea_gamoil * (lev * (ea_oil[1] - ea_oil[0]) + ((1 - lev) * ea_doil[1])))

	ea_ygap[0] = (1 - ea_alpha) * log(ea_ucap[0] / ea_ex_ucap[0]) + (ea_alpha * log(ea_l[0] / ea_ex_l[0]))

	ea_ex_l[0] = ea_llag * (ea_ex_l[0] - ea_dexl[0]) + ((1 - ea_llag) * ea_l[0])

	ea_ex_ucap[0] = ea_ucaplag * (ea_ex_ucap[0] - ea_dexucap[0]) + ((1 - ea_ucaplag) * ea_ucap[0])

	ea_ex_r[0] = ea_rlag * (ea_ex_r[0] - ea_dexr[0]) + ((1 - ea_rlag) * ea_r[0])

	ea_pc[0] = ((1 - ea_soil) * ea_pcy[0] ^ (1 - ea_sigmaoil) + (ea_soil * ea_poil[0] ^ (1 - ea_sigmaoil))) ^ (1 / (1 - ea_sigmaoil))

	ea_pcy[0] = (ea_s * ea_py[0] ^ (1 - ea_sig) + ((1 - ea_s) * ea_pim[0] ^ (1 - ea_sig))) ^ (1 / (1 - ea_sig))

	ea_infy[0] = ea_dpy[0] / (ea_py[0] - ea_dpy[0])

	ea_po[0] = ea_py[0] * ea_py[0] * ea_y[0] / (ea_py[0] * ea_y[0] + (ea_poil[0] * ea_oil[0])) + (ea_poil[0] * ea_poil[0] * ea_oil[0] / (ea_py[0] * ea_y[0] + (ea_poil[0] * ea_oil[0])))

	ea_wrinf[0] = ea_dwr[0] / (ea_wr[0] - ea_dwr[0])

	ea_winf[0] = ea_wrinf[0] + ea_infy[0]

	ea_r[0] = ea_inom[0] - (lev * ea_infy[1] + ((1 - lev) * (ea_infy[0] + ea_dinfy[1])))

	ea_b[0] = ea_br[0] * ea_py[0]

	EA_bs[0] / ea_py[0] / (1 + ea_inom[0] + (0 * (ea_b[0] / (4 * ea_y[0] * ea_py[0]) - ea_ex_by))) = (EA_bs[0] - EA_dbs[0]) / (ea_py[0] - ea_dpy[0]) / (1 + ea_infy[0]) + (ea_pc[0] / ea_py[0] * ea_g[0]) + (ea_pc[0] / ea_py[0] * ea_ig) + ((1 - ea_slc) * ea_tr[0] / ea_py[0]) + (ea_slc * ea_trlc[0] / ea_py[0]) + (ea_ben[0] / ea_py[0] * (1 - ea_npart - ea_l[0])) - (ea_tl[0] * ea_wr[0] * ea_l[0]) - (ea_ssc * ea_wr[0] * ea_l[0]) - (ea_tvat * ea_pc[0] / ea_py[0] * ea_c[0]) - (ea_tc * (ea_y[0] - ((1 + ea_ssc) * ea_wr[0] * ea_l[0])) - (ea_tc * ea_delta * ea_k[0] * ea_pc[0] / ea_py[0])) - (ea_tax[0] / ea_py[0]) - (0 / ea_py[0]) + ((EA_bl[0] - EA_dbl[0]) / (ea_py[0] - ea_dpy[0]) / (1 + ea_infy[0]) * (EA_deltabl * EA_pbl[0] + EA_inoml)) - (EA_bl[0] / ea_py[0] * EA_pbl[0])

	ea_gby[0] = -(ea_b[0] - ((ea_b[0] - ea_db[0]) / ((1 + w_gtfp) * (1 + w_gpop) * (1 + w_coreinf)))) / (4 * ea_py[0] * ea_y[0])

	ea_by[0] = ea_b[0] / 4 / ea_py[0] / ea_y[0]

	ea_tax[0] = ea_taxshare * ea_y[0] * ea_py[0]

	ea_tl[0] = ea_tl[0] - ea_dtl[0] + (ea_taxdum * (ea_tgovb1 * (ea_b[0] / (4 * ea_y[0] * ea_py[0]) - ea_btar) + (ea_tgovb2 * ea_dbr[0]) + (ea_tgovby * (ea_gby[0] - ea_ex_gby)) + (ea_tgovinf * (ea_infc[0]))))

	ea_im[0] = (1 - ea_s) * (ea_pim[0] / ea_pc[0]) ^ (-ea_sig) * (1 - ea_soil) * (ea_c[0] + ea_i[0] + ea_g[0] + ea_ig) * (((lev * ea_im[1] + ((1 - lev) * (ea_im[0] + ea_dim[1]))) / ea_im[0]) ^ ea_sfim / (ea_im[0] / (ea_im[0] - ea_dim[0])) ^ (1 - ea_sfim)) ^ ea_gamim

	ea_tby[0] = (ea_px[0] / ea_py[0] * ea_ex[0] - (ea_pim[0] / ea_py[0] * ea_im[0]) - (ea_poil[0] / ea_py[0] * ea_oil[0])) * 100 / ea_y[0]

	ea_e[0] * ea_bwr[0] + (ea_e[0] * R_pbl[0] * r_size / ea_size * EA_blnlcf[0]) - (EA_pbl[0] * R_blnlcf[0]) = (1 + r_inom[0] - r_dinom[0] - ea_infy[0]) * ea_e[0] * (ea_bwr[0] - ea_dbwr[0]) + (ea_e[0] * (R_inoml + (R_deltabl * R_pbl[0])) * r_size / ea_size * (EA_blnlcf[0] - EA_dblnlcf[0])) - ((EA_inoml + (EA_deltabl * EA_pbl[0])) * (R_blnlcf[0] - R_dblnlcf[0])) + (ea_px[0] / ea_py[0] * ea_ex[0]) - (ea_pim[0] / ea_py[0] * ea_im[0]) - (ea_poil[0] / ea_py[0] * ea_oil[0])

	ea_bw[0] = ea_bwr[0] * ea_py[0]

	ea_lamnlc[0] * (1 + ea_theta + ea_rho) / (lev * ea_lamnlc[1] + ((1 - lev) * (ea_lamnlc[0] + ea_dlamnlc[1]))) * (1 + ea_infy[1]) - 1 = r_inom[0] + ((lev * (ea_e[1] - ea_e[0]) + ((1 - lev) * ea_de[1])) / ea_e[0]) - (ea_rprem * ea_libdum * (ea_bw[0] / (4 * ea_y[0] * ea_py[0])))

	ea_px[0] = 1 / (1 - ea_taux - (ea_gampx * (1 / (1 + ea_theta + ea_rho) * (ea_sfpx * (lev * ea_infx[1] + ((1 - lev) * (ea_infx[0] + ea_dinfx[1]))) + ((1 - ea_sfpx) * (ea_infx[0] - ea_dinfx[0]))) - ea_infx[0]))) * ea_py[0] ^ ea_sxd * ea_pc[0] ^ (1 - ea_sxd)

	ea_infx[0] = ea_dpx[0] / (ea_px[0] - ea_dpx[0])

	ea_v[0] = (1 - ea_tc) * (ea_y[0] - ((1 + ea_ssc) * ea_wr[0] * ea_l[0])) + (ea_tc * ea_delta * ea_k[0] * ea_pc[0] / ea_py[0]) - (ea_pc[0] / ea_py[0] * ea_i[0]) + (1 / (1 + ea_theta + ea_rho) / (1 + ea_rpremk) * (lev * ea_lamnlc[1] + ((1 - lev) * (ea_lamnlc[0] + ea_dlamnlc[1]))) / ea_lamnlc[0] * (lev * ea_v[1] + ((1 - lev) * (ea_v[0] + ea_dv[1]))))

	ea_poil[0] = ea_e[0] / r_e * r_poil[0]

	ea_tot[0] = ea_px[0] / ((1 - ea_soil) * ea_pim[0] + (ea_soil * ea_poil[0]))

	ea_toty[0] = ea_px[0] / ea_pim[0]

	ea_nomint[0] = (1 + ea_inom[0]) * (1 + w_gpop) * (1 + w_gtfp) * (1 + w_coreinf) - 1

	ea_realint[0] = (1 + ea_r[0]) * (1 + w_gpop) * (1 + w_gtfp) - 1

	ea_inflation[0] = (1 + ea_infy[0]) * (1 + w_coreinf) - 1

	ea_cay[0] = ea_e[0] * (ea_bwr[0] - (1 / ((1 + w_gtfp) * (1 + w_gpop)) * (ea_bwr[0] - ea_dbwr[0]))) / ea_y[0] * 100

	ea_dbwr[0] = dyn * (ea_bwr[0] - ea_bwr[-1]) + ((1 - dyn) * 0)

	ea_de[0] = dyn * (ea_e[0] - ea_e[-1]) + ((1 - dyn) * 0)

	ea_dpx[0] = dyn * (ea_px[0] - ea_px[-1]) + ((1 - dyn) * 0)

	ea_dex[0] = dyn * (ea_ex[0] - ea_ex[-1]) + ((1 - dyn) * 0)

	ea_dpim[0] = dyn * (ea_pim[0] - ea_pim[-1]) + ((1 - dyn) * 0)

	ea_dim[0] = dyn * (ea_im[0] - ea_im[-1]) + ((1 - dyn) * 0)

	ea_dq[0] = dyn * (ea_q[0] - ea_q[-1]) + ((1 - dyn) * 0)

	ea_dlamnlc[0] = dyn * (ea_lamnlc[0] - ea_lamnlc[-1]) + ((1 - dyn) * 0)

	ea_dlamlc[0] = dyn * (ea_lamlc[0] - ea_lamlc[-1]) + ((1 - dyn) * 0)

	ea_dk[0] = dyn * (ea_k[0] - ea_k[-1]) + ((1 - dyn) * 0)

	ea_dkg[0] = dyn * (ea_kg[0] - ea_kg[-1]) + ((1 - dyn) * 0)

	ea_dl[0] = dyn * (ea_l[0] - ea_l[-1]) + ((1 - dyn) * 0)

	ea_di[0] = dyn * (ea_i[0] - ea_i[-1]) + ((1 - dyn) * 0)

	ea_dcnlc[0] = dyn * (ea_cnlc[0] - ea_cnlc[-1]) + ((1 - dyn) * 0)

	ea_infc[0] = dyn * (ea_pc[0] / ea_pc[-1] - 1) + ((1 - dyn) * 0)

	ea_dinfc[0] = dyn * (ea_infc[0] - ea_infc[-1]) + ((1 - dyn) * 0)

	ea_dinfy[0] = dyn * (ea_infy[0] - ea_infy[-1]) + ((1 - dyn) * 0)

	ea_dinfx[0] = dyn * (ea_infx[0] - ea_infx[-1]) + ((1 - dyn) * 0)

	ea_dwr[0] = dyn * (ea_wr[0] - ea_wr[-1]) + ((1 - dyn) * 0)

	ea_dwinf[0] = dyn * (ea_winf[0] - ea_winf[-1]) + ((1 - dyn) * 0)

	ea_dltfp[0] = dyn * (ea_ltfp[0] - ea_ltfp[-1]) + ((1 - dyn) * 0)

	ea_dgs[0] = dyn * (ea_gs[0] - ea_gs[-1]) + ((1 - dyn) * 0)

	ea_digs[0] = dyn * (ea_igs[0] - ea_igs[-1]) + ((1 - dyn) * 0)

	ea_db[0] = dyn * (ea_b[0] - ea_b[-1]) + ((1 - dyn) * 0)

	ea_dbr[0] = dyn * (ea_br[0] - ea_br[-1]) + ((1 - dyn) * 0)

	ea_dtl[0] = dyn * (ea_tl[0] - ea_tl[-1]) + ((1 - dyn) * 0)

	ea_dv[0] = dyn * (ea_v[0] - ea_v[-1]) + ((1 - dyn) * 0)

	ea_dc[0] = dyn * (ea_c[0] - ea_c[-1]) + ((1 - dyn) * 0)

	ea_dexr[0] = dyn * (ea_ex_r[0] - ea_ex_r[-1]) + ((1 - dyn) * 0)

	ea_dr[0] = dyn * (ea_r[0] - ea_r[-1]) + ((1 - dyn) * 0)

	ea_drealint[0] = dyn * (ea_realint[0] - ea_realint[-1]) + ((1 - dyn) * 0)

	ea_dexl[0] = dyn * (ea_ex_l[0] - ea_ex_l[-1]) + ((1 - dyn) * 0)

	ea_dexucap[0] = dyn * (ea_ex_ucap[0] - ea_ex_ucap[-1]) + ((1 - dyn) * 0)

	ea_dpy[0] = dyn * (ea_py[0] - ea_py[-1]) + ((1 - dyn) * 0)

	ea_dy[0] = dyn * (ea_y[0] - ea_y[-1]) + ((1 - dyn) * 0)

	ea_dinom[0] = dyn * (ea_inom[0] - ea_inom[-1]) + ((1 - dyn) * 0)

	ea_dnomint[0] = dyn * (ea_nomint[0] - ea_nomint[-1]) + ((1 - dyn) * 0)

	ea_doil[0] = dyn * (ea_oil[0] - ea_oil[-1]) + ((1 - dyn) * 0)

	1 / (1 + r_theta + r_rho) * (lev * r_lamnlc[1] + ((1 - lev) * (r_lamnlc[0] + r_dlamnlc[1]))) / r_lamnlc[0] = 1 / (1 + r_inom[0]) * (1 + r_infy[1]) + (R_gamb * R_pbl[0] * R_kbl * (R_kbl * R_bs[0] / R_blnlc[0] - 1) * (1 + r_infy[1]))

	r_f[0] = r_b[0] / r_py[0] + (r_e * r_bw[0] / r_py[0]) + (r_v[0])

	r_lamnlc[0] = r_ucnlc[0] / ((1 + r_tvat) * r_pc[0] / r_py[0])

	r_ucnlc[0] = (1 - r_hab) ^ r_sigc * (r_cnlc[0] - (r_hab * (r_cnlc[0] - r_dcnlc[0]))) ^ (-r_sigc)

	r_clc[0] = (1 - r_tl[0]) * r_wr[0] * r_py[0] / (r_pc[0] * (1 + r_tvat)) * r_l[0] + (r_ben[0] / (r_pc[0] * (1 + r_tvat)) * (1 - r_npart - r_l[0])) + (r_trlc[0] / (r_pc[0] * (1 + r_tvat))) - (r_tax[0] / (r_pc[0] * (1 + r_tvat)))

	r_lamlc[0] = (1 - r_hab) ^ r_sigc * (r_clc[0] - (r_hab * r_clc[-1])) ^ (-r_sigc) / ((1 + r_tvat) * r_pc[0] / r_py[0])

	r_c[0] = (1 - r_slc) * r_cnlc[0] + (r_slc * r_clc[0])

	r_vl[0] = r_omeg * (1 - r_l[0] - (r_habl * r_l[0]) + (r_habl * (r_l[0] - r_dl[0]))) ^ r_kappa

	r_vl[0] = ((1 - r_slc) * r_lamnlc[0] + (r_slc * r_lamlc[0])) * ((1 - r_thetanlc) / -r_thetanlc * (r_wr[0] * (1 - r_tl[0]) - (r_ben[0] / r_py[0])) - (1 / r_thetanlc * (1 - r_npart) / r_l[0] * r_ben[0] / r_py[0]) + (r_gamw / r_thetanlc * r_wr[0] * r_winf[0])) - ((lev * ((1 - r_slc) * r_lamnlc[1] + (r_slc * r_lamlc[1])) + ((1 - lev) * ((1 - r_slc) * (r_lamnlc[0] + r_dlamnlc[1]) + (r_slc * (r_lamlc[0] + r_dlamlc[1]))))) * 1 / (1 + r_theta + r_rho) * r_gamw / r_thetanlc * r_wr[0] / (1 + r_infy[0] + r_dinfy[1]) * (r_l[0] + r_dl[1]) / r_l[0] * (r_sfw * (lev * r_winf[1] + ((1 - lev) * (r_winf[0] + r_dwinf[1]))) + ((1 - r_sfw) * (r_winf[0] - r_dwinf[0]))))

	r_ben[0] = r_benex * r_ex_ben * r_pc[0] * ((1 + r_tvat) / (1 + r_ex_tvat)) ^ r_bentvat / r_py[0] + ((1 - r_benex) * r_benrr * r_wr[0] * ((1 - r_tl[0]) / (1 - r_ex_tl)) ^ r_bentl * r_py[0] * (r_pc[0] * ((1 + r_tvat) / (1 + r_ex_tvat)) ^ r_bentvat / r_py[0]) ^ r_benpc)

	r_tr[0] = r_trnom * r_trshare * r_y[0] * r_py[0] + ((1 - r_trnom) * r_tryshare * r_py[0])

	r_trlc[0] = r_dumtrlc * r_tr[0] + ((1 - r_dumtrlc) * r_ex_trlc)

	r_g = r_gs[0] * r_y[0] * r_py[0] / r_pc[0] + r_eps_gs[0]

	r_gs[0] = (1 - r_gslag) * r_ex_gs + (r_gslag * (r_gs[0] - r_dgs[0]))

	r_ig = r_igs[0] * r_y[0] * r_py[0] / r_pc[0] + r_eps_igs[0]

	r_igs[0] = (1 - r_igslag) * r_ex_igs + (r_igslag * (r_igs[0] - r_digs[0]))

	r_gami * (r_i[0] / (r_k[0] - r_dk[0]) - (r_delta + w_gtfp + w_gpop)) + (r_gami2 * r_di[0]) - (r_gami2 * 1 / (1 + r_theta + r_rho) * (lev * r_lamnlc[1] + ((1 - lev) * (r_lamnlc[0] + r_dlamnlc[1]))) / r_lamnlc[0] * (1 + r_infc[0] + r_dinfc[1]) / (1 + r_infy[0] + r_dinfy[1]) * (lev * (r_i[1] - r_i[0]) + ((1 - lev) * r_di[1]))) = r_q[0] - 1

	r_eta[0] * r_py[0] / (r_pc[0]) * (1 - r_tc) * (1 - r_alpha) * (r_y[0] + (r_fcy * r_tfp[0])) / r_k[0] + (r_tc * r_delta) = r_q[0] - ((1 - r_delta) / (1 + r_theta + r_rho) / (1 + r_rpremk) * (lev * r_lamnlc[1] + ((1 - lev) * (r_lamnlc[0] + r_dlamnlc[1]))) / r_lamnlc[0] * (lev * r_q[1] + ((1 - lev) * (r_q[0] + r_dq[1])))) + (dyn * (r_a1 * (r_ucap[0] - 1) + (r_a2 * (r_ucap[0] - 1) ^ 2)))

	r_wr[0] * (1 + r_ssc) = (r_eta[0] * r_alpha * (r_y[0] + (r_fcy * r_tfp[0])) / (r_l[0] - r_fcl) - (r_gaml * r_wr[0] * r_dl[0]) + (r_gaml * (lev * r_wr[1] + ((1 - lev) * (r_wr[0] + r_dwr[1]))) / (1 + r_theta + r_rho) * (lev * r_lamnlc[1] + ((1 - lev) * (r_lamnlc[0] + r_dlamnlc[1]))) / r_lamnlc[0] * (lev * (r_l[1] - r_l[0]) + ((1 - lev) * r_dl[1]))))

	r_k[0] = r_i[0] + ((1 - (r_delta + w_gtfp + w_gpop)) * (r_k[0] - r_dk[0]))

	r_eta[0] * (1 - r_alpha) * (r_y[0] + (r_fcy * r_tfp[0])) / r_k[0] = r_pc[0] / r_py[0] * (r_a1 + (2 * r_a2 * (r_ucap[0] - 1))) * r_ucap[0]

	r_eta[0] = 1 - r_tau - (r_gamp * (1 / (1 + r_theta + r_rho) * r_sfp * (lev * r_infy[1] + ((1 - lev) * (r_infy[0] + r_dinfy[1]))) + ((1 - r_sfp) * (r_infy[0] - r_dinfy[0])) - r_infy[0]))

	r_y[0] = r_s * (r_pcy[0] / r_py[0]) ^ r_sig * (1 - r_soil) * (r_pc[0] / r_pcy[0]) ^ r_sigmaoil * (r_c[0] + (r_i[0]) + r_g + r_ig) + r_ex[0] + (r_gami / 2 * (r_i[0] / (r_k[0] - r_dk[0]) - (r_delta + w_gtfp + w_gpop)) ^ 2 * (r_k[0] - r_dk[0])) + (r_gami2 / 2 * r_di[0] ^ 2) + (r_gamp / 2 * r_infy[0] ^ 2 * r_y[0]) + (r_gamw / 2 * r_winf[0] ^ 2 * r_l[0]) + (r_gaml / 2 * r_dl[0] ^ 2 * r_wr[0]) + (R_gamb / 2 * (R_kbl * R_bs[0] / R_blnlc[0] - 1) ^ 2) + (R_gambd / 2 * (R_kblf * R_blnlcd[0] / (1 / ea_e[0] ^ EA_gamxr * ea_size / r_size * R_blnlcf[0]) - 1) ^ 2)

	r_kg[0] = r_ig + ((1 - (r_deltag + w_gtfp + w_gpop)) * (r_kg[0] - r_dkg[0]))

	r_y[0] = r_a * (r_ucap[0] * r_k[0]) ^ (1 - r_alpha) * ((r_l[0] - r_fcl) * r_tfp[0]) ^ r_alpha * r_kg[0] ^ (1 - r_alphag) - (r_fcy * r_tfp[0])

	r_tfp[0] = exp(r_ltfp[0])

	r_ltfp[0] = (1 - r_rhotfp) * 0 + (r_rhotfp * (r_ltfp[0] - r_dltfp[0]))

	r_o[0] = 1 / r_po[0] * (r_py[0] * r_y[0] + (r_poil[0] * r_oil[0]) + (r_poil[0] * r_exoil[0]))

	r_oil[0] = r_soil * (r_c[0] + r_i[0] + r_g + r_ig) * (r_poil[0] / r_pc[0]) ^ (-r_sigmaoil) - (r_gamoil * r_doil[0]) + (r_gamoil * (lev * (r_oil[1] - r_oil[0]) + ((1 - lev) * r_doil[1])))

	r_ygap[0] = (1 - r_alpha) * log(r_ucap[0] / r_ex_ucap[0]) + (r_alpha * log(r_l[0] / r_ex_l[0]))

	r_ex_l[0] = r_llag * (r_ex_l[0] - r_dexl[0]) + ((1 - r_llag) * r_l[0])

	r_ex_ucap[0] = r_ucaplag * (r_ex_ucap[0] - r_dexucap[0]) + ((1 - r_ucaplag) * r_ucap[0])

	r_ex_r[0] = r_rlag * (r_ex_r[0] - r_dexr[0]) + ((1 - r_rlag) * r_r[0])

	r_inom[0] = r_ilag * (r_inom[0] - r_dinom[0]) + ((1 - r_ilag) * (r_ex_r[0] + (r_tinf * (r_infc[0])) + (r_ty * r_ygap[0])))

	r_m[0] / r_py[0] = r_y[0] * (1 + r_inom[0]) ^ (-r_zet)

	r_pc[0] = ((1 - r_soil) * r_pcy[0] ^ (1 - r_sigmaoil) + (r_soil * r_poil[0] ^ (1 - r_sigmaoil))) ^ (1 / (1 - r_sigmaoil))

	r_pcy[0] = (r_s * r_py[0] ^ (1 - r_sig) + ((1 - r_s) * r_pim[0] ^ (1 - r_sig))) ^ (1 / (1 - r_sig))

	r_infy[0] = r_dpy[0] / (r_py[0] - r_dpy[0])

	r_po[0] = r_py[0] * r_py[0] * r_y[0] / (r_py[0] * r_y[0] + (r_poil[0] * r_oil[0]) + (r_poil[0] * r_exoil[0])) + (r_poil[0] * r_poil[0] * r_oil[0] / (r_py[0] * r_y[0] + (r_poil[0] * r_oil[0]) + (r_poil[0] * r_exoil[0]))) + (r_poil[0] * r_poil[0] * r_exoil[0] / (r_py[0] * r_y[0] + (r_poil[0] * r_oil[0]) + (r_poil[0] * r_exoil[0])))

	r_wrinf[0] = r_dwr[0] / (r_wr[0] - r_dwr[0])

	r_winf[0] = r_wrinf[0] + r_infy[0]

	r_r[0] = r_inom[0] - (lev * r_infy[1] + ((1 - lev) * (r_infy[0] + r_dinfy[1])))

	r_b[0] = r_br[0] * r_py[0]

	R_bs[0] / r_py[0] / (1 + r_inom[0] + (0 * (r_b[0] / (4 * r_y[0] * r_py[0]) - r_ex_by))) = (R_bs[0] - R_dbs[0]) / (r_py[0] - r_dpy[0]) / (1 + r_infy[0]) + (r_pc[0] / r_py[0] * r_g) + (r_pc[0] / r_py[0] * r_ig) + ((1 - r_slc) * r_tr[0] / r_py[0]) + (r_slc * r_trlc[0] / r_py[0]) + (r_ben[0] / r_py[0] * (1 - r_npart - r_l[0])) - (r_tl[0] * r_wr[0] * r_l[0]) - (r_ssc * r_wr[0] * r_l[0]) - (r_tvat * r_pc[0] / r_py[0] * r_c[0]) - (r_tc * (r_y[0] - ((1 + r_ssc) * r_wr[0] * r_l[0])) - (r_tc * r_delta * r_k[0] * r_pc[0] / r_py[0])) - (r_tax[0] / r_py[0]) - (R_profcb[0] / r_py[0]) + ((R_bl[0] - R_dbl[0]) / (r_py[0] - r_dpy[0]) / (1 + r_infy[0]) * (R_deltabl * R_pbl[0] + R_inoml)) - (R_bl[0] / r_py[0] * R_pbl[0])

	r_gby[0] = -(r_b[0] - ((r_b[0] - r_db[0]) / ((1 + w_gtfp) * (1 + w_gpop) * (1 + w_coreinf)))) / (4 * r_py[0] * r_y[0])

	r_by[0] = r_b[0] / 4 / r_py[0] / r_y[0]

	r_tax[0] = r_taxshare * r_y[0] * r_py[0]

	r_tl[0] = r_tl[0] - r_dtl[0] + (r_taxdum * (r_tgovb1 * (r_b[0] / (4 * r_y[0] * r_py[0]) - r_btar) + (r_tgovb2 * r_dbr[0]) + (r_tgovby * (r_gby[0] - r_ex_gby)) + (r_tgovinf * (r_infc[0]))))

	r_im[0] = (1 - r_s) * (r_pim[0] / r_pc[0]) ^ (-r_sig) * (1 - r_soil) * (r_c[0] + r_i[0] + r_g + r_ig) * (((lev * r_im[1] + ((1 - lev) * (r_im[0] + r_dim[1]))) / r_im[0]) ^ r_sfim / (r_im[0] / (r_im[0] - r_dim[0])) ^ (1 - r_sfim)) ^ r_gamim

	r_tby[0] = (r_px[0] / r_py[0] * r_ex[0] - (r_pim[0] / r_py[0] * r_im[0]) + (r_poil[0] / r_py[0] * r_exoil[0])) * 100 / r_y[0]

	r_bw[0] = -ea_bw[0] * ea_size / r_size

	r_bw[0] = r_bwr[0] * r_py[0]

	r_px[0] = 1 / (1 - r_taux - (r_gampx * (1 / (1 + r_theta + r_rho) * (r_sfpx * (lev * r_infx[1] + ((1 - lev) * (r_infx[0] + r_dinfx[1]))) + ((1 - r_sfpx) * (r_infx[0] - r_dinfx[0]))) - r_infx[0]))) * r_py[0] ^ r_sxd * r_pc[0] ^ (1 - r_sxd)

	r_infx[0] = r_dpx[0] / (r_px[0] - r_dpx[0])

	r_v[0] = (1 - r_tc) * (r_y[0] - ((1 + r_ssc) * r_wr[0] * r_l[0])) + (r_tc * r_delta * r_k[0] * r_pc[0] / r_py[0]) - (r_pc[0] / r_py[0] * r_i[0]) + (1 / (1 + r_theta + r_rho) / (1 + r_rpremk) * (lev * r_lamnlc[1] + ((1 - lev) * (r_lamnlc[0] + r_dlamnlc[1]))) / r_lamnlc[0] * (lev * r_v[1] + ((1 - lev) * (r_v[0] + r_dv[1]))))

	r_poil[0] = (1 - r_poildol) * r_py[0] + (r_poildol * r_py[0] * r_e)

	r_tot[0] = r_px[0] / ((1 - r_soil) * r_pim[0] + (r_soil * r_poil[0]))

	r_toty[0] = r_px[0] / r_pim[0]

	r_nomint[0] = (1 + r_inom[0]) * (1 + w_gpop) * (1 + w_gtfp) * (1 + w_coreinf) - 1

	r_realint[0] = (1 + r_r[0]) * (1 + w_gpop) * (1 + w_gtfp) - 1

	r_inflation[0] = (1 + r_infy[0]) * (1 + w_coreinf) - 1

	r_cay[0] = r_e * (r_bwr[0] - (1 / ((1 + w_gtfp) * (1 + w_gpop)) * (r_bwr[0] - r_dbwr[0]))) / r_y[0] * 100

	r_dbwr[0] = dyn * (r_bwr[0] - r_bwr[-1]) + ((1 - dyn) * 0)

	r_dpx[0] = dyn * (r_px[0] - r_px[-1]) + ((1 - dyn) * 0)

	r_dex[0] = dyn * (r_ex[0] - r_ex[-1]) + ((1 - dyn) * 0)

	r_dpim[0] = dyn * (r_pim[0] - r_pim[-1]) + ((1 - dyn) * 0)

	r_dim[0] = dyn * (r_im[0] - r_im[-1]) + ((1 - dyn) * 0)

	r_dq[0] = dyn * (r_q[0] - r_q[-1]) + ((1 - dyn) * 0)

	r_dlamnlc[0] = dyn * (r_lamnlc[0] - r_lamnlc[-1]) + ((1 - dyn) * 0)

	r_dlamlc[0] = dyn * (r_lamlc[0] - r_lamlc[-1]) + ((1 - dyn) * 0)

	r_dk[0] = dyn * (r_k[0] - r_k[-1]) + ((1 - dyn) * 0)

	r_dkg[0] = dyn * (r_kg[0] - r_kg[-1]) + ((1 - dyn) * 0)

	r_dl[0] = dyn * (r_l[0] - r_l[-1]) + ((1 - dyn) * 0)

	r_di[0] = dyn * (r_i[0] - r_i[-1]) + ((1 - dyn) * 0)

	r_dcnlc[0] = dyn * (r_cnlc[0] - r_cnlc[-1]) + ((1 - dyn) * 0)

	r_infc[0] = dyn * (r_pc[0] / r_pc[-1] - 1) + ((1 - dyn) * 0)

	r_dinfc[0] = dyn * (r_infc[0] - r_infc[-1]) + ((1 - dyn) * 0)

	r_dinfy[0] = dyn * (r_infy[0] - r_infy[-1]) + ((1 - dyn) * 0)

	r_dinfx[0] = dyn * (r_infx[0] - r_infx[-1]) + ((1 - dyn) * 0)

	r_dwr[0] = dyn * (r_wr[0] - r_wr[-1]) + ((1 - dyn) * 0)

	r_dwinf[0] = dyn * (r_winf[0] - r_winf[-1]) + ((1 - dyn) * 0)

	r_dltfp[0] = dyn * (r_ltfp[0] - r_ltfp[-1]) + ((1 - dyn) * 0)

	r_dgs[0] = dyn * (r_gs[0] - r_gs[-1]) + ((1 - dyn) * 0)

	r_digs[0] = dyn * (r_igs[0] - r_igs[-1]) + ((1 - dyn) * 0)

	r_db[0] = dyn * (r_b[0] - r_b[-1]) + ((1 - dyn) * 0)

	r_dbr[0] = dyn * (r_br[0] - r_br[-1]) + ((1 - dyn) * 0)

	r_dtl[0] = dyn * (r_tl[0] - r_tl[-1]) + ((1 - dyn) * 0)

	r_dv[0] = dyn * (r_v[0] - r_v[-1]) + ((1 - dyn) * 0)

	r_dc[0] = dyn * (r_c[0] - r_c[-1]) + ((1 - dyn) * 0)

	r_dexr[0] = dyn * (r_ex_r[0] - r_ex_r[-1]) + ((1 - dyn) * 0)

	r_dr[0] = dyn * (r_r[0] - r_r[-1]) + ((1 - dyn) * 0)

	r_drealint[0] = dyn * (r_realint[0] - r_realint[-1]) + ((1 - dyn) * 0)

	r_dexl[0] = dyn * (r_ex_l[0] - r_ex_l[-1]) + ((1 - dyn) * 0)

	r_dexucap[0] = dyn * (r_ex_ucap[0] - r_ex_ucap[-1]) + ((1 - dyn) * 0)

	r_dpy[0] = dyn * (r_py[0] - r_py[-1]) + ((1 - dyn) * 0) + r_py_drift

	r_dy[0] = dyn * (r_y[0] - r_y[-1]) + ((1 - dyn) * 0)

	r_dinom[0] = dyn * (r_inom[0] - r_inom[-1]) + ((1 - dyn) * 0)

	r_dnomint[0] = dyn * (r_nomint[0] - r_nomint[-1]) + ((1 - dyn) * 0)

	r_doil[0] = dyn * (r_oil[0] - r_oil[-1]) + ((1 - dyn) * 0)

	ea_ex[0] = r_imea[0] * r_size / ea_size

	r_imea[0] = r_im1lag * r_imea[-1] + ((1 - r_im1lag) * r_s_ea * (ea_py[0] * r_e / (ea_e[0] * r_pim[0])) ^ (-r_sig1) * r_im[0])

	ea_pim[0] = ea_pimlag * ea_pim[-1] + ((1 - ea_pimlag) * (ea_s_r * (r_px[0] * ea_e[0] / r_e) ^ (1 - ea_sig1)) ^ (1 / (1 - ea_sig1)))

	r_ex[0] = ea_imr[0] * ea_size / r_size

	ea_imr[0] = ea_im1lag * ea_imr[-1] + ((1 - ea_im1lag) * ea_s_r * (r_py[0] * ea_e[0] / (r_e * ea_pim[0])) ^ (-ea_sig1) * ea_im[0])

	r_pim[0] = r_pimlag * r_pim[-1] + ((1 - r_pimlag) * (r_s_ea * (ea_px[0] * r_e / ea_e[0]) ^ (1 - r_sig1)) ^ (1 / (1 - r_sig1)))

	r_exoil[0] = r_e / r_poil[0] * ea_poil[0] / ea_e[0] * ea_oil[0] * ea_size / r_size

	1 / (1 + ea_theta + ea_rho) * (lev * ea_lamnlc[1] + ((1 - lev) * (ea_lamnlc[0] + ea_dlamnlc[1]))) / ea_lamnlc[0] = EA_pbl[0] / (EA_deltabl * (EA_pbl[0] + EA_dpbl[1]) + EA_inoml) * (1 + ea_infy[1]) * (1 + (EA_gamb / 2 * (EA_kbl * EA_bs[0] / EA_blnlc[0] - 1) ^ 2) - (EA_gamb * EA_kbl * (EA_kbl * EA_bs[0] / EA_blnlc[0] - 1) * EA_bs[0] / EA_blnlc[0]) + (EA_gambd * EA_kblf * (EA_kblf * EA_blnlcd[0] / (ea_e[0] ^ EA_gamxr * r_size / ea_size * EA_blnlcf[0]) - 1) * ea_e[0] ^ (1 - EA_gamxr) * R_pbl[0]))

	1 / (1 + r_theta + r_rho) * (lev * r_lamnlc[1] + ((1 - lev) * (r_lamnlc[0] + r_dlamnlc[1]))) / r_lamnlc[0] = R_pbl[0] / (R_deltabl * (R_pbl[0] + R_dpbl[1]) + R_inoml) * (1 + r_infy[1]) * (1 + (R_gamb / 2 * (R_kbl * R_bs[0] / R_blnlc[0] - 1) ^ 2) - (R_gamb * R_kbl * (R_kbl * R_bs[0] / R_blnlc[0] - 1) * R_bs[0] / R_blnlc[0]) + (R_gambd * R_kblf * (R_kblf * R_blnlcd[0] / (1 / ea_e[0] ^ EA_gamxr * ea_size / r_size * R_blnlcf[0]) - 1) * 1 / ea_e[0] ^ (1 - EA_gamxr) * EA_pbl[0]))

	1 / (1 + ea_theta + ea_rho) * (lev * ea_lamnlc[1] + ((1 - lev) * (ea_lamnlc[0] + ea_dlamnlc[1]))) / ea_lamnlc[0] = R_pbl[0] / (R_deltabl * (R_pbl[0] + R_dpbl[1]) + R_inoml) * (1 + ea_infy[1]) * ea_e[0] / (ea_e[0] + ea_de[1]) * (1 + (EA_gambd / 2 * (EA_kblf * EA_blnlcd[0] / (ea_e[0] ^ EA_gamxr * r_size / ea_size * EA_blnlcf[0]) - 1) ^ 2) - (EA_gambd * EA_kblf * (EA_kblf * EA_blnlcd[0] / (ea_e[0] ^ EA_gamxr * r_size / ea_size * EA_blnlcf[0]) - 1) * EA_blnlcd[0] / (ea_e[0] ^ EA_gamxr * r_size / ea_size * EA_blnlcf[0])))

	1 / (1 + r_theta + r_rho) * (lev * r_lamnlc[1] + ((1 - lev) * (r_lamnlc[0] + r_dlamnlc[1]))) / r_lamnlc[0] = EA_pbl[0] / (EA_deltabl * (EA_pbl[0] + EA_dpbl[1]) + EA_inoml) * (1 + r_infy[1]) * 1 / (ea_e[0] / (ea_e[0] + ea_de[1])) * (1 + (R_gambd / 2 * (R_kblf * R_blnlcd[0] / (1 / ea_e[0] ^ EA_gamxr * ea_size / r_size * R_blnlcf[0]) - 1) ^ 2) - (R_gambd * R_kblf * (R_kblf * R_blnlcd[0] / (1 / ea_e[0] ^ EA_gamxr * ea_size / r_size * R_blnlcf[0]) - 1) * R_blnlcd[0] / (1 / ea_e[0] ^ EA_gamxr * ea_size / r_size * R_blnlcf[0])))

	ea_b[0] = EA_bs[0] + EA_bl[0]

	r_b[0] = R_bs[0] + R_bl[0]

	EA_bl[0] = EA_blcb[0] + EA_blnlcd[0] + R_blnlcf[0]

	R_bl[0] = R_blcb[0] + R_blnlcd[0] + EA_blnlcf[0]

	EA_blnlc[0] = EA_blnlcd[0] + (ea_e[0] ^ EA_gamxr * r_size / ea_size * EA_blnlcf[0])

	R_blnlc[0] = R_blnlcd[0] + (1 / ea_e[0] ^ EA_gamxr * ea_size / r_size * R_blnlcf[0])

	EA_bl[0] = EA_sbl * ea_b[0]

	R_bl[0] = R_sbl * r_b[0]

	EA_blcb[0] = EA_rhoqe * (EA_blcb[0] - EA_dblcb[0]) + (EA_tqe * ea_ygap[0])

	R_blcb[0] = R_rhoqe * (R_blcb[0] - R_dblcb[0]) + (R_tqe * r_ygap[0])

	0 = EA_dm[0] - (EA_pbl[0] * EA_blcb[0]) + ((EA_blcb[0] - EA_dblcb[0]) * (EA_deltabl * EA_pbl[0] + EA_inoml))

	R_profcb[0] = R_dm[0] - (R_pbl[0] * R_blcb[0]) + ((R_blcb[0] - R_dblcb[0]) * (R_deltabl * R_pbl[0] + R_inoml))

	EA_dbs[0] = dyn * (EA_bs[0] - EA_bs[-1]) + ((1 - dyn) * 0)

	EA_dbl[0] = dyn * (EA_bl[0] - EA_bl[-1]) + ((1 - dyn) * 0)

	EA_dblnlcf[0] = dyn * (EA_blnlcf[0] - EA_blnlcf[-1]) + ((1 - dyn) * 0)

	EA_dpbl[0] = dyn * (EA_pbl[0] - EA_pbl[-1]) + ((1 - dyn) * 0)

	EA_dblcb[0] = dyn * (EA_blcb[0] - EA_blcb[-1]) + ((1 - dyn) * 0)

	R_dbs[0] = dyn * (R_bs[0] - R_bs[-1]) + ((1 - dyn) * 0)

	R_dbl[0] = dyn * (R_bl[0] - R_bl[-1]) + ((1 - dyn) * 0)

	R_dblnlcf[0] = dyn * (R_blnlcf[0] - R_blnlcf[-1]) + ((1 - dyn) * 0)

	R_dpbl[0] = dyn * (R_pbl[0] - R_pbl[-1]) + ((1 - dyn) * 0)

	R_dblcb[0] = dyn * (R_blcb[0] - R_blcb[-1]) + ((1 - dyn) * 0)

	R_dm[0] = dyn * (r_m[0] - r_m[-1]) + ((1 - dyn) * 0)

	EA_yobs[0] = ea_s * (ea_pcy[0] / ea_py[0]) ^ ea_sig * (1 - ea_soil) * (ea_pc[0] / ea_pcy[0]) ^ ea_sigmaoil * (ea_c[0] + (ea_i[0]) + ea_g[0] + ea_ig) + ea_ex[0]

	R_yobs[0] = r_s * (r_pcy[0] / r_py[0]) ^ r_sig * (1 - r_soil) * (r_pc[0] / r_pcy[0]) ^ r_sigmaoil * (r_c[0] + (r_i[0]) + r_g + r_ig) + r_ex[0]
end


@parameters EA_PV17 guess = Dict(:R_blnlcd => 1.065, :ea_ex_l => 0.6564, :ea_ucnlc => 1.561, :ea_ygap => 0, :r_dpy => 0) begin
	cofintintb1 = 0.87 ^ 3

	cofintinf0 = (1 - 0.87 ^ 3) * 1.93 / 4

	cofintinfb1 = (1 - 0.87 ^ 3) * 1.93 / 4

	cofintinfb2 = (1 - 0.87 ^ 3) * 1.93 / 4

	cofintinfb3 = (1 - 0.87 ^ 3) * 1.93 / 4

	cofintout = (1 - 0.87 ^ 3) * 0.28

	std_r_ = 1

	coffispol = 1

	dyn = 1

	ea_a1 = 0.0323611111111111

	ea_a2 = 0.05

	ea_alpha = 0.65

	ea_alphag = 0.9121815166591

	ea_benex = 0

	ea_benpc = 0

	ea_benrr = 0.4

	ea_bentl = 0

	ea_bentvat = 1

	ea_delta = 0.015

	EA_deltabl = 0.975

	ea_deltag = 0.0125

	ea_dumtrlc = 1

	EA_gamb = 0.00014454

	EA_gambd = 0.00014454 * 9

	ea_gami = 20

	ea_gami2 = 75

	ea_gamim = 0.9

	ea_gaml = 25

	ea_gamoil = 200

	ea_gamp = 19.745368045331

	ea_gampx = 15

	ea_gamw = 596.457851250621

	EA_gamxr = 0

	ea_gslag = 0

	ea_hab = 0.7

	ea_habl = 0

	ea_igslag = 0

	ea_kappa = -5

	EA_kbl = 1

	EA_kblf = 1.5

	ea_llag = 0.95

	ea_omeg = 0.0011834753192537

	ea_pimlag = 0.9

	ea_rho = 0

	EA_rhoqe = 0

	ea_rhotfp = 0.95

	ea_rlag = 0.99

	ea_rprem = 0.0001

	ea_s = 0.77262755183341

	EA_sbl = 0.5

	ea_sfim = 0.1

	ea_sfp = 0.9

	ea_sfpx = 0.8

	ea_sfw = 0.9

	ea_sig = 1.1

	ea_sig1 = 0.5

	ea_sigc = 1

	ea_sigmaoil = 0.05

	ea_soil = 0

	ea_sxd = 1

	ea_s_r = 1

	ea_tau = 0.25

	ea_taux = 0

	ea_tgovb1 = 0.01

	ea_tgovb2 = 0.1

	ea_tgovby = 0

	ea_tgovinf = 0

	ea_theta = 0.00323437285093475

	ea_thetanlc = 6.5

	EA_tqe = 0

	ea_trnom = 1

	ea_ucaplag = 0.99

	lev = 0

	r_a1 = 0.0323611111111107

	r_a2 = 0.05

	r_alpha = 0.650000000000003

	r_alphag = 0.9121815166591

	r_benex = 0

	r_benpc = 0

	r_benrr = 0.4

	r_bentl = 0

	r_bentvat = 1

	r_delta = 0.015

	R_deltabl = 0.975

	r_deltag = 0.0125

	r_dumtrlc = 1

	R_gamb = 0.00014454

	R_gambd = 0.00014454 * 9

	r_gami = 20

	r_gami2 = 75

	r_gamim = 0.9

	r_gaml = 25

	r_gamoil = 200

	r_gamp = 19.745368045331

	r_gampx = 15

	r_gamw = 596.457851250621

	r_gslag = 0

	r_hab = 0.7

	r_habl = 0

	r_igslag = 0

	r_kappa = -5

	R_kbl = 1

	R_kblf = 0.138227023763018

	r_llag = 0.95

	r_omeg = 0.00118345148252291

	r_pimlag = 0.9

	r_poildol = 1

	r_rho = 0

	R_rhoqe = 0

	r_rhotfp = 0.95

	r_rlag = 0.99

	r_s = 0.953979572118702

	R_sbl = 0.5

	r_sfim = 0.1

	r_sfp = 0.9

	r_sfpx = 0.8

	r_sfw = 0.9

	r_sig = 1.1

	r_sig1 = 0.5

	r_sigc = 1

	r_sigmaoil = 0.05

	r_soil = 0

	r_sxd = 1

	r_s_ea = 1

	r_tau = 0.250000000000001

	r_taux = 0

	r_tgovb1 = 0.01

	r_tgovb2 = 0.1

	r_tgovby = 0

	r_tgovinf = 0

	r_theta = 0.00323437285093475

	r_thetanlc = 6.5

	R_tqe = 0

	r_trnom = 1

	r_ucaplag = 0.99

	r_zet = 0.4

	ea_a = 0.709497806192587

	ea_btar = 0.605840721534799

	ea_ex_ben = 0.347236353606391

	ea_ex_by = 0.605840721534799

	ea_ex_gby = -0.0220510402407389

	ea_ex_gs = 0.18

	ea_ex_igs = 0.0399999999999997

	ea_ex_tl = 0.295462551974026

	ea_ex_trlc = 0.159999999999999

	ea_ex_tvat = 0.170000000000001

	ea_fcl = 0.0393859271210739

	ea_fcy = 0.263589743589742

	ea_ig = 0.0399999999999997

	ea_im1lag = 0.9

	EA_inoml = 0.0282343728509348

	ea_libdum = 1

	ea_npart = 0.290000000000001

	ea_rpremk = 0.00958808614057749

	ea_size = 12216375411.7955

	ea_slc = 0.400000000000002

	ea_ssc = 0.149999999999999

	ea_taxdum = 1

	ea_taxshare = 6.29295472769353e-005

	ea_tc = 0.280000000000001

	ea_trshare = 0.159999999999999

	ea_tryshare = 0.159999999999999

	ea_tvat = 0.170000000000001

	r_a = 0.709497806192587

	r_btar = 0.605840721534799

	r_e = 1

	r_ex_ben = 0.347236353606391

	r_ex_by = 0.605840721534799

	r_ex_gby = -0.0220510402407389

	r_ex_gs = 0.18

	r_ex_igs = 0.0399999999999997

	r_ex_tl = 0.295462551974026

	r_ex_trlc = 0.159999999999999

	r_ex_tvat = 0.170000000000001

	r_fcl = 0.0393859271210739

	r_fcy = 0.263589743589742

	r_g = 0.18

	r_ig = 0.0399999999999997

	r_ilag = 0.819999999999995

	r_im1lag = 0.9

	R_inoml = 0.0282343728509348

	r_npart = 0.290000000000001

	r_rpremk = 0.00958808614057727

	r_size = 60357265522.749

	r_slc = 0.400000000000002

	r_ssc = 0.149999999999999

	r_taxdum = 1

	r_taxshare = 6.29295472769353e-005

	r_tc = 0.280000000000001

	r_tinf = 1.5

	r_trshare = 0.159999999999999

	r_tryshare = 0.159999999999999

	r_tvat = 0.170000000000001

	r_ty = 0.0500000000000003

	w_coreinf = 0.00499999999999997

	w_gpop = 0.0005

	w_gtfp = 0.00375

	std_interest_ = 1

	std_fiscal_ = 1

	r_py[ss] = 1 | r_py_drift
end
