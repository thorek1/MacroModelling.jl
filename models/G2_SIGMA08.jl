# SIGMA
# Source: Erceg, Guerrieri, and Gust (2008), Trade adjustment and the composition of trade, Journal of Economic Dynamics and Control 32(8)
# https://doi.org/10.1016/j.jedc.2007.09.015
# Implementation follows the Macroeconomic Model Data Base (MMB) version. The interest rate
# rule is the common MMB comparison rule (smoothing 0.87^3, inflation 1.93, output gap 0.28),
# not the rule from the paper.

@model G2_SIGMA08 begin
	interest[0] = rs[0] * 4

	inflation[0] = dpqyoy[0]

	inflationq[0] = dpq[0] * 4

	outputgap[0] = gdpgap[0]

	output[0] = gdp[0]

	fispol[0] = errgcxt[0]

	interest[0] = cofintintb1 * interest[-1] + (cofintinf0 * inflationq[0]) + (cofintinfb1 * inflationq[-1]) + (cofintinfb2 * inflationq[-2]) + (cofintinfb3 * inflationq[-3]) + (cofintout * outputgap[0]) + (std_r_ * (std_interest_ * interest_[x]))

	fispol[0] = coffispol * (std_fiscal_ * fiscal_[x])

	rsf[0] = cofintintb1 * rsf[-1] + (cofintinf0 * dpqf[0] * 4) + (cofintinfb1 * dpqf[-1] * 4) + (cofintinfb2 * dpqf[-2] * 4) + (cofintinfb3 * dpqf[-3] * 4) + (cofintout * gdpgapf[0])

	taxl[0] = taxl[-1] + (phid1 * debtg[0]) + (phid2 * (debtg[0] - debtg[-1]))

	debtg[0] = (1 + rbar) / (gzbar * (1 + popg)) * debtg[-1] + (shrgy * (gcx[0] - gdp[0])) + transhk[0] - taxl[0] - (taul * shrlaby * (zetap[0] + le[0] - gdp[0])) - ((1 - taxlwedgeswitch) * shrlaby * taxlshk[0]) - (tauk * qcapshr * (kp[-1] + rentks[0] - gdp[0] - (inddelta / rkbar * rpipq[0]))) - ((1 - taxwedgeswitch) * qcapshr * taxk[0])

	(1 - shrmc) * ccd[0] = cc[0] - (shrmc * mgsnic[0])

	(1 - shrmi) * ifd[0] = if_var[0] - (shrmi * mgsnii[0])

	mgsnic[0] = rmc[0] + cc[0]

	mgsnii[0] = rmi[0] + if_var[0]

	shrmy * mgsni[0] = shrmc * shrcy * mgsnic[0] + (shrmi * shriy * mgsnii[0])

	(1 - qcapshr) * (le[0] + at[0]) = gdp[0] - (qcapshr * kp[-1])

	gdppot[0] = qcapshr * kp[-1] + ((1 - qcapshr) * at[0])

	gdpgap[0] = gdp[0] - gdppot[0]

	at[0] = at[-1] + gatp[0] + gatt[0] + at_drift

	gat[0] = gatp[0] + gatt[0]

	gatp[0] = rho1p * gatp[-1] + (std_erratp * erratp[x])

	gatt[0] = rho1t * gatt[-1] + (std_erratt * erratt[x])

	gatf1[0] = gat[1]

	gatf2[0] = gatf1[1]

	gatf3[0] = gatf2[1]

	gatf4[0] = gatf3[1]

	dpq[0] = indexp * dpq[-1] + ((1 + popg) * gzbar / (1 + rbar) * (dpq[1] - (indexp * dpq[0]))) + (kappap * mcq[0])

	dpmf[0] = indexm * dpmf[-1] + ((1 + popg) * gzbar / (1 + rbar) * (dpmf[1] - (indexm * dpmf[0]))) + (kappax * (mcq[0] - rpxpq[0]))

	cc[0] = (1 - shrckey) * ccopt[0] + (shrckey * cckey[0])

	lamc[0] = lamc[1] + (rs[0] - dpc[1]) + betashk[0]

	lamc[0] = -1 * σ * (1 / (1 - (phic / gzbar) - xsic)) * (ccopt[0] - (phic / gzbar * ccopt[-1]) - (xsic * (conshk[0] + at[0])))

	cckey[0] = -rpcpq[0] + ((1 - taul) * shrlaby / (shrlaby + (tauk * qcapshr * (1 - (inddelta / rkbar))) - shrgy) * (zetap[0] + le[0] - (1 / (1 - taul) * taxlshk[0]) - gdp[0])) + gdp[0] + (1 / (shrlaby + (tauk * qcapshr * (1 - (inddelta / rkbar))) - shrgy) * (transhk[0] - taxl[0]))

	gdp[0] = shrcy * cc[0] + (shriy * if_var[0]) + (shrgy * gcx[0]) + (shrmy * (mgsnif[0] - mgsni[0]))

	sp2gdp[0] = -shrcy * (cc[0] - gdp[0] + rpcpq[0]) - (shrgy * (gcx[0] - gdp[0])) + debtg[0] - ((1 + rbar) / (gzbar * (1 + popg)) * debtg[-1])

	cc2gdp[0] = shrcy * (cc[0] - gdp[0])

	(1 - ((1 - δ) / (gzbar * (1 + popg)))) * if_var[0] = kp[0] - ((1 - δ) / (gzbar * (1 + popg)) * kp1[0])

	if2gdp[0] = shriy * (if_var[0] - gdp[0] + rpipq[0])

	tobq[0] = rpipq[0] + (phik * (deltahat / (1 + popg)) * (if_var[0] - kp1[0])) + (phii * gzbar * (if_var[0] - if_var[-1])) - (1 / (1 + rbar) * gzbar ^ 2 * (1 + popg) * invfor * phii * (if_var[1] - if_var[0]))

	tobq[0] = 1 / (1 + rbar) * (1 - δ) * tobq[1] - (1 / (1 + rbar) * (rs[0] - dpq[1])) + (1 / (1 + rbar) * (rbar + δ - (inddelta * tauk) + defspread) * rentks[1]) - (1 / (1 + rbar) * ((rbar + δ - inddelta) / (1 - tauk)) * taxk[1]) + (tauk * inddelta * rpipq[1]) + (1 / (1 + rbar) * (phik * deltahat ^ 2 / (1 + popg)) * (if_var[1] - kp[0]))

	kp1[0] = kp[-1]

	rentks[0] = zetap[0] - at[0] + ((1 - cessub) * (le[0] + at[0] - kp[-1]))

	rmc[0] = -etamc * rpmpq[0] - (etamc / (1 - shrmc) * phimc * (rmc[0] - rmc[-1])) + (forswitch * (gzbar * (1 + popg) / (1 + rbar)) * (etamc / (1 - shrmc)) * phimc * (rmc[1] - rmc[0])) + (1 / (1 - shrmc) * impshk[0]) + (lovparm / etamc * (atf[0] - at[0]))

	rmi[0] = -etami * rpmpq[0] - (etami / (1 - shrmi) * phimi * (rmi[0] - rmi[-1])) + (forswitch * (gzbar * (1 + popg) / (1 + rbar)) * (etami / (1 - shrmi)) * phimi * (rmi[1] - rmi[0])) + (1 / (1 - shrmi) * impshk[0]) + (lovparm / etami * (atf[0] - at[0]))

	mcq[0] = zetap[0] - mpl[0]

	mpl[0] = at[0] + ((1 - cessub) * (gdp[0] - at[0] - le[0]))

	wmarkup[0] = mrs[0] - zetac[0] + (1 / (1 - taul) * taxlshk[0])

	mrs[0] = χ * shrlab * le[0] - lamc[0]

	pq[0] = dpq[0] + pq[-1] + pq_drift

	pmf[0] = dpmf[0] + pmf[-1]

	px[0] = pmf[0] + er[0]

	dw[0] = indexw * dw[-1] + ((1 + popg) * gzbar / (1 + rbar) * (dw[1] - (indexw * dw[0]))) + (kappaw * wmarkup[0])

	zetac[0] = zetac[-1] + dw[0] - dpc[0] + zetac_drift

	zetap[0] = zetap[-1] + dw[0] - dpq[0]

	rpmpq[0] = pm[0] - pq[0]

	rpxpq[0] = px[0] - pq[0]

	rpmpx[0] = pm[0] - px[0]

	rpcpq[0] = shrmc * rpmpq[0]

	rpipq[0] = shrmi * rpmpq[0]

	dpc[0] = dpq[0] + rpcpq[0] - rpcpq[-1]

	pc[0] = dpc[0] + pc[-1] + pc_drift

	gdpgapf[0] = gdpf[0] - gdppotf[0]

	rs1[0] = rs[0] - dpq[1]

	rs1f1[0] = rs1[1]

	rs1f2[0] = rs1f1[1]

	rs1f3[0] = rs1f2[1]

	rs1f4[0] = rs1f3[1]

	rs1f5[0] = rs1f4[1]

	rs1f6[0] = rs1f5[1]

	rs1f7[0] = rs1f6[1]

	rs1f8[0] = rs1f7[1]

	rs1f9[0] = rs1f8[1]

	rs1f10[0] = rs1f9[1]

	rs1f11[0] = rs1f10[1]

	rs1f12[0] = rs1f11[1]

	rs1f13[0] = rs1f12[1]

	rs1f14[0] = rs1f13[1]

	rs1f15[0] = rs1f14[1]

	rs1f16[0] = rs1f15[1]

	rs1f17[0] = rs1f16[1]

	rs1f18[0] = rs1f17[1]

	rs1f19[0] = rs1f18[1]

	ronereal[0] = 1 / 4 * (rs1[0] + rs1f1[0] + rs1f2[0] + rs1f3[0])

	r3real[0] = 1 / 20 * (rs1[0] + rs1f1[0] + rs1f2[0] + rs1f3[0] + rs1f4[0] + rs1f5[0] + rs1f6[0] + rs1f7[0] + rs1f8[0] + rs1f9[0] + rs1f10[0] + rs1f11[0] + rs1f12[0] + rs1f13[0] + rs1f14[0] + rs1f15[0] + rs1f16[0] + rs1f17[0] + rs1f18[0] + rs1f19[0])

	rratek[0] = rs[0] - dpq[1] - (shrmi * (rpmpq[1] - rpmpq[0]))

	nfa[0] = (1 + rbar) / (gzbar * (1 + popg)) * (nfa[-1] + (.25 * shrmy * (rpxpq[0] + mgsnif[0] - (pm[0] - pq[0]) - mgsni[0])))

	er[0] = er[1] + rsf[0] - rs[0] + riskp[0] - (.0001 * nfa[0])

	rerpc[0] = er[0] + pcf[0] - pc[0]

	rerpq[0] = er[0] + pqf[0] - pq[0]

	dpql1[0] = dpq[-1]

	dpql2[0] = dpql1[-1]

	dpql3[0] = dpql2[-1]

	dpcl1[0] = dpc[-1]

	dpcl2[0] = dpcl1[-1]

	dpcl3[0] = dpcl2[-1]

	dgdp[0] = gdp[0] - gdp[-1]

	dgdpl1[0] = dgdp[-1]

	dgdpl2[0] = dgdpl1[-1]

	dgdpl3[0] = dgdpl2[-1]

	prabs[0] = shrcy / (shrcy + shriy) * cc[0] + (shriy / (shrcy + shriy) * if_var[0])

	prabsdt[0] = shrmc * shrcy / shrmy * cc[0] + (shrmi * shriy / shrmy * if_var[0])

	nshrgdefy[0] = shrgy * (gcx[0] - gdp[0]) + transhk[0] - taxl[0] - (taul * shrlaby * (zetap[0] + le[0] - gdp[0])) - (shrlaby * taxlshk[0]) - (tauk * qcapshr * (kp[-1] + rentks[0] - gdp[0] - (inddelta / rkbar * rpipq[0]))) - (qcapshr * taxk[0] * (1 - taxwedgeswitch))

	nshrgy[0] = shrgy * (gcx[0] - gdp[0])

	nshrcy[0] = shrcy * (rpcpq[0] + cc[0] - gdp[0])

	nshriy[0] = shriy * (rpipq[0] + if_var[0] - gdp[0])

	nshrxy[0] = shrmy * (rpxpq[0] + mgsnif[0] - gdp[0])

	nshrmy[0] = shrmy * (rpmpq[0] + mgsni[0] - gdp[0])

	ntby[0] = shrmy * (rpxpq[0] + mgsnif[0] - mgsni[0] - rpmpq[0])

	dpqyoy[0] = dpq[0] + dpql1[0] + dpql2[0] + dpql3[0]

	dpcyoy[0] = dpc[0] + dpcl1[0] + dpcl2[0] + dpcl3[0]

	dgdpyoy[0] = dgdp[0] + dgdpl1[0] + dgdpl2[0] + dgdpl3[0]

	dpqyoya4[0] = dpqyoy[4]

	dpqyoya4l1[0] = dpqyoya4[-1]

	dpqyoya4l2[0] = dpqyoya4l1[-1]

	dpqyoya4l3[0] = dpqyoya4l2[-1]

	dpqyoya4l4[0] = dpqyoya4l3[-1]

	gdpgapa4[0] = gdpgap[4]

	gdpgapa4l1[0] = gdpgapa4[-1]

	gdpgapa4l2[0] = gdpgapa4l1[-1]

	gdpgapa4l3[0] = gdpgapa4l2[-1]

	gdpgapa4l4[0] = gdpgapa4l3[-1]

	pitartl1[0] = pitart[-1]

	pitartl2[0] = pitartl1[-1]

	pitartl3[0] = pitartl2[-1]

	pitartl4[0] = pitartl3[-1]

	glprod[0] = gdp[0] - gdp[-1] - (le[0] - le[-1])

	(1 - shrmcf) * ccdf[0] = ccf[0] - (shrmcf * mgsnicf[0])

	(1 - shrmif) * ifdf[0] = iff[0] - (shrmif * mgsniif[0])

	shrmyf * mgsnif[0] = shrmcf * shrcyf * mgsnicf[0] + (shrmif * shriyf * mgsniif[0])

	mgsnicf[0] = rmcf[0] + ccf[0]

	mgsniif[0] = rmif[0] + iff[0]

	(1 - qcapshr) * (lef[0] + atf[0]) = gdpf[0] - (qcapshr * kpf[-1])

	gdppotf[0] = qcapshr * kpf[-1] + ((1 - qcapshr) * atf[0])

	atf[0] = atf[-1] + gatpf[0] + gattf[0] + atf_drift

	gatpf[0] = rho1p * gatpf[-1] + (std_erratpf * erratpf[x])

	gattf[0] = rho1t * gattf[-1] + (std_errattf * errattf[x])

	dpqf[0] = indexp * dpqf[-1] + ((1 + popg) * gzbar / (1 + rbar) * (dpqf[1] - (indexp * dpqf[0]))) + (kappapf * mcqf[0])

	dpm[0] = indexm * dpm[-1] + ((1 + popg) * gzbar / (1 + rbar) * (dpm[1] - (indexm * dpm[0]))) + (kappaxf * (mcqf[0] - rpxpqf[0]))

	ccf[0] = (1 - shrckeyf) * ccoptf[0] + (shrckeyf * cckeyf[0])

	lamcf[0] = lamcf[1] + (rsf[0] - dpcf[1]) + betashkf[0]

	lamcf[0] = -1 * σ * (1 / (1 - (phic / gzbar) - xsic)) * (ccoptf[0] - (phic / gzbar * ccoptf[-1]) - (xsic * (conshkf[0] + atf[0])))

	cckeyf[0] = -rpcpqf[0] + ((1 - taul) * shrlaby / (shrlaby + (tauk * qcapshr * (1 - (inddelta / rkbar))) - shrgy) * (zetapf[0] + lef[0] - (1 / (1 - taul) * taxlshkf[0]) - gdpf[0])) + gdpf[0] + (1 / (shrlaby + (tauk * qcapshr * (1 - (inddelta / rkbar))) - shrgy) * (transhkf[0] - taxlf[0]))

	cc2gdpf[0] = shrcyf * (ccf[0] - gdpf[0] + rpcpqf[0])

	(1 - ((1 - δ) / (gzbar * (1 + popg)))) * iff[0] = kpf[0] - ((1 - δ) / (gzbar * (1 + popg)) * kp1f[0])

	if2gdpf[0] = shriyf * (iff[0] - gdpf[0] + rpipqf[0])

	tobqf[0] = rpipqf[0] + (phik * (deltahat / (1 + popg)) * (iff[0] - kp1f[0])) + (phii * gzbar * (iff[0] - iff[-1])) - (1 / (1 + rbar) * gzbar ^ 2 * (1 + popg) * invfor * phii * (iff[1] - iff[0]))

	tobqf[0] = 1 / (1 + rbar) * (1 - δ) * tobqf[1] - (1 / (1 + rbar) * (rsf[0] - dpqf[1])) + (1 / (1 + rbar) * (rbar + δ - (inddelta * tauk) + defspread) * rentksf[1]) - (1 / (1 + rbar) * ((rbar + δ - inddelta) / (1 - tauk)) * taxkf[1]) + (tauk * inddelta * rpipqf[1]) + (1 / (1 + rbar) * (phik * deltahat ^ 2 / (1 + popg)) * (iff[1] - kpf[0]))

	kp1f[0] = kpf[-1]

	rentksf[0] = zetapf[0] - atf[0] + ((1 - cessub) * (lef[0] + atf[0] - kpf[-1]))

	gdpf[0] = shrcyf * ccf[0] + (shriyf * iff[0]) + (shrgyf * gcxf[0]) + (shrmyf * (mgsni[0] - mgsnif[0]))

	rmcf[0] = -etamcf * rpmpqf[0] - (etamcf / (1 - shrmcf) * phimcf * (rmcf[0] - rmcf[-1])) + (forswitch * (gzbar * (1 + popg) / (1 + rbar)) * (etamcf / (1 - shrmcf)) * phimcf * (rmcf[1] - rmcf[0])) + (1 / (1 - shrmcf) * impshkf[0]) + (lovparm / etamcf * (at[0] - atf[0]))

	rmif[0] = -etamif * rpmpqf[0] - (etamif / (1 - shrmif) * phimif * (rmif[0] - rmif[-1])) + (forswitch * (gzbar * (1 + popg) / (1 + rbar)) * (etamif / (1 - shrmif)) * phimif * (rmif[1] - rmif[0])) + (1 / (1 - shrmif) * impshkf[0]) + (lovparm / etamif * (at[0] - atf[0]))

	mcqf[0] = zetapf[0] - mplf[0]

	mplf[0] = atf[0] + ((1 - cessub) * (gdpf[0] - atf[0] - lef[0]))

	wmarkupf[0] = mrsf[0] - zetacf[0] + (1 / (1 - taul) * taxlshkf[0])

	mrsf[0] = χ * shrlab * lef[0] - lamcf[0]

	pqf[0] = dpqf[0] + pqf[-1] + pqf_drift

	pm[0] = dpm[0] + pm[-1]

	pxf[0] = pm[0] - er[0]

	dwf[0] = indexw * dwf[-1] + ((1 + popg) * gzbar / (1 + rbar) * (dwf[1] - (indexw * dwf[0]))) + (kappawf * wmarkupf[0])

	zetacf[0] = zetacf[-1] + dwf[0] - dpcf[0] + zetacf_drift

	zetapf[0] = zetapf[-1] + dwf[0] - dpqf[0]

	rpmpqf[0] = pmf[0] - pqf[0]

	rpxpqf[0] = pm[0] - er[0] - pqf[0]

	rpmpxf[0] = pmf[0] - pm[0] + er[0]

	rpcpqf[0] = shrmcf * rpmpqf[0]

	rpipqf[0] = shrmif * rpmpqf[0]

	dpcf[0] = dpqf[0] + rpcpqf[0] - rpcpqf[-1]

	pcf[0] = dpcf[0] + pcf[-1] + pcf_drift

	rs1f[0] = rsf[0] - dpqf[1]

	dpql1f[0] = dpqf[-1]

	dpql2f[0] = dpql1f[-1]

	dpql3f[0] = dpql2f[-1]

	dpcl1f[0] = dpcf[-1]

	dpcl2f[0] = dpcl1f[-1]

	dpcl3f[0] = dpcl2f[-1]

	dpqyoyf[0] = dpqf[0] + dpql1f[0] + dpql2f[0] + dpql3f[0]

	dpcyoyf[0] = dpcf[0] + dpcl1f[0] + dpcl2f[0] + dpcl3f[0]

	dgdpf[0] = gdpf[0] - gdpf[-1]

	dgdpl1f[0] = dgdpf[-1]

	dgdpl2f[0] = dgdpl1f[-1]

	dgdpl3f[0] = dgdpl2f[-1]

	prabsf[0] = shrcyf / (shrcyf + shriyf) * ccf[0] + (shriyf / (shrcyf + shriyf) * iff[0])

	prabsdtf[0] = shrmcf * shrcyf / shrmyf * ccf[0] + (shrmif * shriyf / shrmyf * iff[0])

	dgdpyoyf[0] = dgdpf[0] + dgdpl1f[0] + dgdpl2f[0] + dgdpl3f[0]

	taxlf[0] = taxlf[-1] + (phid1 * debtgf[0]) + (phid2 * (debtgf[0] - debtgf[-1]))

	debtgf[0] = (1 + rbar) / (gzbar * (1 + popg)) * debtgf[-1] + (shrgyf * (gcxf[0] - gdpf[0])) + transhkf[0] - taxlf[0] - (taul * shrlaby * (zetapf[0] + lef[0] - gdpf[0])) - ((1 - taxlwedgeswitch) * shrlaby * taxlshkf[0]) - (tauk * qcapshr * (kpf[-1] + rentksf[0] - gdpf[0] - (inddelta / rkbar * rpipqf[0]))) - ((1 - taxwedgeswitch) * qcapshr * taxkf[0])

	gtech[0] = (1 - deltag) * gtech[-1] + (deltag * gcx[0])

	gtechf[0] = (1 - deltag) * gtechf[-1] + (deltag * gcxf[0])

	gcx[0] = switchg * gdp[0] + gcxp[0] + gcxt[0]

	gcxp[0] = rho2p * gcxp[-1] + (1 / shrgy * (std_errgcxp * errgcxp[x]))

	gcxt[0] = rho2t * gcxt[-1] + (1 / shrgy * errgcxt[0])

	gcxf[0] = switchg * gdpf[0] + gcxpf[0] + gcxtf[0]

	gcxpf[0] = rho2p * gcxpf[-1] + (1 / shrgyf * (std_errgcxpf * errgcxpf[x]))

	gcxtf[0] = rho2t * gcxtf[-1] + (1 / shrgyf * (std_errgcxtf * errgcxtf[x]))

	pitar[0] = pitarp[0] + pitart[0]

	pitarp[0] = rho3p * pitarp[-1] + (std_errpitarp * errpitarp[x])

	pitart[0] = rho3t * pitart[-1] + (std_errpitart * errpitart[x])

	pitarf[0] = pitarpf[0] + pitartf[0]

	pitarpf[0] = rho3p * pitarpf[-1] + (std_errpitarpf * errpitarpf[x])

	pitartf[0] = rho3t * pitartf[-1] + (std_errpitartf * errpitartf[x])

	conshk[0] = conshkp[0] + conshkt[0]

	taxk[0] = taxkp[0] + taxkt[0]

	transhk[0] = transhkp[0] + transhkt[0]

	conshkf[0] = conshkpf[0] + conshktf[0]

	taxkf[0] = taxkpf[0] + taxktf[0]

	transhkf[0] = transhkpf[0] + transhktf[0]

	riskp[0] = riskpp[0] + riskpt[0]

	taxlshkf[0] = taxlshkpf[0] + taxlshktf[0]

	conshkp[0] = rho4p * conshkp[-1] + (1 / xsic * (std_errconshkp * errconshkp[x]))

	conshkt[0] = rho4t * conshkt[-1] + (1 / xsic * (std_errconshkt * errconshkt[x]))

	taxkp[0] = (rho5p + taxkgswitch) * taxkp[-1] - (rho5p * taxkgswitch * taxkpl2[0]) - (5.5 * (std_errtaxkp * errtaxkp[x])) + taxkp_drift

	taxkpl1[0] = taxkp[-1]

	taxkpl2[0] = taxkpl1[-1]

	taxkt[0] = rho5t * taxkt[-1] - (5.5 * (std_errtaxkt * errtaxkt[x]))

	transhkp[0] = rho4p * transhkp[-1] + (std_errtranshkp * errtranshkp[x])

	transhkt[0] = rho4t * transhkt[-1] + (std_errtranshkt * errtranshkt[x])

	conshkpf[0] = rho4p * conshkpf[-1] + (1 / xsic * (std_errconshkpf * errconshkpf[x]))

	conshktf[0] = rho4t * conshktf[-1] + (1 / xsic * (std_errconshktf * errconshktf[x]))

	taxkpf[0] = (rho5p + taxkgswitch) * taxkpf[-1] - (rho5p * taxkgswitch * taxkpfl2[0]) - (5.5 * (std_errtaxkpf * errtaxkpf[x])) + taxkpf_drift

	taxkpfl1[0] = taxkpf[-1]

	taxkpfl2[0] = taxkpfl1[-1]

	taxktf[0] = rho5t * taxktf[-1] - (5.5 * (std_errtaxktf * errtaxktf[x]))

	transhkpf[0] = rho4p * transhkpf[-1] + (1 / shrgyf * (std_errtranshkpf * errtranshkpf[x]))

	transhktf[0] = rho4t * transhktf[-1] + (1 / shrgyf * (std_errtranshktf * errtranshktf[x]))

	riskpp[0] = rho11p * riskpp[-1] + ((1 - rho11p) * (10 / 6) * 14.5 * (std_errriskpp * errriskpp[x]))

	riskpt[0] = rho11t * riskpt[-1] + (std_errriskpt * errriskpt[x])

	betashk[0] = rho13 * betashk[-1] - (std_errbetashk * errbetashk[x])

	betashkf[0] = rho13 * betashkf[-1] - (std_errbetashkf * errbetashkf[x])

	impshk[0] = rho14 * impshk[-1] + (std_errimpshk * errimpshk[x])

	impshkf[0] = rho14 * impshkf[-1] + (std_errimpshkf * errimpshkf[x])

	taxlshk[0] = taxlshk[-1] + ((rho15 - 1) * taxlshk[-1]) + (phid3 * debtg[0]) + (phid4 * (debtg[0] - debtg[-1])) - (1 / shrlaby * (std_errtaxlshk * errtaxlshk[x]))

	taxlshkpf[0] = taxlshkpf[-1] + ((rho15p - 1) * taxlshkpf[-1]) + (phid3 * debtgf[0]) + (phid4 * (debtgf[0] - debtgf[-1])) - (1 / shrlaby * (std_errtaxlshkpf * errtaxlshkpf[x]))

	taxlshktf[0] = rho15t * taxlshktf[-1] - (1 / shrlaby * (std_errtaxlshktf * errtaxlshktf[x]))
end


@parameters G2_SIGMA08 begin
	cofintintb1 = 0.87 ^ 3

	cofintinf0 = (1 - 0.87 ^ 3) * 1.93 / 4

	cofintinfb1 = (1 - 0.87 ^ 3) * 1.93 / 4

	cofintinfb2 = (1 - 0.87 ^ 3) * 1.93 / 4

	cofintinfb3 = (1 - 0.87 ^ 3) * 1.93 / 4

	cofintout = (1 - 0.87 ^ 3) * 0.28

	std_r_ = 1

	forswitch = 0

	switchg = 1

	taxkgswitch = 1

	taxwedgeswitch = 1

	taxlwedgeswitch = 1

	invfor = 1

	defspread = 0

	lovparm = 0

	popg = 0.0025

	gzbar = 1.0037

	cessub = -1

	tauk = .3

	taul = .2

	β = .997

	shriy = 0.25

	shrgy = .18

	shrmc = 0.052

	shrmi = 0.36

	phic = .8

	xsic = .01

	shrlab = .5

	thetap = .1

	thetaw = .1

	taup = 0

	σ = 2

	χ = 10

	δ = .025

	phik = 0

	phii = 3

	phimitilde = 10

	phimctilde = phimitilde

	phimi = phimitilde * (1 - shrmi)

	phimc = phimctilde * (1 - shrmc)

	phimif = phimi

	phimcf = phimc

	deltag = .025

	etamc = 1.5

	etami = 1.5

	indexp = 1

	indexw = 1

	indexm = 1

	psip = .75

	psiw = .75

	psixf = 0.5

	popkey = .5

	phid1 = .0001

	phid2 = .01

	phid3 = 0

	phid4 = 0

	rho15 = .98

	rho15p = .98

	rho15t = 0

	rho1p = .975

	rho1t = 0

	rho2p = .975

	rho2t = 0

	rho3p = .999

	rho3t = 0

	rho4p = .95

	rho4t = .5

	rho5p = .995

	rho5t = .9

	rho11p = .98

	rho11t = .7

	rho13 = .95

	rho14 = .95

	etamcf = etamc

	etamif = etami

	shrcy = 1 - shriy - shrgy

	shrmy = shrmc * shrcy + (shrmi * shriy)

	deltahat = gzbar * (1 + popg) - (1 - δ)

	inddelta = δ

	rbar = gzbar ^ σ / β - 1

	rkbar = (rbar + δ - (tauk * inddelta)) / (1 - tauk)

	qcapshr = (1 / β - 1 + δ) * shriy / δ

	shrlaby = (1 + taup) / (1 + thetap) - qcapshr

	shrckey = popkey * (1 / shrcy) * (shrlaby + (tauk * qcapshr * (1 - (inddelta / rkbar))) - shrgy)

	shriyf = shriy

	shrgyf = shrgy

	shrcyf = 1 - shriyf - shrgyf

	shrmcf = shrmc / 3

	shrmif = shrmi / 3

	shrmyf = shrmcf * shrcyf + (shrmif * shriyf)

	psipf = psip

	psiwf = psiw

	psix = psixf

	thetawf = thetaw

	shrckeyf = shrckey

	kappap = (1 - psip) * (1 - (psip * β)) / psip

	kappaw = (1 - psiw) * (1 - (psiw * β)) / (psiw * (1 + (χ * shrlab * (1 + thetaw) / thetaw)))

	kappax = (1 - psix) * (1 - (psix * β)) / psix

	kappapf = (1 - psipf) * (1 - (psipf * β)) / psipf

	kappaxf = (1 - psixf) * (1 - (psixf * β)) / psixf

	kappawf = (1 - psiwf) * (1 - (psiwf * β)) / (psiwf * (1 + (χ * shrlab * (1 + thetawf) / thetawf)))

	coffispol = 1

	std_erratp = 0 ^ 0.5

	std_erratt = 0.1 ^ 0.5

	std_errgcxp = 0 ^ 0.5

	std_errpitarp = 0.1 ^ 0.5

	std_errpitart = 0.1 ^ 0.5

	std_errconshkp = 0 ^ 0.5

	std_errconshkt = 0 ^ 0.5

	std_errtaxkp = 0 ^ 0.5

	std_errtaxkt = 0 ^ 0.5

	std_errtranshkp = 0 ^ 0.5

	std_errtranshkt = 0 ^ 0.5

	std_erratpf = 0.0 ^ 0.5

	std_errattf = 0.1 ^ 0.5

	std_errgcxpf = 0 ^ 0.5

	std_errgcxtf = 0.1 ^ 0.5

	std_errpitarpf = 0 ^ 0.5

	std_errpitartf = 0.1 ^ 0.5

	std_errconshkpf = 0 ^ 0.5

	std_errconshktf = 0 ^ 0.5

	std_errtaxkpf = 0 ^ 0.5

	std_errtaxktf = 0 ^ 0.5

	std_errtranshkpf = 0 ^ 0.5

	std_errtranshktf = 0 ^ 0.5

	std_errriskpp = 0 ^ 0.5

	std_errriskpt = 0 ^ 0.5

	std_errbetashk = 0 ^ 0.5

	std_errbetashkf = 0 ^ 0.5

	std_errimpshk = 0 ^ 0.5

	std_errimpshkf = 0 ^ 0.5

	std_errtaxlshk = 0 ^ 0.5

	std_errtaxlshkpf = 0 ^ 0.5

	std_errtaxlshktf = 0 ^ 0.5

	std_interest_ = 0.1 ^ 0.5

	std_fiscal_ = 0.1 ^ 0.5

	at[ss] = 0.0 | at_drift

	pq[ss] = 0.0 | pq_drift

	zetac[ss] = 0.0 | zetac_drift

	atf[ss] = 0.0 | atf_drift

	pqf[ss] = 0.0 | pqf_drift

	zetacf[ss] = 0.0 | zetacf_drift

	pc[ss] = 0.0 | pc_drift

	pcf[ss] = 0.0 | pcf_drift

	taxkp[ss] = 0.0 | taxkp_drift

	taxkpf[ss] = 0.0 | taxkpf_drift
end
