# FiMod - Spain and rest of the euro area
# Source: Stähler and Thomas (2012), FiMod - A DSGE model for fiscal policy simulations, Economic Modelling 29(2)
# https://doi.org/10.1016/j.econmod.2011.10.001
# Implementation follows the Macroeconomic Model Data Base (MMB) version. The interest rate
# rule is the common MMB comparison rule (smoothing 0.87^3, inflation 1.93, output gap 0.28),
# not the rule from the paper.

@model ESREA_FIMOD12 begin
	interest[0] = 4 * log(RECBt[0] / RECBs)

	inflation[0] = (inflationq[0] + inflationq[-1] + inflationq[-2] + inflationq[-3]) / 4

	inflationq[0] = 4 * log((cpiinf[0] / cpiinfs) ^ ω * (fcpiinf[0] / fcpiinfs) ^ (1 - ω))

	outputgap[0] = 1 * log((Ytot[0] / Ytot[ss]) ^ ω * (fYtot[0] / fYtot[ss]) ^ (1 - ω))

	output[0] = 1 * log(Ytot[0] ^ ω * fYtot[0] ^ (1 - ω))

	fispol[0] = epsiG_agg[0]

	interest[0] = cofintintb1 * interest[-1] + (cofintinf0 * inflationq[0]) + (cofintinfb1 * inflationq[-1]) + (cofintinfb2 * inflationq[-2]) + (cofintinfb3 * inflationq[-3]) + (cofintout * outputgap[0])

	fispol[0] = coffispol * (std_fiscal_ * fiscal_[x])

	consumption[0] = 1 * log(Ctot[0] ^ ω * fCtot[0] ^ (1 - ω))

	investment[0] = 1 * log(It[0] ^ ω * fIt[0] ^ (1 - ω))

	employment[0] = 1 * log(ntot[0] ^ ω * fntot[0] ^ (1 - ω))

	wage[0] = 1 * log(wpt[0] ^ ω * fwpt[0] ^ (1 - ω))

	Ct[0] = (1 / pBt[0]) ^ (1 - ω - Psi) * CAt[0] + (pBt[0] ^ (ω + Psi) * CBt[0])

	CAt[0] / CBt[0] = (Psi + ω) / (1 - ω - Psi) * pBt[0]

	Iot[0] = (1 / pBt[0]) ^ (1 - ω - Psi) * IoAt[0] + (pBt[0] ^ (ω + Psi) * IoBt[0])

	IoAt[0] / IoBt[0] = (Psi + ω) / (1 - ω - Psi) * pBt[0]

	CAtot[0] = (1 - μ) * CAt[0] + (μ * CrAt[0])

	IAtot[0] = (1 - μ) * IoAt[0]

	CBtot[0] = (1 - μ) * CBt[0] + (μ * CrBt[0])

	IBtot[0] = (1 - μ) * IoBt[0]

	Crt[0] = (1 / pBt[0]) ^ (1 - ω - Psi) * CrAt[0] + (pBt[0] ^ (ω + Psi) * CrBt[0])

	CrAt[0] / CrBt[0] = (Psi + ω) / (1 - ω - Psi) * pBt[0]

	betta * (lambdat[1] / lambdat[0]) - (piet[1] / (Rt[0] * (1 - taubt[1]) + taubt[1]))

	lambdat[0] = (cont[0] * (Ct[0] - (h * Ct[-1])) ^ (-sigmac) - (betta * h * cont[1] * (Ct[1] - (h * Ct[0])) ^ (-sigmac))) / (1 + tauct[0])

	Qt[0] = betta * (lambdat[1] / lambdat[0]) * ((1 - δ) * Qt[1] + (rt[1] * (1 - taukt[1])) + (taukt[1] * δ))

	1 = Qt[0] * (1 - St[0] - (It[0] / It[-1] * S1t[0])) + (betta * (lambdat[1] / lambdat[0]) * Qt[1] * (It[1] / It[0]) ^ 2 * S1t[1])

	lambdat[0] = betta * lambdat[1] * (RECBt[0] / piet[1]) * exp(-Psi2 * (ddt[0] - dds) / Yt[0])

	lambdart[0] = (cont[0] * (Crt[0] - (h * Crt[-1])) ^ (-sigmac) - (betta * h * cont[1] * (Crt[1] - (h * Crt[0])) ^ (-sigmac))) / (1 + tauct[0])

	Crt[0] = (nprt[0] * wpt[0] * (1 - taut[0]) + (ngrt[0] * wgt[0] * (1 - taut[0])) + ((1 - nprt[0] - ngrt[0]) * kappaB)) / (1 + tauct[0])

	kt[0] = (1 - δ) * kt[-1] + ((1 - St[0]) * It[0])

	St[0] = tq / 2 * (It[0] / It[-1] - 1) ^ 2

	S1t[0] = tq * (It[0] / It[-1] - 1)

	Ctot[0] = (1 - μ) * Ct[0] + (μ * Crt[0])

	It[0] = (1 - μ) * Iot[0]

	kt[0] = (1 - μ) * kot[0]

	Debt[0] = (1 - μ) * Debtot[0]

	nptot[0] = (1 - μ) * npt[0] + (μ * nprt[0])

	ngtot[0] = (1 - μ) * ngt[0] + (μ * ngrt[0])

	fCt[0] = (1 / pBt[0]) ^ (1 - ω + fPsi) * fCAt[0] + (pBt[0] ^ (ω - fPsi) * fCBt[0])

	fCAt[0] / fCBt[0] = (ω - fPsi) / (1 - ω + fPsi) * pBt[0]

	fIot[0] = (1 / pBt[0]) ^ (1 - ω + fPsi) * fIoAt[0] + (pBt[0] ^ (ω - fPsi) * fIoBt[0])

	fIoAt[0] / fIoBt[0] = (ω - fPsi) / (1 - ω + fPsi) * pBt[0]

	fCAtot[0] = (1 - fmu) * fCAt[0] + (fmu * fCrAt[0])

	fIAtot[0] = (1 - fmu) * fIoAt[0]

	fCBtot[0] = (1 - fmu) * fCBt[0] + (fmu * fCrBt[0])

	fIBtot[0] = (1 - fmu) * fIoBt[0]

	fCrt[0] = (1 / pBt[0]) ^ (1 - ω + fPsi) * fCrAt[0] + (pBt[0] ^ (ω - fPsi) * fCrBt[0])

	fCrAt[0] / fCrBt[0] = (ω - fPsi) / (1 - ω + fPsi) * pBt[0]

	fbetta * (flambdat[1] / flambdat[0]) - (fpiet[1] / (fRt[0] * (1 - ftaubt[1]) + ftaubt[1]))

	flambdat[0] = (fcont[0] * (fCt[0] - (fh * fCt[-1])) ^ (-fsigmac) - (fbetta * fh * fcont[1] * (fCt[1] - (fh * fCt[0])) ^ (-fsigmac))) / (1 + ftauct[0])

	fQt[0] = fbetta * (flambdat[1] / flambdat[0]) * ((1 - fdelta) * fQt[1] + (frt[1] * (1 - ftaukt[1])) + (ftaukt[1] * fdelta))

	1 = fQt[0] * (1 - fSt[0] - (fIt[0] / fIt[-1] * fS1t[0])) + (fbetta * (flambdat[1] / flambdat[0]) * fQt[1] * (fIt[1] / fIt[0]) ^ 2 * fS1t[1])

	flambdat[0] = fbetta * flambdat[1] * (RECBt[0] / fpiet[1]) * exp(fPsi2 * ω / (1 - ω) * (ddt[0] / pBt[0] - (dds / pBs)) / fYt[0])

	flambdart[0] = (fcont[0] * (fCrt[0] - (fh * fCrt[-1])) ^ (-fsigmac) - (fbetta * fh * fcont[1] * (fCrt[1] - (fh * fCrt[0])) ^ (-fsigmac))) / (1 + ftauct[0])

	fCrt[0] = (fnprt[0] * fwpt[0] * (1 - ftaut[0]) + (fngrt[0] * fwgt[0] * (1 - ftaut[0])) + ((1 - fnprt[0] - fngrt[0]) * fkappaB)) / (1 + ftauct[0])

	fkt[0] = (1 - fdelta) * fkt[-1] + ((1 - fSt[0]) * fIt[0])

	fSt[0] = ftq / 2 * (fIt[0] / fIt[-1] - 1) ^ 2

	fS1t[0] = ftq * (fIt[0] / fIt[-1] - 1)

	fCtot[0] = (1 - fmu) * fCt[0] + (fmu * fCrt[0])

	fIt[0] = (1 - fmu) * fIot[0]

	fkt[0] = (1 - fmu) * fkot[0]

	fDebt[0] = (1 - fmu) * fDebtot[0]

	fnptot[0] = (1 - fmu) * fnpt[0] + (fmu * fnprt[0])

	fngtot[0] = (1 - fmu) * fngt[0] + (fmu * fngrt[0])

	Ytot[0] = Yt[0] + ggt[0]

	Yt[0] = Cgt[0] + CAtot[0] + IAtot[0] + Igt[0] + ((1 - ω) / ω * (fCAtot[0] + fIAtot[0]))

	Yt[0] * Dt[0] = At[0] * kt[-1] ^ alphaa * kgt[-1] ^ η * nptot[0] ^ (1 - alphaa)

	rt[0] = mct[0] * alphaa * Yt[0] / kt[-1]

	xt[0] = mct[0] * (1 - alphaa) * Yt[0] / nptot[0]

	q1t[0] - (lambdat[0] * Yt[0] * mct[0]) - (ϕ * betta * pieAt[1] ^ epsi * q1t[1])

	q2t[0] - (lambdat[0] * Yt[0] * pBt[0] ^ (-(1 - ω - Psi))) - (ϕ * betta * pieAt[1] ^ (epsi - 1) * q2t[1])

	ptildt[0] - (markup * q1t[0] / q2t[0])

	1 - (ϕ * pies ^ (gamma2 * (1 - epsi)) * piet[-1] ^ (gamma1 * (1 - epsi)) * pieAt[0] ^ (epsi - 1)) - ((1 - ϕ) * ptildt[0] ^ (1 - epsi))

	Dt[0] - ((1 - ϕ) * ptildt[0] ^ (-epsi)) - (ϕ * pieAt[0] ^ epsi * pies ^ (-epsi * gamma2) * pieAt[-1] ^ (-epsi * gamma1) * Dt[-1])

	piet[0] = pieAt[0] * (pBt[0] / pBt[-1]) ^ (1 - ω - Psi)

	fYtot[0] = fYt[0] + fggt[0]

	fYt[0] = fCgt[0] + fCBtot[0] + fIBtot[0] + fIgt[0] + (ω / (1 - ω) * (CBtot[0] + IBtot[0]))

	fYt[0] * fDt[0] = fAt[0] * fkt[-1] ^ falphaa * fkgt[-1] ^ feta * fnptot[0] ^ (1 - falphaa)

	frt[0] = fmct[0] * falphaa * fYt[0] / fkt[-1]

	fxt[0] = fmct[0] * (1 - falphaa) * fYt[0] / fnptot[0]

	fq1t[0] - (flambdat[0] * fYt[0] * fmct[0]) - (fphi * fbetta * pieBt[1] ^ fepsi * fq1t[1])

	fq2t[0] - (flambdat[0] * fYt[0] * pBt[0] ^ (ω - fPsi)) - (fphi * fbetta * pieBt[1] ^ (fepsi - 1) * fq2t[1])

	fptilfdt[0] - (fmarkup * fq1t[0] / fq2t[0])

	1 - (fphi * fpies ^ (fgamma2 * (1 - fepsi)) * fpiet[-1] ^ (fgamma1 * (1 - fepsi)) * pieBt[0] ^ (fepsi - 1)) - ((1 - fphi) * fptilfdt[0] ^ (1 - fepsi))

	fDt[0] - ((1 - fphi) * fptilfdt[0] ^ (-fepsi)) - (fphi * pieBt[0] ^ fepsi * fpies ^ (-fepsi * fgamma2) * pieBt[-1] ^ (-fepsi * fgamma1) * fDt[-1])

	fpiet[0] = pieBt[0] * (pBt[-1] / pBt[0]) ^ (ω - fPsi)

	qpt[0] = Mpt[0] / vpt[0]

	qgt[0] = Mgt[0] / vgt[0]

	ppt[0] = Mpt[0] / Utildt[0]

	pgt[0] = Mgt[0] / Utildt[0]

	Mpt[0] = kappaep * Utildt[0] ^ varphip * vpt[0] ^ (1 - varphip)

	Mgt[0] = kappaeg * Utildt[0] ^ varphig * vgt[0] ^ (1 - varphig)

	npt[0] = (1 - sp) * npt[-1] + (ppt[0] * (1 - ((1 - sp) * npt[-1]) - ((1 - sg) * ngt[-1])))

	ngt[0] = (1 - sg) * ngt[-1] + (pgt[0] * (1 - ((1 - sp) * npt[-1]) - ((1 - sg) * ngt[-1])))

	nprt[0] = (1 - sp) * nprt[-1] + (ppt[0] * (1 - ((1 - sp) * nprt[-1]) - ((1 - sg) * ngrt[-1])))

	ngrt[0] = (1 - sg) * ngrt[-1] + (pgt[0] * (1 - ((1 - sp) * nprt[-1]) - ((1 - sg) * ngrt[-1])))

	utot[0] = 1 - nptot[0] - ngtot[0]

	ntot[0] = nptot[0] + ngtot[0]

	Utildt[0] = 1 - ((1 - sp) * nptot[-1]) - ((1 - sg) * ngtot[-1])

	nptot[0] * wpt[0] = (1 - sp) * ((1 - phiw) * wopt[0] + (phiw * (piet[-1] ^ gammaw / piet[0]) * wpt[-1])) * nptot[-1] + (Mpt[0] * ((1 - phiwn) * wopt[0] + (phiwn * (piet[-1] ^ gammaw / piet[0]) * wpt[-1])))

	A1t[0] = Jt[0] + (betta * (lambdat[1] / lambdat[0]) * phiw * (1 - sp) * A1t[1])

	A2t[0] = xt[0] + (betta * (lambdat[1] / lambdat[0]) * phiw * (1 - sp) * A2t[1])

	A3t[0] = 1 + (betta * (lambdat[1] / lambdat[0]) * (1 - sp) * phiw * A3t[1])

	A4t[0] = 1 - taut[0] + (betta * (lambdat[1] / lambdat[0]) * (1 - sp) * phiw * (pies ^ gammaw / piet[1]) * A4t[1])

	A5t[0] = 1 + (betta * (lambdart[1] / lambdart[0]) * (1 - sp) * phiw * A5t[1])

	A6t[0] = 1 - taut[0] + (betta * (lambdart[1] / lambdart[0]) * (1 - sp) * phiw * (pies ^ gammaw / piet[1]) * A6t[1])

	A7t[0] = 1 + tausct[0] + (betta * (lambdat[1] / lambdat[0]) * phiw * (1 - sp) * (pies ^ gammaw / piet[1]) * A7t[1])

	Wptot[0] = xoui / (1 - xoui) * (((1 - μ) * A4t[0] + (μ * A6t[0])) / A7t[0]) * Jt[0]

	Jt[0] = A2t[0] - (A7t[0] * wopt[0]) + (A1t[1] * (1 - sp) * (1 - phiw) * betta * (lambdat[1] / lambdat[0]))

	Jot[0] = A2t[0] - (A7t[0] * wpt[-1] * piet[0] ^ (-1)) + (A1t[1] * (1 - sp) * (1 - phiw) * betta * (lambdat[1] / lambdat[0]))

	Hauxot[0] = betta * (1 - sp) * (lambdat[1] / lambdat[0]) * ((1 - phiw - ((1 - phiwn) * ppt[1])) * Wpt[1] - (ppt[1] * phiwn * Wpot[1]) - (pgt[1] * Wgt[1]))

	Aauxot[0] = Hauxot[0] + (betta * (1 - sp) * phiw * (lambdat[1] / lambdat[0]) * Aauxot[1])

	Hauxrt[0] = betta * (1 - sp) * (lambdart[1] / lambdart[0]) * ((1 - phiw - ((1 - phiwn) * ppt[1])) * Wprt[1] - (ppt[1] * phiwn * Wprot[1]) - (pgt[1] * Wgrt[1]))

	Aauxrt[0] = Hauxrt[0] + (betta * (1 - sp) * phiw * (lambdart[1] / lambdart[0]) * Aauxrt[1])

	Wpt[0] = A4t[0] * wopt[0] - (A3t[0] * kappaB) + Aauxot[0]

	Wgt[0] = wgt[0] * (1 - taut[0]) - kappaB + (betta * (lambdat[1] / lambdat[0]) * ((1 - sg) * (1 - pgt[1]) * Wgt[1] - ((1 - sg) * ppt[1] * (1 - phiwn) * Wpt[1]) - ((1 - sg) * ppt[1] * phiwn * Wpot[1])))

	Wpot[0] = A4t[0] * wpt[-1] * piet[0] ^ (-1) - (A3t[0] * kappaB) + Aauxot[0]

	Wprt[0] = A6t[0] * wopt[0] - (A5t[0] * kappaB) + Aauxrt[0]

	Wgrt[0] = wgt[0] * (1 - taut[0]) - kappaB + (betta * (lambdart[1] / lambdart[0]) * ((1 - sg) * (1 - pgt[1]) * Wgt[1] - ((1 - sg) * ppt[1] * (1 - phiwn) * Wprt[1]) - ((1 - sg) * ppt[1] * phiwn * Wprot[1])))

	Wprot[0] = A6t[0] * wpt[-1] * piet[0] ^ (-1) - (A5t[0] * kappaB) + Aauxrt[0]

	Wptot[0] = (1 - μ) * Wpt[0] + (μ * Wprt[0])

	kappav / qpt[0] + tc - Vact[0]

	Vact[0] = (1 - phiwn) * Jt[0] + (phiwn * Jot[0])

	fqpt[0] = fMpt[0] / fvpt[0]

	fqgt[0] = fMgt[0] / fvgt[0]

	fppt[0] = fMpt[0] / fUtilfdt[0]

	fpgt[0] = fMgt[0] / fUtilfdt[0]

	fMpt[0] = fkappaep * fUtilfdt[0] ^ fvarphip * fvpt[0] ^ (1 - fvarphip)

	fMgt[0] = fkappaeg * fUtilfdt[0] ^ fvarphig * fvgt[0] ^ (1 - fvarphig)

	fnpt[0] = (1 - fsp) * fnpt[-1] + (fppt[0] * (1 - ((1 - fsp) * fnpt[-1]) - ((1 - fsg) * fngt[-1])))

	fngt[0] = (1 - fsg) * fngt[-1] + (fpgt[0] * (1 - ((1 - fsp) * fnpt[-1]) - ((1 - fsg) * fngt[-1])))

	fnprt[0] = (1 - fsp) * fnprt[-1] + (fppt[0] * (1 - ((1 - fsp) * fnpt[-1]) - ((1 - fsg) * fngt[-1])))

	fngrt[0] = (1 - fsg) * fngrt[-1] + (fpgt[0] * (1 - ((1 - fsp) * fnpt[-1]) - ((1 - fsg) * fngt[-1])))

	futot[0] = 1 - fnptot[0] - fngtot[0]

	fntot[0] = fnptot[0] + fngtot[0]

	fUtilfdt[0] = 1 - ((1 - fsp) * fnptot[-1]) - ((1 - fsg) * fngtot[-1])

	fnptot[0] * fwpt[0] = (1 - fsp) * ((1 - fphiw) * fwopt[0] + (fphiw * (fpiet[-1] ^ fgammaw / fpiet[0]) * fwpt[-1])) * fnptot[-1] + (fMpt[0] * ((1 - fphiwn) * fwopt[0] + (fphiwn * (fpiet[-1] ^ fgammaw / fpiet[0]) * fwpt[-1])))

	fA1t[0] = fJt[0] + (fbetta * (flambdat[1] / flambdat[0]) * fphiw * (1 - fsp) * fA1t[1])

	fA2t[0] = fxt[0] + (fbetta * (flambdat[1] / flambdat[0]) * fphiw * (1 - fsp) * fA2t[1])

	fA3t[0] = 1 + (fbetta * (flambdat[1] / flambdat[0]) * (1 - fsp) * fphiw * fA3t[1])

	fA4t[0] = 1 - ftaut[0] + (fbetta * (flambdat[1] / flambdat[0]) * (1 - fsp) * fphiw * (fpies ^ fgammaw / fpiet[1]) * fA4t[1])

	fA5t[0] = 1 + (fbetta * (flambdart[1] / flambdart[0]) * (1 - fsp) * fphiw * fA5t[1])

	fA6t[0] = 1 - ftaut[0] + (fbetta * (flambdart[1] / flambdart[0]) * (1 - fsp) * fphiw * (fpies ^ fgammaw / fpiet[1]) * fA6t[1])

	fA7t[0] = 1 + ftausct[0] + (fbetta * (flambdat[1] / flambdat[0]) * fphiw * (1 - fsp) * (fpies ^ fgammaw / fpiet[1]) * fA7t[1])

	fWptot[0] = fxoui / (1 - fxoui) * (((1 - fmu) * fA4t[0] + (fmu * fA6t[0])) / fA7t[0]) * fJt[0]

	fJt[0] = fA2t[0] - (fA7t[0] * fwopt[0]) + (fA1t[1] * (1 - fsp) * (1 - fphiw) * fbetta * (flambdat[1] / flambdat[0]))

	fJot[0] = fA2t[0] - (fA7t[0] * fwpt[-1] * fpiet[0] ^ (-1)) + (fA1t[1] * (1 - fsp) * (1 - fphiw) * fbetta * (flambdat[1] / flambdat[0]))

	fHauxot[0] = fbetta * (1 - fsp) * (flambdat[1] / flambdat[0]) * ((1 - fphiw - ((1 - fphiwn) * fppt[1])) * fWpt[1] - (fppt[1] * fphiwn * fWpot[1]) - (fpgt[1] * fWgt[1]))

	fAauxot[0] = fHauxot[0] + (fbetta * (1 - fsp) * fphiw * (flambdat[1] / flambdat[0]) * fAauxot[1])

	fHauxrt[0] = fbetta * (1 - fsp) * (flambdart[1] / flambdart[0]) * ((1 - fphiw - ((1 - fphiwn) * fppt[1])) * fWprt[1] - (fppt[1] * fphiwn * fWprot[1]) - (fpgt[1] * fWgrt[1]))

	fAauxrt[0] = fHauxrt[0] + (fbetta * (1 - fsp) * fphiw * (flambdart[1] / flambdart[0]) * fAauxrt[1])

	fWpt[0] = fA4t[0] * fwopt[0] - (fA3t[0] * fkappaB) + fAauxot[0]

	fWgt[0] = fwgt[0] * (1 - ftaut[0]) - fkappaB + (fbetta * (flambdat[1] / flambdat[0]) * ((1 - fsg) * (1 - fpgt[1]) * fWgt[1] - ((1 - fsg) * fppt[1] * (1 - fphiwn) * fWpt[1]) - ((1 - fsg) * fppt[1] * fphiwn * fWpot[1])))

	fWpot[0] = fA4t[0] * fwpt[-1] * fpiet[0] ^ (-1) - (fA3t[0] * fkappaB) + fAauxot[0]

	fWprt[0] = fA6t[0] * fwopt[0] - (fA5t[0] * fkappaB) + fAauxrt[0]

	fWgrt[0] = fwgt[0] * (1 - ftaut[0]) - fkappaB + (fbetta * (flambdart[1] / flambdart[0]) * ((1 - fsg) * (1 - fpgt[1]) * fWgt[1] - ((1 - fsg) * fppt[1] * (1 - fphiwn) * fWprt[1]) - ((1 - fsg) * fppt[1] * fphiwn * fWprot[1])))

	fWprot[0] = fA6t[0] * fwpt[-1] * fpiet[0] ^ (-1) - (fA5t[0] * fkappaB) + fAauxrt[0]

	fWptot[0] = (1 - fmu) * fWpt[0] + (fmu * fWprt[0])

	fkappav / fqpt[0] + ftc - fVact[0]

	fVact[0] = (1 - fphiwn) * fJt[0] + (fphiwn * fJot[0])

	Tt[0] + (taut[0] * (wpt[0] * nptot[0] + (wgt[0] * ngtot[0]))) + (tauct[0] * Ctot[0]) + (tausct[0] * (wpt[0] * nptot[0] + (wgt[0] * ngtot[0]))) + (taukt[0] * (rt[0] - δ) * kt[-1]) + Debt[0] + (taubt[0] * ((Rt[-1] - 1) / piet[0]) * Debt[-1]) = Rt[-1] / piet[0] * Debt[-1] + (utot[0] * kappaB) + (Gt[0] * pBt[0] ^ (-(1 - ω - Psi))) + Sub[0]

	Gt[0] = Cgt[0] + Igt[0] + ggt[0]

	ggt[0] = pBt[0] ^ (1 - ω - Psi) * ((1 + tausct[0]) * wgt[0] * ngtot[0])

	taut[0] - taus = rhotw * (taut[-1] - taus) + (ξ_bw * log(Debt[-1] / Debts)) + (ξ_yw * log(Ytot[-1] / Ytots)) + (ψ_w * (std_epsitw * epsitw[x])) + ((1 - ψ_w) * (std_epsitw * epsitw[x-1]))

	tauct[0] - taucs = rhoc * (tauct[-1] - taucs) + (ξ_bc * log(Debt[-1] / Debts)) + (ξ_yc * log(Ytot[-1] / Ytots)) + (ψ_c * (std_epsic * epsic[x])) + ((1 - ψ_c) * (std_epsic * epsic[x-1]))

	tausct[0] - tauscs = rhosc * (tausct[-1] - tauscs) + (ξ_bsc * log(Debt[-1] / Debts)) + (ξ_ysc * log(Ytot[-1] / Ytots)) + (ψ_sc * (std_epsisc * epsisc[x])) + ((1 - ψ_sc) * (std_epsisc * epsisc[x-1]))

	wgt[0] - wgs = rhow * (wgt[-1] - wgs) + (ξ_pubw * log(Debt[-1] / Debt[0])) + (ξ_ypubw * log(Ytot[-1] / Ytots)) + (ψ_pubw * (std_epsiwg * epsiwg[x])) + ((1 - ψ_pubw) * (std_epsiwg * epsiwg[x-1]))

	(Tt[0] - Tt[ss]) / Ytots = rhot * (Tt[-1] - Tt[ss]) / Ytots + (ξ_b * log(Debt[-1] / Debts)) + (ξ_y * log(Ytot[-1] / Ytots))

	log(Cgt[0] / Cgs) = rhoG * log(Cgt[-1] / Cgs) - (ξ_bg * log(Debt[-1] / Debts)) - (ξ_ycg * log(Ytot[-1] / Ytots)) + (ψ_cg * epsiG_agg[0]) + ((1 - ψ_cg) * epsiG_agg[-1])

	log(Igt[0] / Igs) = rhoIg * log(Igt[-1] / Igs) - (ξ_big * log(Debt[-1] / Debts)) - (ξ_yig * log(Ytot[-1] / Ytots)) + (ψ_ig * (std_epsiIg * epsiIg[x])) + ((1 - ψ_ig) * (std_epsiIg * epsiIg[x-1]))

	log(ngt[0] / ngs) = rhon * log(ngt[-1] / ngs) - (ξ_bn * log(Debt[-1] / Debts)) - (ξ_yn * log(Ytot[-1] / Ytots)) + (ψ_n * (std_epsing * epsing[x])) + ((1 - ψ_n) * (std_epsing * epsing[x-1]))

	taukt[0] - tauks = rhok * (taukt[-1] - tauks) + ((1 - rhok) * ξ_bk * (Debt[-1] / Ytot[-1] * pBt[-1] ^ (1 - ω - Psi) - omegad)) + (std_epsik * epsik[x])

	taubt[0] - taubs = rhob * (taubt[-1] - taubs) + ((1 - rhob) * ξ_bb * (Debt[-1] / Ytot[-1] * pBt[-1] ^ (1 - ω - Psi) - omegad)) + (std_epsib * epsib[x])

	Sub[0] / Subs = (Sub[-1] / Subs) ^ rhos * (Debt[-1] / (omegad * Ytot[-1]) * pBt[-1] ^ (1 - ω - Psi)) ^ ((1 - rhos) * ξ_sub)

	kgt[0] = (1 - deltag) * kgt[-1] + Igt[0]

	fTt[0] + (ftaut[0] * (fwpt[0] * fnptot[0] + (fwgt[0] * fngtot[0]))) + (ftauct[0] * fCtot[0]) + (ftausct[0] * (fwpt[0] * fnptot[0] + (fwgt[0] * fngtot[0]))) + (ftaukt[0] * (frt[0] - fdelta) * fkt[-1]) + fDebt[0] + (ftaubt[0] * ((fRt[-1] - 1) / fpiet[0]) * fDebt[-1]) = fRt[-1] / fpiet[0] * fDebt[-1] + (futot[0] * fkappaB) + (fGt[0] * pBt[0] ^ (ω - fPsi)) + fSub[0]

	fGt[0] = fCgt[0] + fIgt[0] + fggt[0]

	fggt[0] = pBt[0] ^ (-ω + fPsi) * ((1 + ftausct[0]) * fwgt[0] * fngtot[0])

	ftaut[0] - ftaus = frhotw * (ftaut[-1] - ftaus) + ((1 - frhotw) * fxi_bw * (fDebt[-1] / fYtot[-1] * (1 / pBt[0]) ^ (ω - fPsi) - fomegad)) + (std_fepsitw * fepsitw[x])

	ftaukt[0] - ftauks = frhok * (ftaukt[-1] - ftauks) + ((1 - frhok) * fxi_bk * (fDebt[-1] / fYtot[-1] * (1 / pBt[0]) ^ (ω - fPsi) - fomegad)) + (std_fepsik * fepsik[x])

	ftausct[0] - ftauscs = frhosc * (ftausct[-1] - ftauscs) + ((1 - frhosc) * fxi_bsc * (fDebt[-1] / fYtot[-1] * (1 / pBt[0]) ^ (ω - fPsi) - fomegad)) + (std_fepsisc * fepsisc[x])

	ftauct[0] - ftaucs = frhoc * (ftauct[-1] - ftaucs) + ((1 - frhoc) * fxi_bc * (fDebt[-1] / fYtot[-1] * (1 / pBt[0]) ^ (ω - fPsi) - fomegad)) + (std_fepsic * fepsic[x])

	ftaubt[0] - ftaubs = frhob * (ftaubt[-1] - ftaubs) + ((1 - frhob) * fxi_bb * (fDebt[-1] / fYtot[-1] * (1 / pBt[0]) ^ (ω - fPsi) - fomegad)) + (std_fepsib * fepsib[x])

	fTt[0] - fTs = frhot * (fTt[-1] - fTs) + ((1 - frhot) * ξ_b * (fDebt[-1] / fYtot[-1] * (1 / pBt[0]) ^ (ω - fPsi) - fomegad))

	fSub[0] / fSubs = (fSub[-1] / fSubs) ^ frhos

	fngt[0] / fngs = (fngt[-1] / fngs) ^ frhon * (fnpt[-1] / fnps) ^ ((1 - frhon) * frhocyc) * exp(std_fepsing * fepsing[x])

	fwgt[0] = fwgs * (fwgt[-1] / fwgs) ^ frhow * exp(std_fepsiwg * fepsiwg[x])

	log(fCgt[0] / fCgs) = frhoG * log(fCgt[-1] / fCgs) - (fxi_bg * log(fDebt[-1] / fDebts)) - (ξ_ycg * log(Ytot[-1] / Ytots)) + (ψ_cg * epsiG_agg[0]) + ((1 - ψ_cg) * epsiG_agg[-1])

	fIgt[0] / fIgs - ((fIgt[-1] / fIgs) ^ frhoIg * exp(std_fepsiIg * fepsiIg[x]))

	fkgt[0] = (1 - fdeltag) * fkgt[-1] + fIgt[0]

	ddt[0] = RECBt[-1] * exp(-Psi2 * (ddt[-1] - dds) / Yt[-1]) / pieAt[0] * ddt[-1] + ((1 - ω) / ω * (fCAtot[0] + fIAtot[0])) - (pBt[0] * (CBtot[0] + IBtot[0]))

	pBt[0] * fddt[0] = -ω / (1 - ω) * ddt[0]

	pBt[0] = pieBt[0] / pieAt[0] * pBt[-1]

	cpiinf[0] = piet[0]

	fcpiinf[0] = fpiet[0]

	PrimDef[0] = Debt[0] - (Rt[-1] / piet[0] * Debt[-1])

	Export[0] = (1 - ω) / ω * (fCAtot[0] + fIAtot[0])

	Import[0] = CBtot[0] + IBtot[0]

	UnitLabCost[0] = (1 + tausct[0]) * wpt[0] * nptot[0] / Yt[0]

	DebttoGDP[0] = pBt[0] ^ (1 - ω - Psi) * Debt[0] / (4 * Ytot[0])

	PrimDefrat[0] = pBt[0] ^ (1 - ω - Psi) * PrimDef[0] / Ytot[0]

	PurchtoGDO[0] = Cgt[0] / Ytot[0]

	Deficit[0] = (Rt[-1] - 1) * DebttoGDP[0] + PrimDefrat[0]

	RealInt[0] = Rt[0] / piet[0]

	Rev_t[0] = Tt[0] + (taut[0] * (wpt[0] * nptot[0] + (wgt[0] * ngtot[0]))) + (tauct[0] * Ctot[0]) + (tausct[0] * (wpt[0] * nptot[0] + (wgt[0] * ngtot[0]))) + (taukt[0] * (rt[0] - δ) * kt[-1])

	Exp_t[0] = utot[0] * kappaB + (Gt[0] * pBt[0] ^ (-(1 - ω - Psi))) + Sub[0]

	Rev_GDP_t[0] = pBt[0] ^ (1 - ω - Psi) * Rev_t[0] / Ytot[0]

	Exp_GDP_t[0] = pBt[0] ^ (1 - ω - Psi) * Exp_t[0] / Ytot[0]

	fPrimDef[0] = fDebt[0] - (fRt[-1] / fpiet[0] * fDebt[-1])

	fImport[0] = fCAtot[0] + fIAtot[0]

	fExport[0] = ω / (1 - ω) * (CBtot[0] + IBtot[0])

	fUnitLabCost[0] = (1 + ftausct[0]) * fwpt[0] * fnptot[0] / fYt[0]

	fDebttoGDP[0] = (1 / pBt[0]) ^ (ω - fPsi) * fDebt[0] / (4 * fYtot[0])

	fDeficit[0] = ((fRt[-1] - 1) * fDebt[-1] + fPrimDef[0]) / fYtot[0]

	fPrimDefrat[0] = (1 / pBt[0]) ^ (ω - fPsi) * fPrimDef[0] / fYtot[0]

	fPurchtoGDO[0] = fCgt[0] / fYtot[0]

	cont[0] / cons - ((cont[-1] / cons) ^ rhocon * exp(std_epsiconsum * epsiconsum[x]))

	At[0] = rhoA * At[-1] + ((1 - rhoA) * As) + (std_epsiA * epsiA[x])

	fcont[0] / fcons - ((fcont[-1] / fcons) ^ frhocon * exp(std_fepsiconsum * fepsiconsum[x]))

	fAt[0] / fAs - ((fAt[-1] / fAs) ^ frhoA * exp(std_fepsiA * fepsiA[x]))
end


@parameters ESREA_FIMOD12 begin
	cofintintb1 = 0.87 ^ 3

	cofintinf0 = (1 - 0.87 ^ 3) * 1.93 / 4

	cofintinfb1 = (1 - 0.87 ^ 3) * 1.93 / 4

	cofintinfb2 = (1 - 0.87 ^ 3) * 1.93 / 4

	cofintinfb3 = (1 - 0.87 ^ 3) * 1.93 / 4

	cofintout = (1 - 0.87 ^ 3) * 0.28

	rhoA = 0.9

	rhocon = 0.99

	rhotw = 0.826

	ξ_bw = -0.005

	ξ_yw = 0.073

	ψ_w = 0.605

	rhoc = 0.921

	ξ_bc = 0

	ξ_yc = 0

	ψ_c = 0.561

	rhosc = 0.925

	ξ_bsc = -0.007

	ξ_ysc = -0.006

	ψ_sc = 0.681

	rhoG = 0.822

	ξ_bg = 0.097

	ξ_ycg = 0.167

	ψ_cg = 0.777

	rhoIg = 0.783

	ξ_big = 0.219

	ξ_yig = 0.199

	ψ_ig = 0.786

	rhon = 0.951

	ξ_bn = 0

	ξ_yn = 0

	ψ_n = 0.519

	rhot = 0.533

	ξ_b = 0.163

	ξ_y = 0.188

	rhow = 0.897

	ξ_pubw = 0

	ξ_ypubw = 0

	ψ_pubw = 0.749

	rhok = 0

	ξ_bk = 0

	rhob = 0

	ξ_bb = 0

	rhos = 0

	ξ_sub = 0

	rhocyc = 0

	ϕ = 0.9

	epsi = 4

	markup = epsi / (epsi - 1)

	gamma1 = 0

	gamma2 = 0

	phiw = 0.83

	phiwn = 0.83

	gammaw = 0

	Psi2 = 0.001

	fPsi2 = Psi2

	betta = 0.9985

	sigmac = 1

	h = 0.494

	μ = 0.283

	cons = 1

	δ = 0.0150

	deltag = 0.0150

	alphaa = 0.3300

	η = 0.0729

	varphip = 0.5

	varphig = 0.3

	rrs = 0.60

	sp = 0.04

	sg = sp / 2

	xoui = .6

	ω_tc = 0.55

	tq = 4.9396

	frhoG = rhoG

	frhoA = rhoA

	frhot = rhot

	frhos = rhos

	fxi_bk = ξ_bk

	fxi_bc = ξ_bc

	fxi_bsc = ξ_bsc

	fxi_bb = ξ_bb

	fxi_bw = 0

	fxi_bg = ξ_bg

	frhon = rhon

	frhow = rhow

	frhocyc = rhocyc

	frhoIg = rhoIg

	frhok = rhok

	frhosc = rhosc

	frhoc = rhoc

	frhob = rhob

	frhotw = rhotw

	fphi = ϕ

	fepsi = epsi

	fmarkup = fepsi / (fepsi - 1)

	fgamma1 = gamma1

	fgamma2 = gamma2

	fphiw = 0.83

	fphiwn = 0.83

	fgammaw = gammaw

	fbetta = betta

	fsigmac = sigmac

	fh = 0.6

	fmu = 0.4

	fcons = cons

	frhocon = rhocon

	fdelta = δ

	fdeltag = deltag

	falphaa = alphaa

	feta = 0.1029

	fvarphip = varphip

	fvarphig = varphig

	frrs = 0.59

	fsp = sp

	fsg = fsp / 2

	fxoui = 0.5

	ω_ftc = 0.55

	ftq = 4.9480

	ω = 0.1

	pieAs = 1

	pies = pieAs

	Ytots = 1

	ω_imp = 0.135

	omegaCg = 0.112

	omegai = 0.017

	omegaNg = 0.064

	omegag = omegaNg + omegaCg + omegai

	omegad = 4 * 0.600

	omegasub = 0.180

	fracpub = 0.113

	utots = 0.082

	ntots = 1 - utots

	ngtots = fracpub * ntots

	nptots = ntots - ngtots

	taucs = 0.183

	tauscs = 0.167

	taus = 0.304

	tauks = 0.214

	taubs = 0 * (taus - 0.0337)

	qps = 0.7

	qgs = 0.8

	pieBs = pieAs

	fpies = pieBs

	fYtots = 0.895

	fomegaCg = 0.102

	fomegai = 0.028

	fomegaNg = 0.087

	fomegag = fomegaNg + fomegaCg + fomegai

	fomegad = 4 * 0.6000

	fomegasub = 0.183

	ffracpub = 0.204

	futots = 0.095

	fntots = 1 - futots

	fngtots = ffracpub * fntots

	fnptots = fntots - fngtots

	ftaucs = 0.196

	ftauscs = 0.246

	ftaus = 0.277

	ftauks = 0.316

	ftaubs = 0 * 0.3220

	fqps = qps

	fqgs = qgs

	dds = 0

	pBs = 1

	Igs = omegai * Ytots

	Gs = omegag * Ytots

	fGs = fomegag * fYtots

	fIgs = fomegai * fYtots

	Cgs = omegaCg * Ytots

	fCgs = fomegaCg * fYtots

	Subs = omegasub * Ytots

	fSubs = fomegasub * fYtots

	Ys = Ytots - Gs + Igs + Cgs

	fYs = fYtots - fGs + fIgs + fCgs

	ggs = Gs - Cgs - Igs

	fggs = fGs - fCgs - fIgs

	wgs = ggs / ((1 + tauscs) * ngtots)

	fwgs = fggs / ((1 + ftauscs) * fngtots)

	fdds = -ω / (1 - ω) * dds

	cpiinfs = pies

	Utilds = 1 - ((1 - sp) * nptots) - ((1 - sg) * ngtots)

	Rs = (pies / betta - taubs) / (1 - taubs)

	rs = ((Rs * (1 - taubs) + taubs) / pies - 1 + (δ * (1 - tauks))) / (1 - tauks)

	ptilds = ((1 - (ϕ * pieAs ^ ((1 - epsi) * (gamma1 + gamma2 - 1)))) / (1 - ϕ)) ^ (1 / (1 - epsi))

	Ds = (1 - ϕ) * ptilds ^ (-epsi) / (1 - (ϕ * pies ^ (epsi * (1 - gamma1 - gamma2))))

	mcs = ptilds * (1 - (ϕ * betta * pies ^ (epsi * (1 - gamma1 - gamma2)))) / (markup * (1 - (ϕ * betta * pies ^ ((1 - epsi) * (gamma1 + gamma2 - 1)))))

	RECBs = (Rs * (1 - taubs) + taubs) * exp(Psi2 * (dds - dds) / Ys)

	vps = sp * nptots / qps

	kappaep = vps * qps / (Utilds ^ varphip * vps ^ (1 - varphip))

	Mps = kappaep * Utilds ^ varphip * vps ^ (1 - varphip)

	vgs = sg * ngtots / qgs

	kappaeg = vgs * qgs / (Utilds ^ varphig * vgs ^ (1 - varphig))

	Mgs = kappaeg * Utilds ^ varphig * vgs ^ (1 - varphig)

	pps = Mps / Utilds

	pgs = Mgs / Utilds

	nprs = Mps / sp

	ngs = Mgs / sg

	ngrs = Mgs / sg

	xs = (1 - alphaa) * mcs * Ys / nptots

	ks = alphaa * mcs * Ys / rs

	Is = δ * ks

	kgs = Igs / deltag

	As = Ys * Ds / (kgs ^ η * ks ^ alphaa * nptots ^ (1 - alphaa))

	Debts = omegad * Ytots

	A1s = 1 / (1 - (betta * (1 - sp) * phiw))

	A2s = xs / (1 - (betta * (1 - sp) * phiw))

	A3s = 1 / (1 - (betta * (1 - sp) * phiw))

	AA = 1 - (betta * (1 - sp) / (1 - (betta * (1 - sp) * phiw)) * (1 - phiw - pps)) - (betta * (1 - sp) / (1 - (betta * (1 - sp) * phiw)) * pgs * betta * pps * (1 - sg) / (1 - (betta * (1 - sg) * (1 - pgs))))

	BB = A3s * (1 - rrs) + (rrs * (betta * (1 - sp) / (1 - (betta * (1 - sp) * phiw)) * pgs / (1 - (betta * (1 - sg) * (1 - pgs)))))

	CC = betta * (1 - sp) * pgs / ((1 - (betta * (1 - sp) * phiw)) * (1 - (betta * (1 - sg) * (1 - pgs))))

	DD = 1 - (A1s * betta * (1 - sp) * (1 - phiw))

	XX = xoui / (1 - xoui)

	wops = (1 + tauscs) ^ (-1) * (XX * A3s / A1s * AA / DD * A2s + ((1 + tauscs) * CC * wgs)) / (BB + (XX * A3s * AA / DD))

	wps = wops

	Js = (A2s - (A1s * wops * (1 + tauscs))) / (1 - (A1s * (1 - sp) * (1 - phiw) * betta))

	Jos = (A2s - (A1s * wps * (1 + tauscs))) / (1 - (A1s * (1 - sp) * (1 - phiw) * betta))

	Vacs = (1 - phiwn) * Js + (phiwn * Jos)

	tc = ω_tc * wps

	kappav = qps * (Vacs - tc)

	Ctots = Ys - Cgs - Igs - ((1 - (1 / betta)) * dds) - Is

	kappaB = rrs * wops * (1 - taus)

	Crs = (nprs * wps * (1 - taus) + (ngrs * wgs * (1 - taus)) + ((1 - nprs - ngrs) * kappaB)) / (1 + taucs)

	Cs = (Ctots - (μ * Crs)) / (1 - μ)

	fcpiinfs = fpies

	fUtilfds = 1 - ((1 - fsp) * fnptots) - ((1 - fsg) * fngtots)

	fRs = (fpies / fbetta - ftaubs) / (1 - ftaubs)

	frs = ((fRs * (1 - ftaubs) + ftaubs) / fpies - 1 + (fdelta * (1 - ftauks))) / (1 - ftauks)

	fptilfds = ((1 - (fphi * fpies ^ ((1 - fepsi) * (fgamma1 + fgamma2 - 1)))) / (1 - fphi)) ^ (1 / (1 - fepsi))

	fDs = (1 - fphi) * fptilfds ^ (-fepsi) / (1 - (fphi * fpies ^ (fepsi * (1 - fgamma1 - fgamma2))))

	fmcs = fptilfds * (1 - (fphi * fbetta * fpies ^ (fepsi * (1 - fgamma1 - fgamma2)))) / (fmarkup * (1 - (fphi * fbetta * fpies ^ ((1 - fepsi) * (fgamma1 + fgamma2 - 1)))))

	fvps = fsp * fnptots / fqps

	fkappaep = fvps * fqps / (fUtilfds ^ fvarphip * fvps ^ (1 - fvarphip))

	fMps = fkappaep * fUtilfds ^ fvarphip * fvps ^ (1 - fvarphip)

	fvgs = fsg * fngtots / fqgs

	fkappaeg = fvgs * fqgs / (fUtilfds ^ fvarphig * fvgs ^ (1 - fvarphig))

	fMgs = fkappaeg * fUtilfds ^ fvarphig * fvgs ^ (1 - fvarphig)

	fpps = fMps / fUtilfds

	fpgs = fMgs / fUtilfds

	fnps = fMps / fsp

	fngs = fMgs / fsg

	fxs = (1 - falphaa) * fmcs * fYs / fnptots

	fks = falphaa * fmcs * fYs / frs

	fIs = fdelta * fks

	fkgs = fIgs / fdeltag

	fAs = fYs * fDs / (fkgs ^ feta * fks ^ falphaa * fnptots ^ (1 - falphaa))

	fDebts = fomegad * fYtots

	fA1s = 1 / (1 - (fbetta * (1 - fsp) * fphiw * fpies ^ (fgammaw - 1)))

	fA2s = fxs / (1 - (fbetta * (1 - fsp) * fphiw))

	fA3s = 1 / (1 - (fbetta * (1 - fsp) * fphiw))

	fAA = 1 - (fA3s * fbetta * (1 - fsp) * (1 - fphiw - (fpps * 1))) - (fA3s * fbetta * (1 - fsp) * fpgs * fbetta * fpps * (1 - fsg) / (1 - (fbetta * (1 - fsg) * (1 - fpgs))))

	fBB = fA3s * (1 - frrs + (frrs * (fbetta * fpgs * (1 - fsp) / (1 - (fbetta * (1 - fsg) * (1 - fpgs))))))

	fCC = fA3s * (fbetta * fpgs * (1 - fsp) / (1 - (fbetta * (1 - fsg) * (1 - fpgs))))

	fDD = 1 - (fA1s * fbetta * (1 - fsp) * (1 - fphiw))

	fXX = fxoui / (1 - fxoui)

	fwops = (1 + ftauscs) ^ (-1) * (fXX * fA3s / fA1s * fAA / fDD * fA2s + ((1 + ftauscs) * fCC * fwgs)) / (fBB + (fXX * fA3s / fA1s * fAA / fDD * fA1s))

	fwps = fwops

	fJs = (fA2s - (fA1s * fwops * (1 + ftauscs))) / (1 - (fA1s * (1 - fsp) * (1 - fphiw) * fbetta))

	fJos = (fA2s - (fA1s * fwps * (1 + ftauscs))) / (1 - (fA1s * (1 - fsp) * (1 - fphiw) * fbetta))

	fVacs = (1 - fphiwn) * fJs + (fphiwn * fJos)

	ftc = ω_ftc * fwps

	fkappav = fqps * (fVacs - ftc)

	fCtots = fYs - fCgs - fIgs - ((1 - (1 / betta)) * fdds) - fIs

	fkappaB = frrs * fwops * (1 - ftaus)

	Aux_Var = ω_imp * Ytots / ((1 - μ) * Cs + (μ * Crs) + Is)

	Psi = 1 - ω - Aux_Var

	AA_tot = (1 - ω - Psi) * (Ys - Cgs - Igs)

	fPsi = ω - (ω / (1 - ω) * AA_tot / (fYs - fCgs - fIgs))

	fTs = fRs / fpies * fDebts + (futots * fkappaB) + (fGs * pBs ^ (ω - fPsi)) + fSubs - (ftaus * (fwps * fnptots + (fwgs * fngtots)) + (ftaucs * fCtots) + (ftauscs * (fwps * fnptots + (fwgs * fngtots))) + (ftauks * (frs - fdelta) * fks) + fDebts + (ftaubs * ((fRs - 1) / fpies) * fDebts))

	coffispol = 1 / (ω * omegaCg + ((1 - ω) * fomegaCg))

	std_epsiA = 0 ^ 0.5

	std_epsing = (0 * (0.01 / (pBs ^ (1 - ω - Psi) * (1 - taus) * (wgs * ngtots) / Ytots)) ^ 2) ^ 0.5

	std_epsik = 0 ^ 0.5

	std_epsisc = (0 * (0.01 / (pBs ^ (1 - ω - Psi) * (wps * nptots + (wgs * ngtots)) / Ytots)) ^ 2) ^ 0.5

	std_epsic = (0 * (0.01 / (pBs ^ (1 - ω - Psi) * Ctots / Ytots)) ^ 2) ^ 0.5

	std_epsiwg = 0 ^ 0.5

	std_epsiIg = (0 * (0.01 / omegai) ^ 2) ^ 0.5

	std_epsiconsum = 0 ^ 0.5

	std_epsib = 0 ^ 0.5

	std_epsitw = (0 * (0.01 / (pBs ^ (1 - ω - Psi) * (wps * nptots + (wgs * ngtots)) / Ytots)) ^ 2) ^ 0.5

	std_fepsiA = 0 ^ 0.5

	std_fepsing = 0 ^ 0.5

	std_fepsik = 0 ^ 0.5

	std_fepsisc = 0 ^ 0.5

	std_fepsic = 0 ^ 0.5

	std_fepsiwg = 0 ^ 0.5

	std_fepsiIg = 0 ^ 0.5

	std_fepsiconsum = 0 ^ 0.5

	std_fepsib = 0 ^ 0.5

	std_fepsitw = 0 ^ 0.5

	std_fiscal_ = 1 ^ 0.5

	0 < utot < 1

	0 < ppt < 1

	0 < qpt < 1

	0 < pgt < 1

	0 < qgt < 1
end
