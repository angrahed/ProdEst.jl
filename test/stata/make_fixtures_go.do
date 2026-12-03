* Reference results for gross-output production functions, in which the intermediate input that
* proxies for productivity is also an input with a coefficient: Stata's prodest (without
* valueadded), acfest (without va) and markupest.
* Run from this directory, after make_panel.jl:  stata-mp -b do make_fixtures_go.do
* Reads ../fixtures/panel.csv. Writes ../fixtures/stata_go.csv (coefficients and criterion values)
* and ../fixtures/stata_go_rows.csv (markups for every seventh row of the panel).
* Requires prodest and markupest (SSC) and acfest (Stata Journal, package st0460).
clear all
set type double
import delimited using "../fixtures/panel.csv", clear asdouble case(preserve)
gen long row = _n
xtset id year

file open fh using "../fixtures/stata_go.csv", write replace
file write fh "spec,kind,name,value" _n

cap program drop dumpb
program dumpb
    args spec
    tempname b
    matrix `b' = e(b)
    local names : colnames `b'
    local k = colsof(`b')
    forvalues j = 1/`k' {
        local nm : word `j' of `names'
        file write fh "`spec',b,`nm'," %21.15e (`b'[1,`j']) _n
    }
end

* markupest leaves the coefficients in variables named _b<input> when asked to.
cap program drop dumpbeta
program dumpbeta
    args spec
    foreach v of varlist _b* {
        local nm = substr("`v'", 3, .)
        file write fh "`spec',b,`nm'," %21.15e (`v'[1]) _n
    }
end

* ------------------------------------------------------------------ prodest, acf
* Output q on labour lg, capital k and materials mg, which are also the proxy. prodest orders the
* coefficients lg, k, mg. Its default optimiser is Nelder-Mead from OLS plus noise.
* Newton-Raphson from that solution follows, for a limited number of iterations: in this panel
* materials respond to a price that the control function leaves out, the moment conditions need
* not have a root, and Newton-Raphson does not settle on its own.
set seed 1
prodest q, free(lg) state(k) proxy(mg) method(lp) acf id(id) t(year) reps(3)
dumpb prodest_nm
matrix b0 = e(b)
prodest q, free(lg) state(k) proxy(mg) method(lp) acf id(id) t(year) reps(3) optimizer(nr) init(b0) maxiter(25)
dumpb prodest
matrix bnr = e(b)

* The price of materials as a second proxy, which is the specification the panel calls for.
* prodest gives the price a coefficient as well.
set seed 1
prodest q, free(lg) state(k) proxy(mg pm) method(lp) acf id(id) t(year) reps(3)
dumpb prodest_price_nm
matrix b1 = e(b)
prodest q, free(lg) state(k) proxy(mg pm) method(lp) acf id(id) t(year) reps(3) optimizer(nr) init(b1) maxiter(100) tolerance(1e-9)
dumpb prodest_price

* prodest's criterion for the first specification, computed here step by step and evaluated at
* the two solutions it reported. The test suite evaluates ProdEst.jl's criterion at the same points.
* prodest fits the cubic in lagged productivity by inverting the cross-product of its raw powers,
* which are close to collinear when productivity has a mean far from zero; kind "crit" follows it.
* Kind "critqr" fits the same cubic by a QR decomposition, and is the more accurate number.
preserve
    keep if !missing(q, lg, k, mg)
    foreach a in k lg mg {
        foreach b in k lg mg {
            if "`a'" <= "`b'" {
                gen double p_`a'`b' = `a'*`b'
                foreach c in k lg mg {
                    if "`b'" <= "`c'" gen double p_`a'`b'`c' = `a'*`b'*`c'
                }
            }
        }
    }
    regress q lg k mg p_*
    predict double phi, xb
    gen double phi_lag = L.phi
    gen double lg_lag = L.lg
    gen double k_lag = L.k
    gen double mg_lag = L.mg
    keep if !missing(phi_lag, lg_lag, k_lag, mg_lag)
    mata:
    real scalar acfcrit(real rowvector b, real scalar qr)
    {
        real matrix X, lX, Z, W, P
        real colvector PHI, LPHI, OMEGA, OL, XI
        PHI = st_data(., "phi")
        LPHI = st_data(., "phi_lag")
        X = st_data(., ("lg", "k", "mg"))
        lX = st_data(., ("lg_lag", "k_lag", "mg_lag"))
        Z = st_data(., ("lg_lag", "k", "mg_lag"))
        W = invsym(cross(Z, Z))/rows(Z)
        OMEGA = PHI - X*b'
        OL = LPHI - lX*b'
        P = (J(rows(PHI), 1, 1), OL, OL:^2, OL:^3)
        if (qr) XI = OMEGA - P*qrsolve(P, OMEGA)
        else XI = OMEGA - P*(invsym(cross(P, P))*cross(P, OMEGA))
        return((cross(Z, XI))'*W*cross(Z, XI))
    }
    st_numscalar("crit_nm", acfcrit(st_matrix("b0"), 0))
    st_numscalar("crit_nr", acfcrit(st_matrix("bnr"), 0))
    st_numscalar("critqr_nm", acfcrit(st_matrix("b0"), 1))
    st_numscalar("critqr_nr", acfcrit(st_matrix("bnr"), 1))
    st_numscalar("crit_n", rows(st_data(., "phi")))
    end
    file write fh "prodest_nm,crit,value," %21.15e (crit_nm) _n
    file write fh "prodest,crit,value," %21.15e (crit_nr) _n
    file write fh "prodest_nm,critqr,value," %21.15e (critqr_nm) _n
    file write fh "prodest,critqr,value," %21.15e (critqr_nr) _n
    file write fh "prodest,crit,N," %21.15e (crit_n) _n
restore

* ------------------------------------------------------------------ acfest
* Revenue, no year dummies in the first step; Nelder-Mead from OLS. acfest orders the
* coefficients k, mg, lg.
acfest q, free(lg) state(k) proxy(mg) i(id) t(year) nodum nbs(2)
dumpb acfest
acfest q, free(lg) state(k) proxy(mg) i(id) t(year) nodum second nbs(2)
dumpb acfest_second

* ------------------------------------------------------------------ markupest
* For gross output markupest takes the share of an input to be exp(input)/(exp(output) - exp(proxy)),
* its cost over value added. The markup from materials, corrected and not, and from labour. Each
* call estimates the production function again, by Nelder-Mead from OLS plus noise, so the seed is
* set before each to give the three the same coefficients.
local common "method(dlw) output(q) free(lg) state(k) proxy(mg)"
set seed 1
markupest mu_m, `common' inputvar(mg) prodestopt("acf") corrected savebeta
dumpbeta markupest
drop _b*
set seed 1
markupest mu_m_raw, `common' inputvar(mg) prodestopt("acf") savebeta
dumpbeta markupest_raw
drop _b*
set seed 1
markupest mu_l, `common' inputvar(lg) prodestopt("acf") corrected savebeta
dumpbeta markupest_l
drop _b*

format mu_* %21.15e
export delimited row mu_m mu_m_raw mu_l using "../fixtures/stata_go_rows.csv" if mod(row, 7) == 0, replace datafmt

file close fh
