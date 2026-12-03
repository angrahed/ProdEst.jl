* Reference results for markups, from Stata's markupest (Rovigatti, 2020), which estimates the
* production function with its own copy of prodest and applies De Loecker and Warzynski (2012).
* Run from this directory, after make_panel.jl:  stata-mp -b do make_fixtures_markups.do
* Reads ../fixtures/panel.csv. Writes ../fixtures/stata_markups.csv (coefficients and criterion
* values) and ../fixtures/stata_markups_rows.csv (markups for every seventh row of the panel).
* Requires markupest and prodest (SSC).
clear all
set type double
import delimited using "../fixtures/panel.csv", clear asdouble case(preserve)
gen long row = _n
xtset id year

file open fh using "../fixtures/stata_markups.csv", write replace
file write fh "spec,kind,name,value" _n

* markupest leaves the coefficients in variables named _b<input> when asked to.
cap program drop dumpbeta
program dumpbeta
    args spec
    foreach v of varlist _b* {
        local nm = substr("`v'", 3, .)
        file write fh "`spec',b,`nm'," %21.15e (`v'[1]) _n
    }
end

* markupest takes the input's share of revenue to be exp(inputvar)/exp(output).
local common "method(dlw) output(y) inputvar(l) free(l) state(k) proxy(m) valueadded"

* ------------------------------------------------------------------ Cobb-Douglas
* The default optimiser is Nelder-Mead from OLS plus noise; Newton-Raphson then starts from its solution.
set seed 1
markupest mu_cd_nm, `common' prodestopt("acf") corrected savebeta
dumpbeta cd_nm
matrix b0 = (_bl[1], _bk[1])
drop _b*
markupest mu_cd, `common' prodestopt("acf optimizer(nr) init(b0) tolerance(1e-9)") corrected savebeta
dumpbeta cd
drop _b*
markupest mu_cd_raw, `common' prodestopt("acf optimizer(nr) init(b0) tolerance(1e-9)")

* ------------------------------------------------------------------ translog
set seed 1
markupest mu_tl_nm, `common' prodestopt("acf translog") corrected savebeta
dumpbeta tl_nm
matrix t0 = (_bl[1], _bk[1], _blXl[1], _blXk[1], _bkXk[1])
drop _b*
markupest mu_tl, `common' prodestopt("acf translog optimizer(nr) init(t0) tolerance(1e-9)") corrected savebeta
dumpbeta tl
matrix tnr = (_bl[1], _bk[1], _blXl[1], _blXk[1], _bkXk[1])
drop _b*
markupest mu_tl_raw, `common' prodestopt("acf translog optimizer(nr) init(t0) tolerance(1e-9)")

format mu_* %21.15e
export delimited row mu_cd_nm mu_cd mu_cd_raw mu_tl_nm mu_tl mu_tl_raw using "../fixtures/stata_markups_rows.csv" ///
    if mod(row, 7) == 0, replace datafmt

* The translog criterion, computed here step by step and evaluated at the two solutions above.
* The test suite evaluates ProdEst.jl's criterion at the same points.
preserve
    keep if !missing(y, l, k, m)
    foreach a in l k m {
        foreach b in l k m {
            if "`a'" <= "`b'" {
                gen double p_`a'`b' = `a'*`b'
                foreach c in l k m {
                    if "`b'" <= "`c'" gen double p_`a'`b'`c' = `a'*`b'*`c'
                }
            }
        }
    }
    regress y l k m p_*
    predict double phi, xb
    gen double ll = l*l
    gen double lk = l*k
    gen double kk = k*k
    foreach v in phi l k ll lk kk {
        gen double `v'_lag = L.`v'
    }
    keep if !missing(phi_lag, l_lag, k_lag)
    gen double z_lk = ll_lag*k
    mata:
    real scalar tlcrit(real rowvector b)
    {
        real matrix X, lX, Z, W, P
        real colvector PHI, LPHI, OMEGA, OL, XI
        PHI = st_data(., "phi")
        LPHI = st_data(., "phi_lag")
        X = st_data(., ("l", "k", "ll", "lk", "kk"))
        lX = st_data(., ("l_lag", "k_lag", "ll_lag", "lk_lag", "kk_lag"))
        Z = st_data(., ("l_lag", "k", "ll_lag", "z_lk", "kk_lag"))
        W = invsym(cross(Z, Z))/rows(Z)
        OMEGA = PHI - X*b'
        OL = LPHI - lX*b'
        P = (J(rows(PHI), 1, 1), OL, OL:^2, OL:^3)
        XI = OMEGA - P*(invsym(cross(P, P))*cross(P, OMEGA))
        return((cross(Z, XI))'*W*cross(Z, XI))
    }
    st_numscalar("crit_nm", tlcrit(st_matrix("t0")))
    st_numscalar("crit_nr", tlcrit(st_matrix("tnr")))
    st_numscalar("crit_n", rows(st_data(., "phi")))
    end
    file write fh "tl_nm,crit,value," %21.15e (crit_nm) _n
    file write fh "tl,crit,value," %21.15e (crit_nr) _n
    file write fh "tl,crit,N," %21.15e (crit_n) _n
restore

file close fh
