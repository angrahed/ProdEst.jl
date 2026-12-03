* Reference results for the Ackerberg-Caves-Frazer estimator, from Stata's prodest and acfest.
* Run from this directory, after make_panel.jl:  stata-mp -b do make_fixtures_acf.do
* Reads ../fixtures/panel.csv and writes ../fixtures/stata_acf.csv.
* Requires prodest (SSC) and acfest (Stata Journal, package st0460).
clear all
set type double
import delimited using "../fixtures/panel.csv", clear asdouble case(preserve)
xtset id year

file open fh using "../fixtures/stata_acf.csv", write replace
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

cap program drop dumpse
program dumpse
    args spec
    tempname V
    matrix `V' = e(V)
    local names : colnames `V'
    local k = colsof(`V')
    forvalues j = 1/`k' {
        local nm : word `j' of `names'
        file write fh "`spec',se,`nm'," %21.15e (sqrt(`V'[`j',`j'])) _n
    }
end

* ------------------------------------------------------------------ prodest, acf
* Default optimiser (Nelder-Mead from OLS plus noise), then Newton-Raphson from its solution.
set seed 1
prodest y, free(l) state(k) proxy(m) va method(lp) acf id(id) t(year) reps(3)
dumpb prodest_k_nm
matrix b0 = e(b)
prodest y, free(l) state(k) proxy(m) va method(lp) acf id(id) t(year) reps(3) optimizer(nr) init(b0) tolerance(1e-9)
dumpb prodest_k
matrix bnr = e(b)

prodest y, free(l) state(k age) proxy(m) va method(lp) acf id(id) t(year) reps(3)
dumpb prodest_kage_nm
matrix b1 = e(b)
prodest y, free(l) state(k age) proxy(m) va method(lp) acf id(id) t(year) reps(3) optimizer(nr) init(b1) tolerance(1e-9)
dumpb prodest_kage

prodest y, free(l) state(k age) proxy(m) va method(lp) acf id(id) t(year) reps(3) attrition
dumpb prodest_kage_att_nm
matrix b2 = e(b)
prodest y, free(l) state(k age) proxy(m) va method(lp) acf id(id) t(year) reps(3) attrition optimizer(nr) init(b2) tolerance(1e-9)
dumpb prodest_kage_att

* Investment as the proxy.
prodest y, free(l) state(k age) proxy(i) va method(op) acf id(id) t(year) reps(3)
dumpb prodest_op_kage_nm
matrix b3 = e(b)
prodest y, free(l) state(k age) proxy(i) va method(op) acf id(id) t(year) reps(3) optimizer(nr) init(b3) tolerance(1e-9)
dumpb prodest_op_kage

* prodest's bootstrap standard errors.
prodest y, free(l) state(k age) proxy(m) va method(lp) acf id(id) t(year) reps(200) optimizer(nr) init(b1)
dumpse prodest_kage

* prodest's criterion for the first specification, computed here step by step and evaluated at
* the two solutions it reported. The test suite evaluates ProdEst.jl's criterion at the same
* points: equal values show that the two programs minimise the same function.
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
    gen double phi_lag = L.phi
    gen double l_lag = L.l
    gen double k_lag = L.k
    keep if !missing(phi_lag, l_lag, k_lag)
    mata:
    real scalar acfcrit(real rowvector b)
    {
        real matrix X, lX, Z, W, P
        real colvector PHI, LPHI, OMEGA, OL, XI
        PHI = st_data(., "phi")
        LPHI = st_data(., "phi_lag")
        X = st_data(., ("l", "k"))
        lX = st_data(., ("l_lag", "k_lag"))
        Z = st_data(., ("l_lag", "k"))
        W = invsym(cross(Z, Z))/rows(Z)
        OMEGA = PHI - X*b'
        OL = LPHI - lX*b'
        P = (J(rows(PHI), 1, 1), OL, OL:^2, OL:^3)
        XI = OMEGA - P*(invsym(cross(P, P))*cross(P, OMEGA))
        return((cross(Z, XI))'*W*cross(Z, XI))
    }
    st_numscalar("crit_nm", acfcrit(st_matrix("b0")))
    st_numscalar("crit_nr", acfcrit(st_matrix("bnr")))
    st_numscalar("crit_n", rows(st_data(., "phi")))
    end
    file write fh "prodest_k_nm,crit,value," %21.15e (crit_nm) _n
    file write fh "prodest_k,crit,value," %21.15e (crit_nr) _n
    file write fh "prodest_k,crit,N," %21.15e (crit_n) _n
restore

* ------------------------------------------------------------------ acfest
* Value added, no year dummies in the first step; Nelder-Mead from OLS.
acfest y, free(l) state(k) proxy(m) i(id) t(year) va nodum nbs(2)
dumpb acfest_k
acfest y, free(l) state(k age) proxy(m) i(id) t(year) va nodum nbs(2)
dumpb acfest_kage
acfest y, free(l) state(k age) proxy(m) i(id) t(year) va nodum second nbs(2)
dumpb acfest_kage_second
* Its bootstrap holds the first step fixed.
set seed 42
acfest y, free(l) state(k age) proxy(m) i(id) t(year) va nodum nbs(200)
dumpse acfest_kage

file close fh
