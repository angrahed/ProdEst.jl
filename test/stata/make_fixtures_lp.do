* Reference results for the Levinsohn-Petrin estimator, from Stata's levpet and prodest.
* Run from this directory, after make_panel.jl:  stata-mp -b do make_fixtures_lp.do
* Reads ../fixtures/panel.csv and writes ../fixtures/stata_lp.csv.
* Requires levpet (Stata Journal, package st0060) and prodest (SSC).
clear all
set type double
import delimited using "../fixtures/panel.csv", clear asdouble case(preserve)
xtset id year

file open fh using "../fixtures/stata_lp.csv", write replace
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

* ------------------------------------------------------------------ levpet
* Value added: a line search over the capital coefficient from 0.5, to a tolerance of 1e-6.
set seed 1
levpet y, free(l) proxy(m) capital(k) i(id) t(year) reps(2)
dumpb levpet_k
levpet y, free(l) proxy(m i) capital(k) i(id) t(year) reps(2)
dumpb levpet_k_mi
* Bootstrap standard errors, to set against the analytic ones.
set seed 42
levpet y, free(l) proxy(m) capital(k) i(id) t(year) reps(200)
dumpse levpet_k

* ------------------------------------------------------------------ prodest
* Default optimiser (Nelder-Mead from OLS plus noise), then Newton-Raphson from its solution.
set seed 1
prodest y, free(l) state(k) proxy(m) va method(lp) id(id) t(year) reps(3)
dumpb prodest_k_nm
matrix b0 = e(b)
prodest y, free(l) state(k) proxy(m) va method(lp) id(id) t(year) reps(3) optimizer(nr) init(b0) tolerance(1e-9)
dumpb prodest_k

prodest y, free(l) state(k age) proxy(m) va method(lp) id(id) t(year) reps(3)
dumpb prodest_kage_nm
matrix b1 = e(b)
prodest y, free(l) state(k age) proxy(m) va method(lp) id(id) t(year) reps(3) optimizer(nr) init(b1) tolerance(1e-9)
dumpb prodest_kage

prodest y, free(l) state(k age) proxy(m) va method(lp) id(id) t(year) reps(3) attrition
dumpb prodest_kage_att_nm
matrix b2 = e(b)
prodest y, free(l) state(k age) proxy(m) va method(lp) id(id) t(year) reps(3) attrition optimizer(nr) init(b2) tolerance(1e-9)
dumpb prodest_kage_att

prodest y, free(l) state(k) proxy(m i) va method(lp) id(id) t(year) reps(3)
dumpb prodest_k_mi_nm
matrix b3 = e(b)
prodest y, free(l) state(k) proxy(m i) va method(lp) id(id) t(year) reps(3) optimizer(nr) init(b3) tolerance(1e-9)
dumpb prodest_k_mi

* prodest's bootstrap standard errors.
prodest y, free(l) state(k age) proxy(m) va method(lp) id(id) t(year) reps(200) optimizer(nr) init(b1)
dumpse prodest_kage

file close fh
