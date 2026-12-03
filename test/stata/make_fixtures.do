* Reference results for the ProdEst.jl test suite, from Stata's opreg and prodest.
* Run from this directory, after make_panel.jl:  stata-mp -b do make_fixtures.do
* Reads ../fixtures/panel.csv and writes ../fixtures/stata.csv.
* Requires opreg (Stata Journal, package st0145) and prodest (SSC).
clear all
set type double
import delimited using "../fixtures/panel.csv", clear asdouble case(preserve)
xtset id year

file open fh using "../fixtures/stata.csv", write replace
file write fh "spec,eq,name,value" _n

cap program drop dumpb
program dumpb
    args spec
    tempname b
    matrix `b' = e(b)
    local names : colnames `b'
    local eqs : coleq `b'
    local k = colsof(`b')
    forvalues j = 1/`k' {
        local nm : word `j' of `names'
        local eq : word `j' of `eqs'
        file write fh "`spec',`eq',`nm'," %21.15e (`b'[1,`j']) _n
    }
end

cap program drop dumpse
program dumpse
    args spec
    tempname V
    matrix `V' = e(V)
    local names : colnames `V'
    local eqs : coleq `V'
    forvalues j = 1/3 {
        local nm : word `j' of `names'
        file write fh "`spec',se,`nm'," %21.15e (sqrt(`V'[`j',`j'])) _n
    }
end

* ------------------------------------------------------------------ opreg
* Its e(b) carries every step: the probit, the first-step regression and the nl fit.
set seed 1
opreg y, exit(exit) state(k) proxy(i) free(l) vce(bootstrap, reps(2))
dumpb opreg_k
opreg y, exit(exit) state(k age) proxy(i) free(l) vce(bootstrap, reps(2))
dumpb opreg_kage
opreg y, exit(exit) state(k) proxy(i) free(l) cvars(x) vce(bootstrap, reps(2))
dumpb opreg_kx
* Bootstrap standard errors, to set against the analytic ones.
opreg y, exit(exit) state(k age) proxy(i) free(l) vce(bootstrap, reps(400) seed(42))
dumpse opreg_kage

* opreg stops nl at eps(1e-4). The same steps with a tight tolerance give a sharper reference.
preserve
    gen double ik = i*k
    gen double i2 = i^2
    gen double k2 = k^2
    gen byte touse = !missing(y) & !missing(i)
    probit exit L.(i k ik i2 k2) if touse
    predict double phat if e(sample)
    gen double phat2 = phat^2
    reg y k l i ik i2 k2 if touse
    predict double xb if e(sample)
    gen double res = y - _b[_cons] - _b[l]*l
    gen double phi = xb - _b[_cons] - _b[l]*l
    gen double L1phi = L.phi
    gen double L1k = L.k
    nl (res = {STATE=0}*k + {bh=0}*(L1phi - {STATE}*L1k) + {bhsq=0}*(L1phi - {STATE}*L1k)^2 ///
        + {bp=0}*phat + {bpsq=0}*phat2 + {bph=0}*phat*(L1phi - {STATE}*L1k) + {bcons}) ///
        if !missing(res, k, L1phi, L1k, phat), eps(1e-12) iterate(1000)
    file write fh "tight_k,NL,STATE," %21.15e (_b[/STATE]) _n
    file write fh "tight_k,NL,rss," %21.15e (e(rss)) _n
    file write fh "tight_k,NL,N," %21.15e (e(N)) _n
restore

preserve
    gen double ik = i*k
    gen double ia = i*age
    gen double ka = k*age
    gen double i2 = i^2
    gen double k2 = k^2
    gen double a2 = age^2
    gen byte touse = !missing(y) & !missing(i)
    probit exit L.(i k age ik ia ka i2 k2 a2) if touse
    predict double phat if e(sample)
    gen double phat2 = phat^2
    reg y k age l i ik ia ka i2 k2 a2 if touse
    predict double xb
    gen double res = y - _b[l]*l
    gen double phi = xb - _b[l]*l
    gen double L1phi = L.phi
    gen double L1k = L.k
    gen double L1a = L.age
    nl (res = {S1=0}*k + {S2=0}*age + {bh=0}*(L1phi - {S1}*L1k - {S2}*L1a) ///
        + {bhsq=0}*(L1phi - {S1}*L1k - {S2}*L1a)^2 + {bp=0}*phat + {bpsq=0}*phat2 ///
        + {bph=0}*phat*(L1phi - {S1}*L1k - {S2}*L1a) + {bcons}) ///
        if touse & !missing(res, k, age, L1phi, L1k, L1a, phat), eps(1e-12) iterate(1000)
    file write fh "tight_kage,NL,STATE1," %21.15e (_b[/S1]) _n
    file write fh "tight_kage,NL,STATE2," %21.15e (_b[/S2]) _n
    file write fh "tight_kage,NL,rss," %21.15e (e(rss)) _n
    file write fh "tight_kage,NL,N," %21.15e (e(N)) _n
restore

* ------------------------------------------------------------------ prodest
* Default optimiser: Nelder-Mead from OLS plus random noise, so only loosely comparable.
set seed 1
prodest y, free(l) state(k) proxy(i) va method(op) id(id) t(year) reps(3)
dumpb prodest_k_nm
matrix b0 = e(b)
prodest y, free(l) state(k) proxy(i) va method(op) id(id) t(year) reps(3) attrition
dumpb prodest_k_att_nm
matrix b1 = e(b)
prodest y, free(l) state(k age) proxy(i) va method(op) id(id) t(year) reps(3) attrition
dumpb prodest_kage_att_nm
matrix b2 = e(b)
prodest y, free(l) state(k age) proxy(i) va method(op) id(id) t(year) reps(3) poly(4)
dumpb prodest_kage_p4_nm
matrix b3 = e(b)

* Newton-Raphson from the Nelder-Mead solution: the minimiser of prodest's criterion.
prodest y, free(l) state(k) proxy(i) va method(op) id(id) t(year) reps(3) optimizer(nr) init(b0) tolerance(1e-9)
dumpb prodest_k
prodest y, free(l) state(k) proxy(i) va method(op) id(id) t(year) reps(3) attrition optimizer(nr) init(b1) tolerance(1e-9)
dumpb prodest_k_att
prodest y, free(l) state(k age) proxy(i) va method(op) id(id) t(year) reps(3) attrition optimizer(nr) init(b2) tolerance(1e-9)
dumpb prodest_kage_att
prodest y, free(l) state(k age) proxy(i) va method(op) id(id) t(year) reps(3) poly(4) optimizer(nr) init(b3) tolerance(1e-9)
dumpb prodest_kage_p4

* prodest's bootstrap standard errors.
prodest y, free(l) state(k age) proxy(i) va method(op) id(id) t(year) reps(400) optimizer(nr) init(b3)
dumpse prodest_kage

file close fh
