* Timing and estimates of De Loecker-Warzynski markups in Stata, from an Ackerberg-Caves-Frazer
* production function, Cobb-Douglas and translog.
* Run from this directory, after make_data.jl:  stata-mp -b do stata_bench_markups.do <tag> <reps>
* Reads data/panel_<tag>.csv; writes results/stata_markups_<tag>.csv with one row per command:
* seconds for the whole command, the coefficients on labour and capital, and the mean and median
* markup. Two routes are timed:
*   markupest          estimates with its own copy of prodest, which has no bootstrap;
*   prodest + predict  estimates with <reps> bootstrap replications, then predicts the markups.
* Both take the share of labour in revenue to be exp(l)/exp(y).
args tag reps
clear all
set type double
import delimited using "data/panel_`tag'.csv", clear asdouble case(preserve)
xtset id year
count
local nobs = r(N)
cap mkdir results

file open fh using "results/stata_markups_`tag'.csv", write replace
file write fh "spec,rows,reps,seconds,b_l,b_k,mean_markup,median_markup" _n

local opt_cd "acf"
local opt_tl "acf translog"

set seed 1
foreach s in cd tl {
    timer clear 1
    timer on 1
    markupest mu_`s', method(dlw) output(y) inputvar(l) free(l) state(k) proxy(m) valueadded corrected savebeta ///
        prodestopt("`opt_`s''")
    timer off 1
    qui timer list 1
    local seconds = r(t1)
    qui summarize mu_`s', detail
    file write fh "markupest_`s',`nobs',0," %12.3f (`seconds') "," %21.15e (_bl[1]) "," %21.15e (_bk[1]) ///
        "," %21.15e (r(mean)) "," %21.15e (r(p50)) _n
    drop _b*
}

foreach s in cd tl {
    timer clear 1
    timer on 1
    prodest y, free(l) state(k) proxy(m) va method(lp) `opt_`s'' id(id) t(year) reps(`reps') fsresiduals(eps_`s')
    predict mup_`s', markups inputvar(l) corrected
    timer off 1
    qui timer list 1
    local seconds = r(t1)
    qui summarize mup_`s', detail
    file write fh "prodest_`s',`nobs',`reps'," %12.3f (`seconds') "," %21.15e (_b[l]) "," %21.15e (_b[k]) ///
        "," %21.15e (r(mean)) "," %21.15e (r(p50)) _n
}
file close fh
