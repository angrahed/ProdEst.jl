* Timing and estimates from Stata's levpet and prodest, method(lp).
* Run from this directory, after make_data.jl:  stata-mp -b do stata_bench_lp.do <tag> <reps>
* Reads data/panel_<tag>.csv; writes results/stata_lp_<tag>.csv with one row per command:
* seconds for the whole command (estimate plus <reps> bootstrap replications), and the estimates.
* levpet takes one capital variable, so its specification has no age.
args tag reps
clear all
set type double
import delimited using "data/panel_`tag'.csv", clear asdouble case(preserve)
xtset id year
count
local nobs = r(N)
cap mkdir results

file open fh using "results/stata_lp_`tag'.csv", write replace
file write fh "spec,rows,reps,seconds,b_l,b_k,b_age,se_l,se_k,se_age" _n

local levpet  "levpet y, free(l) proxy(m) capital(k) i(id) t(year) reps(`reps')"
local prodest "prodest y, free(l) state(k age) proxy(m) va method(lp) id(id) t(year) reps(`reps')"

set seed 1
foreach s in levpet prodest {
    timer clear 1
    timer on 1
    ``s''
    timer off 1
    qui timer list 1
    file write fh "`s',`nobs',`reps'," %12.3f (r(t1))
    foreach v in l k age {
        cap local b = _b[`v']
        if _rc local b = .
        file write fh "," %21.15e (`b')
    }
    foreach v in l k age {
        cap local se = _se[`v']
        if _rc local se = .
        file write fh "," %21.15e (`se')
    }
    file write fh _n
}
file close fh
