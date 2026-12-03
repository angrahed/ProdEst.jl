* Timing and estimates from Stata's prodest, acf and acfest.
* Run from this directory, after make_data.jl:  stata-mp -b do stata_bench_acf.do <tag> <reps>
* Reads data/panel_<tag>.csv; writes results/stata_acf_<tag>.csv with one row per command:
* seconds for the whole command (estimate plus <reps> bootstrap replications), and the estimates.
args tag reps
clear all
set type double
import delimited using "data/panel_`tag'.csv", clear asdouble case(preserve)
xtset id year
count
local nobs = r(N)
cap mkdir results

file open fh using "results/stata_acf_`tag'.csv", write replace
file write fh "spec,rows,reps,seconds,b_l,b_k,b_age,se_l,se_k,se_age" _n

local prodest_acf "prodest y, free(l) state(k age) proxy(m) va method(lp) acf id(id) t(year) reps(`reps')"
local acfest      "acfest y, free(l) state(k age) proxy(m) i(id) t(year) va nodum nbs(`reps')"

set seed 1
foreach s in prodest_acf acfest {
    timer clear 1
    timer on 1
    ``s''
    timer off 1
    qui timer list 1
    file write fh "`s',`nobs',`reps'," %12.3f (r(t1))
    foreach v in l k age {
        file write fh "," %21.15e (_b[`v'])
    }
    foreach v in l k age {
        file write fh "," %21.15e (_se[`v'])
    }
    file write fh _n
}
file close fh
