* Timing and estimates from Stata's opreg and prodest.
* Run from this directory, after make_data.jl:  stata-mp -b do stata_bench.do <tag> <reps>
* e.g. stata-mp -b do stata_bench.do medium 50
* Reads data/panel_<tag>.csv; writes results/stata_<tag>.csv with one row per command:
* seconds for the whole command (estimate plus <reps> bootstrap replications), and the estimates.
args tag reps
clear all
set type double
import delimited using "data/panel_`tag'.csv", clear asdouble case(preserve)
xtset id year
count
local nobs = r(N)
cap mkdir results

file open fh using "results/stata_`tag'.csv", write replace
file write fh "spec,rows,reps,seconds,b_l,b_k,b_age,se_l,se_k,se_age" _n

local opreg       "opreg y, exit(exit) state(k age) proxy(i) free(l) vce(bootstrap, reps(`reps') seed(1))"
local prodest     "prodest y, free(l) state(k age) proxy(i) va method(op) id(id) t(year) reps(`reps')"
local prodest_att "prodest y, free(l) state(k age) proxy(i) va method(op) id(id) t(year) reps(`reps') attrition"

set seed 1
foreach s in opreg prodest prodest_att {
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
