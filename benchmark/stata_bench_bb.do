* Timing and estimates from Stata's xtabond2, for the dynamic equation of Blundell and Bond.
* Run from this directory, after make_data.jl:  stata-mp -b do stata_bench_bb.do <tag>
* Reads data/panel_<tag>.csv; writes results/stata_bb_<tag>.csv with one row per command: seconds
* for the whole command, which estimates the equation with standard errors clustered by firm and
* computes its specification tests, then the coefficients on labour, capital, their lags and
* lagged output, and their standard errors.
* Mata favours speed over memory for the session, the faster of xtabond2's two modes.
args tag
clear all
set type double
mata: mata set matafavor speed
import delimited using "data/panel_`tag'.csv", clear asdouble case(preserve)
xtset id year
quietly tabulate year, generate(yr)
count
local nobs = r(N)
cap mkdir results

file open fh using "results/stata_bb_`tag'.csv", write replace
file write fh "spec,rows,seconds,b_l,b_k,b_Ll,b_Lk,b_Ly,se_l,se_k,se_Ll,se_Lk,se_Ly" _n

local eq "y L.y l L.l k L.k yr*"
local iv "iv(yr*, eq(level)) robust"
local onestep  "xtabond2 `eq', gmm(y l k, lag(3 .)) `iv'"
local twostep  "xtabond2 `eq', gmm(y l k, lag(3 .)) `iv' twostep"
local collapse "xtabond2 `eq', gmm(y l k, lag(3 .) collapse) `iv'"

foreach s in onestep twostep collapse {
    timer clear 1
    timer on 1
    ``s''
    timer off 1
    qui timer list 1
    file write fh "`s',`nobs'," %12.3f (r(t1))
    foreach v in l k L.l L.k L.y {
        file write fh "," %21.15e (_b[`v'])
    }
    foreach v in l k L.l L.k L.y {
        file write fh "," %21.15e (_se[`v'])
    }
    file write fh _n
}
file close fh
