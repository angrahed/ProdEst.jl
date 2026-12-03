* Reference results for the Blundell-Bond estimator, from Stata's xtabond2.
* Run from this directory, after make_panel.jl:  stata-mp -b do make_fixtures_bb.do
* Reads ../fixtures/panel.csv and writes ../fixtures/stata_bb.csv.
* Requires xtabond2 (SSC).
* xtabond2 estimates the dynamic equation. The common factor restrictions are imposed below by
* minimum distance, with Mata's optimize() on numerical derivatives. The criterion can have two
* minima, so the search runs from several values of rho, each with the best beta for that rho,
* and keeps the lowest; the result of the first search alone, which starts at the unrestricted
* estimates, is written too (kind md1).
clear all
set type double
import delimited using "../fixtures/panel.csv", clear asdouble case(preserve)
xtset id year
quietly tabulate year, generate(yr)

file open fh using "../fixtures/stata_bb.csv", write replace
file write fh "spec,kind,name,value" _n

mata:
void mdcriterion(real scalar todo, real rowvector theta, real colvector pi, real matrix W, val, grad, hess)
{
    real scalar n
    real colvector g
    n = (rows(pi) - 1)/2
    g = theta[1..n]' \ -theta[n+1]*theta[1..n]' \ theta[n+1]
    val = (pi - g)'*W*(pi - g)
}

// Minimum distance for the coefficients on `inputs', on their lags and on lagged output.
void mindistance(string rowvector inputs, string scalar output)
{
    real scalar n, j, k, s, best
    real rowvector b, idx, theta, starts, start
    real colvector target
    real matrix V, W, G, A
    string colvector names
    transmorphic S
    b = st_matrix("e(b)")
    V = st_matrix("e(V)")
    names = st_matrixcolstripe("e(b)")[, 2]
    n = cols(inputs)
    idx = J(1, 2*n + 1, .)
    for (j = 1; j <= n; j++) {
        for (k = 1; k <= rows(names); k++) {
            if (names[k] == inputs[j]) idx[j] = k
            if (names[k] == "L." + inputs[j]) idx[n+j] = k
            if (names[k] == "L." + output) idx[2*n+1] = k
        }
    }
    W = invsym(V[idx, idx])
    starts = (b[idx[2*n+1]], -0.9, -0.6, -0.3, 0, 0.3, 0.6, 0.9)
    best = .
    st_matrix("md1_b", J(1, n + 1, .))
    st_numscalar("md1_Q", .)
    for (s = 1; s <= cols(starts); s++) {
        S = optimize_init()
        optimize_init_evaluator(S, &mdcriterion())
        optimize_init_evaluatortype(S, "d0")
        optimize_init_which(S, "min")
        start = (b[idx[1..n]], starts[s])
        if (s > 1) {                    // beta by least squares given rho
            A = I(n) \ -starts[s]*I(n) \ J(1, n, 0)
            target = b[idx]'
            target[2*n+1] = target[2*n+1] - starts[s]
            start = ((invsym(A'*W*A)*A'*W*target)', starts[s])
        }
        optimize_init_params(S, start)
        optimize_init_argument(S, 1, b[idx]')
        optimize_init_argument(S, 2, W)
        optimize_init_conv_ptol(S, 1e-10)
        optimize_init_conv_vtol(S, 1e-13)
        optimize_init_tracelevel(S, "none")
        if (_optimize(S) != 0) continue
        if (s == 1) {
            st_matrix("md1_b", optimize_result_params(S))
            st_numscalar("md1_Q", optimize_result_value(S))
        }
        if (optimize_result_value(S) < best) {
            best = optimize_result_value(S)
            theta = optimize_result_params(S)
        }
    }
    G = (I(n), J(n, 1, 0)) \ (-theta[n+1]*I(n), -theta[1..n]') \ (J(1, n, 0), 1)
    st_matrix("md_b", theta)
    st_matrix("md_V", invsym(G'*W*G))
    st_matrix("md_pi", b[idx])
    st_matrix("md_Omega", V[idx, idx])
    st_numscalar("md_Q", best)
}
end

* Write what xtabond2 left behind, then the minimum-distance estimates for `inputs'.
cap program drop dump
program dump
    args spec inputs
    tempname b V D
    matrix `b' = e(b)
    matrix `V' = e(V)
    local names : colnames `b'
    local k = colsof(`b')
    forvalues j = 1/`k' {
        local nm : word `j' of `names'
        if `b'[1,`j'] != 0 | `V'[`j',`j'] != 0 {
            file write fh "`spec',b,`nm'," %21.15e (`b'[1,`j']) _n
            file write fh "`spec',se,`nm'," %21.15e (sqrt(`V'[`j',`j'])) _n
        }
    }
    foreach s in sargan sar_df hansen hansen_df ar1 ar2 j N N_g {
        file write fh "`spec',e,`s'," %21.15e (e(`s')) _n
    }
    * The difference-in-Hansen test of the instruments for the levels equations.
    capture matrix `D' = e(diffsargan)
    if !_rc {
        local groups : colfullnames `D'
        local g = 0
        foreach group of local groups {
            local ++g
            if strpos("`group'", "GMM instruments for levels") | strpos("`e(diffgroup`g')'", "GMM instruments for levels") {
                file write fh "`spec',levels,excluding," %21.15e (`D'[1,`g']) _n
                file write fh "`spec',levels,difference," %21.15e (`D'[2,`g']) _n
                file write fh "`spec',levels,df," %21.15e (`D'[3,`g']) _n
            }
        }
    }
    mata: mindistance(tokens("`inputs'"), "y")
    local n : word count `inputs'
    forvalues j = 1/`n' {
        local nm : word `j' of `inputs'
        file write fh "`spec',md,`nm'," %21.15e (md_b[1,`j']) _n
        file write fh "`spec',mdse,`nm'," %21.15e (sqrt(md_V[`j',`j'])) _n
    }
    file write fh "`spec',md,rho," %21.15e (md_b[1,`n'+1]) _n
    file write fh "`spec',mdse,rho," %21.15e (sqrt(md_V[`n'+1,`n'+1])) _n
    file write fh "`spec',md,Q," %21.15e (md_Q) _n
    forvalues j = 1/`n' {
        local nm : word `j' of `inputs'
        file write fh "`spec',md1,`nm'," %21.15e (md1_b[1,`j']) _n
    }
    file write fh "`spec',md1,rho," %21.15e (md1_b[1,`n'+1]) _n
    file write fh "`spec',md1,Q," %21.15e (md1_Q) _n
    * The coefficients and variance that enter the minimum-distance step, in the order
    * inputs, their lags, lagged output.
    local m = 2*`n' + 1
    forvalues i = 1/`m' {
        file write fh "`spec',pi,`i'," %21.15e (md_pi[1,`i']) _n
        forvalues j = 1/`m' {
            file write fh "`spec',Omega,`i'_`j'," %21.15e (md_Omega[`i',`j']) _n
        }
    }
end

local eq "y L.y l L.l k L.k yr*"
local iv "iv(yr*, eq(level)) robust"

* One step, instruments dated t-3 and earlier (and differences dated t-2), for each weight matrix.
xtabond2 `eq', gmm(y l k, lag(3 .)) `iv'
dump sys3 "l k"
xtabond2 `eq', gmm(y l k, lag(3 .)) `iv' h(2)
dump sys3_h2 "l k"
xtabond2 `eq', gmm(y l k, lag(3 .)) `iv' h(1)
dump sys3_h1 "l k"

* Instruments dated t-2.
xtabond2 `eq', gmm(y l k, lag(2 .)) `iv'
dump sys2 "l k"

* Two steps, with Windmeijer's correction.
xtabond2 `eq', gmm(y l k, lag(3 .)) `iv' twostep
dump sys3_two "l k"
xtabond2 `eq', gmm(y l k, lag(2 .)) `iv' twostep h(2)
dump sys2_two_h2 "l k"

* Fewer instruments: collapsed, and lags t-3 and t-4 only.
xtabond2 `eq', gmm(y l k, lag(3 .) collapse) `iv'
dump sys3_collapse "l k"
xtabond2 `eq', gmm(y l k, lag(3 4)) `iv'
dump sys3_max4 "l k"
xtabond2 `eq', gmm(y l k, lag(2 3) collapse) `iv' twostep
dump sys2_max3_collapse_two "l k"

* A lag for each kind of variable: output mismeasured, labour free, capital predetermined.
xtabond2 `eq', gmm(y, lag(3 .)) gmm(l, lag(2 .)) gmm(k, lag(1 .)) `iv'
dump timing "l k"

* Three inputs.
xtabond2 y L.y l L.l m L.m k L.k yr*, gmm(y l m k, lag(3 .)) `iv'
dump sys3_lmk "l m k"

* No period effects.
xtabond2 y L.y l L.l k L.k, gmm(y l k, lag(3 .)) robust
dump sys3_notime "l k"

file close fh
