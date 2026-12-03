# Time the Blundell-Bond estimator in ProdEst.jl and set the result against Stata's xtabond2.
# Run from this directory:  julia --project=.. --threads=10 bench_bb.jl [small medium large]
# Reads results/stata_bb_<tag>.csv when stata_bench_bb.do has been run for that panel, and writes
# results/julia_bb_<tag>.csv.
# xtabond2 estimates the dynamic equation, with standard errors clustered by firm, and its
# specification tests. ProdEst.jl is timed on the same and on the minimum-distance step that
# follows, which xtabond2 does not have. Each Julia time is the fastest of three runs after a
# warm-up call. The last column is the largest difference between the two programs in the
# coefficients on labour, capital, their lags and lagged output.
using DelimitedFiles, Printf
include("data.jl")

const ARGUMENTS = (; output = :y, free = :l, state = :k, id = :id, time = :year)
const SPECIFICATIONS = [("One step", BB(), "onestep"), ("Two steps", BB(twostep = true), "twostep"),
                        ("Collapsed", BB(collapse = true), "collapse")]

fastest(f; runs = 3) = minimum(@elapsed(f()) for _ in 1:runs)

function stata(tag)
    out = Dict{String,Any}()
    path = joinpath(@__DIR__, "results", "stata_bb_$tag.csv")
    isfile(path) || return out
    raw = readdlm(path, ','; skipstart = 1)
    for r in axes(raw, 1)
        out[string(raw[r, 1])] = (; seconds = Float64(raw[r, 3]), b = Float64.(raw[r, 4:8]))
    end
    return out
end

function bench(tag)
    data = benchdata(tag)
    ref = stata(tag)
    mkpath(joinpath(@__DIR__, "results"))
    open(joinpath(@__DIR__, "results", "julia_bb_$tag.csv"), "w") do io
        println(io, "spec,rows,instruments,stata_seconds,julia_seconds,labour,capital,rho,largest_difference")
        @printf("\n%s: %d rows, %d firms, %d threads\n", tag, length(data.y), SIZES[tag], Threads.nthreads())
        @printf("  %-22s %11s %9s %9s %7s   %s\n", "specification", "instruments", "Stata (s)", "Julia (s)", "ratio",
                "labour, capital, ρ; largest difference from Stata in the dynamic equation")
        for (name, method, key) in SPECIFICATIONS
            fit() = prodest(data, method; ARGUMENTS...)
            m = fit()
            seconds = fastest(fit)
            theirs = get(ref, key, nothing)
            gap = theirs === nothing ? NaN : maximum(abs, coef(unrestricted(m))[1:5] .- theirs.b)
            @printf("  %-22s %11d %9s %9.4f %7s   %.4f  %.4f  %.4f; %s\n", name, unrestricted(m).ninstruments,
                    theirs === nothing ? "" : @sprintf("%.1f", theirs.seconds), seconds,
                    theirs === nothing ? "" : @sprintf("%.0fx", theirs.seconds / seconds), coef(m)...,
                    theirs === nothing ? "" : @sprintf("%.1e", gap))
            println(io, join((name, length(data.y), unrestricted(m).ninstruments, theirs === nothing ? "" : theirs.seconds,
                              @sprintf("%.5f", seconds), coef(m)..., theirs === nothing ? "" : gap), ","))
        end
    end
end

foreach(bench, isempty(ARGS) ? collect(keys(SIZES)) : Symbol.(ARGS))
