# Time ProdEst.jl on the benchmark panels and set the result against Stata.
# Run from this directory:  julia --project=.. --threads=10 bench.jl [small medium large]
# (set --threads to the number of cores; Stata MP uses them all too).
# Reads results/stata_<tag>.csv, stata_lp_<tag>.csv and stata_acf_<tag>.csv when stata_bench.do,
# stata_bench_lp.do and stata_bench_acf.do have been run for that panel, and writes
# results/julia_<tag>.csv.
# Each Julia time is the fastest of three runs after a warm-up call. Every specification is timed
# with the bootstrap, at Stata's number of replications, and with analytic standard errors.
using DelimitedFiles, Printf, LinearAlgebra
include("data.jl")

const COMMON = (; output = :y, free = :l, id = :id, time = :year)
const INVESTMENT = (; proxy = :i, state = [:k, :age])
const MATERIALS = (; proxy = :m, state = [:k, :age])

# name, method, columns, key of the Stata command that estimates the same thing
const SPECIFICATIONS = [
    ("OP as opreg", OP(:opreg), (; INVESTMENT..., exit = :exit), "opreg"),
    ("OP as prodest", OP(:prodest), INVESTMENT, "prodest"),
    ("OP as prodest, attrition", OP(:prodest; attrition = true), INVESTMENT, "prodest_att"),
    ("LP as levpet", LP(:levpet), (; proxy = :m, state = :k), "levpet"),
    ("LP as prodest", LP(:prodest), MATERIALS, "prodest_lp"),
    ("ACF as prodest", ACF(:prodest), MATERIALS, "prodest_acf"),
    ("ACF as acfest", ACF(:acfest), MATERIALS, "acfest"),
    ("OP, default", OP(), (; INVESTMENT..., exit = :exit), nothing),
    ("LP, default", LP(), MATERIALS, nothing),
    ("ACF, default", ACF(), MATERIALS, nothing),
]

fastest(f; runs = 3) = minimum(@elapsed(f()) for _ in 1:runs)

function stata(tag)
    out = Dict{String,Any}()
    for (file, suffix) in (("stata_$tag.csv", ""), ("stata_lp_$tag.csv", "_lp"), ("stata_acf_$tag.csv", "_acf"))
        path = joinpath(@__DIR__, "results", file)
        isfile(path) || continue
        raw = readdlm(path, ','; skipstart = 1)
        for r in axes(raw, 1)
            key = string(raw[r, 1])
            key = (suffix == "_lp" && key == "prodest") ? "prodest_lp" : key
            number(x) = x isa Number ? Float64(x) : NaN          # Stata writes "." for a coefficient it lacks
            out[key] = (; reps = Int(raw[r, 3]), seconds = Float64(raw[r, 4]), b = number.(raw[r, 5:7]))
        end
    end
    return out
end

estimates(b) = join((@sprintf("%.4f", x) for x in b if !isnan(x)), "  ")

function bench(tag)
    data = benchdata(tag)
    rows = length(data.y)
    ref = stata(tag)
    reps = isempty(ref) ? 50 : first(values(ref)).reps
    mkpath(joinpath(@__DIR__, "results"))
    open(joinpath(@__DIR__, "results", "julia_$tag.csv"), "w") do io
        println(io, "spec,rows,reps,stata_seconds,bootstrap_seconds,analytic_seconds,coefficients,stata_coefficients")
        @printf("\n%s: %d rows, %d firms, %d bootstrap replications, %d threads\n", tag, rows, SIZES[tag], reps, Threads.nthreads())
        @printf("  %-26s %9s %11s %7s %10s %7s   %s\n", "specification", "Stata (s)", "bootstrap", "ratio", "analytic", "ratio",
                "coefficients (Stata's below)")
        for (name, method, columns, key) in SPECIFICATIONS
            boot() = prodest(data, method; COMMON..., columns..., vce = Bootstrap(; reps))
            analytic() = prodest(data, method; COMMON..., columns...)
            m = analytic()
            boot()
            tb, ta = fastest(boot), fastest(analytic)
            theirs = get(ref, something(key, ""), nothing)
            if theirs === nothing
                @printf("  %-26s %9s %11.4f %7s %10.4f %7s   %s\n", name, "", tb, "", ta, "", estimates(coef(m)))
                @printf(io, "%s,%d,%d,,%.5f,%.5f,%s,\n", name, rows, reps, tb, ta, join(coef(m), " "))
            else
                @printf("  %-26s %9.1f %11.4f %6.0fx %10.4f %6.0fx   %s\n", name, theirs.seconds, tb, theirs.seconds / tb, ta,
                        theirs.seconds / ta, estimates(coef(m)))
                @printf("  %-26s %9s %11s %7s %10s %7s   %s\n", "", "", "", "", "", "", estimates(theirs.b))
                @printf(io, "%s,%d,%d,%.3f,%.5f,%.5f,%s,%s\n", name, rows, reps, theirs.seconds, tb, ta, join(coef(m), " "),
                        join(filter(!isnan, theirs.b), " "))
            end
        end
    end
end

foreach(bench, isempty(ARGS) ? collect(keys(SIZES)) : Symbol.(ARGS))
