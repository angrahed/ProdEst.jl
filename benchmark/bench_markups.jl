# Time De Loecker-Warzynski markups in ProdEst.jl and set the result against Stata.
# Run from this directory:  julia --project=.. --threads=10 bench_markups.jl [small medium large]
# Reads results/stata_markups_<tag>.csv when stata_bench_markups.do has been run for that panel,
# and writes results/julia_markups_<tag>.csv.
# Stata is timed on two routes: markupest, which computes no standard errors, and prodest with a
# bootstrap followed by predict. Julia is timed on the production function plus the markups, with
# analytic standard errors and with the bootstrap at Stata's number of replications; each time is
# the fastest of three runs after a warm-up call. Every route takes the share of labour in
# revenue to be exp(l)/exp(y), as the Stata commands do.
using DelimitedFiles, Printf, Statistics
include("data.jl")

const ARGUMENTS = (; output = :y, free = :l, state = :k, proxy = :m, id = :id, time = :year)
const SPECIFICATIONS = [("Cobb-Douglas", ACF(:prodest), "cd"), ("Translog", ACF(:prodest; translog = true), "tl")]

fastest(f; runs = 3) = minimum(@elapsed(f()) for _ in 1:runs)

function stata(tag)
    out = Dict{String,Any}()
    path = joinpath(@__DIR__, "results", "stata_markups_$tag.csv")
    isfile(path) || return out
    raw = readdlm(path, ','; skipstart = 1)
    for r in axes(raw, 1)
        out[string(raw[r, 1])] = (; reps = Int(raw[r, 3]), seconds = Float64(raw[r, 4]), b = Float64.(raw[r, 5:6]),
                                    mean = Float64(raw[r, 7]))
    end
    return out
end

function bench(tag)
    data = benchdata(tag)
    share = exp.(data.l .- data.y)
    truth = mean(data.markup)                   # the simulated firms' markups; the share above does not reflect them
    ref = stata(tag)
    reps = haskey(ref, "prodest_cd") ? ref["prodest_cd"].reps : 50
    mkpath(joinpath(@__DIR__, "results"))
    open(joinpath(@__DIR__, "results", "julia_markups_$tag.csv"), "w") do io
        println(io, "spec,rows,reps,markupest_seconds,prodest_seconds,analytic_seconds,bootstrap_seconds,labour,capital," *
                    "mean_markup,markupest_labour,markupest_capital,markupest_mean_markup,prodest_labour,prodest_capital")
        @printf("\n%s: %d rows, %d bootstrap replications, %d threads\n", tag, length(data.y), reps, Threads.nthreads())
        @printf("  %-13s %10s %10s %7s %10s %10s %7s   %s\n", "form", "markupest", "analytic", "ratio", "prodest", "bootstrap",
                "ratio", "labour, capital, mean markup (markupest's below)")
        for (name, method, key) in SPECIFICATIONS
            analytic() = (m = prodest(data, method; ARGUMENTS...); (m, markups(m, share)))
            boot() = (m = prodest(data, method; ARGUMENTS..., vce = Bootstrap(; reps)); (m, markups(m, share)))
            m, μ = analytic()
            boot()
            ta, tb = fastest(analytic), fastest(boot)
            quick, full = get(ref, "markupest_$key", nothing), get(ref, "prodest_$key", nothing)
            @printf("  %-13s %10s %10.4f %7s %10s %10.4f %7s   %.4f  %.4f  %.4f\n", name,
                    quick === nothing ? "" : @sprintf("%.3f", quick.seconds), ta,
                    quick === nothing ? "" : @sprintf("%.1fx", quick.seconds / ta),
                    full === nothing ? "" : @sprintf("%.1f", full.seconds), tb,
                    full === nothing ? "" : @sprintf("%.0fx", full.seconds / tb), coef(m)[1], coef(m)[2], mean(skipmissing(μ)))
            quick === nothing ||
                @printf("  %-13s %10s %10s %7s %10s %10s %7s   %.4f  %.4f  %.4f\n", "", "", "", "", "", "", "", quick.b[1], quick.b[2], quick.mean)
            number(x, f) = x === nothing ? "" : string(f(x))
            println(io, join((name, length(data.y), reps, number(quick, x -> x.seconds), number(full, x -> x.seconds),
                              @sprintf("%.5f", ta), @sprintf("%.5f", tb), coef(m)[1], coef(m)[2], mean(skipmissing(μ)),
                              number(quick, x -> x.b[1]), number(quick, x -> x.b[2]), number(quick, x -> x.mean),
                              number(full, x -> x.b[1]), number(full, x -> x.b[2])), ","))
        end
    end
end

foreach(bench, isempty(ARGS) ? collect(keys(SIZES)) : Symbol.(ARGS))
