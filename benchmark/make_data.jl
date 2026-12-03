# Write the benchmark panels for Stata. Run from this directory:
#   julia --project=.. make_data.jl [small medium large]
# Writes data/panel_<tag>.csv.
using Printf
include("data.jl")

mkpath(joinpath(@__DIR__, "data"))
for tag in (isempty(ARGS) ? collect(keys(SIZES)) : Symbol.(ARGS))
    d = benchdata(tag)
    open(joinpath(@__DIR__, "data", "panel_$tag.csv"), "w") do io
        println(io, "id,year,y,l,k,age,i,exit,m")
        for r in eachindex(d.y)
            inv = ismissing(d.i[r]) ? "" : @sprintf("%.17g", d.i[r])
            @printf(io, "%d,%d,%.17g,%.17g,%.17g,%d,%s,%d,%.17g\n", d.id[r], d.year[r], d.y[r], d.l[r], d.k[r],
                    d.age[r], inv, d.exit[r], d.m[r])
        end
    end
    println(tag, ": ", length(d.y), " rows")
end
