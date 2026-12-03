# Benchmark panels, shared by make_data.jl (which writes them for Stata) and bench.jl.
using ProdEst

const SIZES = (small = 1_000, medium = 10_000, large = 100_000)      # firms; ten periods each

"A panel with exit, age as a second state variable, investment (missing in 5% of rows) and materials."
benchdata(tag::Symbol) = simulate_panel(firms = SIZES[tag], periods = 10, seed = 2026, exit = true, age = true,
                                     βa = -0.01, missing_proxy = 0.05)
