# Writes docs/src/assets/logo.svg. Run from the repository root:  julia docs/make_logo.jl
#
# Three isoquants of a Cobb–Douglas technology, l·k = d², with labour on the horizontal axis and
# capital on the vertical. A firm that minimises cost at equal input prices chooses l = k = d, the
# point where the isoquant touches an isocost line of slope -1; the Julia dots sit there, on the
# expansion path, which is the dotted ray. The colours are Julia's.
using Printf

const RED, GREEN, PURPLE, BLUE = ("#CB3C33", "#D5635C"), ("#389826", "#60AD51"), ("#9558B2", "#AA79C1"), "#4063D8"
const ORIGIN, TOP, RIGHT = (84, 428), 56, 456     # the corner of the axes and their ends, in a 512 × 512 box
const LEVELS = (104, 188, 272)                     # d for each isoquant: where its dot lies along each axis
const REACH, GAP = 372, 46                         # an isoquant runs at most this far along an axis, and no nearer to it
const RADIUS = 37

f(x) = @sprintf("%.1f", x)

# A smooth curve through the points: cubic Bézier segments with Catmull–Rom tangents.
function smooth(points)
    d = "M$(f(points[1][1])) $(f(points[1][2]))"
    n = length(points)
    for i in 1:n-1
        p0, p1, p2, p3 = points[max(i - 1, 1)], points[i], points[i+1], points[min(i + 2, n)]
        c1 = p1 .+ (p2 .- p0) ./ 6
        c2 = p2 .- (p3 .- p1) ./ 6
        d *= "C$(f(c1[1])) $(f(c1[2])) $(f(c2[1])) $(f(c2[2])) $(f(p2[1])) $(f(p2[2]))"
    end
    return d
end

# The isoquant l·k = d², sampled evenly in log l between the limits that REACH and GAP set.
function isoquant(d; samples = 18)
    lo, hi = max(d^2 / REACH, GAP), min(REACH, d^2 / GAP)
    ls = (exp(log(lo) + (log(hi) - log(lo)) * i / samples) for i in 0:samples)
    return smooth([(ORIGIN[1] + l, ORIGIN[2] - d^2 / l) for l in ls])
end

function logo()
    x0, y0 = ORIGIN
    ray = LEVELS[end] + 60
    io = IOBuffer()
    println(io, """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 512 512" role="img" aria-labelledby="title desc">""")
    println(io, """  <title id="title">ProdEst.jl</title>""")
    println(io, """  <desc id="desc">Three isoquants of a Cobb–Douglas production function, with the Julia dots at the input """ *
                """mixes a cost-minimising firm chooses, on its expansion path.</desc>""")
    println(io, """  <!-- Written by docs/make_logo.jl; change the numbers there. -->""")
    println(io, """  <path d="M$x0 $(TOP)V$(y0)H$RIGHT" fill="none" stroke="$BLUE" stroke-width="16" stroke-linecap="round" stroke-linejoin="round"/>""")
    println(io, """  <path d="M$(x0 + 22) $(y0 - 22)L$(x0 + ray) $(y0 - ray)" stroke="$BLUE" stroke-width="7" stroke-linecap="round" """ *
                """stroke-dasharray="0.1 17" opacity="0.8"/>""")
    for (d, (dark, _)) in zip(LEVELS, (RED, GREEN, PURPLE))
        println(io, """  <path d="$(isoquant(d))" fill="none" stroke="$dark" stroke-width="18" stroke-linecap="round"/>""")
    end
    for (d, (dark, light)) in zip(LEVELS, (RED, GREEN, PURPLE))
        println(io, """  <circle cx="$(x0 + d)" cy="$(y0 - d)" r="$RADIUS" fill="$light" stroke="$dark" stroke-width="7"/>""")
    end
    println(io, "</svg>")
    return String(take!(io))
end

write(joinpath(@__DIR__, "src", "assets", "logo.svg"), logo())
