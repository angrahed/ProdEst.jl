# The last step: state coefficients from the law of motion of productivity.
#
# With h = φ(t-1) - s(t-1)'β the lagged productivity implied by β, and B(β) the series in (P, h),
# the residual is e(β) = M_B a(β) + c, where M_B projects off the columns of B and
#   objective = :nls   a = y - f'β_f - s'β,   c = 0                    (least squares, as Olley and Pakes)
#   objective = :lp    a = φ(t) - s'β,        c = y - f'β_f - φ(t)     (Levinsohn and Petrin)
#   objective = :gmm   a = φ(t) - x'β,        c = 0                    (Ackerberg, Caves and Frazer)
#   objective = :gmmy  a = y - x'β,           c = 0                    (the same, on output)
# The series coefficients are linear given β, so the search is over β alone. The first two
# minimise e'e. The last two solve the moment conditions Z'e = 0 by minimising e'Z(Z'Z)⁻¹Z'e,
# which is the squared length of u = R'⁻¹Z'e for the Cholesky factor R of Z'Z.

"Data and buffers for the search over the state coefficients."
mutable struct Markov
    const basis::MarkovBasis
    const S::Matrix{Float64}          # states at t
    const Slag::Matrix{Float64}       # states at t-1
    const base::Vector{Float64}       # a(β) + Sβ
    const shift::Vector{Float64}      # c
    const φlag::Vector{Float64}
    const sw::Vector{Float64}         # square roots of the weights
    const VP::Matrix{Float64}         # powers of the standardised propensity
    const UP::Matrix{Float64}         # powers of the standardised h
    const B::Matrix{Float64}
    const Bh::Matrix{Float64}
    const h::Vector{Float64}
    const a::Vector{Float64}
    const r::Vector{Float64}          # M_B a
    const e::Vector{Float64}
    const gh::Vector{Float64}
    const A::Matrix{Float64}
    const J::Matrix{Float64}
    const G::Matrix{Float64}
    const d::Vector{Float64}
    const rhs::Vector{Float64}
    const c::Vector{Float64}          # series coefficients
    const T::Matrix{Float64}
    const GT::Matrix{Float64}
    const H::Matrix{Float64}
    const g::Vector{Float64}
    const β::Vector{Float64}
    const trial::Vector{Float64}
    const step::Vector{Float64}
    const curvature::Matrix{Float64}  # secant estimate of the Hessian less J'J
    const Z::Matrix{Float64}          # instruments; no columns under least squares
    const Zw::Matrix{Float64}         # instruments times the square roots of the weights
    const R::Matrix{Float64}          # Cholesky factor of Zw'Zw
    const u::Vector{Float64}
    const Ju::Matrix{Float64}
    scale::Float64                    # e'e, the size against which rounding in the criterion is judged
    μh::Float64
    σh::Float64
    μP::Float64
    σP::Float64
    rank::Int
end

function Markov(basis::MarkovBasis, S::Matrix{Float64}, Slag::Matrix{Float64}, Z::Matrix{Float64} = zeros(size(S, 1), 0))
    n, m = size(S)
    p = length(basis)
    q = size(Z, 2)
    z(dims...) = zeros(dims...)
    return Markov(basis, S, Slag, z(n), z(n), z(n), ones(n), z(n, basis.degree + 1), z(n, basis.degree + 1),
                  z(n, p), z(n, p), z(n), z(n), z(n), z(n), z(n), z(n, m), z(n, m), z(p, p), z(p), z(p), z(p),
                  z(p, m), z(p, m), z(m, m), z(m), z(m), z(m), z(m), z(m, m), Z, z(n, q), z(q, q), z(q), z(q, m),
                  0.0, 0.0, 1.0, 0.0, 1.0, 0)
end

"Fix the centre and scale of `h` (at the coefficients `β`) and of the propensity `P`."
function standardise!(mk::Markov, β::AbstractVector{Float64}, P)
    mul!(mk.h, mk.Slag, β)
    @. mk.h = mk.φlag - mk.h
    mk.μh, mk.σh = moments(mk.h)
    if P !== nothing
        mk.μP, mk.σP = moments(P)
    end
    return mk
end

function moments(x::AbstractVector{Float64})
    μ = sum(x) / length(x)
    σ = sqrt(sum(v -> abs2(v - μ), x) / length(x))
    return μ, (σ > 0 ? σ : 1.0)
end

"Powers of the standardised propensity; `P` is `nothing` without an attrition correction."
function propensity!(mk::Markov, P)
    if P === nothing
        fill!(view(mk.VP, :, 1), 1.0)
    else
        @. mk.r = (P - mk.μP) / mk.σP
        powers!(mk.VP, mk.r)
    end
    return mk
end

"""
    evaluate!(mk, β; jacobian = false)

The criterion `e'e` at `β`. With `jacobian`, also `mk.J = ∂e/∂β'`, `mk.g = J'e` and `mk.H = J'J`.
"""
function evaluate!(mk::Markov, β::AbstractVector{Float64}; jacobian::Bool = false)
    bs, sw, B, UP, VP, h = mk.basis, mk.sw, mk.B, mk.UP, mk.VP, mk.h
    n, m = size(mk.S)
    p = length(bs)
    mul!(h, mk.Slag, β)
    μh, σh = mk.μh, mk.σh
    φlag = mk.φlag
    @inbounds @simd for i in 1:n
        h[i] = (φlag[i] - h[i] - μh) / σh
    end
    powers!(UP, h)
    @inbounds for k in 1:p
        ka, kb = bs.a[k] + 1, bs.b[k] + 1
        @simd for i in 1:n
            B[i, k] = sw[i] * VP[i, ka] * UP[i, kb]
        end
    end
    a, base = mk.a, mk.base
    mul!(a, mk.S, β)
    @inbounds @simd for i in 1:n
        a[i] = sw[i] * (base[i] - a[i])
    end
    BLAS.syrk!('U', 'T', 1.0, B, 0.0, mk.G)
    mul!(mk.rhs, B', a)
    F = psdfactor!(mk.G, mk.d)
    mk.rank = F.rank
    psdsolve!(mk.c, F, mk.d, mk.rhs)
    r, e, shift = mk.r, mk.e, mk.shift
    mul!(r, B, mk.c)
    Q = 0.0
    @inbounds @simd for i in 1:n
        r[i] = a[i] - r[i]
        e[i] = r[i] + sw[i] * shift[i]
        Q += e[i] * e[i]
    end
    mk.scale = Q
    gmm = size(mk.Z, 2) > 0
    if gmm
        mul!(mk.u, mk.Zw', e)
        ldiv!(UpperTriangular(mk.R)', mk.u)
        Q = sum(abs2, mk.u)
    end
    jacobian || return Q

    # ∂e/∂β_j = A_j - B G⁻¹ (B'A_j - B_h'(s_lag,j ∘ r)),  A_j = sw ∘ (-s_j + s_lag,j ∘ ∂g/∂h)
    Bh, gh, A, J, S, Slag = mk.Bh, mk.gh, mk.A, mk.J, mk.S, mk.Slag
    @inbounds for k in 1:p
        ka, kb = bs.a[k] + 1, bs.b[k]
        if kb == 0
            fill!(view(Bh, :, k), 0.0)
        else
            scale = kb / σh
            @simd for i in 1:n
                Bh[i, k] = scale * sw[i] * VP[i, ka] * UP[i, kb]
            end
        end
    end
    mul!(gh, Bh, mk.c)
    @inbounds for j in 1:m
        @simd for i in 1:n
            A[i, j] = -sw[i] * S[i, j] + Slag[i, j] * gh[i]
            J[i, j] = Slag[i, j] * r[i]
        end
    end
    mul!(mk.T, B', A)
    mul!(mk.T, Bh', J, -1.0, 1.0)
    psdsolve!(mk.GT, F, mk.d, mk.T)
    copyto!(J, A)
    mul!(J, B, mk.GT, -1.0, 1.0)
    if gmm
        mul!(mk.Ju, mk.Zw', J)
        ldiv!(UpperTriangular(mk.R)', mk.Ju)
        mul!(mk.g, mk.Ju', mk.u)
        mul!(mk.H, mk.Ju', mk.Ju)
    else
        mul!(mk.g, J', e)
        mul!(mk.H, J', J)
    end
    return Q
end

"""
    instruments!(mk) -> Bool

Weight the instruments and factor their cross-product, once the weights of a fit are set.
Returns `false` when the instruments are collinear.

Collinearity is judged on the rank of the scaled, pivoted factor that the rest of the package
uses. The plain factor kept for the criterion cannot tell: rounding can leave the pivot of a
dependent column just above zero, and the search would then run on moment conditions that are
one short.
"""
function instruments!(mk::Markov)
    q = size(mk.Z, 2)
    q == 0 && return true
    mk.Zw .= mk.sw .* mk.Z
    mul!(mk.R, mk.Zw', mk.Zw)
    psdfactor!(copy(mk.R), zeros(q)).rank == q || return false
    return issuccess(cholesky!(Symmetric(mk.R, :U); check = false))
end

const NOISE = 1e-12          # relative change in the criterion that counts as none

"""
    search!(mk, β0; xtol = 1e-11) -> (Q, converged)

Levenberg–Marquardt from `β0`. The minimiser is left in `mk.β`, with the buffers evaluated there.

Gauss–Newton alone converges linearly here, because `J'J` leaves out the curvature of the
residuals. The matrix `mk.curvature` stands in for that term: it is updated by a symmetric
rank-one secant formula from successive gradients (as in Dennis, Gay and Welsch, 1981), which
makes convergence superlinear. It is kept between searches, so a bootstrap replication starts
from the curvature at the estimate.
"""
function search!(mk::Markov, β0::AbstractVector{Float64}; maxiter::Int = 100, xtol::Float64 = 1e-11)
    m = length(mk.β)
    copyto!(mk.β, β0)
    Q = evaluate!(mk, mk.β; jacobian = true)
    C = mk.curvature
    H, g, damped = copy(mk.H), copy(mk.g), Matrix{Float64}(undef, m, m)
    y, r = zeros(m), zeros(m)
    λ = 1e-4
    converged = false
    moments = size(mk.Z, 2) > 0
    current = true                          # the buffers hold the evaluation at mk.β
    for _ in 1:maxiter
        isfinite(Q) || break
        accepted = false
        while λ < 1e12
            @inbounds for j in 1:m, i in 1:m
                damped[i, j] = H[i, j] + C[i, j] + (i == j ? λ * max(H[i, i], eps()) : 0.0)
            end
            F = cholesky!(Symmetric(damped); check = false)
            if !issuccess(F) && !iszero(C)  # the secant term has made the matrix indefinite: drop it
                fill!(C, 0.0)
                continue
            end
            if issuccess(F)
                mk.step .= g
                ldiv!(F, mk.step)
                @. mk.trial = mk.β - mk.step
                Qtrial = evaluate!(mk, mk.trial; jacobian = true)
                current = false
                # Near the minimum the criterion changes by less than its rounding error, which
                # grows with the number of rows. A step is therefore also taken when it leaves
                # the criterion unchanged to twelve digits; the search ends on the size of the
                # Gauss–Newton step, which comes from the gradient and is far more precise.
                if isfinite(Qtrial) && Qtrial <= Q + NOISE * max(Q, mk.scale)
                    # Secant condition (J'J + C)s = Δg for the step s = -mk.step, imposed once
                    # J'J has settled: a long early step says little about curvature at the minimum.
                    if all(i -> abs(mk.H[i, i] - H[i, i]) <= 0.2 * mk.H[i, i], 1:m)
                        @. y = mk.g - g
                        mul!(r, mk.H, mk.step)
                        mul!(r, C, mk.step, 1.0, 1.0)
                        @. r = y + r
                        denom = -dot(r, mk.step)
                        if abs(denom) > 1e-8 * norm(r) * norm(mk.step)
                            @inbounds for j in 1:m, i in 1:m
                                C[i, j] += r[i] * r[j] / denom
                            end
                        end
                    end
                    copyto!(mk.β, mk.trial)
                    copyto!(H, mk.H)
                    copyto!(g, mk.g)
                    Q = Qtrial
                    current = true
                    λ = max(λ / 10, 1e-12)
                    accepted = true
                    converged = gaussnewton!(mk.step, damped, H, g) <= xtol * (1 + maximum(abs, mk.β)) ||
                                (moments && stationary(H, g, Q, 1e-3 * sqrt(xtol)))
                    break
                end
            end
            λ *= 10
        end
        if !accepted                        # no downhill step at any damping: a stationary point
            converged = gaussnewton!(mk.step, damped, H, g) <= 1e-6 * (1 + maximum(abs, mk.β)) ||
                        (moments && stationary(H, g, Q, 1e-6))
            break
        end
        converged && break
    end
    current || evaluate!(mk, mk.β; jacobian = true)
    return Q, converged
end

# Whether the residual is orthogonal to every column of the Jacobian, to within `tol` as a cosine.
# Moment conditions without a root have a minimum at which the Jacobian is singular; the
# Gauss–Newton step is not defined there, and this is the test that the search has arrived. It is
# not applied to least squares, where the step is always defined and is the stricter test.
function stationary(H::Matrix{Float64}, g::Vector{Float64}, Q::Float64, tol::Float64)
    Q > 0 || return false
    return all(j -> abs(g[j]) <= tol * sqrt(H[j, j] * Q), eachindex(g))
end

# Size of the Gauss–Newton step (J'J)⁻¹J'e. It measures the distance to a stationary point
# whatever the secant term holds, so the search ends on it and not on the step just taken.
function gaussnewton!(step::Vector{Float64}, work::Matrix{Float64}, H::Matrix{Float64}, g::Vector{Float64})
    copyto!(work, H)
    F = cholesky!(Symmetric(work); check = false)
    issuccess(F) || return Inf
    step .= g
    ldiv!(F, step)
    return maximum(abs, step)
end

"""
    subsample(mk, rows, cols = all) -> Markov or nothing

The search problem on a subset of the pairs, and of the variables with their instruments.
[`multistart!`](@ref) explores the criterion on a subset of rows; the leading columns of a
translog problem are the Cobb–Douglas problem nested in it. `nothing` when the instruments are
dependent on the subset, which leaves the problem without a factored weighting matrix.
"""
function subsample(mk::Markov, rows::Vector{Int}, cols = axes(mk.S, 2))
    sub = Markov(mk.basis, mk.S[rows, cols], mk.Slag[rows, cols], size(mk.Z, 2) == 0 ? mk.Z[rows, :] : mk.Z[rows, cols])
    for name in (:base, :shift, :φlag, :sw)
        copyto!(getfield(sub, name), view(getfield(mk, name), rows))
    end
    copyto!(sub.VP, view(mk.VP, rows, :))
    sub.μh, sub.σh, sub.μP, sub.σP = mk.μh, mk.σh, mk.μP, mk.σP
    return instruments!(sub) ? sub : nothing
end

"""
    multistart!(mk, start, explorer = mk) -> (Q, converged)

The criterion can have more than one basin. Search `explorer` (the problem itself, or a subsample
of it) loosely from several points, then polish each distinct minimum on the full problem and
keep the lowest.
"""
function multistart!(mk::Markov, start::Vector{Float64}, explorer::Markov = mk)
    candidates = Vector{Float64}[]
    for scale in (1.0, 0.5, 1.5, 0.0)
        fill!(explorer.curvature, 0.0)
        _, ok = search!(explorer, scale .* start; xtol = 1e-5, maxiter = 40)
        ok || continue
        β = explorer.β
        any(c -> maximum(abs, c .- β) <= 1e-3 * (1 + maximum(abs, β)), candidates) || push!(candidates, copy(β))
    end
    isempty(candidates) && return search!(mk, start)
    best, bestQ, bestok = candidates[1], Inf, false
    for c in candidates
        fill!(mk.curvature, 0.0)
        Q, ok = search!(mk, c)
        if ok && Q < bestQ
            best, bestQ, bestok = copy(mk.β), Q, true
        end
    end
    bestok || return search!(mk, start)
    mk.β == best || return search!(mk, best)
    return bestQ, true
end
