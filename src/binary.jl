# Probit and logit by Newton's method, with weights and warm starts.

# Log-likelihood, score and (negative) second derivative with respect to the index.
@inline function probit_terms(η::Float64, d::Float64)
    q = d > 0.5 ? 1.0 : -1.0
    z = q * η
    if z > -5.0
        Φ = normcdf(z)
        λ = normpdf(z) / Φ
        return log(Φ), q * λ, λ * (λ + z)
    else
        ll = normlogcdf(z)
        λ = exp(normlogpdf(z) - ll)
        return ll, q * λ, λ * (λ + z)
    end
end

@inline function logit_terms(η::Float64, d::Float64)
    p = logistic(η)
    ll = d > 0.5 ? -log1pexp(-η) : -log1pexp(η)
    return ll, d - p, p * (1 - p)
end

@inline linkterms(link::Symbol, η, d) = link === :probit ? probit_terms(η, d) : logit_terms(η, d)
@inline cdf(link::Symbol, η) = link === :probit ? normcdf(η) : logistic(η)
@inline pdf(link::Symbol, η) = link === :probit ? normpdf(η) : (p = logistic(η); p * (1 - p))

"Buffers for [`fitbinary!`](@ref)."
struct BinaryWork
    η::Vector{Float64}
    score::Vector{Float64}
    curv::Vector{Float64}
    H::Matrix{Float64}
    g::Vector{Float64}
    δ::Vector{Float64}
    d::Vector{Float64}
    previous::Vector{Float64}
end
BinaryWork(n::Int, K::Int) = BinaryWork(zeros(n), zeros(n), zeros(n), zeros(K, K), zeros(K), zeros(K), zeros(K), zeros(K))

function likelihood!(bw::BinaryWork, γ, X, y, w, link::Symbol)
    mul!(bw.η, X, γ)
    ll = 0.0
    @inbounds for i in eachindex(w)
        if w[i] > 0
            l, s, c = linkterms(link, bw.η[i], y[i])
            ll += w[i] * l
            bw.score[i] = w[i] * s
            bw.curv[i] = w[i] * c
        else
            bw.score[i] = 0.0
            bw.curv[i] = 0.0
        end
    end
    return ll
end

"""
    fitbinary!(γ, X, y, w, link, bw, scratch) -> Bool

Maximum likelihood for `Pr(y = 1) = F(Xγ)` by Newton's method, starting from `γ`. On return
`bw.η = Xγ`. Returns `false` when the iteration does not settle, as under perfect separation.

The iteration ends on the size of the step that would come next. Once a full step is small enough
for the Hessian to have settled (within `sqrt(tol)`), the score at the new point through the
factor already in hand is that next step to first order; when it is within `tol` it is taken and
the fit is done, without the Hessian and the likelihood of a further iteration that would move
nothing.

Only a full Newton step counts. Under separation the steps do not shrink; the Hessian loses rank
in the end, the direction stops pointing uphill and the line search cuts the step to nothing,
which is a stalled search and not a maximum.
"""
function fitbinary!(γ::Vector{Float64}, X::AbstractMatrix{Float64}, y::Vector{Float64}, w::Vector{Float64},
                    link::Symbol, bw::BinaryWork, scratch::Scratch; maxiter::Int = 50, tol::Float64 = 1e-8)
    ll = likelihood!(bw, γ, X, y, w, link)
    mul!(bw.g, X', bw.score)
    for _ in 1:maxiter
        wcross!(bw.H, nothing, X, nothing, bw.curv, scratch)
        F = psdfactor!(bw.H, bw.d)
        psdsolve!(bw.δ, F, bw.d, bw.g)
        settled = maximum(abs, bw.δ) <= sqrt(tol) * (1 + maximum(abs, γ))
        copyto!(bw.previous, γ)
        step = 1.0
        llnew = ll
        for _ in 1:20                       # the likelihood is concave: halve a step that lowers it
            @. γ = bw.previous + step * bw.δ
            llnew = likelihood!(bw, γ, X, y, w, link)
            (isfinite(llnew) && llnew >= ll - 1e-10 * abs(ll)) && break
            step /= 2
        end
        ll = llnew
        mul!(bw.g, X', bw.score)
        (settled && step == 1.0) || continue
        psdsolve!(bw.δ, F, bw.d, bw.g)
        if maximum(abs, bw.δ) <= tol * (1 + maximum(abs, γ))
            γ .+= bw.δ
            mul!(bw.η, X, γ)
            return all(isfinite, γ) && maximum(abs, γ) < 1e6
        end
    end
    return false
end
