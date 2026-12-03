# Weighted least squares on normal equations, tolerant of collinear columns.

const BLOCK = 1024          # rows scaled and passed to BLAS at a time
const RANKTOL = 1e-11       # a column is dropped when 1 - R² on the columns before it falls below this

"Scratch space for [`wcross!`](@ref): a block of scaled rows, their indices and square-root weights."
struct Scratch
    rowsbuf::Matrix{Float64}
    scale::Vector{Float64}
    index::Vector{Int}
end
Scratch(K::Int) = Scratch(Matrix{Float64}(undef, BLOCK, K), Vector{Float64}(undef, BLOCK), Vector{Int}(undef, BLOCK))

"""
    wcross!(G, b, X, y, w, scratch)

`G = X'WX` (upper triangle) and, unless `b` is `nothing`, `b = X'Wy`. Rows of zero weight are
skipped, so a bootstrap replication costs in proportion to the firms it draws.
"""
function wcross!(G::Matrix{Float64}, b, X::AbstractMatrix{Float64}, y, w::Vector{Float64}, s::Scratch)
    n, K = size(X)
    fill!(G, 0.0)
    b === nothing || fill!(b, 0.0)
    buf, scale, index = s.rowsbuf, s.scale, s.index
    i = 0
    @inbounds while i < n
        k = 0
        while i < n && k < BLOCK
            i += 1
            if w[i] > 0
                k += 1
                index[k] = i
                scale[k] = sqrt(w[i])
            end
        end
        k == 0 && continue
        for j in 1:K, q in 1:k
            buf[q, j] = scale[q] * X[index[q], j]
        end
        V = view(buf, 1:k, 1:K)
        BLAS.syrk!('U', 'T', 1.0, V, 1.0, G)
        if b !== nothing
            for q in 1:k
                scale[q] *= y[index[q]]
            end
            BLAS.gemv!('T', 1.0, V, view(scale, 1:k), 1.0, b)
        end
    end
    return G
end

"""
    psdfactor!(G, d)

Pivoted Cholesky factor of the positive semi-definite `G` (upper triangle, overwritten) after
scaling it to a unit diagonal; `d` receives the scale. The factor's rank counts the columns that
are not linear combinations of others.
"""
function psdfactor!(G::Matrix{Float64}, d::Vector{Float64})
    K = length(d)
    @inbounds for j in 1:K
        d[j] = G[j, j] > 0 ? inv(sqrt(G[j, j])) : 0.0
    end
    @inbounds for j in 1:K, i in 1:j
        G[i, j] *= d[i] * d[j]
    end
    return cholesky!(Symmetric(G, :U), RowMaximum(); tol = RANKTOL, check = false)
end

"Solve `G x = b` given [`psdfactor!`](@ref); coefficients of dropped columns are zero."
function psdsolve!(x::AbstractVector{Float64}, F::CholeskyPivoted, d::Vector{Float64}, b::AbstractVector{Float64})
    r, p = F.rank, F.piv
    z = Vector{Float64}(undef, r)
    @inbounds for k in 1:r
        z[k] = d[p[k]] * b[p[k]]
    end
    U = UpperTriangular(view(F.factors, 1:r, 1:r))
    ldiv!(U', z)
    ldiv!(U, z)
    fill!(x, 0.0)
    @inbounds for k in 1:r
        x[p[k]] = z[k] * d[p[k]]
    end
    return x
end

function psdsolve!(X::AbstractMatrix{Float64}, F::CholeskyPivoted, d::Vector{Float64}, B::AbstractMatrix{Float64})
    for j in axes(B, 2)
        psdsolve!(view(X, :, j), F, d, view(B, :, j))
    end
    return X
end

"The generalised inverse matching [`psdsolve!`](@ref): zero rows and columns where a column was dropped."
function psdinverse(G::AbstractMatrix{Float64})
    K = size(G, 1)
    d = Vector{Float64}(undef, K)
    F = psdfactor!(Matrix(Symmetric(G, :U)), d)
    return psdsolve!(Matrix{Float64}(undef, K, K), F, d, Matrix{Float64}(I, K, K))
end

"""
Generalised inverse of a square matrix that need not be symmetric, such as the Jacobian of a set
of estimating equations. Rows and columns are scaled by the diagonal first, and directions with a
relative singular value below `RANKTOL` are left out.
"""
function scaledinverse(G::AbstractMatrix{Float64})
    d = [g != 0 ? inv(sqrt(abs(g))) : 1.0 for g in diag(G)]
    return d .* pinv(d .* G .* d'; rtol = RANKTOL) .* d'
end
