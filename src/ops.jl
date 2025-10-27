module Ops

using LinearAlgebra
using LinearAlgebra.BLAS

"""
Generates a random n x n spd matrix.
"""
function rand_spd(n::Int)
    A = rand(n,n)
    return (0.5*(A+A')) + n*I
end

function rand_spd_2(n::Int)
    A = rand(n,n)
    return A * A'
end

function rand_spd_illc(n::Int)
    A = rand(n,n)
    return (A*A')+I
end


"""
computes the cholsky decomposition (A = R^*R = LL^*) of A if A is SPD.
returns L, P where P is the permutation matrix for L
"""
function cholesky(A::AbstractMatrix)
    m,n = size(A)
    @assert m==n "matrix dims m,n are not equal, $(m) x $(n)."

    @views for k in 1:m
        @assert A[k,k]>0 "matrix A is not SPD because A[$(k),$(k)] = $(A[k,k])."
        syr!('L', -1.0/A[k,k], A[k+1:m, k], A[k+1:m, k+1:m])
        A[k,k] = sqrt(A[k,k])
        scal!(1.0/A[k,k], A[k+1:m, k])
    end
    return LowerTriangular(A)
end

"""
My original 0 alloc cholesky algorithm.
"""
function cholesky_naive(A::AbstractMatrix)
    m,n = size(A)
    @assert m==n "matrix dims m,n are not equal, $(m) x $(n)."

    # Alg 23.1 from Trefethen-Bau
    @views for k in 1:m
        @assert A[k,k]>0 "matrix A is not SPD because A[$(k),$(k)] = $(A[k,k])."
        for j in k+1:m
            #A[j,j:m] .-= A[k,j:m] * (A[k,j]/A[k,k])
            blascopy!(m-j+1, A[k, j:m], stride(A,2), A[j:m, k], stride(A,1))
            scal!(A[k,j]/A[k,k], A[j:m, k])
            A[j, j:m] .-= A[j:m, k]
        end
        A[k, k:m] ./= sqrt(A[k,k])
    end
    return UpperTriangular(A)
end

"""
Implementation of the cholesky_crout algorithm, not really my own and not claiming it as such,
used as a performance baseline for something that isnt implemented directly in C/FORTRAN.
"""
function cholesky_crout(A::AbstractMatrix)
    m,n = size(A)
    @assert m==n "matrix dims m,n are not equal, $(m) x $(n)."

    # Cholesky-Crout algorithm
    @views for i in 1:m
        A[i,i] = sqrt(A[i,i] - dot(A[1:i-1,i], A[1:i-1,i]))
        A[i, i+1:m] = (reshape(A[i, i+1:m], 1, m-i) - A[1:i-1,i]' * A[1:i-1,i+1:m]) / A[i,i]
    end

    return UpperTriangular(A)
end

"""
Compute the determinant of A by cholesky factorizing it.
non-destructive.
"""
function det(A::AbstractMatrix)
    # det(A) = det(LL') = det(L) * det(L')
    # det(L) = det(L')
    L = cholesky(deepcopy(A))
    return det(L)^2
end

"""
Compute the determinant of a triangular matrix, like a cholesky factor.
The determinant of a triangular matrix is the product of the main diagonal.
"""
function det(A::Union{UpperTriangular, LowerTriangular})
    prod = A[1,1]
    for k in 2:size(A,1)
        prod *= A[k,k]
    end
    return prod
end


end
