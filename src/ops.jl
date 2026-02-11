module Ops

export cholesky

using LinearAlgebra
using LinearAlgebra.BLAS

"""
computes the cholsky decomposition (A = R'R = LL') of A if A is SPD.
returns L, P where P is the permutation matrix for L
"""
function cholesky(A::AbstractMatrix)
    m,n = size(A)

    @assert m==n "matrix dims m,n are not equal, $(m) x $(n)."
    # Uses the block matrix equation
    # |a_11 w'| = |α    0| |1            0 | |α  w'/α|
    # |w    K |   |w/α  I| |0    K-ww'/a_11| |0    I |

    @views for k in 1:m
        @assert A[k,k]>0 "matrix A is not SPD because A[$(k),$(k)] = $(A[k,k])."
        # syr! is a BLAS function:
        # Rank-1 update of the symmetric matrix A with vector x as α*x*transpose(x) + A.
        # first param controls which triangle of A is updated. happens in-place.
        syr!('L', -1.0/A[k,k], A[k+1:m, k], A[k+1:m, k+1:m]) # K-ww'/a_11
        A[k,k] = sqrt(A[k,k]) # α
        scal!(1.0/A[k,k], A[k+1:m, k]) # w/α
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
        A[i,i] = sqrt(A[i,i] - (A[1:i-1,i] ⋅ A[1:i-1,i]))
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


"""
Perform forward substitution to calculate y from Ly=b
"""
function forward_sub(L::LowerTriangular, b::AbstractVector)
    n = size(L,2)
    y = zeros(n)
    @views for i in 1:n
        y[i] += b[i] - y[1:i-1] ⋅ L[i,1:i-1]
        y[i] /= L[i,i]
    end
    return y
end

"""
Perform backward substitution to calculate x from L'x = y
"""
function backward_sub(L::LowerTriangular, y::AbstractVector)
    n = size(L, 1)
    x = zeros(n)
    @views for i in n:-1:1
        x[i] += y[i] - dot(x[i+1:n], L[i+1:n, i])
        x[i] /= L[i, i]
    end
    return x
end
"""
Solve the equation Ax=b for x where A is a symmetric positive definite matrix.
Overwrites A.
"""
function solve(A::AbstractMatrix, b::AbstractVector)
    L = cholesky(A)
    y = forward_sub(L, b)
    x = backward_sub(L, y)
    return x
end

function stdlib_solve(A::AbstractMatrix, b::AbstractVector)
    L = LinearAlgebra.cholesky(A).L
    y = forward_sub(L, b)
    x = backward_sub(L, y)
    return x
end

"""
Solve the equation Ax=b where A is not SPD by taking advantage of A'Ax=A'b
"""
function solve_ls(A::AbstractMatrix, b::AbstractVector)
    b = A'b
    A = A'A
    return solve(A,b)
end

"""
compute the inverse of a lower triangular matrix L
"""
function lt_inv(L::AbstractMatrix)
    n = size(L,1)
    X = zeros(n,n)
    e = zeros(n)
    @views for i in 1:n
        e[i] = 1.0
        X[:, i] = forward_sub(L, e)
        e[i] = 0.0
    end
    return X
end

"""
Find the inverse of symmetric positive definite matrix A
destructive
"""
function inv(A::AbstractMatrix)
    @views begin
        L = cholesky(A)
        Linv = lt_inv(L)
        A .= Linv'Linv
        return A
    end
end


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
Generate a pascal matrix where the first row and column are p and all other values are defined
a_i,j = a_i,j-1 + a_i-1,j
"""
function pascal(p::Number, n::Number)::Matrix{Float64}
    A = zeros(n,n)
    A[:, 1] .= p
    A[1, :] .= p
    for i in 2:n, j in 2:n
        A[i,j] = A[i, j-1] + A[i-1, j]
    end
    return A
end

function special_lls_setup(λ::Number)
    B = [0. 2. 0.; λ λ 0.; λ 0. λ; 0. 1. 1.]
    b = [2;2*λ;2*λ;2]
    x = [1;1;1]
    return B, b, x
end

function q4matrix(n::Number)
    A = zeros(n,n)
    for i in 1:n-1
        A[i,i] = 2
        A[i, i+1] = 1
        A[i+1, i] = 1
    end
    A[n,n]=2
    A[n,1]=1
    A[1,n]=1
    return A
end


end
