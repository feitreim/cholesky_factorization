module Ops

using LinearAlgebra
using LinearAlgebra.BLAS

"""
Generates a random n x n spd matrix.
"""
#function rand_spd(n::Int)
#    A = rand(n,n); A=A'*A;A=(A + A')/2
#    return A
#end
function rand_spd(n::Int)
    A = rand(n,n)
    return (0.5*(A+A')) + n*I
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

    # Alg 23.1 from Trefethen-Bau
    for k in 1:m
        @assert A[k,k]>0 "matrix A is not SPD because A[$(k),$(k)] = $(A[k,k])."
        for j in k+1:m
            @view(A[j,j:m]) .-= @view(A[k,j:m]) * (A[k,j]/A[k,k])
        end
        @view(A[k, k:m]) ./= sqrt(A[k,k])
    end
    return UpperTriangular(A)
end

end
