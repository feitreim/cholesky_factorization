using LinearAlgebra
using Test

include("../src/ops.jl")

atol = 1e-5

# test spd generation methods
@testset "rand_spd_stability" begin
    for n in [2, 16, 64, 100, 256, 512, 1000]
        for i in 1:1000
            @test cholesky(Ops.rand_spd(n)) isa Any
        end
    end
end


@testset "cholesky" begin
    A = [0.622548  0.0385103  0.747635  0.314817; 0.61049   0.486353   0.897483  0.0451619; 0.267503  0.983028   0.982042  0.748898; 0.749914  0.187257 0.451923  0.600364]
    @test_throws PosDefException cholesky(A)
    @test_throws AssertionError Ops.cholesky(A)

    A = [1.71172  1.33413  0.80027; 1.33413  1.04237  0.6271; 0.80027  0.6271   0.391646]
    U = cholesky(A).U
    @test norm(U - Ops.cholesky(A)) < atol

    A = Ops.rand_spd(100)
    U = cholesky(A).U
    @test norm(U - Ops.cholesky(A)) < atol

    for n in [3, 10, 16, 64, 100, 128, 256, 512, 1000, 1024]
        for i in 1:10
            local A = Ops.rand_spd(n)
            local U = cholesky(A).U
            @test norm(U - Ops.cholesky(A)) < atol
        end
    end

    for n in [3, 10, 16, 64, 100, 128, 256, 512, 1000, 1024]
        for i in 1:10
            local A = Ops.rand_spd_illc(n)
            local U = cholesky(A).U
            @test norm(U - Ops.cholesky(A)) < atol
        end
    end
end
