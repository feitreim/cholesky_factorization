using LinearAlgebra
using Test

include("../src/ops.jl")

atol = 1e-8

sizes = [3, 16, 256, 1024]

@testset "cholesky" begin
    A = [0.622548  0.0385103  0.747635  0.314817; 0.61049   0.486353   0.897483  0.0451619; 0.267503  0.983028   0.982042  0.748898; 0.749914  0.187257 0.451923  0.600364]
    @test_throws PosDefException cholesky(A)
    @test_throws AssertionError Ops.cholesky(A)

    A = [1.71172  1.33413  0.80027; 1.33413  1.04237  0.6271; 0.80027  0.6271   0.391646]
    L = cholesky(A).L
    @test norm(L - Ops.cholesky(A)) < atol

    A = Ops.rand_spd(100)
    L = cholesky(A).L
    @test norm(L - Ops.cholesky(A)) < atol

    for n in sizes
        for i in 1:10
            local A = Ops.rand_spd(n)
            local L = cholesky(A).L
            @test norm(L - Ops.cholesky(A)) < atol
        end
    end

    for n in sizes
        for i in 1:10
            local A = Ops.rand_spd_illc(n)
            local L = cholesky(A).L
            @test norm(L - Ops.cholesky(A)) < atol
        end
    end
end

# test spd generation methods
@testset "rand_spd_stability" begin
    for n in sizes
        for i in 1:100
            @test cholesky(Ops.rand_spd(n)) isa Any
        end
    end
end

@testset "determinant" begin
    for n in [8, 16, 32], i in 1:100
        local A = Ops.rand_spd_2(n) # matrices with more stable determinants
        local gt = det(A) # stdlib
        local d = Ops.det(A) # mine
        @test abs(gt - d) < atol
    end
end
