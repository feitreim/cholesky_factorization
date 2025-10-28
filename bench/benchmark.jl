using LinearAlgebra
using BenchmarkTools

include("../src/ops.jl")

suite = BenchmarkGroup()

suite["chol"] = BenchmarkGroup(["cholesky decomp"])

for n in [8, 16, 256, 512, 1024, 2048, 4096, 8192, 16484]
    suite["chol"]["trefethen-bau"][n] = @benchmarkable Ops.cholesky_naive(S) setup=(S=Ops.rand_spd($n)) evals=1
    suite["chol"]["vectorized"][n] = @benchmarkable Ops.cholesky(S) setup=(S=Ops.rand_spd($n)) evals=1
    suite["chol"]["crout"][n] = @benchmarkable Ops.cholesky_crout(S) setup=(S=Ops.rand_spd($n)) evals=1
    suite["chol"]["stdlib"][n] = @benchmarkable cholesky!(S) setup=(S=Ops.rand_spd($n)) evals=1
end

for n in [16, 256, 1024]
    suite["solve"][n] = @benchmarkable Ops.solve(U, v) setup=(U=Ops.rand_spd($n); v=rand($n)) evals=1
    suite["backward_sub"][n] = @benchmarkable Ops.forward_sub(L, v) setup=(U=Ops.rand_spd($n);L=Ops.cholesky(U); v=rand($n)) evals=1
    suite["forward_sub"][n] = @benchmarkable Ops.backward_sub(L, v) setup=(U=Ops.rand_spd($n);L=Ops.cholesky(U); v=rand($n)) evals=1
    suite["lt_inv"][n] = @benchmarkable Ops.lt_inv(L) setup=(A=Ops.rand_spd($n);L=Ops.cholesky(A)) evals=1
    suite["inv"][n] = @benchmarkable Ops.inv(A) setup=(A=Ops.rand_spd($n)) evals=1
    suite["det"][n] = @benchmarkable Ops.det(S) setup=(S=Ops.rand_spd($n)) evals=1
end
