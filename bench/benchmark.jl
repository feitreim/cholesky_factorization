using LinearAlgebra
using BenchmarkTools

include("../src/ops.jl")

suite = BenchmarkGroup()

suite["chol"] = BenchmarkGroup(["cholesky decomp"])

for n in [16, 256, 1024]
    suite["chol"]["trefethen-bau"][n] = @benchmarkable Ops.cholesky_naive(S) setup=(S=Ops.rand_spd($n)) evals=1
    suite["chol"]["vectorized"][n] = @benchmarkable Ops.cholesky(S) setup=(S=Ops.rand_spd($n)) evals=1
    suite["chol"]["crout"][n] = @benchmarkable Ops.cholesky_crout(S) setup=(S=Ops.rand_spd($n)) evals=1
    suite["chol"]["stdlib"][n] = @benchmarkable cholesky!(S) setup=(S=Ops.rand_spd($n)) evals=1
end
