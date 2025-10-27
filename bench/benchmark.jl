using LinearAlgebra
using BenchmarkTools

include("../src/ops.jl")

suite = BenchmarkGroup()

suite["chol"] = BenchmarkGroup(["cholesky decomp"])

for n in [10, 64, 100, 128, 256, 512, 1000, 1024]
    suite["chol"]["$(n)x$(n)"] = @benchmarkable Ops.cholesky(S) setup=(S=Ops.rand_spd(n))
end
