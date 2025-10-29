diary.txt contains a worklog of sorts
choleskyperf.txt contains a log of the performance of my main algorithm.

All the operations are in src/ops.jl
Tests are in /test/runtests.jl
Benchmarks are in /bench/benchmark.jl

Open the Julia REPL and input the following commands:

```
# Press ]
(@v1.12) pkg> activate .

# this will run the tests
(assignment1) pkg> test

# press backspace/delete
julia> using LinearAlgebra

julia> using BenchmarkTools

julia> include("src/ops.jl")

```

now the ops are available in the Ops namespace, so Ops.cholesky(A), Ops.det(A), Ops.rand_spd(n), etc...
You can run the benchmarks:

```
julia> include("bench/benchmark.jl")

julia> tune!(suite)

julia> results = run(suite, verbose=true, seconds=5)
```

beware, the 4096x4096 on the naive trefethen-bau algo takes me 120 seconds. everything else is pretty fast.
