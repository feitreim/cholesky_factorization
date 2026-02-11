module assignment1

include("ops.jl")

# Re-export Ops module so it's available when you do `using assignment1`
using .Ops
export Ops
export cholesky

end
