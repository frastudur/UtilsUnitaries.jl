module UtilsUnitaries
using LinearAlgebra
using ITensors
using ITensorMPS

include("utils.jl")

export 
adjoint_gate,
unitary_gate,
applygate,
projection_on_tangentspace,
retraction_on_unitarymanifold,
inner_product #Frobenius 
end