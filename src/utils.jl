function unitary_itensor(s1::Index, s2::Index)
    Rand=rand(ComplexF64, 4, 4)
    u,s,v=svd(Rand)
    M=u*v
    return op(M, [s1, s2])
end



function unitary_gate(s1::Index, s2::Index; delt=0.1)
    M = Matrix{ComplexF64}(I, 4, 4)
    Id=op(M, [s1, s2])
    Rand = randn(Float64, 4, 4) .+ (1im .* randn(Float64, 4, 4))
    R = op(Rand, [s1, s2])
    R*=delt
    R .+= Id 
    U, S, V = svd(R, [s1',s2'], lefttags="Bond, u", righttags="Bond, v")
    bl = filter(i->hastags(i,"Bond, u"), inds(U))
    br = filter(i->hastags(i,"Bond, v"), inds(V))
    U = U * delta(bl, br)
    return U*V
end


    
function adjoint_gate(U::ITensor)
    Uh=swapprime(dag(U), 1=>0) 
    return Uh
end


function applygate(x::ITensor, y::ITensor)
    return replaceprime(contract(x', y), 2=>1)
end


function projection_on_tangentspace(x::ITensor, vec::ITensor)
    skew = applygate(adjoint_gate(vec),x) + applygate(adjoint_gate(x),vec)
    vecproj=vec - 0.5 * applygate(x, skew)
    return vecproj
end

#svd is one possible choice for the retraction (mapping tensor into the unitary manifold)
#=
inds = s_i, s_j, s'_i, s'_j

          s'_i |       | s'_j
               |       |
          _____|_______|_____
          |                 |
          |        T        |
          |_________________|
               |       |
             s_i       s_j


SVD w.r.t. primed indices = horizontal cut

          s'_i |       | s'_j
               |       |
          _____|_______|_____
          |                 |
          |        U        |
          |_________________|
                    |
                    α
                    |
                   Λ
                    |
                    α
          _____ ____|_____ ____
          |                 |
          |       V†        |
          |_________________|
               |       |
             s_i       s_j
=#

function retraction_on_unitarymanifold(x::ITensor)
    linds=filter(i->hasplev(i,1),inds(x))
    U, _, V = svd(x,linds)
    bl = filter(i->hastags(i,"Link,u"), inds(U))
    br = filter(i->hastags(i,"Link,v"), inds(V))
    U = U * delta(bl, br)
    return U*V
end



function inner_product(x::ITensor, y::ITensor)
    return tr(applygate(adjoint_gate(x), y))
end


#=
function isunitary_gate(U::ITensor, psi::MPS)
    Uh=adjoint_gate(U) 
    Id=apply(Uh, U) 
    Idpsi=replaceprime(apply(Id, psi), 2=>1) 
    println("gate isunitary: ", isapprox(Idpsi, psi))
end
=#
