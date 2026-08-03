"""
    ExaModelsAMPL

Write an `ExaModels.ExaModel` to AMPL's `.nl` interchange format, so the
model can be consumed by any ASL-based tool (AMPL solvers, AmplNLReader.jl,
...) without building a JuMP model first.

The nonlinear expressions are emitted by walking the parameterized
expression trees at each data point; subtrees that do not reference the
decision variables are evaluated numerically and emitted as constants
(problem parameters are therefore baked in at write time).

Limitations of this first version:
- constraint augmentations (`@add_con!`) are supported for scalar integer
  index expressions;
- named subexpressions and external oracles are not supported;
- every variable is declared nonlinear (valid, slightly conservative for ASL).
"""
module ExaModelsAMPL

import ExaModels
import ExaModels: AbstractNode, Node1, Node2, Var, ParameterNode, Constant

export write_nl

# --- ASL opcodes -------------------------------------------------------------

const OP2 = Dict{Any,Int}(
    (+) => 0, (-) => 1, (*) => 2, (/) => 3, rem => 4, (^) => 5,
    atan => 48, min => 11, max => 12,
)
const OP1 = Dict{Any,Int}(
    (-) => 16, abs => 15, sqrt => 39, sin => 41, cos => 46, tan => 38,
    sinh => 40, cosh => 45, tanh => 37, asin => 51, acos => 53, atan => 49,
    asinh => 50, acosh => 52, atanh => 47, log => 43, log10 => 42, exp => 44,
)

# --- expression analysis -----------------------------------------------------

has_x(::Var) = true
has_x(::Constant) = false
has_x(::ParameterNode) = false
has_x(n::Node1) = has_x(n.inner)
has_x(n::Node2) = has_x(n.inner1) || has_x(n.inner2)
has_x(::Any) = false           # data sources / indexed data / raw numbers

varindex(v::Var, p) = v.i isa Int ? v.i : Int(v.i(p, nothing, nothing))

collect_vars!(s::Set{Int}, v::Var, p) = push!(s, varindex(v, p))
collect_vars!(s::Set{Int}, n::Node1, p) = collect_vars!(s, n.inner, p)
function collect_vars!(s::Set{Int}, n::Node2, p)
    collect_vars!(s, n.inner1, p); collect_vars!(s, n.inner2, p)
end
collect_vars!(::Set{Int}, ::Any, p) = nothing

# --- expression emission (Polish prefix) -------------------------------------

num(io, v) = println(io, "n", Float64(v))

function emit(io, n, p, θ)
    if !has_x(n)
        return num(io, n isa AbstractNode ? n(p, nothing, θ) : n)
    end
    _emit(io, n, p, θ)
end

_emit(io, v::Var, p, θ) = println(io, "v", varindex(v, p) - 1)      # 0-based

function _emit(io, n::Node1{F}, p, θ) where {F}
    f = F.instance
    haskey(OP1, f) || error("ExaModelsAMPL: unsupported unary operation $f")
    f === abs2 && error("unreachable")
    println(io, "o", OP1[f])
    emit(io, n.inner, p, θ)
end

function _emit(io, n::Node1{typeof(abs2)}, p, θ)
    println(io, "o5")                 # x^2 as general pow
    emit(io, n.inner, p, θ)
    num(io, 2.0)
end

function _emit(io, n::Node2{F}, p, θ) where {F}
    f = F.instance
    haskey(OP2, f) || error("ExaModelsAMPL: unsupported binary operation $f")
    println(io, "o", OP2[f])
    emit(io, n.inner1, p, θ)
    emit(io, n.inner2, p, θ)
end

# sum of a list of (tree, datapoint) terms
function emit_sum(io, terms, θ)
    if length(terms) == 1
        t, p = terms[1]
        emit(io, t, p, θ)
    elseif length(terms) == 2         # OPSUMLIST requires >= 3 operands
        println(io, "o0")
        emit(io, terms[1][1], terms[1][2], θ)
        emit(io, terms[2][1], terms[2][2], θ)
    else
        println(io, "o54")            # OPSUMLIST
        println(io, length(terms))
        for (t, p) in terms
            emit(io, t, p, θ)
        end
    end
end

# --- row/objective assembly --------------------------------------------------

aug_row(f, a, p) = f.o0 + (a.first isa Int ? a.first : Int(a.first(p, nothing, nothing)))

function assemble(m::ExaModels.ExaModel)
    ncon = m.meta.ncon
    rows = [Vector{Tuple{Any,Any}}() for _ in 1:ncon]   # (tree, datapoint)
    objs = Vector{Tuple{Any,Any}}()

    for o in m.objs
        tree = o.f.f
        for p in o.itr
            push!(objs, (tree, p))
        end
    end
    for c in m.cons
        if c isa ExaModels.ConstraintAugmentation
            tree = c.f.f              # Pair: idx => value
            tree isa Pair || error("ExaModelsAMPL: unsupported augmentation tree $(typeof(tree))")
            for p in c.itr
                r = aug_row(c.f, tree, p)
                push!(rows[r], (tree.second, p))
            end
        else
            tree = c.f.f
            o0 = c.f.o0
            for (j, p) in enumerate(c.itr)
                push!(rows[o0 + j], (tree, p))
            end
        end
    end
    return rows, objs
end

# --- bounds segments ---------------------------------------------------------

function bound_line(io, lb, ub)
    if lb == ub
        println(io, "4 ", Float64(lb))
    elseif isfinite(lb) && isfinite(ub)
        println(io, "0 ", Float64(lb), " ", Float64(ub))
    elseif isfinite(ub)
        println(io, "1 ", Float64(ub))
    elseif isfinite(lb)
        println(io, "2 ", Float64(lb))
    else
        println(io, "3")
    end
end

# --- main entry --------------------------------------------------------------

"""
    write_nl(path::AbstractString, m::ExaModels.ExaModel)

Write `m` in AMPL `.nl` (text) format to `path`. Returns `path`.
"""
function write_nl(path::AbstractString, m::ExaModels.ExaModel)
    θ = m.θ
    nvar, ncon = m.meta.nvar, m.meta.ncon
    lvar, uvar = Array(m.meta.lvar), Array(m.meta.uvar)
    lcon, ucon = Array(m.meta.lcon), Array(m.meta.ucon)
    x0 = Array(m.meta.x0)

    rows, objs = assemble(m)

    # sparsity: variables per row / objective
    rowvars = [Set{Int}() for _ in 1:ncon]
    for r in 1:ncon, (t, p) in rows[r]
        collect_vars!(rowvars[r], t, p)
    end
    objvars = Set{Int}()
    for (t, p) in objs
        collect_vars!(objvars, t, p)
    end
    nnzj = sum(length, rowvars; init = 0)
    nnzg = length(objvars)
    neq = count(i -> lcon[i] == ucon[i], 1:ncon)
    nrange = count(i -> isfinite(lcon[i]) && isfinite(ucon[i]) && lcon[i] != ucon[i], 1:ncon)

    open(path, "w") do io
        # header (all variables declared nonlinear in objective and constraints)
        println(io, "g3 1 1 0\t# problem exa")
        println(io, " ", nvar, " ", ncon, " 1 ", nrange, " ", neq, " 0")
        println(io, " ", ncon, " 1")
        println(io, " 0 0")
        println(io, " ", nvar, " ", nvar, " ", nvar)
        println(io, " 0 0 0 1")
        println(io, " 0 0 0 0 0")
        println(io, " ", nnzj, " ", nnzg)
        println(io, " 0 0")
        println(io, " 0 0 0 0 0")

        # constraint nonlinear parts
        for r in 1:ncon
            println(io, "C", r - 1)
            if isempty(rows[r])
                num(io, 0.0)
            else
                emit_sum(io, rows[r], θ)
            end
        end
        # objective (0 = minimize, 1 = maximize)
        println(io, "O0 ", m.meta.minimize ? 0 : 1)
        if isempty(objs)
            num(io, 0.0)
        else
            emit_sum(io, objs, θ)
        end
        # initial primal point
        nz = findall(!iszero, x0)
        println(io, "x", length(nz))
        for i in nz
            println(io, i - 1, " ", Float64(x0[i]))
        end
        # constraint and variable bounds
        println(io, "r")
        for i in 1:ncon
            bound_line(io, lcon[i], ucon[i])
        end
        println(io, "b")
        for i in 1:nvar
            bound_line(io, lvar[i], uvar[i])
        end
        # Jacobian column counts (cumulative, first nvar-1 columns)
        colcount = zeros(Int, nvar)
        for s in rowvars, i in s
            colcount[i] += 1
        end
        println(io, "k", nvar - 1)
        acc = 0
        for i in 1:nvar-1
            acc += colcount[i]
            println(io, acc)
        end
        # Jacobian linear parts (zero coefficients; sparsity carrier)
        for r in 1:ncon
            isempty(rowvars[r]) && continue
            println(io, "J", r - 1, " ", length(rowvars[r]))
            for i in sort(collect(rowvars[r]))
                println(io, i - 1, " 0")
            end
        end
        # objective gradient linear part
        if !isempty(objvars)
            println(io, "G0 ", length(objvars))
            for i in sort(collect(objvars))
                println(io, i - 1, " 0")
            end
        end
    end
    return path
end

end # module
