"""
    ExaModelsAMPL

Write an `ExaModels.ExaModel` to AMPL's `.nl` interchange format, so the
model can be consumed by any ASL-based tool (AMPL solvers, AmplNLReader.jl,
...) without building a JuMP model first.

The nonlinear expressions are emitted by walking the parameterized
expression trees at each data point; subtrees that do not reference the
decision variables are evaluated numerically and emitted as constants
(problem parameters are therefore baked in at write time).

Every variable is declared nonlinear in both objective and constraints,
which is valid (if slightly conservative) for ASL and removes any need to
reorder columns.
"""
module ExaModelsAMPL

import ExaModels
import ExaModels:
    AbstractNode,
    Node1,
    Node2,
    Var,
    ParameterNode,
    Constant,
    Null,
    SumNode,
    ProdNode,
    DataSource,
    DataIndexed,
    ParameterSource

export write_nl

# --- errors ------------------------------------------------------------------

struct UnsupportedOperation <: Exception
    f::Any
    arity::Int
end
Base.showerror(io::IO, e::UnsupportedOperation) = print(
    io,
    "ExaModelsAMPL: the $(e.arity)-argument operation `$(e.f)` has no AMPL .nl ",
    "equivalent and no exact rewrite; the model cannot be written.",
)

struct UnsupportedNode <: Exception
    T::Any
end
Base.showerror(io::IO, e::UnsupportedNode) = print(
    io,
    "ExaModelsAMPL: unhandled expression node type `$(e.T)`. Refusing to write ",
    "rather than silently treating it as a constant.",
)

# --- ASL opcodes (Gay, `opcode.hd`) ------------------------------------------

const O_PLUS = 0
const O_MINUS = 1
const O_MULT = 2
const O_DIV = 3
const O_REM = 4
const O_POW = 5
const O_MINLIST = 11
const O_MAXLIST = 12
const O_FLOOR = 13
const O_CEIL = 14
const O_ABS = 15
const O_UMINUS = 16
const O_LT = 22
const O_GE = 28
const O_GT = 29
const O_IFNL = 35
const O_TANH = 37
const O_TAN = 38
const O_SQRT = 39
const O_SINH = 40
const O_SIN = 41
const O_LOG10 = 42
const O_LOG = 43
const O_EXP = 44
const O_COSH = 45
const O_COS = 46
const O_ATANH = 47
const O_ATAN2 = 48
const O_ATAN = 49
const O_ASINH = 50
const O_ASIN = 51
const O_ACOSH = 52
const O_ACOS = 53
const O_SUMLIST = 54

# Unary operations that map one-to-one onto an ASL opcode.
const OP1 = Dict{Any,Int}(
    (-) => O_UMINUS,
    abs => O_ABS,
    sqrt => O_SQRT,
    exp => O_EXP,
    log => O_LOG,
    log10 => O_LOG10,
    sin => O_SIN,
    cos => O_COS,
    tan => O_TAN,
    asin => O_ASIN,
    acos => O_ACOS,
    atan => O_ATAN,
    sinh => O_SINH,
    cosh => O_COSH,
    tanh => O_TANH,
    asinh => O_ASINH,
    acosh => O_ACOSH,
    atanh => O_ATANH,
    floor => O_FLOOR,
    ceil => O_CEIL,
)

# Binary operations that map one-to-one onto a *fixed-arity* ASL opcode.
# `min`/`max` are deliberately absent: ASL's MINLIST/MAXLIST are list
# operators and need an operand count (see `emit_binary`).
const OP2 = Dict{Any,Int}(
    (+) => O_PLUS,
    (-) => O_MINUS,
    (*) => O_MULT,
    (/) => O_DIV,
    rem => O_REM,
    (^) => O_POW,
    atan => O_ATAN2,
)

# --- low-level writing -------------------------------------------------------

# A `.nl` file for a large model is tens of millions of short tokens, and
# `print(::IO, ::Float64)` allocates ~430 bytes per call (`print(::IO, ::Int)`
# ~80). Formatting into a reusable byte buffer instead keeps the whole write
# allocation-free apart from the buffer itself.
mutable struct Buffered{IOT<:IO}
    io::IOT
    buf::Vector{UInt8}
    pos::Int          # 1-based index of the next free byte
end
Buffered(io::IO; cap::Int = 1 << 20) = Buffered(io, Vector{UInt8}(undef, cap), 1)

function flushbuf!(w::Buffered)
    if w.pos > 1
        GC.@preserve w unsafe_write(w.io, pointer(w.buf), UInt(w.pos - 1))
        w.pos = 1
    end
    nothing
end

@inline room!(w::Buffered, n::Int) = (w.pos + n > length(w.buf) && flushbuf!(w); nothing)

@inline function putbyte!(w::Buffered, b::UInt8)
    room!(w, 1)
    @inbounds w.buf[w.pos] = b
    w.pos += 1
    nothing
end

@inline function putstr!(w::Buffered, s::String)
    n = ncodeunits(s)
    if n > length(w.buf)          # longer than the buffer: bypass it
        flushbuf!(w)
        write(w.io, s)
        return nothing
    end
    room!(w, n)
    for k = 1:n
        @inbounds w.buf[w.pos+k-1] = codeunit(s, k)
    end
    w.pos += n
    nothing
end

@inline function putint!(w::Buffered, v::Integer)
    room!(w, 24)
    x = Int64(v)
    if x < 0
        @inbounds w.buf[w.pos] = UInt8('-')
        w.pos += 1
        x = -x
    end
    n = ndigits(x)
    p = w.pos + n - 1
    while true
        x, r = divrem(x, 10)
        @inbounds w.buf[p] = UInt8('0') + (r % UInt8)
        p -= 1
        x == 0 && break
    end
    w.pos += n
    nothing
end

# Shortest round-trippable form, matching what `print` would produce.
@inline function putfloat!(w::Buffered, v::Float64)
    room!(w, 32)
    w.pos = Base.Ryu.writeshortest(w.buf, w.pos, v)
    nothing
end

@inline nl!(w::Buffered) = putbyte!(w, UInt8('\n'))
@inline sp!(w::Buffered) = putbyte!(w, UInt8(' '))

@inline opcode(w, code::Int) = (putbyte!(w, UInt8('o')); putint!(w, code); nl!(w))
@inline num(w, v) = (putbyte!(w, UInt8('n')); putfloat!(w, Float64(v)); nl!(w))
@inline count_line(w, k::Int) = (putint!(w, k); nl!(w))

# --- expression analysis -----------------------------------------------------

# `has_x` decides whether a subtree references any decision variable. A subtree
# that does not is evaluated numerically at write time. Getting this wrong in
# the "false" direction silently bakes a variable into a constant, so every node
# type is listed explicitly and anything unrecognised raises.
has_x(::Var) = true
has_x(::Constant) = false
has_x(::Null) = false
has_x(::ParameterNode) = false
has_x(::ParameterSource) = false
has_x(::DataSource) = false
has_x(::DataIndexed) = false
has_x(n::Node1) = has_x(n.inner)
has_x(n::Node2) = has_x(n.inner1) || has_x(n.inner2)
has_x(n::SumNode) = any(has_x, n.inners)
has_x(n::ProdNode) = any(has_x, n.inners)
has_x(::Val) = false
has_x(::Real) = false
has_x(n::AbstractNode) = throw(UnsupportedNode(typeof(n)))
has_x(::Any) = false

varindex(v::Var, p, θ) = v.i isa Int ? v.i : Int(v.i(p, NOX, θ))

# Appends every variable index the subtree references; duplicates are fine, the
# caller sorts and deduplicates once per row.
collect_vars!(s::Vector{Int}, v::Var, p, θ) = push!(s, varindex(v, p, θ))
collect_vars!(s::Vector{Int}, n::Node1, p, θ) = collect_vars!(s, n.inner, p, θ)
function collect_vars!(s::Vector{Int}, n::Node2, p, θ)
    collect_vars!(s, n.inner1, p, θ)
    collect_vars!(s, n.inner2, p, θ)
end
function collect_vars!(s::Vector{Int}, n::SumNode, p, θ)
    for c in n.inners
        collect_vars!(s, c, p, θ)
    end
    s
end
function collect_vars!(s::Vector{Int}, n::ProdNode, p, θ)
    for c in n.inners
        collect_vars!(s, c, p, θ)
    end
    s
end
collect_vars!(::Vector{Int}, ::Constant, p, θ) = nothing
collect_vars!(::Vector{Int}, ::Null, p, θ) = nothing
collect_vars!(::Vector{Int}, ::ParameterNode, p, θ) = nothing
collect_vars!(::Vector{Int}, ::ParameterSource, p, θ) = nothing
collect_vars!(::Vector{Int}, ::DataSource, p, θ) = nothing
collect_vars!(::Vector{Int}, ::DataIndexed, p, θ) = nothing
collect_vars!(::Vector{Int}, ::Val, p, θ) = nothing
collect_vars!(::Vector{Int}, n::AbstractNode, p, θ) = throw(UnsupportedNode(typeof(n)))
collect_vars!(::Vector{Int}, ::Any, p, θ) = nothing

# --- constant folding --------------------------------------------------------

# Variable-free subtrees are evaluated numerically. ExaModels' node callables
# take `(datapoint, x, θ)`; `SumNode`/`ProdNode` require `x` to be an
# `AbstractVector`, so an empty vector stands in for the (unused) primal.
const NOX = Float64[]

@inline foldconst(n::AbstractNode, p, θ) = n(p, NOX, θ)
@inline foldconst(::Val{V}, p, θ) where {V} = V
@inline foldconst(n, p, θ) = n

# --- expression emission (Polish prefix) -------------------------------------

function emit(io, n, p, θ)
    has_x(n) || return num(io, foldconst(n, p, θ))
    _emit(io, n, p, θ)
end

_emit(io, v::Var, p, θ) = (putbyte!(io, UInt8('v')); putint!(io, varindex(v, p, θ) - 1); nl!(io))

_emit(io, n::Node1, p, θ) = emit_unary(io, _fn(n), n.inner, p, θ)
_emit(io, n::Node2, p, θ) = emit_binary(io, _fn(n), n.inner1, n.inner2, p, θ)

function _emit(io, n::SumNode, p, θ)
    emit_nary(io, O_SUMLIST, O_PLUS, n.inners, p, θ)
end

function _emit(io, n::ProdNode, p, θ)
    # ASL has no product-list opcode; fold into a left-nested chain of OPMULT.
    k = length(n.inners)
    k == 1 && return emit(io, n.inners[1], p, θ)
    for _ in 1:k-1
        opcode(io, O_MULT)
    end
    emit(io, n.inners[1], p, θ)
    for i in 2:k
        emit(io, n.inners[i], p, θ)
    end
end

_emit(io, n, p, θ) = throw(UnsupportedNode(typeof(n)))

# `Node1{F}` / `Node2{F}` carry the operation in the type parameter; recover the
# singleton instance. A closure captured by a user-registered operation has no
# `.instance`, and cannot be emitted.
@inline function _fn(n::Node1{F}) where {F}
    isdefined(F, :instance) || throw(UnsupportedOperation(F, 1))
    F.instance
end
@inline function _fn(n::Node2{F,I1,I2}) where {F,I1,I2}
    isdefined(F, :instance) || throw(UnsupportedOperation(F, 2))
    F.instance
end

# n-ary list operator, honouring ASL's rule that list opcodes take an operand
# count and require at least three operands.
function emit_nary(io, listcode::Int, paircode::Int, args, p, θ)
    k = length(args)
    if k == 1
        emit(io, args[1], p, θ)
    elseif k == 2
        opcode(io, paircode)
        emit(io, args[1], p, θ)
        emit(io, args[2], p, θ)
    else
        opcode(io, listcode)
        count_line(io, k)
        for a in args
            emit(io, a, p, θ)
        end
    end
end

# --- unary operations --------------------------------------------------------

function emit_unary(io, f::F, inner, p, θ) where {F}
    code = get(OP1, f, nothing)
    code === nothing && throw(UnsupportedOperation(f, 1))
    opcode(io, code)
    emit(io, inner, p, θ)
end

# `+x` is the identity.
emit_unary(io, ::typeof(+), inner, p, θ) = emit(io, inner, p, θ)

# x^2 — emitted as a general power so the exponent stays exact.
function emit_unary(io, ::typeof(abs2), inner, p, θ)
    opcode(io, O_POW)
    emit(io, inner, p, θ)
    num(io, 2.0)
end

# 1/x and the reciprocal trigonometric / hyperbolic family.
_recip(io, code, inner, p, θ) = begin
    opcode(io, O_DIV)
    num(io, 1.0)
    opcode(io, code)
    emit(io, inner, p, θ)
end
function emit_unary(io, ::typeof(inv), inner, p, θ)
    opcode(io, O_DIV)
    num(io, 1.0)
    emit(io, inner, p, θ)
end
emit_unary(io, ::typeof(csc), inner, p, θ) = _recip(io, O_SIN, inner, p, θ)
emit_unary(io, ::typeof(sec), inner, p, θ) = _recip(io, O_COS, inner, p, θ)
emit_unary(io, ::typeof(cot), inner, p, θ) = _recip(io, O_TAN, inner, p, θ)
emit_unary(io, ::typeof(csch), inner, p, θ) = _recip(io, O_SINH, inner, p, θ)
emit_unary(io, ::typeof(sech), inner, p, θ) = _recip(io, O_COSH, inner, p, θ)
emit_unary(io, ::typeof(coth), inner, p, θ) = _recip(io, O_TANH, inner, p, θ)

# acot(x) == atan(1/x) and acoth(x) == atanh(1/x) on Julia's branches.
_of_recip(io, code, inner, p, θ) = begin
    opcode(io, code)
    opcode(io, O_DIV)
    num(io, 1.0)
    emit(io, inner, p, θ)
end
emit_unary(io, ::typeof(acot), inner, p, θ) = _of_recip(io, O_ATAN, inner, p, θ)
emit_unary(io, ::typeof(acoth), inner, p, θ) = _of_recip(io, O_ATANH, inner, p, θ)

# exponentials and logarithms with a base or an offset.
_base_pow(io, b, inner, p, θ) = begin
    opcode(io, O_POW)
    num(io, b)
    emit(io, inner, p, θ)
end
emit_unary(io, ::typeof(exp2), inner, p, θ) = _base_pow(io, 2.0, inner, p, θ)
emit_unary(io, ::typeof(exp10), inner, p, θ) = _base_pow(io, 10.0, inner, p, θ)
function emit_unary(io, ::typeof(expm1), inner, p, θ)
    opcode(io, O_MINUS)
    opcode(io, O_EXP)
    emit(io, inner, p, θ)
    num(io, 1.0)
end
function emit_unary(io, ::typeof(log2), inner, p, θ)
    opcode(io, O_DIV)
    opcode(io, O_LOG)
    emit(io, inner, p, θ)
    num(io, log(2.0))
end
function emit_unary(io, ::typeof(log1p), inner, p, θ)
    opcode(io, O_LOG)
    opcode(io, O_PLUS)
    num(io, 1.0)
    emit(io, inner, p, θ)
end

# scaled arguments: degrees, multiples of pi, unit conversions.
_scaled(io, code, s, inner, p, θ) = begin
    opcode(io, code)
    opcode(io, O_MULT)
    num(io, s)
    emit(io, inner, p, θ)
end
_scale_of(io, s, code, inner, p, θ) = begin
    opcode(io, O_MULT)
    num(io, s)
    opcode(io, code)
    emit(io, inner, p, θ)
end
const DEG2RAD = pi / 180
const RAD2DEG = 180 / pi

emit_unary(io, ::typeof(sind), inner, p, θ) = _scaled(io, O_SIN, DEG2RAD, inner, p, θ)
emit_unary(io, ::typeof(cosd), inner, p, θ) = _scaled(io, O_COS, DEG2RAD, inner, p, θ)
emit_unary(io, ::typeof(tand), inner, p, θ) = _scaled(io, O_TAN, DEG2RAD, inner, p, θ)
emit_unary(io, ::typeof(sinpi), inner, p, θ) = _scaled(io, O_SIN, pi, inner, p, θ)
emit_unary(io, ::typeof(cospi), inner, p, θ) = _scaled(io, O_COS, pi, inner, p, θ)
emit_unary(io, ::typeof(atand), inner, p, θ) = _scale_of(io, RAD2DEG, O_ATAN, inner, p, θ)
emit_unary(io, ::typeof(deg2rad), inner, p, θ) =
    (opcode(io, O_MULT); num(io, DEG2RAD); emit(io, inner, p, θ))
emit_unary(io, ::typeof(rad2deg), inner, p, θ) =
    (opcode(io, O_MULT); num(io, RAD2DEG); emit(io, inner, p, θ))

_recip_scaled(io, code, s, inner, p, θ) = begin
    opcode(io, O_DIV)
    num(io, 1.0)
    _scaled(io, code, s, inner, p, θ)
end
emit_unary(io, ::typeof(cscd), inner, p, θ) = _recip_scaled(io, O_SIN, DEG2RAD, inner, p, θ)
emit_unary(io, ::typeof(secd), inner, p, θ) = _recip_scaled(io, O_COS, DEG2RAD, inner, p, θ)
emit_unary(io, ::typeof(cotd), inner, p, θ) = _recip_scaled(io, O_TAN, DEG2RAD, inner, p, θ)

function emit_unary(io, ::typeof(acotd), inner, p, θ)
    opcode(io, O_MULT)
    num(io, RAD2DEG)
    _of_recip(io, O_ATAN, inner, p, θ)
end

# Piecewise operations. ASL has no `sign`/`signbit`/`cbrt` opcode, but OPIFnl
# reproduces each exactly: it evaluates and differentiates only the branch the
# comparison selects, so the constant branches of `sign`/`signbit` carry zero
# derivative just as ExaModels' registered rules do.
function emit_unary(io, ::typeof(sign), inner, p, θ)
    opcode(io, O_IFNL)
    opcode(io, O_GT)
    emit(io, inner, p, θ)
    num(io, 0.0)
    num(io, 1.0)
    opcode(io, O_IFNL)
    opcode(io, O_LT)
    emit(io, inner, p, θ)
    num(io, 0.0)
    num(io, -1.0)
    num(io, 0.0)
end

function emit_unary(io, ::typeof(signbit), inner, p, θ)
    opcode(io, O_IFNL)
    opcode(io, O_LT)
    emit(io, inner, p, θ)
    num(io, 0.0)
    num(io, 1.0)
    num(io, 0.0)
end

# cbrt(x) = x^(1/3) for x >= 0, -(-x)^(1/3) otherwise; the branch keeps the
# real cube root of negative arguments, which a bare `pow` would return as NaN.
function emit_unary(io, ::typeof(cbrt), inner, p, θ)
    opcode(io, O_IFNL)
    opcode(io, O_GE)
    emit(io, inner, p, θ)
    num(io, 0.0)
    opcode(io, O_POW)
    emit(io, inner, p, θ)
    num(io, 1 / 3)
    opcode(io, O_UMINUS)
    opcode(io, O_POW)
    opcode(io, O_UMINUS)
    emit(io, inner, p, θ)
    num(io, 1 / 3)
end

# sinc(x) = sin(pi x) / (pi x); the removable singularity at x == 0 is not
# representable in .nl, so the exported model differs from ExaModels there.
function emit_unary(io, ::typeof(sinc), inner, p, θ)
    opcode(io, O_DIV)
    _scaled(io, O_SIN, pi, inner, p, θ)
    opcode(io, O_MULT)
    num(io, pi)
    emit(io, inner, p, θ)
end

# --- binary operations -------------------------------------------------------

function emit_binary(io, f::F, a, b, p, θ) where {F}
    code = get(OP2, f, nothing)
    code === nothing && throw(UnsupportedOperation(f, 2))
    opcode(io, code)
    emit(io, a, p, θ)
    emit(io, b, p, θ)
end

# MINLIST / MAXLIST are list operators: the operand count must be written.
function emit_binary(io, ::typeof(min), a, b, p, θ)
    opcode(io, O_MINLIST)
    count_line(io, 2)
    emit(io, a, p, θ)
    emit(io, b, p, θ)
end
function emit_binary(io, ::typeof(max), a, b, p, θ)
    opcode(io, O_MAXLIST)
    count_line(io, 2)
    emit(io, a, p, θ)
    emit(io, b, p, θ)
end

# hypot(a, b) = sqrt(a^2 + b^2); ASL has no hypot opcode. This loses hypot's
# overflow protection but matches its value and derivatives.
function emit_binary(io, ::typeof(hypot), a, b, p, θ)
    opcode(io, O_SQRT)
    opcode(io, O_PLUS)
    opcode(io, O_POW)
    emit(io, a, p, θ)
    num(io, 2.0)
    opcode(io, O_POW)
    emit(io, b, p, θ)
    num(io, 2.0)
end

# --- row/objective assembly --------------------------------------------------

"""
Which constraint terms land in which row, in compressed form.

`ptr[r]:ptr[r+1]-1` indexes into `blk`/`pnt`, giving the constraint block and
the point within that block's iterator that contribute to row `r`. A row
collects more than one term when constraint augmentations target it.

Row indices come from `ExaModels.offset0`, the same function the evaluator
uses, so plain constraints, scalar-indexed augmentations and tuple-indexed
augmentations are all placed identically to how ExaModels evaluates them.
"""
struct RowTerms
    ptr::Vector{Int}
    blk::Vector{Int32}
    pnt::Vector{Int32}
end

Base.@propagate_inbounds nterms(rt::RowTerms, r::Int) = rt.ptr[r+1] - rt.ptr[r]

# The constraint blocks live in a heterogeneous tuple. Walking it recursively
# keeps each block concretely typed at its call site, so `offset0`, the
# iterator indexing and the emitter all specialize; indexing the tuple with a
# runtime integer instead would box every index and every expression tree.
_count_rows!(::Vector{Int}, ::Tuple{}, ::Int, ::Int) = nothing
function _count_rows!(counts::Vector{Int}, cons::Tuple, b::Int, ncon::Int)
    c = first(cons)
    for i = 1:length(c.itr)
        r = ExaModels.offset0(c, i)
        (1 <= r <= ncon) || error(
            "ExaModelsAMPL: constraint block $b maps point $i to row $r, " *
            "outside 1:$ncon",
        )
        @inbounds counts[r] += 1
    end
    _count_rows!(counts, Base.tail(cons), b + 1, ncon)
end

_fill_rows!(::RowTerms, ::Vector{Int}, ::Tuple{}, ::Int) = nothing
function _fill_rows!(rt::RowTerms, at::Vector{Int}, cons::Tuple, b::Int)
    c = first(cons)
    for i = 1:length(c.itr)
        r = ExaModels.offset0(c, i)
        @inbounds k = at[r]
        @inbounds rt.blk[k] = b
        @inbounds rt.pnt[k] = i
        @inbounds at[r] = k + 1
    end
    _fill_rows!(rt, at, Base.tail(cons), b + 1)
end

function assemble(m::ExaModels.ExaModel)
    ncon = m.meta.ncon
    counts = zeros(Int, ncon)
    _count_rows!(counts, m.cons, 1, ncon)
    ptr = Vector{Int}(undef, ncon + 1)
    ptr[1] = 1
    for r = 1:ncon
        @inbounds ptr[r+1] = ptr[r] + counts[r]
    end
    n = ptr[ncon+1] - 1
    rt = RowTerms(ptr, Vector{Int32}(undef, n), Vector{Int32}(undef, n))
    _fill_rows!(rt, copy(ptr), m.cons, 1)
    return rt
end

# The expression tree of a term: the constraint's own tree, or the right-hand
# side of the `index => expression` pair an augmentation carries.
@inline _tree(c) = (t = c.f.f; t isa Pair ? t.second : t)

# Emit / scan the term at (block b, point i), again by recursive tuple walk so
# nothing is boxed on the way to the emitter.
_emit_term(io, ::Tuple{}, b, i, θ) = error("ExaModelsAMPL: block index $b out of range")
function _emit_term(io, cons::Tuple, b::Int, i::Int, θ)
    if b == 1
        c = first(cons)
        emit(io, _tree(c), ExaModels.idx(c.itr, i), θ)
    else
        _emit_term(io, Base.tail(cons), b - 1, i, θ)
    end
end

_scan_term!(::Vector{Int}, ::Tuple{}, b, i, θ) =
    error("ExaModelsAMPL: block index $b out of range")
function _scan_term!(buf::Vector{Int}, cons::Tuple, b::Int, i::Int, θ)
    if b == 1
        c = first(cons)
        collect_vars!(buf, _tree(c), ExaModels.idx(c.itr, i), θ)
    else
        _scan_term!(buf, Base.tail(cons), b - 1, i, θ)
    end
end

function emit_row(io, cons, rt::RowTerms, r::Int, θ)
    lo, hi = rt.ptr[r], rt.ptr[r+1] - 1
    k = hi - lo + 1
    if k == 0
        return num(io, 0.0)
    elseif k == 2
        opcode(io, O_PLUS)
    elseif k > 2
        opcode(io, O_SUMLIST)
        count_line(io, k)
    end
    for j = lo:hi
        _emit_term(io, cons, Int(rt.blk[j]), Int(rt.pnt[j]), θ)
    end
end

function emit_objective(io, objs, θ)
    k = sum(o -> length(o.itr), objs; init = 0)
    if k == 0
        num(io, 0.0)
        return
    end
    if k >= 3
        opcode(io, O_SUMLIST)
        count_line(io, k)
    elseif k == 2
        opcode(io, O_PLUS)
    end
    _emit_objs(io, objs, θ)
end

_emit_objs(io, ::Tuple{}, θ) = nothing
function _emit_objs(io, objs::Tuple, θ)
    o = first(objs)
    tree = o.f.f
    for i = 1:length(o.itr)
        emit(io, tree, ExaModels.idx(o.itr, i), θ)
    end
    _emit_objs(io, Base.tail(objs), θ)
end

_scan_objs!(::Vector{Int}, ::Tuple{}, θ) = nothing
function _scan_objs!(buf::Vector{Int}, objs::Tuple, θ)
    o = first(objs)
    tree = o.f.f
    for i = 1:length(o.itr)
        collect_vars!(buf, tree, ExaModels.idx(o.itr, i), θ)
    end
    _scan_objs!(buf, Base.tail(objs), θ)
end

"""
Jacobian sparsity in compressed-row form: `col[rowptr[r]:rowptr[r+1]-1]` are the
(sorted, deduplicated) variables row `r` references.

Variables are gathered into one reusable buffer and deduplicated per row, rather
than into a per-row `Set`, which would allocate a hash table for every one of
what can be hundreds of thousands of rows.
"""
function jac_structure(cons, rt::RowTerms, ncon::Int, θ)
    rowptr = Vector{Int}(undef, ncon + 1)
    rowptr[1] = 1
    col = Int[]
    buf = Int[]
    for r = 1:ncon
        empty!(buf)
        for j = rt.ptr[r]:rt.ptr[r+1]-1
            _scan_term!(buf, cons, Int(rt.blk[j]), Int(rt.pnt[j]), θ)
        end
        sort!(buf)
        unique!(buf)
        append!(col, buf)
        rowptr[r+1] = rowptr[r] + length(buf)
    end
    return rowptr, col
end

# --- bounds segments ---------------------------------------------------------

function bound_line(w, lb, ub)
    if lb == ub
        putstr!(w, "4 ")
        putfloat!(w, Float64(lb))
    elseif isfinite(lb) && isfinite(ub)
        putstr!(w, "0 ")
        putfloat!(w, Float64(lb))
        sp!(w)
        putfloat!(w, Float64(ub))
    elseif isfinite(ub)
        putstr!(w, "1 ")
        putfloat!(w, Float64(ub))
    elseif isfinite(lb)
        putstr!(w, "2 ")
        putfloat!(w, Float64(lb))
    else
        putbyte!(w, UInt8('3'))
    end
    nl!(w)
end

# --- main entry --------------------------------------------------------------

"""
    write_nl(path::AbstractString, m::ExaModels.ExaModel)

Write `m` in AMPL `.nl` (text) format to `path`. Returns `path`.

Problem parameters (`θ`) and any data referenced by the expression trees are
evaluated at write time and baked into the file as constants.
"""
function write_nl(path::AbstractString, m::ExaModels.ExaModel)
    open(path, "w") do io
        write_nl(io, m)
    end
    return path
end

function write_nl(io::IO, m::ExaModels.ExaModel)
    w = Buffered(io)
    try
        _write_nl(w, m)
    finally
        flushbuf!(w)
    end
    return io
end

function _write_nl(w::Buffered, m::ExaModels.ExaModel)
    θ = Array(m.θ)
    cons = m.cons
    objs = m.objs
    nvar, ncon = m.meta.nvar, m.meta.ncon
    lvar, uvar = Array(m.meta.lvar), Array(m.meta.uvar)
    lcon, ucon = Array(m.meta.lcon), Array(m.meta.ucon)
    x0 = Array(m.meta.x0)

    rows = assemble(m)

    # sparsity: which variables each row / the objective touches
    rowptr, jcol = jac_structure(cons, rows, ncon, θ)
    objvars = Int[]
    _scan_objs!(objvars, objs, θ)
    sort!(objvars)
    unique!(objvars)
    nnzj = length(jcol)
    nnzg = length(objvars)
    neq = count(i -> lcon[i] == ucon[i], 1:ncon)
    nrange = count(i -> isfinite(lcon[i]) && isfinite(ucon[i]) && lcon[i] != ucon[i], 1:ncon)

    # header (all variables declared nonlinear in objective and constraints)
    putstr!(w, "g3 1 1 0\t# problem exa\n")
    putstr!(w, " "); putint!(w, nvar); sp!(w); putint!(w, ncon); putstr!(w, " 1 ")
    putint!(w, nrange); sp!(w); putint!(w, neq); putstr!(w, " 0\n")
    putstr!(w, " "); putint!(w, ncon); putstr!(w, " 1\n")
    putstr!(w, " 0 0\n")
    putstr!(w, " "); putint!(w, nvar); sp!(w); putint!(w, nvar); sp!(w); putint!(w, nvar); nl!(w)
    putstr!(w, " 0 0 0 1\n")
    putstr!(w, " 0 0 0 0 0\n")
    putstr!(w, " "); putint!(w, nnzj); sp!(w); putint!(w, nnzg); nl!(w)
    putstr!(w, " 0 0\n")
    putstr!(w, " 0 0 0 0 0\n")

    # constraint nonlinear parts
    for r = 1:ncon
        putbyte!(w, UInt8('C'))
        putint!(w, r - 1)
        nl!(w)
        emit_row(w, cons, rows, r, θ)
    end
    # objective (0 = minimize, 1 = maximize)
    putstr!(w, m.meta.minimize ? "O0 0\n" : "O0 1\n")
    emit_objective(w, objs, θ)
    # initial primal point
    nz = findall(!iszero, x0)
    putbyte!(w, UInt8('x'))
    putint!(w, length(nz))
    nl!(w)
    for i in nz
        putint!(w, i - 1)
        sp!(w)
        putfloat!(w, Float64(x0[i]))
        nl!(w)
    end
    # constraint and variable bounds
    putstr!(w, "r\n")
    for i = 1:ncon
        bound_line(w, lcon[i], ucon[i])
    end
    putstr!(w, "b\n")
    for i = 1:nvar
        bound_line(w, lvar[i], uvar[i])
    end
    # Jacobian column counts (cumulative, first nvar-1 columns)
    colcount = zeros(Int, nvar)
    for i in jcol
        colcount[i] += 1
    end
    putbyte!(w, UInt8('k'))
    putint!(w, nvar - 1)
    nl!(w)
    acc = 0
    for i = 1:nvar-1
        acc += colcount[i]
        putint!(w, acc)
        nl!(w)
    end
    # Jacobian linear parts (zero coefficients; sparsity carrier)
    for r = 1:ncon
        lo, hi = rowptr[r], rowptr[r+1] - 1
        hi < lo && continue
        putbyte!(w, UInt8('J'))
        putint!(w, r - 1)
        sp!(w)
        putint!(w, hi - lo + 1)
        nl!(w)
        for j = lo:hi
            putint!(w, jcol[j] - 1)
            putstr!(w, " 0\n")
        end
    end
    # objective gradient linear part
    if !isempty(objvars)
        putstr!(w, "G0 ")
        putint!(w, length(objvars))
        nl!(w)
        for i in objvars
            putint!(w, i - 1)
            putstr!(w, " 0\n")
        end
    end
    return nothing
end

end # module
