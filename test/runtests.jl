using Test
using ExaModels, ExaModelsAMPL
using AmplNLReader, NLPModels
using SparseArrays, LinearAlgebra, Random

# Every test round-trips an ExaModel through `write_nl` and back in through the
# ASL, then compares objective, constraints, gradient, Jacobian and Lagrangian
# Hessian at randomized points. Structure is compared as sparse matrices so a
# spurious or missing nonzero fails even when its value is zero.

function jacmat(m, x)
    r, c = NLPModels.jac_structure(m)
    sparse(r, c, NLPModels.jac_coord(m, x), m.meta.ncon, m.meta.nvar)
end

function hessmat(m, x, y, ow)
    r, c = NLPModels.hess_structure(m)
    n = m.meta.nvar
    H = sparse(r, c, NLPModels.hess_coord(m, x, y; obj_weight = ow), n, n)
    H + H' - spdiagm(0 => diag(H))
end

relerr(a, b) = norm(a .- b, Inf) / max(1.0, norm(b, Inf))

# Draw a point near x0 at the largest perturbation that keeps the ExaModel in
# domain. Comparing where the model already evaluates to NaN tests nothing, and
# the ASL signals out-of-domain by raising rather than returning NaN.
function trial_point(m, d)
    lo, hi = Array(m.meta.lvar), Array(m.meta.uvar)
    x = Array(m.meta.x0)
    for s in (0.05, 5e-3, 5e-4, 5e-5, 0.0)
        x = clamp.(Array(m.meta.x0) .+ s .* d, lo .+ 1e-8, hi .- 1e-8)
        ok = try
            isfinite(NLPModels.obj(m, x)) &&
                all(isfinite, NLPModels.grad(m, x)) &&
                (m.meta.ncon == 0 || all(isfinite, NLPModels.cons(m, x)))
        catch
            false
        end
        ok && break
    end
    x
end

function compare(m::ExaModels.ExaModel; ntrial = 3, atol = 1e-8, seed = 0)
    nl = tempname() * ".nl"
    write_nl(nl, m)
    a = AmplNLReader.AmplModel(nl)
    try
        @test a.meta.nvar == m.meta.nvar
        @test a.meta.ncon == m.meta.ncon
        @test Array(a.meta.lvar) ≈ Array(m.meta.lvar) nans = true
        @test Array(a.meta.uvar) ≈ Array(m.meta.uvar) nans = true
        @test Array(a.meta.x0) ≈ Array(m.meta.x0)
        if m.meta.ncon > 0
            @test Array(a.meta.lcon) ≈ Array(m.meta.lcon) nans = true
            @test Array(a.meta.ucon) ≈ Array(m.meta.ucon) nans = true
        end
        rng = MersenneTwister(seed)
        for _ = 1:ntrial
            x = trial_point(m, randn(rng, m.meta.nvar))
            y = randn(rng, m.meta.ncon)
            @test NLPModels.obj(a, x) ≈ NLPModels.obj(m, x) atol = atol
            @test relerr(NLPModels.grad(a, x), NLPModels.grad(m, x)) < atol
            if m.meta.ncon > 0
                @test relerr(NLPModels.cons(a, x), NLPModels.cons(m, x)) < atol
                Ja, Jm = jacmat(a, x), jacmat(m, x)
                @test Ja.rowval == Jm.rowval && Ja.colptr == Jm.colptr
                @test relerr(Ja.nzval, Jm.nzval) < atol
            end
            Ha, Hm = hessmat(a, x, y, 0.7), hessmat(m, x, y, 0.7)
            @test norm(Ha - Hm, Inf) / max(1.0, norm(Hm, Inf)) < atol
        end
    finally
        finalize(a)
        rm(nl; force = true)
    end
end

# --- operation coverage ------------------------------------------------------

# (operation, start, lower, upper) — bounds keep the argument inside the
# operation's real domain.
const UNARY = [
    (+, 0.7, -2.0, 2.0), (-, 0.7, -2.0, 2.0), (inv, 1.3, 0.5, 3.0),
    (sqrt, 1.3, 0.2, 3.0), (cbrt, 1.3, 0.2, 3.0), (abs, 0.7, -2.0, 2.0),
    (abs2, 0.7, -2.0, 2.0), (sign, 0.7, -2.0, 2.0),
    (exp, 0.7, -2.0, 2.0), (exp2, 0.7, -2.0, 2.0), (exp10, 0.4, -1.0, 1.0),
    (expm1, 0.7, -2.0, 2.0),
    (log, 1.3, 0.2, 3.0), (log2, 1.3, 0.2, 3.0), (log1p, 0.7, -0.5, 3.0),
    (log10, 1.3, 0.2, 3.0),
    (sin, 0.7, -2.0, 2.0), (cos, 0.7, -2.0, 2.0), (tan, 0.7, -1.0, 1.0),
    (asin, 0.3, -0.8, 0.8), (acos, 0.3, -0.8, 0.8), (atan, 0.7, -2.0, 2.0),
    (acot, 1.7, 1.2, 3.0),
    (csc, 0.7, 0.3, 2.5), (sec, 0.7, -1.0, 1.0), (cot, 0.7, 0.3, 2.5),
    (sinh, 0.7, -2.0, 2.0), (cosh, 0.7, -2.0, 2.0), (tanh, 0.7, -2.0, 2.0),
    (asinh, 0.7, -2.0, 2.0), (acosh, 1.7, 1.2, 3.0), (atanh, 0.3, -0.8, 0.8),
    (acoth, 1.7, 1.2, 3.0),
    (csch, 0.7, 0.3, 2.5), (sech, 0.7, -2.0, 2.0), (coth, 0.7, 0.3, 2.5),
    (sind, 30.0, 5.0, 80.0), (cosd, 30.0, 5.0, 80.0), (tand, 30.0, 5.0, 80.0),
    (cscd, 30.0, 5.0, 80.0), (secd, 30.0, 5.0, 80.0), (cotd, 30.0, 5.0, 80.0),
    (atand, 0.7, -2.0, 2.0), (acotd, 1.7, 1.2, 3.0),
    (sinpi, 0.3, -0.8, 0.8), (cospi, 0.3, -0.8, 0.8), (sinc, 0.3, 0.1, 0.8),
    (deg2rad, 30.0, 5.0, 80.0), (rad2deg, 0.7, -2.0, 2.0),
    (signbit, 0.7, -2.0, 2.0), (floor, 0.7, -2.0, 2.0), (ceil, 0.7, -2.0, 2.0),
]

const BINARY = [
    (+, 0.7, -2.0, 2.0), (-, 0.7, -2.0, 2.0), (*, 0.7, -2.0, 2.0),
    (/, 1.3, 0.5, 3.0), (^, 1.3, 0.5, 3.0), (atan, 1.3, 0.5, 3.0),
    (hypot, 1.3, 0.5, 3.0), (max, 0.7, -2.0, 2.0), (min, 0.7, -2.0, 2.0),
]

# Operations whose emitted form branches on the sign of the argument. A start
# point on one side of the kink leaves the other branch unexercised, so these
# are also tested on a strictly negative interval.
const SIGN_BRANCHING = Set(Any[abs, abs2, sign, signbit, cbrt, floor, ceil, atan,
                               sinh, tanh, asinh, sinpi, cospi, sin, cos,
                               rad2deg, atand, +, -])

function unary_model(f, x0, lo, hi)
    N = 4
    c = ExaCore(concrete = Val(true))
    c, x = add_var(c, N; start = fill(x0, N), lvar = fill(lo, N), uvar = fill(hi, N))
    c, _ = add_obj(c, f(x[i]) for i = 1:N)
    c, _ = add_con(c, f(x[i]) + x[i+1] for i = 1:N-1;
                   lcon = fill(-10.0, N - 1), ucon = fill(10.0, N - 1))
    ExaModel(c)
end

function binary_model(f, x0, lo, hi)
    N = 4
    c = ExaCore(concrete = Val(true))
    c, x = add_var(c, N; start = fill(x0, N), lvar = fill(lo, N), uvar = fill(hi, N))
    c, _ = add_obj(c, f(x[i], x[i+1]) for i = 1:N-1)
    c, _ = add_con(c, f(x[i], 1.5) + f(0.6, x[i+1]) for i = 1:N-1;
                   lcon = fill(-20.0, N - 1), ucon = fill(20.0, N - 1))
    ExaModel(c)
end

@testset "unary operations" begin
    for (f, x0, lo, hi) in UNARY
        @testset "$f" begin
            compare(unary_model(f, x0, lo, hi))
            if f in SIGN_BRANCHING
                compare(unary_model(f, -x0, -abs(hi), -0.05))
            end
        end
    end
end

@testset "binary operations" begin
    for (f, x0, lo, hi) in BINARY
        @testset "$f" begin
            compare(binary_model(f, x0, lo, hi))
        end
    end
end

# Integer *literal* powers take ExaModels' `Base.literal_pow` fast path, which
# stores the exponent as a `Val{P}` operand rather than a numeric node. The
# exponent must be written as a literal here: `x[i]^P` for a bound `P` lowers
# to an ordinary `^` call and never reaches that path.
@testset "integer literal powers" begin
    powmodel(f) = begin
        c = ExaCore(concrete = Val(true))
        c, x = add_var(c, 4; start = fill(1.3, 4), lvar = fill(0.5, 4), uvar = fill(3.0, 4))
        c, _ = add_obj(c, f(x[i]) for i = 1:4)
        ExaModel(c)
    end
    for f in (v -> v^-3, v -> v^-2, v -> v^-1, v -> v^0, v -> v^1,
              v -> v^2, v -> v^3, v -> v^4, v -> v^7)
        compare(powmodel(f))
    end
    # and with a non-literal exponent, which lowers to a plain `^` node
    for P in (-2, 2, 3)
        compare(powmodel(v -> v^P))
    end
end

# --- model structure ---------------------------------------------------------

@testset "unconstrained extended Rosenbrock" begin
    N = 20
    c = ExaCore(concrete = Val(true))
    c, x = add_var(c, N; start = [i % 2 == 1 ? -1.2 : 1.0 for i = 1:N])
    c, _ = add_obj(c, 100 * (x[i-1]^2 - x[i])^2 + (x[i-1] - 1)^2 for i = 2:N)
    compare(ExaModel(c))
end

@testset "constraints: ranges, equalities, one-sided" begin
    N = 6
    c = ExaCore(concrete = Val(true))
    c, x = add_var(c, N; start = fill(0.5, N))
    c, _ = add_obj(c, (x[i] - 1)^2 for i = 1:N)
    c, _ = add_con(c, x[i]^2 + x[i+1] for i = 1:N-2; lcon = fill(-1.0, N - 2), ucon = fill(1.0, N - 2))
    c, _ = add_con(c, x[i] * x[i+1] - 0.25 for i = 1:2; lcon = zeros(2), ucon = zeros(2))
    c, _ = add_con(c, x[i] + 1 for i = 1:2; lcon = fill(-Inf, 2), ucon = zeros(2))
    c, _ = add_con(c, x[i] - 1 for i = 1:2; lcon = zeros(2), ucon = fill(Inf, 2))
    c, _ = add_con(c, x[i] for i = 1:2; lcon = fill(-Inf, 2), ucon = fill(Inf, 2))
    compare(ExaModel(c))
end

@testset "variable bounds: free, boxed, fixed, one-sided" begin
    c = ExaCore(concrete = Val(true))
    c, x = add_var(c, 5; start = fill(0.5, 5),
                   lvar = [-Inf, -1.0, 0.25, -Inf, 0.0],
                   uvar = [Inf, 1.0, 0.25, 2.0, Inf])
    c, _ = add_obj(c, (x[i] - 0.3)^2 for i = 1:5)
    compare(ExaModel(c))
end

@testset "parametric model (theta baked at write time)" begin
    N = 5
    c = ExaCore(concrete = Val(true))
    c, x = add_var(c, N; start = fill(1.0, N))
    c, p = add_par(c, [2.0, 3.0])
    c, _ = add_obj(c, p[1] * x[i]^2 + p[2] * x[i] for i = 1:N)
    compare(ExaModel(c))
end

@testset "multi-dimensional variable array" begin
    M, N = 3, 4
    c = ExaCore(concrete = Val(true))
    c, x = add_var(c, M, N; start = [0.3 + 0.1i + 0.01j for i = 1:M, j = 1:N])
    c, _ = add_obj(c, (x[i, j] - 0.5)^2 for i = 1:M, j = 1:N)
    c, _ = add_con(c, x[i, j] * x[i+1, j] for i = 1:M-1, j = 1:N;
                   lcon = fill(-5.0, (M - 1) * N), ucon = fill(5.0, (M - 1) * N))
    compare(ExaModel(c))
end

# `sum(... for k in ...)` inside a model macro becomes a `SumNode`, and
# `prod(...)` a `ProdNode` — reduction nodes with a tuple of children rather
# than the binary trees the rest of the graph uses.
@testset "sum / prod reduction nodes" begin
    N = 5
    c = ExaCore(concrete = Val(true))
    c, x = add_var(c, N; start = fill(0.7, N), lvar = fill(0.2, N), uvar = fill(2.0, N))
    ExaModels.@add_obj(c, sum(x[i]^2 * k for k = 1:3) for i = 1:N)
    ExaModels.@add_con(c, cc, sum(x[i] * k for k = 1:4) + prod(x[i] + k for k = 1:3) for i = 1:N;
                       lcon = fill(-50.0, N), ucon = fill(50.0, N))
    compare(ExaModel(c))
end

@testset "constraint augmentation (scalar index)" begin
    N = 4
    c = ExaCore(concrete = Val(true))
    c, x = add_var(c, N; start = fill(0.8, N))
    c, _ = add_obj(c, (x[i] - 2)^2 for i = 1:N)
    c, con = add_con(c, x[i] + x[i+1] for i = 1:N-1; lcon = fill(-5.0, N - 1), ucon = fill(5.0, N - 1))
    c, _ = add_con!(c, con, i - 1 => x[i]^2 for i = 2:N-1)
    compare(ExaModel(c))
end

# A tuple-indexed augmentation targets a multi-dimensional constraint block;
# the row it lands in is a linear index over the block's dimensions.
@testset "constraint augmentation (tuple index)" begin
    M, N = 3, 4
    c = ExaCore(concrete = Val(true))
    c, x = add_var(c, M, N; start = [0.4 + 0.05i + 0.02j for i = 1:M, j = 1:N])
    c, _ = add_obj(c, x[i, j]^2 for i = 1:M, j = 1:N)
    c, g = add_con(c, x[i, j] for i = 1:M, j = 1:N;
                   lcon = fill(-9.0, M * N), ucon = fill(9.0, M * N))
    c, _ = add_con!(c, g, (i, j) => x[i, j] * x[i, j] for i = 1:M, j = 1:N)
    compare(ExaModel(c))
end

@testset "several objective blocks" begin
    N = 4
    c = ExaCore(concrete = Val(true))
    c, x = add_var(c, N; start = fill(0.6, N))
    c, _ = add_obj(c, (x[i] - 1)^2 for i = 1:N)
    c, _ = add_obj(c, 0.5 * sin(x[i]) for i = 1:N)
    c, _ = add_con(c, x[i] + x[i+1] for i = 1:N-1; lcon = fill(-4.0, N - 1), ucon = fill(4.0, N - 1))
    compare(ExaModel(c))
end

@testset "feasibility problem (no objective)" begin
    N = 4
    c = ExaCore(concrete = Val(true))
    c, x = add_var(c, N; start = fill(0.5, N))
    c, _ = add_con(c, x[i]^2 + x[i+1] - 1 for i = 1:N-1; lcon = zeros(N - 1), ucon = zeros(N - 1))
    compare(ExaModel(c))
end

@testset "single-term objective and constraint" begin
    c = ExaCore(concrete = Val(true))
    c, x = add_var(c, 2; start = [0.4, 0.6])
    c, _ = add_obj(c, x[i]^2 for i = 1:1)
    c, _ = add_con(c, x[i] * x[i+1] for i = 1:1; lcon = [-1.0], ucon = [1.0])
    compare(ExaModel(c))
end

@testset "variable absent from every expression" begin
    # x[3] appears nowhere: it must still be declared, with no Jacobian or
    # gradient entry.
    c = ExaCore(concrete = Val(true))
    c, x = add_var(c, 3; start = [0.4, 0.6, 0.9], lvar = fill(-1.0, 3), uvar = fill(2.0, 3))
    c, _ = add_obj(c, x[i]^2 for i = 1:2)
    c, _ = add_con(c, x[i] + x[i+1] for i = 1:1; lcon = [-3.0], ucon = [3.0])
    compare(ExaModel(c))
end

@testset "write_nl to an IO" begin
    c = ExaCore(concrete = Val(true))
    c, x = add_var(c, 3; start = fill(0.5, 3))
    c, _ = add_obj(c, x[i]^2 for i = 1:3)
    m = ExaModel(c)
    buf = IOBuffer()
    ExaModelsAMPL.write_nl(buf, m)
    s = String(take!(buf))
    @test startswith(s, "g3 1 1 0")
    @test occursin("O0 0", s)
end

# Output goes through a reusable byte buffer that flushes when full. Every
# token must be written whole, so the bytes cannot depend on where the flush
# boundaries fall — a model small enough to fit in one buffer would never
# exercise that.
@testset "buffer flush boundaries do not alter the bytes" begin
    c = ExaCore(concrete = Val(true))
    c, x = add_var(c, 30; start = [0.1i for i = 1:30], lvar = fill(-3.0, 30), uvar = fill(3.0, 30))
    c, _ = add_obj(c, sin(x[i]) * exp(x[i] / 3) + 1.2345678901234e-7 * x[i]^3 for i = 1:30)
    c, _ = add_con(c, x[i] * x[i+1] - 0.5 for i = 1:29; lcon = fill(-2.0, 29), ucon = fill(2.0, 29))
    m = ExaModel(c)

    ref = IOBuffer()
    ExaModelsAMPL.write_nl(ref, m)
    reference = take!(ref)
    @test length(reference) > 4096                # so the small caps really flush

    for cap in (17, 64, 4096)
        out = IOBuffer()
        w = ExaModelsAMPL.Buffered(out; cap = cap)
        ExaModelsAMPL._write_nl(w, m)
        ExaModelsAMPL.flushbuf!(w)
        @test take!(out) == reference
    end
end

@testset "unsupported operations are refused, not mis-emitted" begin
    # A user-registered operation ExaModels knows about but .nl has no form for.
    myop(x) = x + sin(x)
    dmyop(x) = 1 + cos(x)
    ddmyop(x) = -sin(x)
    ExaModels.@register_univariate(myop, dmyop, ddmyop)
    c = ExaCore(concrete = Val(true))
    c, x = add_var(c, 2; start = fill(0.5, 2))
    c, _ = add_obj(c, myop(x[i]) for i = 1:2)
    m = ExaModel(c)
    @test_throws ExaModelsAMPL.UnsupportedOperation write_nl(tempname() * ".nl", m)
end
