using Test
using ExaModels, ExaModelsAMPL
using AmplNLReader, NLPModels

# Compare an ExaModel against the ASL's reading of its .nl export, at
# random points: objective, constraints, gradient, Jacobian, and Lagrangian
# Hessian (as dense matrices assembled from the sparse triplets).

function dense_jac(m, x)
    J = zeros(m.meta.ncon, m.meta.nvar)
    r, c = NLPModels.jac_structure(m)
    v = NLPModels.jac_coord(m, x)
    for (i, j, val) in zip(r, c, v)
        J[i, j] += val
    end
    J
end

function dense_hess(m, x, y; obj_weight = 1.0)
    H = zeros(m.meta.nvar, m.meta.nvar)
    r, c = NLPModels.hess_structure(m)
    v = NLPModels.hess_coord(m, x, y; obj_weight = obj_weight)
    for (i, j, val) in zip(r, c, v)
        H[i, j] += val
        i != j && (H[j, i] += val)
    end
    H
end

function compare(m::ExaModels.ExaModel; ntrial = 3, atol = 1e-8)
    nl = tempname() * ".nl"
    write_nl(nl, m)
    a = AmplNLReader.AmplModel(nl)
    try
        @test a.meta.nvar == m.meta.nvar
        @test a.meta.ncon == m.meta.ncon
        for _ in 1:ntrial
            x = m.meta.x0 .+ 0.1 .* randn(m.meta.nvar)
            @test NLPModels.obj(a, x) ≈ NLPModels.obj(m, x) atol = atol
            @test NLPModels.grad(a, x) ≈ NLPModels.grad(m, x) atol = atol
            if m.meta.ncon > 0
                @test NLPModels.cons(a, x) ≈ NLPModels.cons(m, x) atol = atol
                @test dense_jac(a, x) ≈ dense_jac(m, x) atol = atol
            end
            y = randn(m.meta.ncon)
            @test dense_hess(a, x, y; obj_weight = 0.7) ≈ dense_hess(m, x, y; obj_weight = 0.7) atol = atol
        end
    finally
        finalize(a)
        rm(nl; force = true)
    end
end

@testset "unconstrained extended Rosenbrock" begin
    N = 20
    c = ExaCore(concrete = Val(true))
    c, x = ExaModels.add_var(c, N; start = [i % 2 == 1 ? -1.2 : 1.0 for i in 1:N])
    c, _ = ExaModels.add_obj(c, 100 * (x[i-1]^2 - x[i])^2 + (x[i-1] - 1)^2 for i in 2:N)
    compare(ExaModel(c))
end

@testset "transcendental operations" begin
    N = 8
    c = ExaCore(concrete = Val(true))
    c, x = ExaModels.add_var(c, N; start = fill(0.3, N), lvar = fill(-2.0, N), uvar = fill(2.0, N))
    c, _ = ExaModels.add_obj(c, sin(x[i]) * exp(x[i] / 3) + log(x[i]^2 + 1.5) - cos(x[i]) for i in 1:N)
    compare(ExaModel(c))
end

@testset "constraints: ranges, equalities, one-sided" begin
    N = 6
    c = ExaCore(concrete = Val(true))
    c, x = ExaModels.add_var(c, N; start = fill(0.5, N))
    c, _ = ExaModels.add_obj(c, (x[i] - 1)^2 for i in 1:N)
    c, _ = ExaModels.add_con(c, x[i]^2 + x[i+1] for i in 1:N-2; lcon = fill(-1.0, N - 2), ucon = fill(1.0, N - 2))
    c, _ = ExaModels.add_con(c, x[i] * x[i+1] - 0.25 for i in 1:2; lcon = zeros(2), ucon = zeros(2))
    compare(ExaModel(c))
end

@testset "parametric model (theta baked at write time)" begin
    N = 5
    c = ExaCore(concrete = Val(true))
    c, x = ExaModels.add_var(c, N; start = fill(1.0, N))
    c, p = ExaModels.add_par(c, [2.0, 3.0])
    c, _ = ExaModels.add_obj(c, p[1] * x[i]^2 + p[2] * x[i] for i in 1:N)
    compare(ExaModel(c))
end

@testset "constraint augmentation (scalar index)" begin
    N = 4
    c = ExaCore(concrete = Val(true))
    c, x = ExaModels.add_var(c, N; start = fill(0.8, N))
    c, _ = ExaModels.add_obj(c, (x[i] - 2)^2 for i in 1:N)
    c, con = ExaModels.add_con(c, x[i] + x[i+1] for i in 1:N-1; lcon = fill(-5.0, N - 1), ucon = fill(5.0, N - 1))
    c, _ = ExaModels.add_con!(c, con, i - 1 => x[i]^2 for i in 2:N-1)
    compare(ExaModel(c))
end
