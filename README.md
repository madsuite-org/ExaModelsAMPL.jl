# ExaModelsAMPL.jl

Write an [ExaModels.jl](https://github.com/exanauts/ExaModels.jl) model to AMPL's
`.nl` interchange format, so it can be consumed by any ASL-based tool (AMPL-compatible
solvers, [AmplNLReader.jl](https://github.com/JuliaSmoothOptimizers/AmplNLReader.jl), ...)
without building a JuMP model first.

```julia
using ExaModels, ExaModelsAMPL

core = ExaCore(concrete = Val(true))
core, x = add_var(core, 10; start = fill(0.5, 10))
core, _ = add_obj(core, 100*(x[i-1]^2 - x[i])^2 + (x[i-1]-1)^2 for i in 2:10)
model = ExaModel(core)

write_nl("rosenbrock.nl", model)
```

The nonlinear expressions are emitted by walking ExaModels' parameterized expression
trees at each data point; subtrees that do not reference the decision variables are
evaluated numerically and emitted as constants (problem parameters are baked in at
write time).

## Scope (v0.1)

- objectives, constraints, bounds, ranges, equalities, initial points;
- constraint augmentations (`@add_con!`) with scalar integer index expressions;
- the registered operation set: arithmetic, powers, `abs`, `sqrt`, exp/log family,
  trigonometric and hyperbolic functions and their inverses, `min`/`max`, `atan(y, x)`;
- not yet supported: named subexpressions, external oracles, tuple-indexed
  augmentations, multiple objectives (ExaModels sums objective patterns into one).

## Testing

The test suite round-trips models through `write_nl` and AmplNLReader.jl (ASL) and
compares objective, constraint, gradient, Jacobian, and Lagrangian Hessian values at
randomized points against ExaModels' own evaluations.

```julia
using Pkg; Pkg.test("ExaModelsAMPL")
```
