# Round-trip verification of `write_nl` over whole benchmark suites.
#
# Each model is written to .nl, read back with AmplNLReader (ASL), and compared
# against ExaModels' own evaluations: objective, constraints, gradient, Jacobian
# and Lagrangian Hessian, plus the model metadata.
#
# This is not part of `Pkg.test` — the benchmark packages are not test
# dependencies. Set up an environment with:
#
#   pkg> add AmplNLReader NLPModels
#   pkg> dev ExaModelsAMPL COPSBenchmark ExaModelsPower LuksanVlcekBenchmark
#
# then
#
#   julia --project=<env> bench/verify_suites.jl [luksan|cops|power|all]
#
# `PGLIB` points at a pglib-opf checkout; set the environment variable of the
# same name to use a different one. Cases missing from it are skipped.

using ExaModels, ExaModelsAMPL
using AmplNLReader, NLPModels
using SparseArrays, LinearAlgebra, Random, Printf

using COPSBenchmark
using ExaModelsPower
using LuksanVlcekBenchmark

const EB = COPSBenchmark.ExaModelsBackend()
const LB = LuksanVlcekBenchmark.ExaModelsBackend()
const PGLIB = get(ENV, "PGLIB", joinpath(homedir(), "git", "pkg", "pglib-opf"))

relerr(a, b) = norm(a .- b, Inf) / max(1.0, norm(b, Inf))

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

# Largest perturbation of x0 at which the ExaModel itself stays in domain:
# at a point where the model is already NaN, agreement means nothing, and the
# ASL reports out-of-domain by raising rather than returning NaN.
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

function check(name, build; ntrial = 2, tol = 1e-6, seed = 0)
    row = Dict{Symbol,Any}(:name => name, :status => "?", :nvar => -1, :ncon => -1,
                           :err => NaN, :field => "", :t_write => NaN, :t_read => NaN,
                           :bytes => -1, :msg => "")
    m = try
        mm = build()
        mm isa Tuple ? first(mm) : mm
    catch e
        row[:status] = "BUILD_FAIL"
        row[:msg] = first(sprint(showerror, e), 200)
        return row
    end
    row[:nvar], row[:ncon] = m.meta.nvar, m.meta.ncon
    nl = joinpath(tempdir(), "exanl_" * replace(name, r"[^A-Za-z0-9_]" => "x") * ".nl")
    try
        row[:t_write] = @elapsed write_nl(nl, m)
        row[:bytes] = filesize(nl)
    catch e
        row[:status] = "WRITE_FAIL"
        row[:msg] = first(sprint(showerror, e), 300)
        return row
    end
    a = try
        local aa
        row[:t_read] = @elapsed aa = AmplNLReader.AmplModel(nl)
        aa
    catch e
        row[:status] = "READ_FAIL"
        row[:msg] = first(sprint(showerror, e), 300)
        rm(nl; force = true)
        return row
    end
    try
        a.meta.nvar == m.meta.nvar || return mismatch!(row, "nvar")
        a.meta.ncon == m.meta.ncon || return mismatch!(row, "ncon")
        for f in (:lvar, :uvar, :lcon, :ucon, :x0)
            ea, em = Array(getfield(a.meta, f)), Array(getfield(m.meta, f))
            isempty(em) && continue
            fin(v) = isfinite(v) ? v : sign(v) * 1e30
            relerr(map(fin, ea), map(fin, em)) < tol || return mismatch!(row, string(f))
        end
        rng = MersenneTwister(seed)
        worst, worstf = 0.0, ""
        note!(e, f) = (e > worst && ((worst, worstf) = (e, f)); nothing)
        for _ = 1:ntrial
            x = trial_point(m, randn(rng, m.meta.nvar))
            y = randn(rng, m.meta.ncon)
            note!(abs(NLPModels.obj(a, x) - NLPModels.obj(m, x)) /
                  max(1.0, abs(NLPModels.obj(m, x))), "obj")
            note!(relerr(NLPModels.grad(a, x), NLPModels.grad(m, x)), "grad")
            if m.meta.ncon > 0
                note!(relerr(NLPModels.cons(a, x), NLPModels.cons(m, x)), "cons")
                Ja, Jm = jacmat(a, x), jacmat(m, x)
                note!(norm(Ja - Jm, Inf) / max(1.0, norm(Jm, Inf)), "jac")
            end
            Ha, Hm = hessmat(a, x, y, 0.7), hessmat(m, x, y, 0.7)
            note!(norm(Ha - Hm, Inf) / max(1.0, norm(Hm, Inf)), "hess")
        end
        row[:err], row[:field] = worst, worstf
        row[:status] = worst < tol ? "OK" : "MISMATCH"
    catch e
        row[:status] = "EVAL_FAIL"
        row[:msg] = first(sprint(showerror, e), 300)
    finally
        try
            finalize(a)
        catch
        end
        rm(nl; force = true)
    end
    return row
end

mismatch!(row, field) = (row[:status] = "MISMATCH"; row[:field] = field; row)

# ---------------------------------------------------------------- instances

# `glider_model` is excluded: ExaModels does not finish building it (the model
# constructor sits in code generation for tens of minutes). That is upstream of
# this package — nothing is known about its .nl conversion either way.
cops_instances() = [
    ("cops_bearing", () -> COPSBenchmark.bearing_model(EB, 25, 25)),
    ("cops_camshape", () -> COPSBenchmark.camshape_model(EB, 100)),
    ("cops_catmix", () -> COPSBenchmark.catmix_model(EB, 50)),
    ("cops_chain", () -> COPSBenchmark.chain_model(EB, 200)),
    ("cops_channel", () -> COPSBenchmark.channel_model(EB, 50)),
    ("cops_dirichlet", () -> COPSBenchmark.dirichlet_model(EB, 10)),
    ("cops_elec", () -> COPSBenchmark.elec_model(EB, 25)),
    ("cops_gasoil", () -> COPSBenchmark.gasoil_model(EB, 50)),
    ("cops_henon", () -> COPSBenchmark.henon_model(EB, 6)),
    ("cops_lane_emden", () -> COPSBenchmark.lane_emden_model(EB, 10)),
    ("cops_marine", () -> COPSBenchmark.marine_model(EB, 50)),
    ("cops_methanol", () -> COPSBenchmark.methanol_model(EB, 50)),
    ("cops_minsurf", () -> COPSBenchmark.minsurf_model(EB, 25, 25)),
    ("cops_pinene", () -> COPSBenchmark.pinene_model(EB, 50)),
    ("cops_polygon", () -> COPSBenchmark.polygon_model(EB, 50)),
    ("cops_robot", () -> COPSBenchmark.robot_model(EB, 100)),
    ("cops_rocket", () -> COPSBenchmark.rocket_model(EB, 200)),
    ("cops_steering", () -> COPSBenchmark.steering_model(EB, 100)),
    ("cops_tetra_duct12", () -> COPSBenchmark.tetra_duct12_model(EB)),
    ("cops_tetra_duct15", () -> COPSBenchmark.tetra_duct15_model(EB)),
    ("cops_tetra_duct20", () -> COPSBenchmark.tetra_duct20_model(EB)),
    ("cops_tetra_foam5", () -> COPSBenchmark.tetra_foam5_model(EB)),
    ("cops_tetra_gear", () -> COPSBenchmark.tetra_gear_model(EB)),
    ("cops_tetra_hook", () -> COPSBenchmark.tetra_hook_model(EB)),
    ("cops_torsion", () -> COPSBenchmark.torsion_model(EB, 25, 25)),
    ("cops_triangle_deer", () -> COPSBenchmark.triangle_deer_model(EB)),
    ("cops_triangle_pacman", () -> COPSBenchmark.triangle_pacman_model(EB)),
    ("cops_triangle_turtle", () -> COPSBenchmark.triangle_turtle_model(EB)),
]

luksan_instances() = [
    ("lv_$n", () -> getfield(LuksanVlcekBenchmark, Symbol(n, "_model"))(LB)) for n in [
        "Chained_HS46", "Chained_HS47", "Chained_HS48", "Chained_HS49",
        "Chained_HS50", "Chained_HS51", "Chained_HS52", "Chained_HS53",
        "augmented_lagrangian", "broyden_banded", "broyden_tridiagonal",
        "chained_powell", "cragg_levy", "generalized_brown", "modified_brown",
        "rosenrock", "trigo_tridiagonal", "wood",
    ]
]

function power_instances()
    bundled = ["pglib_opf_case3_lmbd.m", "pglib_opf_case5_pjm.m", "pglib_opf_case14_ieee.m"]
    big = filter(isfile, [joinpath(PGLIB, f) for f in
                          ("pglib_opf_case118_ieee.m", "pglib_opf_case1354_pegase.m")])
    out = Any[]
    for c in vcat(bundled, big)
        tag = replace(replace(basename(c), "pglib_opf_" => ""), ".m" => "")
        push!(out, ("pw_acopf_polar_$tag", () -> ExaModelsPower.ac_opf_model(c; form = :polar)))
        push!(out, ("pw_acopf_rect_$tag", () -> ExaModelsPower.ac_opf_model(c; form = :rect)))
        push!(out, ("pw_dcopf_$tag", () -> ExaModelsPower.dcopf_model(c)))
    end
    curve = [0.9, 1.0, 1.1, 1.0]
    for c in ("pglib_opf_case5_pjm.m", "pglib_opf_case14_ieee.m")
        tag = replace(replace(c, "pglib_opf_" => ""), ".m" => "")
        push!(out, ("pw_mpopf_polar_$tag", () -> ExaModelsPower.mpopf_model(c, curve; form = :polar)))
        push!(out, ("pw_mpopf_rect_$tag", () -> ExaModelsPower.mpopf_model(c, curve; form = :rect)))
    end
    out
end

# ---------------------------------------------------------------- driver

function run_suite(instances; kwargs...)
    rows = Any[]
    for (name, build) in instances
        r = check(name, build; kwargs...)
        push!(rows, r)
        @printf("%-26s %-11s n=%-7d m=%-7d err=%-10.3g %-5s write=%-7.2fs read=%-7.2fs nl=%-10d %s\n",
                r[:name], r[:status], r[:nvar], r[:ncon], r[:err], r[:field],
                r[:t_write], r[:t_read], r[:bytes], r[:msg])
        flush(stdout)
    end
    rows
end

function summarize(rows)
    println("\n", "="^92)
    ok = count(r -> r[:status] == "OK", rows)
    @printf("TOTAL %d   OK %d   FAIL %d\n", length(rows), ok, length(rows) - ok)
    mb = sum(r -> max(r[:bytes], 0), rows) / 2^20
    tw = sum(r -> isnan(r[:t_write]) ? 0.0 : r[:t_write], rows)
    @printf("wrote %.1f MiB in %.1f s (%.1f MiB/s)\n", mb, tw, tw > 0 ? mb / tw : NaN)
    for r in rows
        r[:status] == "OK" && continue
        @printf("  %-26s %-11s %-8s %s\n", r[:name], r[:status], r[:field], r[:msg])
    end
    ok == length(rows)
end

if abspath(PROGRAM_FILE) == @__FILE__
    which = isempty(ARGS) ? "all" : ARGS[1]
    instances = which == "luksan" ? luksan_instances() :
                which == "cops" ? cops_instances() :
                which == "power" ? power_instances() :
                vcat(luksan_instances(), cops_instances(), power_instances())
    exit(summarize(run_suite(instances)) ? 0 : 1)
end
