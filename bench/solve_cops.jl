# End-to-end check: write the .nl, solve it with Ipopt driven entirely by ASL
# evaluations of that file, and compare the optimum against the objective values
# published in the COPS 3.0 report (http://www.mcs.anl.gov/~more/cops/cops3.pdf).
#
# This tests more than pointwise agreement: the solver walks the whole feasible
# path, so a misclassified bound, a wrong range or a bad initial point shows up
# as a different optimum rather than as a matching derivative at x0.
#
#   pkg> add AmplNLReader NLPModelsIpopt
#   pkg> dev ExaModelsAMPL COPSBenchmark
#   julia --project=<env> bench/solve_cops.jl

using ExaModels, ExaModelsAMPL, COPSBenchmark
using AmplNLReader, NLPModelsIpopt, Printf

const EB = COPSBenchmark.ExaModelsBackend()

const CASES = [
    ("chain", () -> COPSBenchmark.chain_model(EB, 800), 5.06891),
    ("camshape", () -> COPSBenchmark.camshape_model(EB, 200), 4.2791),
    ("catmix", () -> COPSBenchmark.catmix_model(EB, 100), -4.80556e-2),
    ("channel", () -> COPSBenchmark.channel_model(EB, 100), 1.0),
    ("elec", () -> COPSBenchmark.elec_model(EB, 50), 1.0552e3),
    ("gasoil", () -> COPSBenchmark.gasoil_model(EB, 100), 5.2366e-3),
    ("marine", () -> COPSBenchmark.marine_model(EB, 100), 1.97462e7),
    ("methanol", () -> COPSBenchmark.methanol_model(EB, 100), 9.02229e-3),
    ("minsurf", () -> COPSBenchmark.minsurf_model(EB, 50, 50), 2.51488),
    ("pinene", () -> COPSBenchmark.pinene_model(EB, 100), 1.98721e1),
    ("polygon", () -> COPSBenchmark.polygon_model(EB, 100), -0.674981),
    ("robot", () -> COPSBenchmark.robot_model(EB, 200), 9.14138),
    ("rocket", () -> COPSBenchmark.rocket_model(EB, 400), 1.01283),
    ("steering", () -> COPSBenchmark.steering_model(EB, 200), 5.54577e-1),
    ("torsion", () -> COPSBenchmark.torsion_model(EB, 50, 50), -4.18087e-1),
    ("bearing", () -> COPSBenchmark.bearing_model(EB, 50, 50), -1.5482e-1),
]

function main(; rtol = 1e-4)
    bad = 0
    for (nm, build, ref) in CASES
        m = build()
        nl = joinpath(tempdir(), "exanl_solve_$nm.nl")
        write_nl(nl, m)
        a = AmplNLReader.AmplModel(nl)
        try
            ra = ipopt(a; print_level = 0, tol = 1e-8, max_iter = 3000)
            re = ipopt(m; print_level = 0, tol = 1e-8, max_iter = 3000)
            e = abs(ra.objective - ref) / max(1, abs(ref))
            ok = ra.status == :first_order && e < rtol
            ok || (bad += 1)
            @printf("%-9s %-4s via_nl=% -14.7g via_exa=% -14.7g cops_ref=% -14.7g rel=%-9.2g %s\n",
                    nm, ok ? "ok" : "FAIL", ra.objective, re.objective, ref, e, ra.status)
        finally
            finalize(a)
            rm(nl; force = true)
        end
        flush(stdout)
    end
    @printf("\n%d / %d reach the published optimum\n", length(CASES) - bad, length(CASES))
    return bad == 0
end

if abspath(PROGRAM_FILE) == @__FILE__
    exit(main() ? 0 : 1)
end
