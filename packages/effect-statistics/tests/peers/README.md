# Benchmarks against Python, R and Julia

The same cases are timed in effect-statistics and in NumPy / SciPy / statsmodels, base R and Julia (SpecialFunctions, Distributions, FFTW, GLM, Optim). The [workflow](../../../../.github/workflows/bench-peers.yml) runs weekly and on demand, and on a PR that changes these files. It runs everything on one runner with one thread per library and writes the table to the job summary.

Every harness times a case the same way. It calibrates a batch of calls to last at least 0.1 s, runs five batches, and reports the median batch's time per call. Each harness builds its inputs from the same formulas, with `hash(k) = frac(sin(k) · 43758.5453) − 0.5` standing in for uniform noise. Each case also returns a checksum, and the report marks with ⚠️ any library whose checksum disagrees with effect-statistics' (relative 1e-8, or 1e-4 for optimisers). Sampling cases have no checksum: each library draws from its own generator.

| Cases            | What each times                                                                                                          |
| ---------------- | ------------------------------------------------------------------------------------------------------------------------ |
| `special.*`      | `logGamma(50p)`, `digamma(50p)`, `erf(4p − 2)`, `P(5, 10p)`, `I_p(2, 3)` and `Φ⁻¹(p)` at 1,000 points `p = (i + ½)/1000` |
| `dist.*`         | Gamma(5) cdf at `20p` and quantile at `p`; Student-t(4) cdf at `10p − 5` and quantile at `p`                             |
| `sample.*`       | 10,000 draws: normal, gamma(0.5), gamma(5), beta(2, 5), Poisson(3), binomial(1000, 0.3)                                  |
| `linalg.*`       | 100 × 100 multiply, solve and Cholesky; QR and least squares of 1000 × 20; symmetric eigenvalues of 50 × 50              |
| `fft.*`          | Real FFT of 4,096 points; complex FFT of 4,095 (not a power of two)                                                      |
| `summary.*`      | Mean, variance, median, three quantiles (type 7) and 150 group means of 1,000,000 values                                 |
| `glm.*`          | Logistic and Poisson regression, 2,000 × 5, by IRLS                                                                      |
| `optimise.lbfgs` | L-BFGS on the 10-dimensional Rosenbrock function, with its gradient                                                      |

To run it locally from `packages/effect-statistics`, with Python, R and Julia installed:

```sh
mkdir -p results
node tests/peers/effect-statistics.ts > results/effect-statistics.json
pip install -r tests/peers/requirements.txt && python3 -I tests/peers/python.py > results/python.json
Rscript tests/peers/r.R > results/r.json
julia --project=tests/peers -e 'using Pkg; Pkg.instantiate()'
julia --project=tests/peers tests/peers/julia.jl > results/julia.json
node tests/peers/report.ts results
```

A new case goes in every harness under the same name, built from the same inputs.

Every version is pinned, so the weekly numbers move only when effect-statistics, the runner or a pin does: Python and its packages in the workflow and `requirements.txt`, R and Julia in the workflow, and Julia's packages in `Manifest.toml`. Dependabot doesn't cover the last three; to move Julia's packages, run `julia --project=tests/peers -e 'using Pkg; Pkg.update()'` with the workflow's Julia and commit the manifest.
