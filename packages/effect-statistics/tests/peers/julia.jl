# The Julia side of the cross-language benchmarks: every case in the README,
# timed as the other harnesses time theirs. Prints one JSON result:
# `julia --project=tests/peers tests/peers/julia.jl > results/julia.json`.

using Distributions
using FFTW
using GLM
using LinearAlgebra
using Optim
using Random
using SpecialFunctions
using Statistics

BLAS.set_num_threads(1)
FFTW.set_num_threads(1)

const TARGET = 0.1
const BATCHES = 5

# The median batch's time per call, in milliseconds.
function measure(f)
    n = 1
    while true
        start = time_ns()
        for _ in 1:n
            f()
        end
        elapsed = (time_ns() - start) / 1e9
        elapsed >= TARGET && break
        n = max(n * 2, ceil(Int, n * TARGET * 1.2 / max(elapsed, 1e-6)))
    end
    times = map(1:BATCHES) do _
        start = time_ns()
        for _ in 1:n
            f()
        end
        (time_ns() - start) / 1e6 / n
    end
    sort(times)[BATCHES ÷ 2 + 1]
end

# A deterministic stand-in for uniform noise on [-0.5, 0.5).
hash01(k) = (x = sin(Float64(k)) * 43758.5453; x - floor(x) - 0.5)
# Row-major, as `Linalg.make`: entry k (from 1) is hash(k + offset).
matrix_of(rows, cols, offset = 0) =
    permutedims(reshape(hash01.((1:rows*cols) .+ offset), cols, rows))

const points = ((0:999) .+ 0.5) ./ 1000
const weights = 1 .+ points
over(f) = () -> sum(f.(points) .* weights)

const a100 = matrix_of(100, 100)
const b100 = matrix_of(100, 100, 10_000)
const rhs = hash01.((0:99) .+ 20_001)
spd(n) = (a = matrix_of(n, n); Symmetric(a' * a + n * I))
const s100 = spd(100)
const s50 = spd(50)
const tall = matrix_of(1000, 20)
const y1000 = cos.((0:999) .+ 1.0)
const signal = [sin(i * 0.37) + cos(i * 1.3) for i in 0:4095]
const signal4095 = complex.(signal[1:4095])
const data = (hash01.((0:999_999) .+ 1) .+ 0.5) .* 100_000
const group_keys = [(i * 7919) % 150 + 1 for i in 0:999_999]
const design = let d = 2 .* matrix_of(2000, 5)
    d[:, 1] .= 1
    d
end
const eta = design * [0.3, -1, 0.5, 2, -0.25]
const binary = Float64.(hash01.((0:1999) .+ 50_001) .+ 0.5 .< 1 ./ (1 .+ exp.(-eta)))
const counts = floor.(exp.(0.5 .* eta) .* (1 .+ hash01.((0:1999) .+ 60_001)))

function group_mean(keys, xs, groups)
    sums = zeros(groups)
    ns = zeros(groups)
    @inbounds for i in eachindex(keys, xs)
        sums[keys[i]] += xs[i]
        ns[keys[i]] += 1
    end
    sums ./ ns
end

rosenbrock(x) = sum(100 .* (x[2:end] .- x[1:end-1] .^ 2) .^ 2 .+ (1 .- x[1:end-1]) .^ 2)
function rosenbrock_gradient!(g, x)
    fill!(g, 0)
    d = x[2:end] .- x[1:end-1] .^ 2
    g[1:end-1] .+= -400 .* x[1:end-1] .* d .- 2 .* (1 .- x[1:end-1])
    g[2:end] .+= 200 .* d
    g
end

const rng = Xoshiro(1)
const draws = zeros(10_000)
sampled(d) = () -> (rand!(rng, d, draws); nothing)
const gamma5 = Gamma(5)
const t4 = TDist(4)

const cases = [
    "special.logGamma" => over(p -> loggamma(50p)),
    "special.digamma" => over(p -> digamma(50p)),
    "special.erf" => over(p -> erf(4p - 2)),
    "special.gammaP" => over(p -> gamma_inc(5, 10p)[1]),
    "special.betaI" => over(p -> beta_inc(2, 3, p)[1]),
    "special.normalQuantile" => over(p -> quantile(Normal(), p)),
    "dist.gamma.cdf" => over(p -> cdf(gamma5, 20p)),
    "dist.gamma.quantile" => over(p -> quantile(gamma5, p)),
    "dist.t.cdf" => over(p -> cdf(t4, 10p - 5)),
    "dist.t.quantile" => over(p -> quantile(t4, p)),
    "sample.normal" => () -> (randn!(rng, draws); nothing),
    "sample.gamma(0.5)" => sampled(Gamma(0.5)),
    "sample.gamma(5)" => sampled(gamma5),
    "sample.beta(2,5)" => sampled(Beta(2, 5)),
    "sample.poisson(3)" => () -> (rand(rng, Poisson(3), 10_000); nothing),
    "sample.binomial(1000,0.3)" => () -> (rand(rng, Binomial(1000, 0.3), 10_000); nothing),
    "linalg.multiply" => () -> sum(a100 * b100),
    "linalg.solve" => () -> sum(a100 \ rhs),
    "linalg.cholesky" => () -> sum(cholesky(s100).L),
    "linalg.qr" => () -> sum(abs.(diag(qr(tall).R))),
    "linalg.leastSquares" => () -> sum(tall \ y1000),
    "linalg.eigenSymmetric" => () -> sum(eigvals(s50)),
    "fft.real(4096)" => () -> abs(rfft(signal)[8]),
    "fft.complex(4095)" => () -> abs(fft(signal4095)[8]),
    "summary.mean" => () -> mean(data),
    "summary.variance" => () -> var(data),
    "summary.median" => () -> median(data),
    "summary.quantiles" => () -> sum(quantile(data, [0.1, 0.5, 0.9])),
    "summary.groupMean" => () -> sum(group_mean(group_keys, data, 150)),
    # GLM.jl stops at a relative deviance change of 1e-6 by default; R and statsmodels at 1e-8.
    "glm.logistic" => () -> sum(coef(glm(design, binary, Binomial(); atol = 0, rtol = 1e-8))),
    "glm.poisson" => () -> sum(coef(glm(design, counts, Poisson(); atol = 0, rtol = 1e-8))),
    "optimise.lbfgs" =>
        () -> sum(Optim.minimizer(optimize(rosenbrock, rosenbrock_gradient!, zeros(10), LBFGS()))),
]

json_number(x) = x === nothing ? "null" : repr(Float64(x))
results = map(cases) do (name, f)
    value = f()
    "{\"case\":\"$name\",\"ms\":$(json_number(measure(f))),\"value\":$(json_number(value))}"
end

versions = join(
    ["$(name) $(pkgversion(m))" for (name, m) in
     [("Distributions", Distributions), ("GLM", GLM), ("Optim", Optim)]],
    ", ",
)
println(
    "{\"library\":\"Julia\",\"version\":\"$(VERSION) ($versions)\",\"results\":[$(join(results, ","))]}",
)
