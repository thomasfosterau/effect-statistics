# The base R side of the cross-language benchmarks: every case in the README,
# timed as the other harnesses time theirs. Prints one JSON result:
# `Rscript tests/peers/r.R > results/r.json`. Base R only, so nothing to install.

target <- 0.1
batches <- 5

# The median batch's time per call, in milliseconds.
measure <- function(f) {
  n <- 1
  repeat {
    start <- proc.time()[["elapsed"]]
    for (i in seq_len(n)) f()
    elapsed <- proc.time()[["elapsed"]] - start
    if (elapsed >= target) break
    n <- max(n * 2, ceiling(n * target * 1.2 / max(elapsed, 1e-3)))
  }
  times <- vapply(seq_len(batches), function(b) {
    start <- proc.time()[["elapsed"]]
    for (i in seq_len(n)) f()
    (proc.time()[["elapsed"]] - start) * 1000 / n
  }, numeric(1))
  sort(times)[batches %/% 2 + 1]
}

# A deterministic stand-in for uniform noise on [-0.5, 0.5).
hash <- function(k) {
  x <- sin(k) * 43758.5453
  x - floor(x) - 0.5
}
# Row-major, as `Linalg.make`: entry k (from 1) is hash(k + offset).
matrix_of <- function(rows, cols, offset = 0) {
  matrix(hash(seq_len(rows * cols) + offset), rows, cols, byrow = TRUE)
}

points <- (0:999 + 0.5) / 1000
weights <- 1 + points
over <- function(f) function() sum(f(points) * weights)

a100 <- matrix_of(100, 100)
b100 <- matrix_of(100, 100, 10000)
rhs <- hash(0:99 + 20001)
spd <- function(n) {
  a <- matrix_of(n, n)
  crossprod(a) + n * diag(n)
}
s100 <- spd(100)
s50 <- spd(50)
tall <- matrix_of(1000, 20)
y1000 <- cos(0:999 + 1)
i4096 <- 0:4095
signal <- sin(i4096 * 0.37) + cos(i4096 * 1.3)
signal4095 <- signal[1:4095]
values <- (hash(0:999999 + 1) + 0.5) * 100000
keys <- factor((0:999999 * 7919) %% 150, levels = 0:149)
design <- 2 * matrix_of(2000, 5)
design[, 1] <- 1
eta <- drop(design %*% c(0.3, -1, 0.5, 2, -0.25))
binary <- as.numeric(hash(0:1999 + 50001) + 0.5 < 1 / (1 + exp(-eta)))
counts <- floor(exp(0.5 * eta) * (1 + hash(0:1999 + 60001)))

rosenbrock <- function(x) {
  n <- length(x)
  sum(100 * (x[-1] - x[-n]^2)^2 + (1 - x[-n])^2)
}
rosenbrock_gradient <- function(x) {
  n <- length(x)
  d <- x[-1] - x[-n]^2
  g <- numeric(n)
  g[-n] <- -400 * x[-n] * d - 2 * (1 - x[-n])
  g[-1] <- g[-1] + 200 * d
  g
}

set.seed(1)
sampled <- function(f) function() {
  f()
  NULL
}

cases <- list(
  "special.logGamma" = over(function(p) lgamma(50 * p)),
  "special.digamma" = over(function(p) digamma(50 * p)),
  "special.erf" = over(function(p) 2 * pnorm((4 * p - 2) * sqrt(2)) - 1),
  "special.gammaP" = over(function(p) pgamma(10 * p, 5)),
  "special.betaI" = over(function(p) pbeta(p, 2, 3)),
  "special.normalQuantile" = over(qnorm),
  "dist.gamma.cdf" = over(function(p) pgamma(20 * p, 5)),
  "dist.gamma.quantile" = over(function(p) qgamma(p, 5)),
  "dist.t.cdf" = over(function(p) pt(10 * p - 5, 4)),
  "dist.t.quantile" = over(function(p) qt(p, 4)),
  "sample.normal" = sampled(function() rnorm(10000)),
  "sample.gamma(0.5)" = sampled(function() rgamma(10000, 0.5)),
  "sample.gamma(5)" = sampled(function() rgamma(10000, 5)),
  "sample.beta(2,5)" = sampled(function() rbeta(10000, 2, 5)),
  "sample.poisson(3)" = sampled(function() rpois(10000, 3)),
  "sample.binomial(1000,0.3)" = sampled(function() rbinom(10000, 1000, 0.3)),
  "linalg.multiply" = function() sum(a100 %*% b100),
  "linalg.solve" = function() sum(solve(a100, rhs)),
  "linalg.cholesky" = function() sum(chol(s100)),
  "linalg.qr" = function() sum(abs(diag(qr.R(qr(tall))))),
  "linalg.leastSquares" = function() sum(qr.coef(qr(tall), y1000)),
  "linalg.eigenSymmetric" = function() sum(eigen(s50, symmetric = TRUE, only.values = TRUE)$values),
  "fft.real(4096)" = function() Mod(fft(signal)[8]),
  "fft.complex(4095)" = function() Mod(fft(signal4095)[8]),
  "summary.mean" = function() mean(values),
  "summary.variance" = function() var(values),
  "summary.median" = function() median(values),
  "summary.quantiles" = function() sum(quantile(values, c(0.1, 0.5, 0.9), names = FALSE)),
  "summary.groupMean" = function() sum(tapply(values, keys, mean)),
  "glm.logistic" = function() sum(coef(glm.fit(design, binary, family = binomial()))),
  "glm.poisson" = function() sum(coef(glm.fit(design, counts, family = poisson()))),
  "optimise.lbfgs" = function() {
    sum(optim(numeric(10), rosenbrock, rosenbrock_gradient, method = "L-BFGS-B")$par)
  }
)

json_number <- function(x) if (is.null(x)) "null" else format(x, digits = 17)
results <- vapply(names(cases), function(name) {
  f <- cases[[name]]
  value <- f()
  sprintf(
    '{"case":"%s","ms":%s,"value":%s}', name, json_number(measure(f)), json_number(value)
  )
}, character(1))

blas <- sub(".*/", "", extSoftVersion()[["BLAS"]])
cat(sprintf(
  '{"library":"R","version":"%s (BLAS %s)","results":[%s]}\n',
  paste(R.version$major, R.version$minor, sep = "."),
  if (nzchar(blas)) blas else "reference",
  paste(results, collapse = ",")
))
