/**
 * Special functions: gamma and beta functions and their regularised
 * incomplete forms with inverses, the error function, the normal quantile,
 * and the numerically careful helpers (`logSumExp`, `log1pExp`, `logit`)
 * that likelihoods need. Each is tested against SciPy or mpmath reference
 * values; the tests state the relative error each meets.
 *
 * @example
 * ```ts
 * import * as Special from "@thomasfosterau/effect-statistics/Special"
 *
 * Special.logGamma(100) // 359.13…
 * Special.normalQuantile(0.975) // 1.959963984540054
 * Special.logSumExp([1000, 1000]) // 1000.693…, without overflow
 * ```
 *
 * @since 0.2.0
 */
import * as Internal from "./internal/special.ts";

/**
 * `ln |Γ(x)|`. Lanczos below 15 and Stirling's series above, about 1e-14
 * relative error away from the roots at 1 and 2 (absolute error there).
 *
 * @example
 * ```ts
 * import * as Special from "@thomasfosterau/effect-statistics/Special"
 *
 * Special.logGamma(5) // ln 24
 * ```
 *
 * @category gamma
 * @since 0.2.0
 */
export const logGamma: (x: number) => number = Internal.logGamma;

/**
 * `Γ(x)`, signed; exact for integers up to 171, where it overflows.
 *
 * @example
 * ```ts
 * import * as Special from "@thomasfosterau/effect-statistics/Special"
 *
 * Special.gamma(0.5) // √π
 * ```
 *
 * @category gamma
 * @since 0.2.0
 */
export const gamma: (x: number) => number = Internal.gammaFn;

/**
 * `ln B(a, b) = ln Γ(a) + ln Γ(b) − ln Γ(a + b)`, without the cancellation
 * of that difference when `a` or `b` is large.
 *
 * @example
 * ```ts
 * import * as Special from "@thomasfosterau/effect-statistics/Special"
 *
 * Special.logBeta(2, 3) // ln(1 / 12)
 * ```
 *
 * @category gamma
 * @since 0.2.0
 */
export const logBeta: (a: number, b: number) => number = Internal.logBeta;

/**
 * `ln C(n, k)`, the log binomial coefficient, for real `n ≥ k ≥ 0`.
 *
 * @example
 * ```ts
 * import * as Special from "@thomasfosterau/effect-statistics/Special"
 *
 * Math.exp(Special.logChoose(5, 2)) // 10
 * ```
 *
 * @category gamma
 * @since 0.2.0
 */
export const logChoose: (n: number, k: number) => number = Internal.logChoose;

/**
 * The digamma function `ψ(x) = d/dx ln Γ(x)`.
 *
 * @example
 * ```ts
 * import * as Special from "@thomasfosterau/effect-statistics/Special"
 *
 * Special.digamma(1) // −γ, the Euler–Mascheroni constant negated
 * ```
 *
 * @category gamma
 * @since 0.2.0
 */
export const digamma: (x: number) => number = Internal.digamma;

/**
 * The trigamma function `ψ′(x)`.
 *
 * @example
 * ```ts
 * import * as Special from "@thomasfosterau/effect-statistics/Special"
 *
 * Special.trigamma(1) // π² / 6
 * ```
 *
 * @category gamma
 * @since 0.2.0
 */
export const trigamma: (x: number) => number = Internal.trigamma;

/**
 * The regularised lower incomplete gamma function `P(a, x)`: the CDF of a
 * Gamma(a, 1) at `x`. Series below `a + 1`, a continued fraction above.
 *
 * @example
 * ```ts
 * import * as Special from "@thomasfosterau/effect-statistics/Special"
 *
 * Special.gammaP(1, 2) // 1 − e⁻²
 * ```
 *
 * @category incomplete
 * @since 0.2.0
 */
export const gammaP: (a: number, x: number) => number = Internal.gammaP;

/**
 * The regularised upper incomplete gamma function `Q(a, x) = 1 − P(a, x)`,
 * computed directly so it keeps its relative accuracy when small.
 *
 * @example
 * ```ts
 * import * as Special from "@thomasfosterau/effect-statistics/Special"
 *
 * Special.gammaQ(1, 50) // e⁻⁵⁰
 * ```
 *
 * @category incomplete
 * @since 0.2.0
 */
export const gammaQ: (a: number, x: number) => number = Internal.gammaQ;

/**
 * The `x` with `P(a, x) = p`, by Halley's method from a Wilson–Hilferty
 * start. Pass `q = 1 − p` when it is known more exactly than `1 − p`.
 *
 * @example
 * ```ts
 * import * as Special from "@thomasfosterau/effect-statistics/Special"
 *
 * Special.gammaPInverse(3, 0.5) // the median of Gamma(3, 1), 2.674…
 * ```
 *
 * @category incomplete
 * @since 0.2.0
 */
export const gammaPInverse: (a: number, p: number, q?: number) => number = Internal.gammaPInverse;

/**
 * The regularised incomplete beta function `I_x(a, b)`: the CDF of a
 * Beta(a, b) at `x`, by its continued fraction. Pass `y = 1 − x` when it is
 * known more exactly than `1 − x`.
 *
 * @example
 * ```ts
 * import * as Special from "@thomasfosterau/effect-statistics/Special"
 *
 * Special.betaI(2, 2, 0.5) // 0.5
 * ```
 *
 * @category incomplete
 * @since 0.2.0
 */
export const betaI: (a: number, b: number, x: number, y?: number) => number = Internal.betaI;

/**
 * `1 − I_x(a, b)`, computed directly so it keeps its relative accuracy when
 * small.
 *
 * @example
 * ```ts
 * import * as Special from "@thomasfosterau/effect-statistics/Special"
 *
 * Special.betaIComplement(2, 2, 0.5) // 0.5
 * ```
 *
 * @category incomplete
 * @since 0.2.0
 */
export const betaIComplement: (a: number, b: number, x: number, y?: number) => number =
  Internal.betaIComplement;

/**
 * The `x` with `I_x(a, b) = p`, by Halley's method inside a shrinking
 * bracket. Pass `q = 1 − p` when it is known more exactly than `1 − p`.
 *
 * @example
 * ```ts
 * import * as Special from "@thomasfosterau/effect-statistics/Special"
 *
 * Special.betaIInverse(2, 2, 0.5) // 0.5
 * ```
 *
 * @category incomplete
 * @since 0.2.0
 */
export const betaIInverse: (a: number, b: number, p: number, q?: number) => number =
  Internal.betaIInverse;

/**
 * The error function.
 *
 * @example
 * ```ts
 * import * as Special from "@thomasfosterau/effect-statistics/Special"
 *
 * Special.erf(1) // 0.8427…
 * ```
 *
 * @category error function
 * @since 0.2.0
 */
export const erf: (x: number) => number = Internal.erf;

/**
 * The complementary error function `1 − erf(x)`, accurate deep into the
 * tail (`erfc(26) ≈ 5.7e-296`).
 *
 * @example
 * ```ts
 * import * as Special from "@thomasfosterau/effect-statistics/Special"
 *
 * Special.erfc(10) // 2.088e-45
 * ```
 *
 * @category error function
 * @since 0.2.0
 */
export const erfc: (x: number) => number = Internal.erfc;

/**
 * The inverse error function.
 *
 * @example
 * ```ts
 * import * as Special from "@thomasfosterau/effect-statistics/Special"
 *
 * Special.erfInverse(Special.erf(0.3)) // 0.3
 * ```
 *
 * @category error function
 * @since 0.2.0
 */
export const erfInverse: (y: number) => number = Internal.erfInverse;

/**
 * The inverse complementary error function.
 *
 * @example
 * ```ts
 * import * as Special from "@thomasfosterau/effect-statistics/Special"
 *
 * Special.erfcInverse(1e-20) // 6.601…
 * ```
 *
 * @category error function
 * @since 0.2.0
 */
export const erfcInverse: (y: number) => number = Internal.erfcInverse;

/**
 * The standard normal CDF `Φ(z)`.
 *
 * @example
 * ```ts
 * import * as Special from "@thomasfosterau/effect-statistics/Special"
 *
 * Special.normalCdf(0) // 0.5
 * ```
 *
 * @category normal
 * @since 0.2.0
 */
export const normalCdf: (z: number) => number = Internal.normalCdf;

/**
 * The standard normal quantile `Φ⁻¹(p)`: Acklam's approximation refined by
 * two Halley steps, to about 1e-15 relative error down to `p = 1e-300`.
 *
 * @example
 * ```ts
 * import * as Special from "@thomasfosterau/effect-statistics/Special"
 *
 * Special.normalQuantile(0.975) // 1.959963984540054
 * ```
 *
 * @category normal
 * @since 0.2.0
 */
export const normalQuantile: (p: number) => number = Internal.normalQuantile;

/**
 * `ln Σ exp(x)`, shifted by the maximum so it neither overflows nor
 * underflows: the normaliser of log-probabilities.
 *
 * @example
 * ```ts
 * import * as Special from "@thomasfosterau/effect-statistics/Special"
 *
 * Special.logSumExp([-1000, -1000]) // −1000 + ln 2
 * ```
 *
 * @category numerics
 * @since 0.2.0
 */
export const logSumExp: (xs: ArrayLike<number>) => number = Internal.logSumExp;

/**
 * `ln(1 + x)` minus `x`, accurate near zero where the difference cancels.
 *
 * @example
 * ```ts
 * import * as Special from "@thomasfosterau/effect-statistics/Special"
 *
 * Special.log1pmx(1e-5) // −4.99996…e-11
 * ```
 *
 * @category numerics
 * @since 0.2.0
 */
export const log1pmx: (x: number) => number = Internal.log1pmx;

/**
 * `ln(1 + eˣ)`, the softplus, without overflow: the log-likelihood term of a
 * logistic regression.
 *
 * @example
 * ```ts
 * import * as Special from "@thomasfosterau/effect-statistics/Special"
 *
 * Special.log1pExp(800) // 800
 * ```
 *
 * @category numerics
 * @since 0.2.0
 */
export const log1pExp: (x: number) => number = Internal.log1pExp;

/**
 * The logistic function `1 / (1 + e⁻ˣ)`, the inverse of `logit`.
 *
 * @example
 * ```ts
 * import * as Special from "@thomasfosterau/effect-statistics/Special"
 *
 * Special.expit(0) // 0.5
 * ```
 *
 * @category numerics
 * @since 0.2.0
 */
export const expit: (x: number) => number = Internal.expit;

/**
 * The log-odds `ln(p / (1 − p))`.
 *
 * @example
 * ```ts
 * import * as Special from "@thomasfosterau/effect-statistics/Special"
 *
 * Special.logit(0.5) // 0
 * ```
 *
 * @category numerics
 * @since 0.2.0
 */
export const logit: (p: number) => number = Internal.logit;

/**
 * `ln Φ(z)`, the log of the standard normal CDF, accurate far into the lower
 * tail where `Φ` itself underflows.
 *
 * @example
 * ```ts
 * import * as Special from "@thomasfosterau/effect-statistics/Special"
 *
 * Special.logNormalCdf(-40) // −804.608…
 * ```
 *
 * @category normal
 * @since 0.3.0
 */
export const logNormalCdf: (z: number) => number = Internal.logNormalCdf;

/**
 * Owen's T function `T(h, a) = (1/2π) ∫₀ᵃ e^{−h²(1+x²)/2} / (1 + x²) dx`:
 * the kernel of the bivariate normal and skew-normal CDFs. By tanh–sinh
 * quadrature, to full relative accuracy.
 *
 * @example
 * ```ts
 * import * as Special from "@thomasfosterau/effect-statistics/Special"
 *
 * Special.owensT(0.5, 0.3) // 0.0407867…
 * ```
 *
 * @category normal
 * @since 0.3.0
 */
export const owensT: (h: number, a: number) => number = Internal.owensT;

/**
 * The exponentially scaled modified Bessel function of the first kind of
 * order zero, `e^{−|x|} I₀(x)`, which does not overflow.
 *
 * @example
 * ```ts
 * import * as Special from "@thomasfosterau/effect-statistics/Special"
 *
 * Special.besselI0e(1) // 0.465759…
 * ```
 *
 * @category bessel
 * @since 0.3.0
 */
export const besselI0e: (x: number) => number = Internal.besselI0e;

/**
 * The exponentially scaled modified Bessel function of the first kind of
 * order one, `e^{−|x|} I₁(x)`.
 *
 * @example
 * ```ts
 * import * as Special from "@thomasfosterau/effect-statistics/Special"
 *
 * Special.besselI1e(1) // 0.207910…
 * ```
 *
 * @category bessel
 * @since 0.3.0
 */
export const besselI1e: (x: number) => number = Internal.besselI1e;

/**
 * The multivariate log-gamma function `ln Γ_p(a)`, the normaliser of the
 * Wishart family.
 *
 * @example
 * ```ts
 * import * as Special from "@thomasfosterau/effect-statistics/Special"
 *
 * Special.logMultivariateGamma(1, 3) // ln Γ(3) = ln 2
 * ```
 *
 * @category gamma
 * @since 0.3.0
 */
export const logMultivariateGamma: (p: number, a: number) => number = Internal.logMultivariateGamma;
