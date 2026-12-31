import { assert, describe, it } from "@effect/vitest";
import * as Option from "effect/Option";
import * as Record from "effect/Record";
import * as Arima from "../src/Arima.ts";
import * as Ets from "../src/Ets.ts";
import * as Linalg from "../src/Linalg.ts";
import * as MarkovChain from "../src/MarkovChain.ts";
import * as Structural from "../src/Structural.ts";
import * as TimeSeries from "../src/TimeSeries.ts";
import * as Var from "../src/Var.ts";
import r from "./fixtures/timeseries-r.json" with { type: "json" };
import sm from "./fixtures/timeseries-statsmodels.json" with { type: "json" };
import { assertSuccess } from "./helpers/result.ts";
import { seeded } from "./helpers/source.ts";

/** Each entry within `tolerance` of the reference, relative to its scale. */
const assertClose = (
  actual: ArrayLike<number>,
  expected: ReadonlyArray<number>,
  tolerance: number,
  label: string,
) => {
  assert.strictEqual(actual.length, expected.length, `${label} length`);
  expected.forEach((exponent, index) =>
    assert.closeTo(
      actual[index] ?? Number.NaN,
      exponent,
      tolerance * Math.max(1, Math.abs(exponent)),
      `${label}[${index}]`,
    ),
  );
};

const rows = (matrix: Linalg.Matrix) => Linalg.toRows(matrix).flat();

interface ArimaReference {
  readonly coef: Readonly<Record<string, number>>;
  readonly se: Readonly<Record<string, number>>;
  readonly sigma2: number;
  readonly loglik: number;
  readonly aic: number;
  readonly forecast: ReadonlyArray<number>;
  readonly forecastSe: ReadonlyArray<number>;
  readonly residuals: ReadonlyArray<number>;
}

const arimaCases: ReadonlyArray<{
  readonly name: string;
  readonly y: ReadonlyArray<number>;
  readonly options: Arima.Options;
  readonly reference: ArimaReference;
  readonly future?: ReadonlyArray<ReadonlyArray<number>>;
}> = [
  { name: "AR(1) with mean", y: r.lh.data, options: { order: [1, 0, 0] }, reference: r.lh.ar1 },
  { name: "AR(3) with mean", y: r.lh.data, options: { order: [3, 0, 0] }, reference: r.lh.ar3 },
  {
    name: "ARMA(1, 1) with mean",
    y: r.lh.data,
    options: { order: [1, 0, 1] },
    reference: r.lh.arma11,
  },
  {
    name: "the airline model",
    y: r.airline.data,
    options: { order: [0, 1, 1], seasonal: { order: [0, 1, 1], period: r.airline.period } },
    reference: r.airline.fit,
  },
  { name: "ARIMA(1, 1, 1)", y: r.www.data, options: { order: [1, 1, 1] }, reference: r.www.fit },
  {
    name: "AR(2) with a regressor",
    y: r.lakeHuron.data,
    options: { order: [2, 0, 0], xreg: [r.lakeHuron.xreg] },
    reference: r.lakeHuron.fit,
    future: [r.lakeHuron.newxreg],
  },
];

describe("Arima", () => {
  arimaCases.forEach(({ future, name, options, reference, y: response }) =>
    it(`matches R's arima: ${name}`, () => {
      const fitted = assertSuccess(Arima.fit(response, options));
      assertClose(fitted.coefficients, Record.values(reference.coef), 2e-5, "coefficients");
      assertClose(fitted.standardErrors, Record.values(reference.se), 2e-3, "standard errors");
      assert.closeTo(fitted.logLikelihood, reference.loglik, 1e-8);
      assert.closeTo(fitted.aic, reference.aic, 1e-7);
      assert.closeTo(fitted.sigma2 / reference.sigma2, 1, 1e-6);
      assertClose(fitted.residuals, reference.residuals, 1e-3, "residuals");
      const ahead = Arima.forecast(fitted, reference.forecast.length, future);
      assertClose(ahead.mean, reference.forecast, 1e-6, "forecast");
      assertClose(ahead.standardError, reference.forecastSe, 1e-5, "forecast standard error");
    }),
  );

  it("needs each regressor's future values to forecast", () => {
    const fitted = assertSuccess(
      Arima.fit(r.lakeHuron.data, { order: [2, 0, 0], xreg: [r.lakeHuron.xreg] }),
    );
    assert.throws(() => Arima.forecast(fitted, 3));
  });
});

describe("Ets", () => {
  const smoothing = (part: Readonly<Record<string, number>>): Ets.Smoothing => ({
    alpha: part["smoothing_level"] ?? 0,
    beta: part["smoothing_trend"] ?? 0,
    gamma: part["smoothing_seasonal"] ?? 0,
    phi: part["damping_trend"] ?? 1,
  });
  const initial = (part: Readonly<Record<string, number>>, period: number): Ets.States => ({
    level: part["initial_level"] ?? 0,
    trend: part["initial_trend"] ?? 0,
    // statsmodels lists the most recent seasonal first.
    seasonal: Float64Array.from(
      { length: period },
      (_, row) => part[`initial_seasonal.${period - 1 - row}`] ?? 0,
    ),
  });
  const cases = [
    { name: "ANN", y: sm.ets.nile.data, options: {}, reference: sm.ets.nile.ann },
    { name: "AAN", y: sm.ets.jj.data, options: { trend: "additive" }, reference: sm.ets.jj.aan },
    {
      name: "AAdN",
      y: sm.ets.bjsales.data,
      options: { trend: "additive", damped: true },
      reference: sm.ets.bjsales.aadn,
    },
    {
      name: "ANA",
      y: sm.ets.ldeaths.data,
      options: { seasonal: "additive", period: sm.ets.ldeaths.period },
      reference: sm.ets.ldeaths.ana,
    },
  ] as const;

  cases.forEach(({ name, options, reference, y: response }) => {
    const period = "period" in options ? options.period : 0;
    it(`reproduces statsmodels' likelihood and forecasts at its estimates: ${name}`, () => {
      const model = Ets.evaluate(
        response,
        { smoothing: smoothing(reference.params), initial: initial(reference.params, period) },
        options,
      );
      assert.closeTo(model.logLikelihood, reference.loglik, 1e-8);
      assert.closeTo(model.aic, reference.aic, 1e-8);
      const ahead = Ets.forecast(model, reference.forecast.length);
      assertClose(ahead.mean, reference.forecast, 1e-10, "forecast");
      assertClose(ahead.variance, reference.variance, 1e-10, "variance");
    });

    it(`fits at least as well as statsmodels: ${name}`, () => {
      const fitted = assertSuccess(Ets.fit(response, options));
      assert.isAtLeast(fitted.logLikelihood, reference.loglik - 1e-6);
    });
  });

  it("finds statsmodels' interior optima", () => {
    const aan = assertSuccess(Ets.fit(sm.ets.jj.data, { trend: "additive" }));
    assertClose(
      [aan.smoothing.alpha, aan.smoothing.beta],
      [0.1632910353064337, 0.022951033585554073],
      1e-4,
      "AAN",
    );
    const aadn = assertSuccess(Ets.fit(sm.ets.bjsales.data, { trend: "additive", damped: true }));
    assertClose(
      [aadn.smoothing.alpha, aadn.smoothing.beta, aadn.smoothing.phi],
      [0.9644766774444691, 0.2962309570086887, 0.8738196912997283],
      1e-4,
      "AAdN",
    );
    assertClose(Ets.forecast(aadn, 10).mean, sm.ets.bjsales.aadn.forecast, 1e-6, "AAdN forecast");
  });

  it("keeps the trend's smoothing below the level's", () => {
    const { smoothing: source } = assertSuccess(
      Ets.fit(sm.ets.bjsales.data, { trend: "additive" }),
    );
    assert.isAtMost(source.beta, source.alpha);
  });
});

describe("Structural", () => {
  const cases = [
    {
      name: "local level",
      y: r.structural.nile.data,
      options: { type: "level" },
      reference: r.structural.nile.level,
    },
    {
      name: "local linear trend",
      y: r.structural.nile.data,
      options: { type: "trend" },
      reference: r.structural.nile.trend,
    },
    {
      name: "basic structural model",
      y: r.structural.ukgas.data,
      options: { type: "seasonal", period: r.structural.ukgas.period },
      reference: r.structural.ukgas.bsm,
    },
  ] as const;

  cases.forEach(({ name, options, reference, y: response }) =>
    it(`matches R's StructTS: ${name}`, () => {
      const fitted = assertSuccess(Structural.fit(response, options));
      assert.isAtLeast(fitted.logLikelihood, reference.loglik - 1e-6);
      assert.closeTo(fitted.logLikelihood, reference.loglik, 1e-4);
      const expected: Readonly<Record<string, number>> = reference.coef;
      const scale = Record.values(expected).reduce((total, value) => Math.max(total, value), 0);
      const variances = fitted.variances;
      [
        [variances.level, expected["level"] ?? 0],
        [variances.slope, expected["slope"] ?? 0],
        [variances.seasonal, expected["seas"] ?? 0],
        [variances.epsilon, expected["epsilon"] ?? 0],
      ].forEach(([amount = 0, exponent = 0], index) =>
        assert.closeTo(amount, exponent, 2e-3 * scale, `variance ${index}`),
      );
      const ahead = Structural.forecast(fitted, reference.forecast.length);
      assertClose(ahead.mean, reference.forecast, 1e-5, "forecast");
      ahead.standardError.forEach((se, index) =>
        assert.closeTo(se / (reference.forecastSe[index] ?? 0), 1, 1e-3),
      );
    }),
  );
});

describe("Var", () => {
  const { data, lags } = sm.var;
  const fitted = Option.getOrElse(Var.fit(data, lags), () => assert.fail("expected a fit"));

  it("matches statsmodels' estimates", () => {
    assertClose(fitted.intercept, sm.var.intercept, 1e-10, "intercept");
    fitted.coefficients.forEach((coefficient, index) =>
      assertClose(rows(coefficient), sm.var.coefs[index]?.flat() ?? [], 1e-10, `lag ${index + 1}`),
    );
    assertClose(rows(fitted.standardErrors), sm.var.stderr.flat(), 1e-10, "standard errors");
    assertClose(rows(fitted.sigma), sm.var.sigma.flat(), 1e-10, "sigma");
    assertClose(rows(fitted.sigmaMle), sm.var.sigmaMle.flat(), 1e-10, "sigma (ML)");
    assertClose(
      [fitted.logLikelihood, fitted.aic, fitted.bic, fitted.hqic, fitted.fpe / sm.var.fpe],
      [sm.var.loglik, sm.var.aic, sm.var.bic, sm.var.hqic, 1],
      1e-10,
      "criteria",
    );
  });

  it("forecasts and their error covariance match statsmodels", () => {
    assertClose(rows(Var.forecast(fitted, 5)), sm.var.forecast.flat(), 1e-9, "forecast");
    Var.forecastCovariance(fitted, 5).forEach((matrix, h) =>
      assertClose(rows(matrix), sm.var.mse[h]?.flat() ?? [], 1e-9, `mse ${h + 1}`),
    );
  });

  it("impulse responses match statsmodels", () => {
    Var.impulseResponse(fitted, 10).forEach((matrix, h) =>
      assertClose(rows(matrix), sm.var.irf[h]?.flat() ?? [], 1e-9, `irf ${h}`),
    );
    Var.impulseResponse(fitted, 10, { orthogonal: true }).forEach((matrix, h) =>
      assertClose(rows(matrix), sm.var.orthIrf[h]?.flat() ?? [], 1e-9, `orthogonal irf ${h}`),
    );
  });

  it("selects the lag order as statsmodels does", () => {
    assert.deepStrictEqual(Var.selectOrder(data, 8), sm.var.select);
  });
});

describe("MarkovChain", () => {
  const matrix = Linalg.fromRows(sm.markov.transition);

  it("matches the stationary distribution, powers and passage times", () => {
    assertClose(
      assertSuccess(MarkovChain.stationary(matrix)),
      sm.markov.stationary,
      1e-12,
      "stationary",
    );
    assertClose(rows(MarkovChain.power(matrix, 5)), sm.markov.power5.flat(), 1e-12, "P⁵");
    assertClose(
      rows(assertSuccess(MarkovChain.meanFirstPassage(matrix))),
      sm.markov.meanFirstPassage.flat(),
      1e-12,
      "passage",
    );
  });

  it("analyses an absorbing chain", () => {
    const absorbing = assertSuccess(
      MarkovChain.absorbing(Linalg.fromRows(sm.markov.absorbing.transition)),
    );
    assert.deepStrictEqual(
      [absorbing.transient, absorbing.absorbing],
      [
        [1, 2],
        [0, 3],
      ],
    );
    assertClose(rows(absorbing.fundamental), sm.markov.absorbing.fundamental.flat(), 1e-12, "N");
    assertClose(rows(absorbing.absorption), sm.markov.absorbing.absorption.flat(), 1e-12, "NR");
    assertClose(absorbing.steps, sm.markov.absorbing.steps, 1e-12, "steps");
  });

  it("estimates transitions from a sequence", () => {
    assertClose(
      rows(MarkovChain.estimate(sm.markov.sequence, 3)),
      sm.markov.estimated.flat(),
      1e-15,
      "estimate",
    );
  });

  it("simulates paths whose visits approach the stationary distribution", () => {
    const steps = 200_000;
    const path = MarkovChain.simulate(matrix, 0, steps, seeded(32));
    const visits = [0, 1, 2].map(
      (spread) => path.filter((value) => value === spread).length / (steps + 1),
    );
    // The chain mixes fast, so a few thousand effective draws: 5 standard errors.
    assertClose(visits, sm.markov.stationary, 0.01, "visits");
  });

  it("rejects a matrix whose rows don't sum to 1", () => {
    assert.throws(() =>
      MarkovChain.stationary(
        Linalg.fromRows([
          [0.5, 0.4],
          [0.5, 0.5],
        ]),
      ),
    );
  });
});

describe("TimeSeries", () => {
  it("matches R's acf, pacf and diff", () => {
    assertClose(TimeSeries.acf(r.lh.data, 10), r.acf.acf, 1e-12, "acf");
    assertClose(TimeSeries.pacf(r.lh.data, 10), r.acf.pacf, 1e-12, "pacf");
    assertClose(
      TimeSeries.difference(r.airline.data, { lag: 12 }).subarray(0, 5),
      r.acf.diff,
      1e-12,
      "seasonal diff",
    );
    assertClose(
      TimeSeries.difference(r.lh.data, { times: 2 }).subarray(0, 5),
      r.acf.diff2,
      1e-12,
      "second diff",
    );
  });

  it("simulates correlated AR(1) and random-walk shocks", () => {
    const covariance = Linalg.fromRows([
      [1, 0.6],
      [0.6, 2],
    ]);
    const steps = 50_000;
    const paths = TimeSeries.shocks({ steps, covariance, persistence: [0.7, 1] }, seeded(5));
    const at = (statistic: number, row: number) => Linalg.get(paths, statistic, row);
    // Recover the innovations, then their covariance and the AR coefficient.
    const innovations = Array.from({ length: steps - 1 }, (_, index) => [
      at(index + 1, 0) - 0.7 * at(index, 0),
      at(index + 1, 1) - at(index, 1),
    ]);
    const cov = (row: number, right: number) =>
      innovations.reduce(
        (total, innovation) => total + (innovation[row] ?? 0) * (innovation[right] ?? 0),
        0,
      ) / innovations.length;
    // Standard errors: √(2/n)·σ² ≈ 0.013 for the variances; 5 of them.
    assertClose([cov(0, 0), cov(0, 1), cov(1, 1)], [1, 0.6, 2], 0.065, "innovation covariance");
    const lagged = Array.from(
      { length: steps - 1 },
      (_, index) => at(index, 0) * at(index + 1, 0),
    ).reduce((total, second) => total + second, 0);
    const squares = Array.from({ length: steps - 1 }, (_, index) => at(index, 0) ** 2).reduce(
      (total, second) => total + second,
      0,
    );
    // The AR coefficient's standard error is √((1 − φ²)/n) ≈ 0.0032.
    assert.closeTo(lagged / squares, 0.7, 0.016);
  });
});
