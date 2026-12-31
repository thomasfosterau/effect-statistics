import { it } from "@effect/vitest";
import * as Fft from "../../src/Fft.ts";
import * as Linalg from "../../src/Linalg.ts";
import { seeded } from "../helpers/source.ts";

const source = seeded(2);
const random = (rows: number, cols: number) =>
  Linalg.make(
    rows,
    cols,
    Float64Array.from({ length: rows * cols }, () => source.nextDouble() - 0.5),
  );

// A well-conditioned symmetric positive-definite matrix: AᵀA + nI.
const spd = (columns: number) => {
  const firstMatrix = random(columns, columns);
  const secondMatrix = Linalg.multiply(Linalg.transpose(firstMatrix), firstMatrix);
  for (let row = 0; row < columns; row++)
    secondMatrix.data[row * columns + row] =
      (secondMatrix.data[row * columns + row] ?? 0) + columns;
  return secondMatrix;
};

const a100 = random(100, 100);
const b100 = random(100, 100);
const s100 = spd(100);
const s50 = spd(50);
const rhs = Float64Array.from({ length: 100 }, () => source.nextDouble());
const tall = random(1000, 20);
const responses = Float64Array.from({ length: 1000 }, () => source.nextDouble());
let sink = 0;

it("Linalg", async ({ bench }) => {
  await bench.compare(
    bench("multiply (100 × 100)", () => {
      sink += Linalg.multiply(a100, b100).data[0] ?? 0;
    }),
    bench("lu (100)", () => {
      sink += Number(Linalg.lu(a100)._tag === "Success");
    }),
    bench("solve (100)", () => {
      sink += Number(Linalg.solve(a100, rhs)._tag === "Success");
    }),
    bench("inverse (100)", () => {
      sink += Number(Linalg.inverse(a100)._tag === "Success");
    }),
    bench("cholesky (100)", () => {
      sink += Number(Linalg.cholesky(s100)._tag === "Success");
    }),
    bench("qr (1000 × 20)", () => {
      sink += Linalg.qr(tall).r.data[0] ?? 0;
    }),
    bench("leastSquares (1000 × 20)", () => {
      sink += Number(Linalg.leastSquares(tall, responses)._tag === "Success");
    }),
    bench("eigenSymmetric (50)", () => {
      sink += Linalg.eigenSymmetric(s50).values[0] ?? 0;
    }),
    bench("eigenvaluesSymmetric (50)", () => {
      sink += Linalg.eigenvaluesSymmetric(s50)[0] ?? 0;
    }),
  );
  return sink;
});

const signal = Float64Array.from({ length: 4096 }, () => source.nextDouble());
const kernel = Float64Array.from({ length: 257 }, () => source.nextDouble());

it("Fft", async ({ bench }) => {
  await bench.compare(
    bench("realForward (4096)", () => {
      sink += Fft.realForward(signal).re[0] ?? 0;
    }),
    bench("forward (4096)", () => {
      sink += Fft.forward(signal, signal).re[0] ?? 0;
    }),
    bench("forward (4095, Bluestein)", () => {
      sink += Fft.forward(signal.subarray(1), signal.subarray(1)).re[0] ?? 0;
    }),
    bench("convolve (4096 ⊛ 257)", () => {
      sink += Fft.convolve(signal, kernel)[0] ?? 0;
    }),
  );
  return sink;
});
