// Generates src/internal/wasm/fft.wat, the FFT's Stockham passes in
// WebAssembly SIMD, from one butterfly description per radix: `vp run wasm`.
import { readFileSync, writeFileSync } from "node:fs";

const target = new URL("../../src/internal/wasm/fft.wat", import.meta.url);

/** The radices with a SIMD pass. */
export const radices = [2, 3, 4, 5] as const;

type Expr = string;

const get = (name: string): Expr => `(local.get $${name})`;
const add = (a: Expr, b: Expr): Expr => `(f64x2.add ${a} ${b})`;
const sub = (a: Expr, b: Expr): Expr => `(f64x2.sub ${a} ${b})`;
const mul = (a: Expr, b: Expr): Expr => `(f64x2.mul ${a} ${b})`;
const constant = (c: number): Expr => `(f64x2.splat (f64.const ${c}))`;
const set = (name: string, value: Expr): string => `(local.set $${name} ${value})`;
const sum = (terms: ReadonlyArray<Expr>): Expr => terms.reduce((total, term) => add(total, term));

/**
 * The radix-p DFT of inputs x0…x(p−1) (locals `x{j}r`, `x{j}i`), forward
 * sign, as statements that leave output r in locals `y{r}r`, `y{r}i`.
 */
const butterfly = (p: number): Array<string> => {
  const x = (j: number, part: "r" | "i") => get(`x${j}${part}`);
  if (p === 2) {
    return [
      set("y0r", add(x(0, "r"), x(1, "r"))),
      set("y0i", add(x(0, "i"), x(1, "i"))),
      set("y1r", sub(x(0, "r"), x(1, "r"))),
      set("y1i", sub(x(0, "i"), x(1, "i"))),
    ];
  }
  if (p === 4) {
    // s = x0 + x2, t = x0 − x2, u = x1 + x3, v = x1 − x3; y1 = t − iv, y3 = t + iv.
    return [
      set("sr", add(x(0, "r"), x(2, "r"))),
      set("si", add(x(0, "i"), x(2, "i"))),
      set("tr", sub(x(0, "r"), x(2, "r"))),
      set("ti", sub(x(0, "i"), x(2, "i"))),
      set("ur", add(x(1, "r"), x(3, "r"))),
      set("ui", add(x(1, "i"), x(3, "i"))),
      set("vr", sub(x(1, "r"), x(3, "r"))),
      set("vi", sub(x(1, "i"), x(3, "i"))),
      set("y0r", add(get("sr"), get("ur"))),
      set("y0i", add(get("si"), get("ui"))),
      set("y1r", add(get("tr"), get("vi"))),
      set("y1i", sub(get("ti"), get("vr"))),
      set("y2r", sub(get("sr"), get("ur"))),
      set("y2i", sub(get("si"), get("ui"))),
      set("y3r", sub(get("tr"), get("vi"))),
      set("y3i", add(get("ti"), get("vr"))),
    ];
  }
  // Odd p by conjugate pairs: tⱼ = xⱼ + x₍ₚ₋ⱼ₎, dⱼ = xⱼ − x₍ₚ₋ⱼ₎;
  // y_r = P − iQ and y_(p−r) = P + iQ, P = x0 + Σ cos(2πjr/p) tⱼ, Q = Σ sin(2πjr/p) dⱼ.
  const h = (p - 1) / 2;
  const pairs = Array.from({ length: h }, (_, i) => i + 1);
  const out = pairs.flatMap((j) => [
    set(`t${j}r`, add(x(j, "r"), x(p - j, "r"))),
    set(`t${j}i`, add(x(j, "i"), x(p - j, "i"))),
    set(`d${j}r`, sub(x(j, "r"), x(p - j, "r"))),
    set(`d${j}i`, sub(x(j, "i"), x(p - j, "i"))),
  ]);
  out.push(set("y0r", sum([x(0, "r"), ...pairs.map((j) => get(`t${j}r`))])));
  out.push(set("y0i", sum([x(0, "i"), ...pairs.map((j) => get(`t${j}i`))])));
  for (const r of pairs) {
    const cos = (j: number) => constant(Math.cos((2 * Math.PI * ((j * r) % p)) / p));
    const sin = (j: number) => constant(Math.sin((2 * Math.PI * ((j * r) % p)) / p));
    for (const part of ["r", "i"] as const) {
      out.push(
        set(`P${part}`, sum([x(0, part), ...pairs.map((j) => mul(cos(j), get(`t${j}${part}`)))])),
      );
      out.push(set(`Q${part}`, sum(pairs.map((j) => mul(sin(j), get(`d${j}${part}`))))));
    }
    out.push(set(`y${r}r`, add(get("Pr"), get("Qi"))));
    out.push(set(`y${r}i`, sub(get("Pi"), get("Qr"))));
    out.push(set(`y${p - r}r`, sub(get("Pr"), get("Qi"))));
    out.push(set(`y${p - r}i`, add(get("Pi"), get("Qr"))));
  }
  return out;
};

/** v128 locals a radix-p pass uses. */
const vectors = (p: number): Array<string> => {
  const indexed = (prefix: string, count: number) =>
    Array.from({ length: count }, (_, j) => [`${prefix}${j}r`, `${prefix}${j}i`]).flat();
  const h = (p - 1) >> 1;
  return [
    ...indexed("x", p),
    ...indexed("y", p),
    ...indexed("w", p),
    ...Array.from({ length: h }, (_, j) => [
      `t${j + 1}r`,
      `t${j + 1}i`,
      `d${j + 1}r`,
      `d${j + 1}i`,
    ]).flat(),
    "sr",
    "si",
    "tr",
    "ti",
    "ur",
    "ui",
    "vr",
    "vi",
    "Pr",
    "Pi",
    "Qr",
    "Qi",
  ];
};

const i32 = (n: number): Expr => `(i32.const ${n})`;
const at = (base: Expr, stride: Expr, j: number): Expr =>
  j === 0 ? base : `(i32.add ${base} (i32.mul ${stride} ${i32(j)}))`;

/** Statements storing output r, given its re and im. */
type Emit = (r: number, re: Expr, im: Expr) => Array<string>;

/**
 * One pass body for a pair of lanes, or for lane 0 alone with `single`.
 * `input(j, part)` is input j's byte address; the twiddles are in `w{r}`.
 */
const body = (
  p: number,
  input: (j: number, part: "r" | "i") => Expr,
  emit: Emit,
  single: boolean,
): Array<string> => {
  const load = single ? "v128.load64_zero" : "v128.load";
  const lines: Array<string> = [];
  for (let j = 0; j < p; j++) {
    lines.push(set(`x${j}r`, `(${load} ${input(j, "r")})`));
    lines.push(set(`x${j}i`, `(${load} ${input(j, "i")})`));
  }
  lines.push(...butterfly(p));
  for (let r = 0; r < p; r++) {
    const y = (part: "r" | "i") => get(`y${r}${part}`);
    const w = (part: "r" | "i") => get(`w${r}${part}`);
    lines.push(
      ...(r === 0
        ? emit(0, y("r"), y("i"))
        : emit(
            r,
            sub(mul(y("r"), w("r")), mul(y("i"), w("i"))),
            add(mul(y("r"), w("i")), mul(y("i"), w("r"))),
          )),
    );
  }
  return lines;
};

/**
 * The pass for radix p: x → y over m groups of stride s (all pointers in
 * bytes); `tw` holds, for r = 1…p−1, m cosines then m sines of −2πqr/(pm).
 * With s = 1 the lanes run over q (q and q + 1); otherwise over k.
 */
const pass = (p: number): string => {
  const locals = [
    "(local $q i32) (local $k i32) (local $ms8 i32) (local $s8 i32) (local $m8 i32)",
    "(local $in i32) (local $out i32) (local $t i32) (local $end i32)",
    vectors(p)
      .map((name) => `(local $${name} v128)`)
      .join(" "),
  ];
  const twiddle = (r: number, part: "r" | "i", how: "splat" | "vector" | "zero") => {
    const address = `(i32.add (local.get $t) (i32.mul (local.get $m8) ${i32(2 * (r - 1) + (part === "r" ? 0 : 1))}))`;
    const op =
      how === "splat" ? "v128.load64_splat" : how === "vector" ? "v128.load" : "v128.load64_zero";
    return set(`w${r}${part}`, `(${op} ${address})`);
  };
  const twiddles = (how: "splat" | "vector" | "zero") =>
    Array.from({ length: p - 1 }, (_, i) => [
      twiddle(i + 1, "r", how),
      twiddle(i + 1, "i", how),
    ]).flat();
  // x and y are split: x re at $xr, im at $xi; $in and $out are byte offsets within each.
  const xin = (j: number, part: "r" | "i") =>
    `(i32.add (local.get $x${part}) ${at("(local.get $in)", "(local.get $ms8)", j)})`;
  const y = (part: "r" | "i", offset: Expr) => `(i32.add (local.get $y${part}) ${offset})`;
  // Wide (s > 1): output r at out + r·s.
  const wide =
    (single: boolean): Emit =>
    (r, re, im) => {
      const op = single ? "v128.store64_lane 0" : "v128.store";
      const offset = at("(local.get $out)", "(local.get $s8)", r);
      return [`(${op} ${y("r", offset)} ${re})`, `(${op} ${y("i", offset)} ${im})`];
    };
  // Narrow (s = 1): lane 0 to p·q + r, lane 1 to p·(q + 1) + r. Every y is
  // computed before the first store, so staging through $sr is safe.
  const narrow =
    (single: boolean): Emit =>
    (r, re, im) =>
      (["r", "i"] as const).flatMap((part) => {
        const lane = (n: number, index: number) =>
          `(v128.store64_lane ${n} ${y(part, `(i32.add (local.get $out) ${i32(8 * index)})`)} (local.get $sr))`;
        return [set("sr", part === "r" ? re : im), lane(0, r), ...(single ? [] : [lane(1, p + r)])];
      });
  const indent = (lines: ReadonlyArray<string>, depth: number) =>
    lines.map((line) => " ".repeat(depth) + line).join("\n");
  return `
  (func $pass${p} (export "pass${p}")
    (param $xr i32) (param $xi i32) (param $yr i32) (param $yi i32)
    (param $m i32) (param $s i32) (param $tw i32)
    ${locals.join("\n    ")}
    (local.set $ms8 (i32.shl (i32.mul (local.get $m) (local.get $s)) (i32.const 3)))
    (local.set $s8 (i32.shl (local.get $s) (i32.const 3)))
    (local.set $m8 (i32.shl (local.get $m) (i32.const 3)))
    (if (i32.eq (local.get $s) (i32.const 1))
      (then
        ;; Lanes over q, q + 1.
        (local.set $q (i32.const 0))
        (block $done (loop $next
          (br_if $done (i32.ge_u (i32.add (local.get $q) (i32.const 1)) (local.get $m)))
          (local.set $in (i32.shl (local.get $q) (i32.const 3)))
          (local.set $out (i32.mul (local.get $in) ${i32(p)}))
          (local.set $t (i32.add (local.get $tw) (local.get $in)))
${indent(twiddles("vector"), 10)}
${indent(body(p, xin, narrow(false), false), 10)}
          (local.set $q (i32.add (local.get $q) (i32.const 2)))
          (br $next)))
        ;; An odd m leaves one q.
        (if (i32.lt_u (local.get $q) (local.get $m))
          (then
            (local.set $in (i32.shl (local.get $q) (i32.const 3)))
            (local.set $out (i32.mul (local.get $in) ${i32(p)}))
            (local.set $t (i32.add (local.get $tw) (local.get $in)))
${indent(twiddles("zero"), 12)}
${indent(body(p, xin, narrow(true), true), 12)})))
      (else
        ;; Lanes over k, k + 1.
        (local.set $q (i32.const 0))
        (block $done (loop $next
          (br_if $done (i32.ge_u (local.get $q) (local.get $m)))
          (local.set $t (i32.add (local.get $tw) (i32.shl (local.get $q) (i32.const 3))))
${indent(twiddles("splat"), 10)}
          (local.set $in (i32.mul (local.get $s8) (local.get $q)))
          (local.set $out (i32.mul (local.get $in) ${i32(p)}))
          (local.set $end (i32.add (local.get $in) (i32.and (local.get $s8) (i32.const -16))))
          (block $kdone (loop $knext
            (br_if $kdone (i32.ge_u (local.get $in) (local.get $end)))
${indent(body(p, xin, wide(false), false), 12)}
            (local.set $in (i32.add (local.get $in) (i32.const 16)))
            (local.set $out (i32.add (local.get $out) (i32.const 16)))
            (br $knext)))
          ;; An odd s leaves one k.
          (if (i32.and (local.get $s) (i32.const 1))
            (then
${indent(body(p, xin, wide(true), true), 14)}))
          (local.set $q (i32.add (local.get $q) (i32.const 1)))
          (br $next))))))`;
};

/** The whole module. */
export const render = (): string =>
  `(module
  ;; Generated by tests/wasm/fftWat.ts (\`vp run wasm\`); don't edit.
  ;; Stockham FFT passes for src/internal/fftWasm.ts, decimation in frequency,
  ;; as fftPasses.ts: a radix-p pass reads p runs of x (length s, m·s apart)
  ;; and writes y[s·(p·q + r) + k] = (Σⱼ aⱼ W_p^(jr)) · W_(pm)^(qr). Complex
  ;; data are split (re and im arrays); every pointer is a byte offset.
  (memory (export "memory") 1)
${radices.map(pass).join("\n")}
)
`;

/** The generated file as committed. */
export const committed = (): string => readFileSync(target, "utf8");

if (import.meta.url === `file://${process.argv[1]}`) {
  writeFileSync(target, render());
}
