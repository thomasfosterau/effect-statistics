// Generates src/internal/wasm/fft.wat, the FFT's Stockham passes in
// WebAssembly SIMD, from one butterfly description per radix: `vp run wasm`.
import { readFileSync, writeFileSync } from "node:fs";
import { radices } from "../../src/internal/fftWasm.ts";

const target = new URL("../../src/internal/wasm/fft.wat", import.meta.url);

type Expr = string;
type Part = "r" | "i";

const parts = ["r", "i"] as const;
const get = (name: string): Expr => `(local.get $${name})`;
const add = (a: Expr, b: Expr): Expr => `(f64x2.add ${a} ${b})`;
const sub = (a: Expr, b: Expr): Expr => `(f64x2.sub ${a} ${b})`;
const mul = (a: Expr, b: Expr): Expr => `(f64x2.mul ${a} ${b})`;
const set = (name: string, value: Expr): string => `(local.set $${name} ${value})`;
const i32 = (n: number): Expr => `(i32.const ${n})`;
const x = (j: number, part: Part): Expr => get(`x${j}${part}`);

/** Terms with signs, summed; the first must be positive. */
const signedSum = (terms: ReadonlyArray<readonly [1 | -1, Expr]>): Expr =>
  terms.reduce(
    (total, [sign, term], i) => (i === 0 ? term : (sign > 0 ? add : sub)(total, term)),
    "",
  );

/**
 * The radix-p DFT of inputs x0…x(p−1) (locals `x{j}r`, `x{j}i`), forward
 * sign, as statements that leave output r in locals `y{r}r`, `y{r}i`. Odd
 * radices read cos(2πk/p) and sin(2πk/p), k = 1…(p−1)/2, from `cos{k}`, `sin{k}`.
 */
const butterfly = (p: number): Array<string> => {
  if (p === 2) {
    return parts.flatMap((part) => [
      set(`y0${part}`, add(x(0, part), x(1, part))),
      set(`y1${part}`, sub(x(0, part), x(1, part))),
    ]);
  }
  if (p === 4) {
    // s = x0 + x2, t = x0 − x2, u = x1 + x3, v = x1 − x3; y1 = t − iv, y3 = t + iv.
    return [
      ...parts.flatMap((part) => [
        set(`s${part}`, add(x(0, part), x(2, part))),
        set(`t${part}`, sub(x(0, part), x(2, part))),
        set(`u${part}`, add(x(1, part), x(3, part))),
        set(`v${part}`, sub(x(1, part), x(3, part))),
        set(`y0${part}`, add(get(`s${part}`), get(`u${part}`))),
        set(`y2${part}`, sub(get(`s${part}`), get(`u${part}`))),
      ]),
      set("y1r", add(get("tr"), get("vi"))),
      set("y1i", sub(get("ti"), get("vr"))),
      set("y3r", sub(get("tr"), get("vi"))),
      set("y3i", add(get("ti"), get("vr"))),
    ];
  }
  // Odd p by conjugate pairs: tⱼ = xⱼ + x₍ₚ₋ⱼ₎, dⱼ = xⱼ − x₍ₚ₋ⱼ₎;
  // y_r = P − iQ and y_(p−r) = P + iQ, P = x0 + Σ cos(2πjr/p) tⱼ, Q = Σ sin(2πjr/p) dⱼ.
  const h = (p - 1) / 2;
  const pairs = Array.from({ length: h }, (_, i) => i + 1);
  const out = pairs.flatMap((j) =>
    parts.flatMap((part) => [
      set(`t${j}${part}`, add(x(j, part), x(p - j, part))),
      set(`d${j}${part}`, sub(x(j, part), x(p - j, part))),
    ]),
  );
  for (const part of parts) {
    out.push(
      set(
        `y0${part}`,
        pairs.reduce((total, j) => add(total, get(`t${j}${part}`)), x(0, part)),
      ),
    );
  }
  for (const r of pairs) {
    // cos(2πk/p) = cos(2π(p−k)/p) and sin(2πk/p) = −sin(2π(p−k)/p).
    const k = (j: number) => (j * r) % p;
    const folded = (j: number) => Math.min(k(j), p - k(j));
    for (const part of parts) {
      out.push(
        set(
          `P${part}`,
          pairs.reduce(
            (total, j) => add(total, mul(get(`cos${folded(j)}`), get(`t${j}${part}`))),
            x(0, part),
          ),
        ),
        set(
          `Q${part}`,
          signedSum(
            pairs.map(
              (j) =>
                [k(j) <= h ? 1 : -1, mul(get(`sin${folded(j)}`), get(`d${j}${part}`))] as const,
            ),
          ),
        ),
      );
    }
    out.push(
      set(`y${r}r`, add(get("Pr"), get("Qi"))),
      set(`y${r}i`, sub(get("Pi"), get("Qr"))),
      set(`y${p - r}r`, sub(get("Pr"), get("Qi"))),
      set(`y${p - r}i`, add(get("Pi"), get("Qr"))),
    );
  }
  return out;
};

/** v128 locals a radix-p pass uses. */
const vectors = (p: number): Array<string> => {
  const h = (p - 1) >> 1;
  const each = (count: number, from: number, names: (j: number) => ReadonlyArray<string>) =>
    Array.from({ length: count }, (_, j) => names(j + from)).flat();
  const complex = (prefix: string) => (j: number) => [`${prefix}${j}r`, `${prefix}${j}i`];
  return [
    ...each(p, 0, complex("x")),
    ...each(p, 0, complex("y")),
    ...each(p - 1, 1, complex("w")),
    ...each(h, 1, (j) => [`t${j}r`, `t${j}i`, `d${j}r`, `d${j}i`, `cos${j}`, `sin${j}`]),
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

/**
 * The pass for radix p: x → y over m groups of stride s (all pointers in
 * bytes); `tw` holds, for r = 1…p−1, m cosines then m sines of −2πqr/(pm).
 * With s = 1 the lanes run over q and q + 1; otherwise over k and k + 1. An
 * odd count's last pair overlaps the one before, recomputing one output, so
 * every pass reads and writes only within its arrays and table.
 */
const pass = (p: number): string => {
  const h = (p - 1) >> 1;
  const rs = Array.from({ length: p - 1 }, (_, i) => i + 1);
  const twiddles = (op: string) =>
    rs.flatMap((r) =>
      parts.map((part, i) =>
        set(
          `w${r}${part}`,
          `(${op} (i32.add (local.get $t) (i32.mul (local.get $m8) ${i32(2 * (r - 1) + i)})))`,
        ),
      ),
    );
  const loads = Array.from({ length: p }, (_, j) => j).flatMap((j) =>
    parts.map((part) => {
      const offset =
        j === 0
          ? "(local.get $in)"
          : `(i32.add (local.get $in) (i32.mul (local.get $ms8) ${i32(j)}))`;
      return set(`x${j}${part}`, `(v128.load (i32.add (local.get $x${part}) ${offset}))`);
    }),
  );
  // Output r > 0 times its twiddle, into x{r} (free once the butterfly has run).
  const rotate = rs.flatMap((r) => {
    const y = (part: Part) => get(`y${r}${part}`);
    const w = (part: Part) => get(`w${r}${part}`);
    return [
      set(`x${r}r`, sub(mul(y("r"), w("r")), mul(y("i"), w("i")))),
      set(`x${r}i`, add(mul(y("r"), w("i")), mul(y("i"), w("r")))),
    ];
  });
  const result = (r: number, part: Part) => (r === 0 ? get(`y0${part}`) : x(r, part));
  const outputs = (store: (r: number, part: Part) => ReadonlyArray<string>) =>
    Array.from({ length: p }, (_, r) => r).flatMap((r) => parts.flatMap((part) => store(r, part)));
  const into = (part: Part, offset: Expr) => `(i32.add (local.get $y${part}) ${offset})`;
  // Narrow (s = 1): lane 0 to p·q + r, lane 1 to p·(q + 1) + r.
  const narrow = outputs((r, part) =>
    [0, 1].map(
      (lane) =>
        `(v128.store64_lane ${lane} ${into(part, `(i32.add (local.get $out) ${i32(8 * (lane * p + r))})`)} ${result(r, part)})`,
    ),
  );
  // Wide (s > 1): output r at out + r·s.
  const wide = outputs((r, part) => {
    const offset =
      r === 0
        ? "(local.get $out)"
        : `(i32.add (local.get $out) (i32.mul (local.get $s8) ${i32(r)}))`;
    return [`(v128.store ${into(part, offset)} ${result(r, part)})`];
  });
  const indent = (lines: ReadonlyArray<string>, depth: number) =>
    lines.map((line) => " ".repeat(depth) + line).join("\n");
  const constants = Array.from({ length: h }, (_, i) => i + 1).flatMap((k) => [
    set(`cos${k}`, `(f64x2.splat (f64.const ${Math.cos((2 * Math.PI * k) / p)}))`),
    set(`sin${k}`, `(f64x2.splat (f64.const ${Math.sin((2 * Math.PI * k) / p)}))`),
  ]);
  return `
  (func $pass${p} (export "pass${p}")
    (param $xr i32) (param $xi i32) (param $yr i32) (param $yi i32)
    (param $m i32) (param $s i32) (param $tw i32)
    (local $q i32) (local $at i32) (local $ms8 i32) (local $s8 i32) (local $m8 i32) (local $narrow i32)
    (local $k i32) (local $span i32) (local $in i32) (local $out i32) (local $t i32)
    ${vectors(p)
      .map((name) => `(local $${name} v128)`)
      .join(" ")}
${indent(constants, 4)}
    (local.set $ms8 (i32.shl (i32.mul (local.get $m) (local.get $s)) (i32.const 3)))
    (local.set $s8 (i32.shl (local.get $s) (i32.const 3)))
    (local.set $m8 (i32.shl (local.get $m) (i32.const 3)))
    (local.set $narrow (i32.eq (local.get $s) (i32.const 1)))
    ;; Bytes of k per group, at least one vector: a narrow pass runs one pair per q.
    (local.set $span (select (i32.const 16) (local.get $s8) (local.get $narrow)))
    (block $done (loop $next
      (br_if $done (i32.ge_u (local.get $q) (local.get $m)))
      ;; A narrow pass with odd m ends on q = m − 2, m − 1.
      (local.set $at
        (select
          (i32.sub (local.get $m) (i32.const 2))
          (local.get $q)
          (i32.and (local.get $narrow) (i32.ge_u (i32.add (local.get $q) (i32.const 1)) (local.get $m)))))
      (local.set $t (i32.add (local.get $tw) (i32.shl (local.get $at) (i32.const 3))))
      (if (local.get $narrow)
        (then
${indent(twiddles("v128.load"), 10)})
        (else
${indent(twiddles("v128.load64_splat"), 10)}))
      (local.set $k (i32.const 0))
      (block $kdone (loop $knext
        (br_if $kdone (i32.ge_u (local.get $k) (local.get $span)))
        ;; With odd s the last pair is k = s − 2, s − 1.
        (local.set $in
          (select
            (i32.sub (local.get $span) (i32.const 16))
            (local.get $k)
            (i32.gt_u (i32.add (local.get $k) (i32.const 16)) (local.get $span))))
        (local.set $out (i32.add (i32.mul (i32.mul (local.get $s8) (local.get $at)) ${i32(p)}) (local.get $in)))
        (local.set $in (i32.add (i32.mul (local.get $s8) (local.get $at)) (local.get $in)))
${indent(loads, 8)}
${indent(butterfly(p), 8)}
${indent(rotate, 8)}
        (if (local.get $narrow)
          (then
${indent(narrow, 12)})
          (else
${indent(wide, 12)}))
        (local.set $k (i32.add (local.get $k) (i32.const 16)))
        (br $knext)))
      (local.set $q (i32.add (local.get $q) (select (i32.const 2) (i32.const 1) (local.get $narrow))))
      (br $next))))`;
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
