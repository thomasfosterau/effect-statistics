// Generates src/internal/wasm/fft.wat, the FFT's Stockham passes in
// WebAssembly SIMD, from one butterfly description per radix: `vp run wasm`.
import { readFileSync, writeFileSync } from "node:fs";
import { radices } from "../../src/internal/fftWasm.ts";

const target = new URL("../../src/internal/wasm/fft.wat", import.meta.url);

type Expr = string;
type Part = "r" | "i";

const parts = ["r", "i"] as const;
const get = (name: string): Expr => `(local.get $${name})`;
const add = (left: Expr, right: Expr): Expr => `(f64x2.add ${left} ${right})`;
const sub = (left: Expr, right: Expr): Expr => `(f64x2.sub ${left} ${right})`;
const mul = (left: Expr, right: Expr): Expr => `(f64x2.mul ${left} ${right})`;
const set = (name: string, value: Expr): string => `(local.set $${name} ${value})`;
const i32 = (size: number): Expr => `(i32.const ${size})`;
const callback = (column: number, part: Part): Expr => get(`x${column}${part}`);

/** Terms with signs, summed; the first must be positive. */
const signedSum = (terms: ReadonlyArray<readonly [1 | -1, Expr]>): Expr =>
  terms.reduce(
    (total, [sign, term], index) => (index === 0 ? term : (sign > 0 ? add : sub)(total, term)),
    "",
  );

/**
 * The radix-p DFT of inputs x0…x(p−1) (locals `x{j}r`, `x{j}i`), forward
 * sign, as statements that leave output r in locals `y{r}r`, `y{r}i`. Odd
 * radices read cos(2πk/p) and sin(2πk/p), k = 1…(p−1)/2, from `cos{k}`, `sin{k}`.
 */
const butterfly = (radix: number): Array<string> => {
  if (radix === 2) {
    return parts.flatMap((part) => [
      set(`y0${part}`, add(callback(0, part), callback(1, part))),
      set(`y1${part}`, sub(callback(0, part), callback(1, part))),
    ]);
  }
  if (radix === 4) {
    // s = x0 + x2, t = x0 − x2, u = x1 + x3, v = x1 − x3; y1 = t − iv, y3 = t + iv.
    return [
      ...parts.flatMap((part) => [
        set(`s${part}`, add(callback(0, part), callback(2, part))),
        set(`t${part}`, sub(callback(0, part), callback(2, part))),
        set(`u${part}`, add(callback(1, part), callback(3, part))),
        set(`v${part}`, sub(callback(1, part), callback(3, part))),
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
  const quotient = (radix - 1) / 2;
  const pairs = Array.from({ length: quotient }, (_, row) => row + 1);
  const out = pairs.flatMap((pair) =>
    parts.flatMap((part) => [
      set(`t${pair}${part}`, add(callback(pair, part), callback(radix - pair, part))),
      set(`d${pair}${part}`, sub(callback(pair, part), callback(radix - pair, part))),
    ]),
  );
  for (const part of parts) {
    out.push(
      set(
        `y0${part}`,
        pairs.reduce((total, pair) => add(total, get(`t${pair}${part}`)), callback(0, part)),
      ),
    );
  }
  for (const pair of pairs) {
    // cos(2πk/p) = cos(2π(p−k)/p) and sin(2πk/p) = −sin(2π(p−k)/p).
    const resume = (column: number) => (column * pair) % radix;
    const folded = (column: number) => Math.min(resume(column), radix - resume(column));
    for (const part of parts) {
      out.push(
        set(
          `P${part}`,
          pairs.reduce(
            (total, column) =>
              add(total, mul(get(`cos${folded(column)}`), get(`t${column}${part}`))),
            callback(0, part),
          ),
        ),
        set(
          `Q${part}`,
          signedSum(
            pairs.map(
              (column) =>
                [
                  resume(column) <= quotient ? 1 : -1,
                  mul(get(`sin${folded(column)}`), get(`d${column}${part}`)),
                ] as const,
            ),
          ),
        ),
      );
    }
    out.push(
      set(`y${pair}r`, add(get("Pr"), get("Qi"))),
      set(`y${pair}i`, sub(get("Pi"), get("Qr"))),
      set(`y${radix - pair}r`, sub(get("Pr"), get("Qi"))),
      set(`y${radix - pair}i`, add(get("Pi"), get("Qr"))),
    );
  }
  return out;
};

/** v128 locals a radix-p pass uses. */
const vectors = (radix: number): Array<string> => {
  const shifted = (radix - 1) >> 1;
  const each = (count: number, from: number, names: (j: number) => ReadonlyArray<string>) =>
    Array.from({ length: count }, (_, innerIndex) => names(innerIndex + from)).flat();
  const complex = (prefix: string) => (column: number) => [
    `${prefix}${column}r`,
    `${prefix}${column}i`,
  ];
  return [
    ...each(radix, 0, complex("x")),
    ...each(radix, 0, complex("y")),
    ...each(radix - 1, 1, complex("w")),
    ...each(shifted, 1, (column) => [
      `t${column}r`,
      `t${column}i`,
      `d${column}r`,
      `d${column}i`,
      `cos${column}`,
      `sin${column}`,
    ]),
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
const pass = (radix: number): string => {
  const shifted = (radix - 1) >> 1;
  const rs = Array.from({ length: radix - 1 }, (_, row) => row + 1);
  const twiddles = (op: string) =>
    rs.flatMap((realPart) =>
      parts.map((part, index) =>
        set(
          `w${realPart}${part}`,
          `(${op} (i32.add (local.get $t) (i32.mul (local.get $m8) ${i32(2 * (realPart - 1) + index)})))`,
        ),
      ),
    );
  const loads = Array.from({ length: radix }, (_, innerIndex) => innerIndex).flatMap((column) =>
    parts.map((part) => {
      const offset =
        column === 0
          ? "(local.get $in)"
          : `(i32.add (local.get $in) (i32.mul (local.get $ms8) ${i32(column)}))`;
      return set(`x${column}${part}`, `(v128.load (i32.add (local.get $x${part}) ${offset}))`);
    }),
  );
  // Output r > 0 times its twiddle, into x{r} (free once the butterfly has run).
  const rotate = rs.flatMap((realPart) => {
    const firstCallback = (part: Part) => get(`y${realPart}${part}`);
    const secondCallback = (part: Part) => get(`w${realPart}${part}`);
    return [
      set(
        `x${realPart}r`,
        sub(
          mul(firstCallback("r"), secondCallback("r")),
          mul(firstCallback("i"), secondCallback("i")),
        ),
      ),
      set(
        `x${realPart}i`,
        add(
          mul(firstCallback("r"), secondCallback("i")),
          mul(firstCallback("i"), secondCallback("r")),
        ),
      ),
    ];
  });
  const result = (realPart: number, part: Part) =>
    realPart === 0 ? get(`y0${part}`) : callback(realPart, part);
  const outputs = (store: (r: number, part: Part) => ReadonlyArray<string>) =>
    Array.from({ length: radix }, (_, index) => index).flatMap((realPart) =>
      parts.flatMap((part) => store(realPart, part)),
    );
  const into = (part: Part, offset: Expr) => `(i32.add (local.get $y${part}) ${offset})`;
  // Narrow (s = 1): lane 0 to p·q + r, lane 1 to p·(q + 1) + r.
  const narrow = outputs((realPart, part) =>
    [0, 1].map(
      (lane) =>
        `(v128.store64_lane ${lane} ${into(part, `(i32.add (local.get $out) ${i32(8 * (lane * radix + realPart))})`)} ${result(realPart, part)})`,
    ),
  );
  // Wide (s > 1): output r at out + r·s.
  const wide = outputs((realPart, part) => {
    const offset =
      realPart === 0
        ? "(local.get $out)"
        : `(i32.add (local.get $out) (i32.mul (local.get $s8) ${i32(realPart)}))`;
    return [`(v128.store ${into(part, offset)} ${result(realPart, part)})`];
  });
  const indent = (lines: ReadonlyArray<string>, depth: number) =>
    lines.map((line) => " ".repeat(depth) + line).join("\n");
  const constants = Array.from({ length: shifted }, (_, row) => row + 1).flatMap((frequency) => [
    set(
      `cos${frequency}`,
      `(f64x2.splat (f64.const ${Math.cos((2 * Math.PI * frequency) / radix)}))`,
    ),
    set(
      `sin${frequency}`,
      `(f64x2.splat (f64.const ${Math.sin((2 * Math.PI * frequency) / radix)}))`,
    ),
  ]);
  return `
  (func $pass${radix} (export "pass${radix}")
    (param $xr i32) (param $xi i32) (param $yr i32) (param $yi i32)
    (param $m i32) (param $s i32) (param $tw i32)
    (local $q i32) (local $at i32) (local $ms8 i32) (local $s8 i32) (local $m8 i32)
    (local $k i32) (local $in i32) (local $out i32) (local $t i32)
    ${vectors(radix)
      .map((name) => `(local $${name} v128)`)
      .join(" ")}
${indent(constants, 4)}
    (local.set $ms8 (i32.shl (i32.mul (local.get $m) (local.get $s)) (i32.const 3)))
    (local.set $s8 (i32.shl (local.get $s) (i32.const 3)))
    (local.set $m8 (i32.shl (local.get $m) (i32.const 3)))
    (if (i32.eq (local.get $s) (i32.const 1))
      (then
        ;; Lanes over q, q + 1; with odd m the last pair is m − 2, m − 1.
        (block $done (loop $next
          (br_if $done (i32.ge_u (local.get $q) (local.get $m)))
          (local.set $at
            (select
              (i32.sub (local.get $m) (i32.const 2))
              (local.get $q)
              (i32.ge_u (i32.add (local.get $q) (i32.const 1)) (local.get $m))))
          (local.set $in (i32.shl (local.get $at) (i32.const 3)))
          (local.set $out (i32.mul (local.get $in) ${i32(radix)}))
          (local.set $t (i32.add (local.get $tw) (local.get $in)))
${indent(twiddles("v128.load"), 10)}
${indent(loads, 10)}
${indent(butterfly(radix), 10)}
${indent(rotate, 10)}
${indent(narrow, 10)}
          (local.set $q (i32.add (local.get $q) (i32.const 2)))
          (br $next))))
      (else
        ;; Lanes over k, k + 1; with odd s the last pair is s − 2, s − 1.
        (block $done (loop $next
          (br_if $done (i32.ge_u (local.get $q) (local.get $m)))
          (local.set $t (i32.add (local.get $tw) (i32.shl (local.get $q) (i32.const 3))))
${indent(twiddles("v128.load64_splat"), 10)}
          (local.set $k (i32.const 0))
          (block $kdone (loop $knext
            (br_if $kdone (i32.ge_u (local.get $k) (local.get $s8)))
            (local.set $in
              (select
                (i32.sub (local.get $s8) (i32.const 16))
                (local.get $k)
                (i32.gt_u (i32.add (local.get $k) (i32.const 16)) (local.get $s8))))
            (local.set $out (i32.add (i32.mul (i32.mul (local.get $s8) (local.get $q)) ${i32(radix)}) (local.get $in)))
            (local.set $in (i32.add (i32.mul (local.get $s8) (local.get $q)) (local.get $in)))
${indent(loads, 12)}
${indent(butterfly(radix), 12)}
${indent(rotate, 12)}
${indent(wide, 12)}
            (local.set $k (i32.add (local.get $k) (i32.const 16)))
            (br $knext)))
          (local.set $q (i32.add (local.get $q) (i32.const 1)))
          (br $next))))))`;
};

const lanes = (from: number, count: number) =>
  Array.from({ length: count }, (_, row) => from + row);
/** Lane 0 of a and lane 0 of b, or lane 1 of each with `high`. */
const pick = (left: Expr, right: Expr, high: boolean): Expr =>
  `(i8x16.shuffle ${[...lanes(high ? 8 : 0, 8), ...lanes(high ? 24 : 16, 8)].join(" ")} ${left} ${right})`;
/** The two lanes of v, swapped. */
const swap = (value: Expr): Expr =>
  `(i8x16.shuffle ${[...lanes(8, 8), ...lanes(0, 8)].join(" ")} ${value} ${value})`;
const load = (base: string, offset: Expr): Expr =>
  `(v128.load (i32.add (local.get $${base}) ${offset}))`;
const store = (base: string, offset: Expr, value: Expr): string =>
  `(v128.store (i32.add (local.get $${base}) ${offset}) ${value})`;
const output = "(local.get $o)";
const twice = "(i32.shl (local.get $o) (i32.const 1))";
/** The byte offset of index h − k − 1, for o = 8k. */
const mirror = "(i32.sub (i32.sub (local.get $h8) (i32.const 8)) (local.get $o))";

/** A loop over o = 8k, k = 0, 2, 4, … < h. */
const overPairs = (body: ReadonlyArray<string>): string =>
  [
    "(local.set $h8 (i32.shl (local.get $h) (i32.const 3)))",
    "(block $done (loop $next",
    "  (br_if $done (i32.ge_u (local.get $o) (local.get $h8)))",
    ...body.map((line) => `  ${line}`),
    "  (local.set $o (i32.add (local.get $o) (i32.const 16)))",
    "  (br $next)))",
  ]
    .map((line) => `    ${line}`)
    .join("\n");

const v128s = (names: ReadonlyArray<string>) =>
  names.map((name) => `(local $${name} v128)`).join(" ");

/**
 * The real transforms' packing, each over pairs of indices: a real signal of
 * length 2h is a complex one of length h, its even samples the real parts and
 * its odd ones the imaginary.
 */
const packing = `
  ;; x (interleaved, 2h) → re, im (h each).
  (func $deinterleave (export "deinterleave")
    (param $x i32) (param $re i32) (param $im i32) (param $h i32)
    (local $o i32) (local $h8 i32) ${v128s(["a", "b"])}
${overPairs([
  set("a", load("x", twice)),
  set("b", load("x", `(i32.add ${twice} (i32.const 16))`)),
  store("re", output, pick(get("a"), get("b"), false)),
  store("im", output, pick(get("a"), get("b"), true)),
])})

  ;; X_k = E + wᵏ O for k < h, E = (Z_k + conj Z_(h−k))/2, O = (Z_k − conj Z_(h−k))/2i; Z_h = Z_0.
  (func $realPost (export "realPost")
    (param $zr i32) (param $zi i32) (param $wr i32) (param $wi i32) (param $xr i32) (param $xi i32) (param $h i32)
    (local $o i32) (local $h8 i32) ${v128s(["half", "pr", "pi", "qr", "qi", "er", "ei", "or", "oi", "wR", "wI"])}
    (f64.store (i32.add (local.get $zr) (i32.shl (local.get $h) (i32.const 3))) (f64.load (local.get $zr)))
    (f64.store (i32.add (local.get $zi) (i32.shl (local.get $h) (i32.const 3))) (f64.load (local.get $zi)))
    (local.set $half (f64x2.splat (f64.const 0.5)))
${overPairs([
  set("pr", load("zr", output)),
  set("pi", load("zi", output)),
  set("qr", swap(load("zr", mirror))),
  set("qi", swap(load("zi", mirror))),
  set("er", mul(get("half"), add(get("pr"), get("qr")))),
  set("ei", mul(get("half"), sub(get("pi"), get("qi")))),
  set("or", mul(get("half"), add(get("pi"), get("qi")))),
  set("oi", mul(get("half"), sub(get("qr"), get("pr")))),
  set("wR", load("wr", output)),
  set("wI", load("wi", output)),
  store("xr", output, add(get("er"), sub(mul(get("wR"), get("or")), mul(get("wI"), get("oi"))))),
  store("xi", output, add(get("ei"), add(mul(get("wR"), get("oi")), mul(get("wI"), get("or"))))),
])})

  ;; Z_k = E + iO for k < h (twice the packed spectrum), E = X_k + conj X_(h−k), O = (X_k − conj X_(h−k)) conj wᵏ.
  (func $realPre (export "realPre")
    (param $xr i32) (param $xi i32) (param $wr i32) (param $wi i32) (param $zr i32) (param $zi i32) (param $h i32)
    (local $o i32) (local $h8 i32) ${v128s(["pr", "pi", "qr", "qi", "dr", "di", "wR", "wI"])}
${overPairs([
  set("pr", load("xr", output)),
  set("pi", load("xi", output)),
  set("qr", swap(load("xr", mirror))),
  set("qi", swap(load("xi", mirror))),
  set("dr", sub(get("pr"), get("qr"))),
  set("di", add(get("pi"), get("qi"))),
  set("wR", load("wr", output)),
  set("wI", load("wi", output)),
  store(
    "zr",
    output,
    sub(add(get("pr"), get("qr")), sub(mul(get("di"), get("wR")), mul(get("dr"), get("wI")))),
  ),
  store(
    "zi",
    output,
    add(sub(get("pi"), get("qi")), add(mul(get("dr"), get("wR")), mul(get("di"), get("wI")))),
  ),
])})

  ;; x (n doubles) times by, in place.
  (func $scale (export "scale") (param $x i32) (param $n i32) (param $by f64)
    (local $o i32) (local $end i32) (local $scale v128)
    (local.set $scale (f64x2.splat (local.get $by)))
    (local.set $end (i32.shl (i32.and (local.get $n) (i32.const -2)) (i32.const 3)))
    (block $done (loop $next
      (br_if $done (i32.ge_u (local.get $o) (local.get $end)))
      ${store("x", output, mul(load("x", output), get("scale")))}
      (local.set $o (i32.add (local.get $o) (i32.const 16)))
      (br $next)))
    (if (i32.and (local.get $n) (i32.const 1))
      (then
        (f64.store (i32.add (local.get $x) (local.get $end))
          (f64.mul (f64.load (i32.add (local.get $x) (local.get $end))) (local.get $by))))))

  ;; re, im (h each) → out (interleaved, 2h), times by.
  (func $interleave (export "interleave")
    (param $re i32) (param $im i32) (param $out i32) (param $h i32) (param $by f64)
    (local $o i32) (local $h8 i32) ${v128s(["a", "b", "scale"])}
    (local.set $scale (f64x2.splat (local.get $by)))
${overPairs([
  set("a", load("re", output)),
  set("b", load("im", output)),
  store("out", twice, mul(pick(get("a"), get("b"), false), get("scale"))),
  store(
    "out",
    `(i32.add ${twice} (i32.const 16))`,
    mul(pick(get("a"), get("b"), true), get("scale")),
  ),
])})`;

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
${packing}
)
`;

/** The generated file as committed. */
export const committed = (): string => readFileSync(target, "utf8");

if (import.meta.url === `file://${process.argv[1]}`) {
  writeFileSync(target, render());
}
