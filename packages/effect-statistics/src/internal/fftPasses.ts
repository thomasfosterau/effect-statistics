/**
 * The butterfly passes of a Stockham autosort FFT, decimation in frequency.
 * A pass of radix p reads p strided runs of x (each length s, m apart) and
 * writes y[s·(p·q + r) + k] = (Σⱼ aⱼ W_p^(jr)) · W_(pm)^(qr). Radices 7, 11
 * and 13 unroll the same conjugate-pair scheme as 5.
 */

const C5_1 = Math.cos((2 * Math.PI) / 5);
const C5_2 = Math.cos((4 * Math.PI) / 5);
const S5_1 = Math.sin((2 * Math.PI) / 5);
const S5_2 = Math.sin((4 * Math.PI) / 5);
const S3 = Math.sin((2 * Math.PI) / 3);

export const radix2 = (
  xr: Float64Array,
  xi: Float64Array,
  yr: Float64Array,
  yi: Float64Array,
  half: number,
  stride: number,
  tw: Float64Array,
  off: number,
) => {
  for (let position = 0; position < half; position++) {
    const wr = tw[off + 2 * position]!;
    const wi = tw[off + 2 * position + 1]!;
    const i0 = stride * position;
    const i1 = stride * (position + half);
    const o0 = stride * 2 * position;
    const o1 = o0 + stride;
    for (let inner = 0; inner < stride; inner++) {
      const ar = xr[i0 + inner]!,
        ai = xi[i0 + inner]!,
        br = xr[i1 + inner]!,
        bi = xi[i1 + inner]!;
      yr[o0 + inner] = ar + br;
      yi[o0 + inner] = ai + bi;
      const dr = ar - br,
        di = ai - bi;
      yr[o1 + inner] = dr * wr - di * wi;
      yi[o1 + inner] = dr * wi + di * wr;
    }
  }
};

export const radix4 = (
  xr: Float64Array,
  xi: Float64Array,
  yr: Float64Array,
  yi: Float64Array,
  half: number,
  stride: number,
  tw: Float64Array,
  off: number,
) => {
  for (let position = 0; position < half; position++) {
    const sum = off + 6 * position;
    const w1r = tw[sum]!,
      w1i = tw[sum + 1]!,
      w2r = tw[sum + 2]!,
      w2i = tw[sum + 3]!,
      w3r = tw[sum + 4]!,
      w3i = tw[sum + 5]!;
    const i0 = stride * position,
      i1 = stride * (position + half),
      i2 = stride * (position + 2 * half),
      i3 = stride * (position + 3 * half);
    const o0 = stride * 4 * position,
      o1 = o0 + stride,
      o2 = o1 + stride,
      o3 = o2 + stride;
    for (let inner = 0; inner < stride; inner++) {
      const ar = xr[i0 + inner]!,
        ai = xi[i0 + inner]!;
      const br = xr[i1 + inner]!,
        bi = xi[i1 + inner]!;
      const cr = xr[i2 + inner]!,
        ci = xi[i2 + inner]!;
      const dr = xr[i3 + inner]!,
        di = xi[i3 + inner]!;
      const sr = ar + cr,
        si = ai + ci,
        tr = ar - cr,
        ti = ai - ci;
      const ur = br + dr,
        ui = bi + di,
        vr = br - dr,
        vi = bi - di;
      // b1 = t − i v, b3 = t + i v
      yr[o0 + inner] = sr + ur;
      yi[o0 + inner] = si + ui;
      const e1r = tr + vi,
        e1i = ti - vr;
      yr[o1 + inner] = e1r * w1r - e1i * w1i;
      yi[o1 + inner] = e1r * w1i + e1i * w1r;
      const e2r = sr - ur,
        e2i = si - ui;
      yr[o2 + inner] = e2r * w2r - e2i * w2i;
      yi[o2 + inner] = e2r * w2i + e2i * w2r;
      const e3r = tr - vi,
        e3i = ti + vr;
      yr[o3 + inner] = e3r * w3r - e3i * w3i;
      yi[o3 + inner] = e3r * w3i + e3i * w3r;
    }
  }
};

export const radix3 = (
  xr: Float64Array,
  xi: Float64Array,
  yr: Float64Array,
  yi: Float64Array,
  half: number,
  stride: number,
  tw: Float64Array,
  off: number,
) => {
  for (let position = 0; position < half; position++) {
    const sum = off + 4 * position;
    const w1r = tw[sum]!,
      w1i = tw[sum + 1]!,
      w2r = tw[sum + 2]!,
      w2i = tw[sum + 3]!;
    const i0 = stride * position,
      i1 = stride * (position + half),
      i2 = stride * (position + 2 * half);
    const o0 = stride * 3 * position,
      o1 = o0 + stride,
      o2 = o1 + stride;
    for (let inner = 0; inner < stride; inner++) {
      const ar = xr[i0 + inner]!,
        ai = xi[i0 + inner]!;
      const br = xr[i1 + inner]!,
        bi = xi[i1 + inner]!;
      const cr = xr[i2 + inner]!,
        ci = xi[i2 + inner]!;
      const tr = br + cr,
        ti = bi + ci;
      const dr = S3 * (br - cr),
        di = S3 * (bi - ci);
      yr[o0 + inner] = ar + tr;
      yi[o0 + inner] = ai + ti;
      const hr = ar - 0.5 * tr,
        hi = ai - 0.5 * ti;
      // b1 = h − i d, b2 = h + i d
      const e1r = hr + di,
        e1i = hi - dr;
      yr[o1 + inner] = e1r * w1r - e1i * w1i;
      yi[o1 + inner] = e1r * w1i + e1i * w1r;
      const e2r = hr - di,
        e2i = hi + dr;
      yr[o2 + inner] = e2r * w2r - e2i * w2i;
      yi[o2 + inner] = e2r * w2i + e2i * w2r;
    }
  }
};

export const radix5 = (
  xr: Float64Array,
  xi: Float64Array,
  yr: Float64Array,
  yi: Float64Array,
  half: number,
  stride: number,
  tw: Float64Array,
  off: number,
) => {
  for (let position = 0; position < half; position++) {
    const sum = off + 8 * position;
    const w1r = tw[sum]!,
      w1i = tw[sum + 1]!,
      w2r = tw[sum + 2]!,
      w2i = tw[sum + 3]!;
    const w3r = tw[sum + 4]!,
      w3i = tw[sum + 5]!,
      w4r = tw[sum + 6]!,
      w4i = tw[sum + 7]!;
    const i0 = stride * position,
      i1 = stride * (position + half),
      i2 = stride * (position + 2 * half),
      i3 = stride * (position + 3 * half),
      i4 = stride * (position + 4 * half);
    const o0 = stride * 5 * position,
      o1 = o0 + stride,
      o2 = o1 + stride,
      o3 = o2 + stride,
      o4 = o3 + stride;
    for (let inner = 0; inner < stride; inner++) {
      const ar = xr[i0 + inner]!,
        ai = xi[i0 + inner]!;
      const b1r = xr[i1 + inner]!,
        b1i = xi[i1 + inner]!;
      const b2r = xr[i2 + inner]!,
        b2i = xi[i2 + inner]!;
      const b3r = xr[i3 + inner]!,
        b3i = xi[i3 + inner]!;
      const b4r = xr[i4 + inner]!,
        b4i = xi[i4 + inner]!;
      const t1r = b1r + b4r,
        t1i = b1i + b4i,
        d1r = b1r - b4r,
        d1i = b1i - b4i;
      const t2r = b2r + b3r,
        t2i = b2i + b3i,
        d2r = b2r - b3r,
        d2i = b2i - b3i;
      yr[o0 + inner] = ar + t1r + t2r;
      yi[o0 + inner] = ai + t1i + t2i;
      const p1r = ar + C5_1 * t1r + C5_2 * t2r,
        p1i = ai + C5_1 * t1i + C5_2 * t2i;
      const p2r = ar + C5_2 * t1r + C5_1 * t2r,
        p2i = ai + C5_2 * t1i + C5_1 * t2i;
      const q1r = S5_1 * d1r + S5_2 * d2r,
        q1i = S5_1 * d1i + S5_2 * d2i;
      const q2r = S5_2 * d1r - S5_1 * d2r,
        q2i = S5_2 * d1i - S5_1 * d2i;
      // b1 = p1 − i q1, b4 = p1 + i q1, b2 = p2 − i q2, b3 = p2 + i q2
      let er = p1r + q1i,
        ei = p1i - q1r;
      yr[o1 + inner] = er * w1r - ei * w1i;
      yi[o1 + inner] = er * w1i + ei * w1r;
      er = p2r + q2i;
      ei = p2i - q2r;
      yr[o2 + inner] = er * w2r - ei * w2i;
      yi[o2 + inner] = er * w2i + ei * w2r;
      er = p2r - q2i;
      ei = p2i + q2r;
      yr[o3 + inner] = er * w3r - ei * w3i;
      yi[o3 + inner] = er * w3i + ei * w3r;
      er = p1r - q1i;
      ei = p1i + q1r;
      yr[o4 + inner] = er * w4r - ei * w4i;
      yi[o4 + inner] = er * w4i + ei * w4r;
    }
  }
};

const C7_1 = Math.cos((2 * Math.PI) / 7);
const S7_1 = Math.sin((2 * Math.PI) / 7);
const C7_2 = Math.cos((4 * Math.PI) / 7);
const S7_2 = Math.sin((4 * Math.PI) / 7);
const C7_3 = Math.cos((6 * Math.PI) / 7);
const S7_3 = Math.sin((6 * Math.PI) / 7);

export const radix7 = (
  xr: Float64Array,
  xi: Float64Array,
  yr: Float64Array,
  yi: Float64Array,
  half: number,
  stride: number,
  tw: Float64Array,
  off: number,
) => {
  for (let position = 0; position < half; position++) {
    const sum = off + 12 * position;
    const i0 = stride * position;
    const o0 = stride * 7 * position;
    for (let inner = 0; inner < stride; inner++) {
      const ar = xr[i0 + inner]!;
      const ai = xi[i0 + inner]!;
      const u1r = xr[i0 + 1 * half * stride + inner]!;
      const u1i = xi[i0 + 1 * half * stride + inner]!;
      const v1r = xr[i0 + 6 * half * stride + inner]!;
      const v1i = xi[i0 + 6 * half * stride + inner]!;
      const t1r = u1r + v1r;
      const t1i = u1i + v1i;
      const d1r = u1r - v1r;
      const d1i = u1i - v1i;
      const u2r = xr[i0 + 2 * half * stride + inner]!;
      const u2i = xi[i0 + 2 * half * stride + inner]!;
      const v2r = xr[i0 + 5 * half * stride + inner]!;
      const v2i = xi[i0 + 5 * half * stride + inner]!;
      const t2r = u2r + v2r;
      const t2i = u2i + v2i;
      const d2r = u2r - v2r;
      const d2i = u2i - v2i;
      const u3r = xr[i0 + 3 * half * stride + inner]!;
      const u3i = xi[i0 + 3 * half * stride + inner]!;
      const v3r = xr[i0 + 4 * half * stride + inner]!;
      const v3i = xi[i0 + 4 * half * stride + inner]!;
      const t3r = u3r + v3r;
      const t3i = u3i + v3i;
      const d3r = u3r - v3r;
      const d3i = u3i - v3i;
      yr[o0 + inner] = ar + t1r + t2r + t3r;
      yi[o0 + inner] = ai + t1i + t2i + t3i;
      const p1r = ar + C7_1 * t1r + C7_2 * t2r + C7_3 * t3r;
      const q1r = S7_1 * d1r + S7_2 * d2r + S7_3 * d3r;
      const p1i = ai + C7_1 * t1i + C7_2 * t2i + C7_3 * t3i;
      const q1i = S7_1 * d1i + S7_2 * d2i + S7_3 * d3i;
      {
        const er = p1r + q1i;
        const ei = p1i - q1r;
        const wr = tw[sum + 0]!;
        const wi = tw[sum + 1]!;
        yr[o0 + 1 * stride + inner] = er * wr - ei * wi;
        yi[o0 + 1 * stride + inner] = er * wi + ei * wr;
      }
      {
        const er = p1r - q1i;
        const ei = p1i + q1r;
        const wr = tw[sum + 10]!;
        const wi = tw[sum + 11]!;
        yr[o0 + 6 * stride + inner] = er * wr - ei * wi;
        yi[o0 + 6 * stride + inner] = er * wi + ei * wr;
      }
      const p2r = ar + C7_2 * t1r + C7_3 * t2r + C7_1 * t3r;
      const q2r = S7_2 * d1r - S7_3 * d2r - S7_1 * d3r;
      const p2i = ai + C7_2 * t1i + C7_3 * t2i + C7_1 * t3i;
      const q2i = S7_2 * d1i - S7_3 * d2i - S7_1 * d3i;
      {
        const er = p2r + q2i;
        const ei = p2i - q2r;
        const wr = tw[sum + 2]!;
        const wi = tw[sum + 3]!;
        yr[o0 + 2 * stride + inner] = er * wr - ei * wi;
        yi[o0 + 2 * stride + inner] = er * wi + ei * wr;
      }
      {
        const er = p2r - q2i;
        const ei = p2i + q2r;
        const wr = tw[sum + 8]!;
        const wi = tw[sum + 9]!;
        yr[o0 + 5 * stride + inner] = er * wr - ei * wi;
        yi[o0 + 5 * stride + inner] = er * wi + ei * wr;
      }
      const p3r = ar + C7_3 * t1r + C7_1 * t2r + C7_2 * t3r;
      const q3r = S7_3 * d1r - S7_1 * d2r + S7_2 * d3r;
      const p3i = ai + C7_3 * t1i + C7_1 * t2i + C7_2 * t3i;
      const q3i = S7_3 * d1i - S7_1 * d2i + S7_2 * d3i;
      {
        const er = p3r + q3i;
        const ei = p3i - q3r;
        const wr = tw[sum + 4]!;
        const wi = tw[sum + 5]!;
        yr[o0 + 3 * stride + inner] = er * wr - ei * wi;
        yi[o0 + 3 * stride + inner] = er * wi + ei * wr;
      }
      {
        const er = p3r - q3i;
        const ei = p3i + q3r;
        const wr = tw[sum + 6]!;
        const wi = tw[sum + 7]!;
        yr[o0 + 4 * stride + inner] = er * wr - ei * wi;
        yi[o0 + 4 * stride + inner] = er * wi + ei * wr;
      }
    }
  }
};

const C11_1 = Math.cos((2 * Math.PI) / 11);
const S11_1 = Math.sin((2 * Math.PI) / 11);
const C11_2 = Math.cos((4 * Math.PI) / 11);
const S11_2 = Math.sin((4 * Math.PI) / 11);
const C11_3 = Math.cos((6 * Math.PI) / 11);
const S11_3 = Math.sin((6 * Math.PI) / 11);
const C11_4 = Math.cos((8 * Math.PI) / 11);
const S11_4 = Math.sin((8 * Math.PI) / 11);
const C11_5 = Math.cos((10 * Math.PI) / 11);
const S11_5 = Math.sin((10 * Math.PI) / 11);

export const radix11 = (
  xr: Float64Array,
  xi: Float64Array,
  yr: Float64Array,
  yi: Float64Array,
  half: number,
  stride: number,
  tw: Float64Array,
  off: number,
) => {
  for (let position = 0; position < half; position++) {
    const sum = off + 20 * position;
    const i0 = stride * position;
    const o0 = stride * 11 * position;
    for (let inner = 0; inner < stride; inner++) {
      const ar = xr[i0 + inner]!;
      const ai = xi[i0 + inner]!;
      const u1r = xr[i0 + 1 * half * stride + inner]!;
      const u1i = xi[i0 + 1 * half * stride + inner]!;
      const v1r = xr[i0 + 10 * half * stride + inner]!;
      const v1i = xi[i0 + 10 * half * stride + inner]!;
      const t1r = u1r + v1r;
      const t1i = u1i + v1i;
      const d1r = u1r - v1r;
      const d1i = u1i - v1i;
      const u2r = xr[i0 + 2 * half * stride + inner]!;
      const u2i = xi[i0 + 2 * half * stride + inner]!;
      const v2r = xr[i0 + 9 * half * stride + inner]!;
      const v2i = xi[i0 + 9 * half * stride + inner]!;
      const t2r = u2r + v2r;
      const t2i = u2i + v2i;
      const d2r = u2r - v2r;
      const d2i = u2i - v2i;
      const u3r = xr[i0 + 3 * half * stride + inner]!;
      const u3i = xi[i0 + 3 * half * stride + inner]!;
      const v3r = xr[i0 + 8 * half * stride + inner]!;
      const v3i = xi[i0 + 8 * half * stride + inner]!;
      const t3r = u3r + v3r;
      const t3i = u3i + v3i;
      const d3r = u3r - v3r;
      const d3i = u3i - v3i;
      const u4r = xr[i0 + 4 * half * stride + inner]!;
      const u4i = xi[i0 + 4 * half * stride + inner]!;
      const v4r = xr[i0 + 7 * half * stride + inner]!;
      const v4i = xi[i0 + 7 * half * stride + inner]!;
      const t4r = u4r + v4r;
      const t4i = u4i + v4i;
      const d4r = u4r - v4r;
      const d4i = u4i - v4i;
      const u5r = xr[i0 + 5 * half * stride + inner]!;
      const u5i = xi[i0 + 5 * half * stride + inner]!;
      const v5r = xr[i0 + 6 * half * stride + inner]!;
      const v5i = xi[i0 + 6 * half * stride + inner]!;
      const t5r = u5r + v5r;
      const t5i = u5i + v5i;
      const d5r = u5r - v5r;
      const d5i = u5i - v5i;
      yr[o0 + inner] = ar + t1r + t2r + t3r + t4r + t5r;
      yi[o0 + inner] = ai + t1i + t2i + t3i + t4i + t5i;
      const p1r = ar + C11_1 * t1r + C11_2 * t2r + C11_3 * t3r + C11_4 * t4r + C11_5 * t5r;
      const q1r = S11_1 * d1r + S11_2 * d2r + S11_3 * d3r + S11_4 * d4r + S11_5 * d5r;
      const p1i = ai + C11_1 * t1i + C11_2 * t2i + C11_3 * t3i + C11_4 * t4i + C11_5 * t5i;
      const q1i = S11_1 * d1i + S11_2 * d2i + S11_3 * d3i + S11_4 * d4i + S11_5 * d5i;
      {
        const er = p1r + q1i;
        const ei = p1i - q1r;
        const wr = tw[sum + 0]!;
        const wi = tw[sum + 1]!;
        yr[o0 + 1 * stride + inner] = er * wr - ei * wi;
        yi[o0 + 1 * stride + inner] = er * wi + ei * wr;
      }
      {
        const er = p1r - q1i;
        const ei = p1i + q1r;
        const wr = tw[sum + 18]!;
        const wi = tw[sum + 19]!;
        yr[o0 + 10 * stride + inner] = er * wr - ei * wi;
        yi[o0 + 10 * stride + inner] = er * wi + ei * wr;
      }
      const p2r = ar + C11_2 * t1r + C11_4 * t2r + C11_5 * t3r + C11_3 * t4r + C11_1 * t5r;
      const q2r = S11_2 * d1r + S11_4 * d2r - S11_5 * d3r - S11_3 * d4r - S11_1 * d5r;
      const p2i = ai + C11_2 * t1i + C11_4 * t2i + C11_5 * t3i + C11_3 * t4i + C11_1 * t5i;
      const q2i = S11_2 * d1i + S11_4 * d2i - S11_5 * d3i - S11_3 * d4i - S11_1 * d5i;
      {
        const er = p2r + q2i;
        const ei = p2i - q2r;
        const wr = tw[sum + 2]!;
        const wi = tw[sum + 3]!;
        yr[o0 + 2 * stride + inner] = er * wr - ei * wi;
        yi[o0 + 2 * stride + inner] = er * wi + ei * wr;
      }
      {
        const er = p2r - q2i;
        const ei = p2i + q2r;
        const wr = tw[sum + 16]!;
        const wi = tw[sum + 17]!;
        yr[o0 + 9 * stride + inner] = er * wr - ei * wi;
        yi[o0 + 9 * stride + inner] = er * wi + ei * wr;
      }
      const p3r = ar + C11_3 * t1r + C11_5 * t2r + C11_2 * t3r + C11_1 * t4r + C11_4 * t5r;
      const q3r = S11_3 * d1r - S11_5 * d2r - S11_2 * d3r + S11_1 * d4r + S11_4 * d5r;
      const p3i = ai + C11_3 * t1i + C11_5 * t2i + C11_2 * t3i + C11_1 * t4i + C11_4 * t5i;
      const q3i = S11_3 * d1i - S11_5 * d2i - S11_2 * d3i + S11_1 * d4i + S11_4 * d5i;
      {
        const er = p3r + q3i;
        const ei = p3i - q3r;
        const wr = tw[sum + 4]!;
        const wi = tw[sum + 5]!;
        yr[o0 + 3 * stride + inner] = er * wr - ei * wi;
        yi[o0 + 3 * stride + inner] = er * wi + ei * wr;
      }
      {
        const er = p3r - q3i;
        const ei = p3i + q3r;
        const wr = tw[sum + 14]!;
        const wi = tw[sum + 15]!;
        yr[o0 + 8 * stride + inner] = er * wr - ei * wi;
        yi[o0 + 8 * stride + inner] = er * wi + ei * wr;
      }
      const p4r = ar + C11_4 * t1r + C11_3 * t2r + C11_1 * t3r + C11_5 * t4r + C11_2 * t5r;
      const q4r = S11_4 * d1r - S11_3 * d2r + S11_1 * d3r + S11_5 * d4r - S11_2 * d5r;
      const p4i = ai + C11_4 * t1i + C11_3 * t2i + C11_1 * t3i + C11_5 * t4i + C11_2 * t5i;
      const q4i = S11_4 * d1i - S11_3 * d2i + S11_1 * d3i + S11_5 * d4i - S11_2 * d5i;
      {
        const er = p4r + q4i;
        const ei = p4i - q4r;
        const wr = tw[sum + 6]!;
        const wi = tw[sum + 7]!;
        yr[o0 + 4 * stride + inner] = er * wr - ei * wi;
        yi[o0 + 4 * stride + inner] = er * wi + ei * wr;
      }
      {
        const er = p4r - q4i;
        const ei = p4i + q4r;
        const wr = tw[sum + 12]!;
        const wi = tw[sum + 13]!;
        yr[o0 + 7 * stride + inner] = er * wr - ei * wi;
        yi[o0 + 7 * stride + inner] = er * wi + ei * wr;
      }
      const p5r = ar + C11_5 * t1r + C11_1 * t2r + C11_4 * t3r + C11_2 * t4r + C11_3 * t5r;
      const q5r = S11_5 * d1r - S11_1 * d2r + S11_4 * d3r - S11_2 * d4r + S11_3 * d5r;
      const p5i = ai + C11_5 * t1i + C11_1 * t2i + C11_4 * t3i + C11_2 * t4i + C11_3 * t5i;
      const q5i = S11_5 * d1i - S11_1 * d2i + S11_4 * d3i - S11_2 * d4i + S11_3 * d5i;
      {
        const er = p5r + q5i;
        const ei = p5i - q5r;
        const wr = tw[sum + 8]!;
        const wi = tw[sum + 9]!;
        yr[o0 + 5 * stride + inner] = er * wr - ei * wi;
        yi[o0 + 5 * stride + inner] = er * wi + ei * wr;
      }
      {
        const er = p5r - q5i;
        const ei = p5i + q5r;
        const wr = tw[sum + 10]!;
        const wi = tw[sum + 11]!;
        yr[o0 + 6 * stride + inner] = er * wr - ei * wi;
        yi[o0 + 6 * stride + inner] = er * wi + ei * wr;
      }
    }
  }
};

const C13_1 = Math.cos((2 * Math.PI) / 13);
const S13_1 = Math.sin((2 * Math.PI) / 13);
const C13_2 = Math.cos((4 * Math.PI) / 13);
const S13_2 = Math.sin((4 * Math.PI) / 13);
const C13_3 = Math.cos((6 * Math.PI) / 13);
const S13_3 = Math.sin((6 * Math.PI) / 13);
const C13_4 = Math.cos((8 * Math.PI) / 13);
const S13_4 = Math.sin((8 * Math.PI) / 13);
const C13_5 = Math.cos((10 * Math.PI) / 13);
const S13_5 = Math.sin((10 * Math.PI) / 13);
const C13_6 = Math.cos((12 * Math.PI) / 13);
const S13_6 = Math.sin((12 * Math.PI) / 13);

export const radix13 = (
  xr: Float64Array,
  xi: Float64Array,
  yr: Float64Array,
  yi: Float64Array,
  half: number,
  stride: number,
  tw: Float64Array,
  off: number,
) => {
  for (let position = 0; position < half; position++) {
    const sum = off + 24 * position;
    const i0 = stride * position;
    const o0 = stride * 13 * position;
    for (let inner = 0; inner < stride; inner++) {
      const ar = xr[i0 + inner]!;
      const ai = xi[i0 + inner]!;
      const u1r = xr[i0 + 1 * half * stride + inner]!;
      const u1i = xi[i0 + 1 * half * stride + inner]!;
      const v1r = xr[i0 + 12 * half * stride + inner]!;
      const v1i = xi[i0 + 12 * half * stride + inner]!;
      const t1r = u1r + v1r;
      const t1i = u1i + v1i;
      const d1r = u1r - v1r;
      const d1i = u1i - v1i;
      const u2r = xr[i0 + 2 * half * stride + inner]!;
      const u2i = xi[i0 + 2 * half * stride + inner]!;
      const v2r = xr[i0 + 11 * half * stride + inner]!;
      const v2i = xi[i0 + 11 * half * stride + inner]!;
      const t2r = u2r + v2r;
      const t2i = u2i + v2i;
      const d2r = u2r - v2r;
      const d2i = u2i - v2i;
      const u3r = xr[i0 + 3 * half * stride + inner]!;
      const u3i = xi[i0 + 3 * half * stride + inner]!;
      const v3r = xr[i0 + 10 * half * stride + inner]!;
      const v3i = xi[i0 + 10 * half * stride + inner]!;
      const t3r = u3r + v3r;
      const t3i = u3i + v3i;
      const d3r = u3r - v3r;
      const d3i = u3i - v3i;
      const u4r = xr[i0 + 4 * half * stride + inner]!;
      const u4i = xi[i0 + 4 * half * stride + inner]!;
      const v4r = xr[i0 + 9 * half * stride + inner]!;
      const v4i = xi[i0 + 9 * half * stride + inner]!;
      const t4r = u4r + v4r;
      const t4i = u4i + v4i;
      const d4r = u4r - v4r;
      const d4i = u4i - v4i;
      const u5r = xr[i0 + 5 * half * stride + inner]!;
      const u5i = xi[i0 + 5 * half * stride + inner]!;
      const v5r = xr[i0 + 8 * half * stride + inner]!;
      const v5i = xi[i0 + 8 * half * stride + inner]!;
      const t5r = u5r + v5r;
      const t5i = u5i + v5i;
      const d5r = u5r - v5r;
      const d5i = u5i - v5i;
      const u6r = xr[i0 + 6 * half * stride + inner]!;
      const u6i = xi[i0 + 6 * half * stride + inner]!;
      const v6r = xr[i0 + 7 * half * stride + inner]!;
      const v6i = xi[i0 + 7 * half * stride + inner]!;
      const t6r = u6r + v6r;
      const t6i = u6i + v6i;
      const d6r = u6r - v6r;
      const d6i = u6i - v6i;
      yr[o0 + inner] = ar + t1r + t2r + t3r + t4r + t5r + t6r;
      yi[o0 + inner] = ai + t1i + t2i + t3i + t4i + t5i + t6i;
      const p1r =
        ar + C13_1 * t1r + C13_2 * t2r + C13_3 * t3r + C13_4 * t4r + C13_5 * t5r + C13_6 * t6r;
      const q1r = S13_1 * d1r + S13_2 * d2r + S13_3 * d3r + S13_4 * d4r + S13_5 * d5r + S13_6 * d6r;
      const p1i =
        ai + C13_1 * t1i + C13_2 * t2i + C13_3 * t3i + C13_4 * t4i + C13_5 * t5i + C13_6 * t6i;
      const q1i = S13_1 * d1i + S13_2 * d2i + S13_3 * d3i + S13_4 * d4i + S13_5 * d5i + S13_6 * d6i;
      {
        const er = p1r + q1i;
        const ei = p1i - q1r;
        const wr = tw[sum + 0]!;
        const wi = tw[sum + 1]!;
        yr[o0 + 1 * stride + inner] = er * wr - ei * wi;
        yi[o0 + 1 * stride + inner] = er * wi + ei * wr;
      }
      {
        const er = p1r - q1i;
        const ei = p1i + q1r;
        const wr = tw[sum + 22]!;
        const wi = tw[sum + 23]!;
        yr[o0 + 12 * stride + inner] = er * wr - ei * wi;
        yi[o0 + 12 * stride + inner] = er * wi + ei * wr;
      }
      const p2r =
        ar + C13_2 * t1r + C13_4 * t2r + C13_6 * t3r + C13_5 * t4r + C13_3 * t5r + C13_1 * t6r;
      const q2r = S13_2 * d1r + S13_4 * d2r + S13_6 * d3r - S13_5 * d4r - S13_3 * d5r - S13_1 * d6r;
      const p2i =
        ai + C13_2 * t1i + C13_4 * t2i + C13_6 * t3i + C13_5 * t4i + C13_3 * t5i + C13_1 * t6i;
      const q2i = S13_2 * d1i + S13_4 * d2i + S13_6 * d3i - S13_5 * d4i - S13_3 * d5i - S13_1 * d6i;
      {
        const er = p2r + q2i;
        const ei = p2i - q2r;
        const wr = tw[sum + 2]!;
        const wi = tw[sum + 3]!;
        yr[o0 + 2 * stride + inner] = er * wr - ei * wi;
        yi[o0 + 2 * stride + inner] = er * wi + ei * wr;
      }
      {
        const er = p2r - q2i;
        const ei = p2i + q2r;
        const wr = tw[sum + 20]!;
        const wi = tw[sum + 21]!;
        yr[o0 + 11 * stride + inner] = er * wr - ei * wi;
        yi[o0 + 11 * stride + inner] = er * wi + ei * wr;
      }
      const p3r =
        ar + C13_3 * t1r + C13_6 * t2r + C13_4 * t3r + C13_1 * t4r + C13_2 * t5r + C13_5 * t6r;
      const q3r = S13_3 * d1r + S13_6 * d2r - S13_4 * d3r - S13_1 * d4r + S13_2 * d5r + S13_5 * d6r;
      const p3i =
        ai + C13_3 * t1i + C13_6 * t2i + C13_4 * t3i + C13_1 * t4i + C13_2 * t5i + C13_5 * t6i;
      const q3i = S13_3 * d1i + S13_6 * d2i - S13_4 * d3i - S13_1 * d4i + S13_2 * d5i + S13_5 * d6i;
      {
        const er = p3r + q3i;
        const ei = p3i - q3r;
        const wr = tw[sum + 4]!;
        const wi = tw[sum + 5]!;
        yr[o0 + 3 * stride + inner] = er * wr - ei * wi;
        yi[o0 + 3 * stride + inner] = er * wi + ei * wr;
      }
      {
        const er = p3r - q3i;
        const ei = p3i + q3r;
        const wr = tw[sum + 18]!;
        const wi = tw[sum + 19]!;
        yr[o0 + 10 * stride + inner] = er * wr - ei * wi;
        yi[o0 + 10 * stride + inner] = er * wi + ei * wr;
      }
      const p4r =
        ar + C13_4 * t1r + C13_5 * t2r + C13_1 * t3r + C13_3 * t4r + C13_6 * t5r + C13_2 * t6r;
      const q4r = S13_4 * d1r - S13_5 * d2r - S13_1 * d3r + S13_3 * d4r - S13_6 * d5r - S13_2 * d6r;
      const p4i =
        ai + C13_4 * t1i + C13_5 * t2i + C13_1 * t3i + C13_3 * t4i + C13_6 * t5i + C13_2 * t6i;
      const q4i = S13_4 * d1i - S13_5 * d2i - S13_1 * d3i + S13_3 * d4i - S13_6 * d5i - S13_2 * d6i;
      {
        const er = p4r + q4i;
        const ei = p4i - q4r;
        const wr = tw[sum + 6]!;
        const wi = tw[sum + 7]!;
        yr[o0 + 4 * stride + inner] = er * wr - ei * wi;
        yi[o0 + 4 * stride + inner] = er * wi + ei * wr;
      }
      {
        const er = p4r - q4i;
        const ei = p4i + q4r;
        const wr = tw[sum + 16]!;
        const wi = tw[sum + 17]!;
        yr[o0 + 9 * stride + inner] = er * wr - ei * wi;
        yi[o0 + 9 * stride + inner] = er * wi + ei * wr;
      }
      const p5r =
        ar + C13_5 * t1r + C13_3 * t2r + C13_2 * t3r + C13_6 * t4r + C13_1 * t5r + C13_4 * t6r;
      const q5r = S13_5 * d1r - S13_3 * d2r + S13_2 * d3r - S13_6 * d4r - S13_1 * d5r + S13_4 * d6r;
      const p5i =
        ai + C13_5 * t1i + C13_3 * t2i + C13_2 * t3i + C13_6 * t4i + C13_1 * t5i + C13_4 * t6i;
      const q5i = S13_5 * d1i - S13_3 * d2i + S13_2 * d3i - S13_6 * d4i - S13_1 * d5i + S13_4 * d6i;
      {
        const er = p5r + q5i;
        const ei = p5i - q5r;
        const wr = tw[sum + 8]!;
        const wi = tw[sum + 9]!;
        yr[o0 + 5 * stride + inner] = er * wr - ei * wi;
        yi[o0 + 5 * stride + inner] = er * wi + ei * wr;
      }
      {
        const er = p5r - q5i;
        const ei = p5i + q5r;
        const wr = tw[sum + 14]!;
        const wi = tw[sum + 15]!;
        yr[o0 + 8 * stride + inner] = er * wr - ei * wi;
        yi[o0 + 8 * stride + inner] = er * wi + ei * wr;
      }
      const p6r =
        ar + C13_6 * t1r + C13_1 * t2r + C13_5 * t3r + C13_2 * t4r + C13_4 * t5r + C13_3 * t6r;
      const q6r = S13_6 * d1r - S13_1 * d2r + S13_5 * d3r - S13_2 * d4r + S13_4 * d5r - S13_3 * d6r;
      const p6i =
        ai + C13_6 * t1i + C13_1 * t2i + C13_5 * t3i + C13_2 * t4i + C13_4 * t5i + C13_3 * t6i;
      const q6i = S13_6 * d1i - S13_1 * d2i + S13_5 * d3i - S13_2 * d4i + S13_4 * d5i - S13_3 * d6i;
      {
        const er = p6r + q6i;
        const ei = p6i - q6r;
        const wr = tw[sum + 10]!;
        const wi = tw[sum + 11]!;
        yr[o0 + 6 * stride + inner] = er * wr - ei * wi;
        yi[o0 + 6 * stride + inner] = er * wi + ei * wr;
      }
      {
        const er = p6r - q6i;
        const ei = p6i + q6r;
        const wr = tw[sum + 12]!;
        const wi = tw[sum + 13]!;
        yr[o0 + 7 * stride + inner] = er * wr - ei * wi;
        yi[o0 + 7 * stride + inner] = er * wi + ei * wr;
      }
    }
  }
};

const sqrt12 = Math.SQRT1_2;
export const radix8 = (
  xr: Float64Array,
  xi: Float64Array,
  yr: Float64Array,
  yi: Float64Array,
  half: number,
  stride: number,
  tw: Float64Array,
  off: number,
) => {
  for (let position = 0; position < half; position++) {
    const sum = off + 14 * position;
    const i0 = stride * position;
    const ms = half * stride;
    const o0 = stride * 8 * position;
    for (let inner = 0; inner < stride; inner++) {
      const row = i0 + inner;
      const a0r = xr[row]!,
        a0i = xi[row]!;
      const a1r = xr[row + ms]!,
        a1i = xi[row + ms]!;
      const a2r = xr[row + 2 * ms]!,
        a2i = xi[row + 2 * ms]!;
      const a3r = xr[row + 3 * ms]!,
        a3i = xi[row + 3 * ms]!;
      const a4r = xr[row + 4 * ms]!,
        a4i = xi[row + 4 * ms]!;
      const a5r = xr[row + 5 * ms]!,
        a5i = xi[row + 5 * ms]!;
      const a6r = xr[row + 6 * ms]!,
        a6i = xi[row + 6 * ms]!;
      const a7r = xr[row + 7 * ms]!,
        a7i = xi[row + 7 * ms]!;
      // E = DFT4(a0, a2, a4, a6)
      let sr = a0r + a4r,
        si = a0i + a4i,
        tr = a0r - a4r,
        ti = a0i - a4i;
      let ur = a2r + a6r,
        ui = a2i + a6i,
        vr = a2r - a6r,
        vi = a2i - a6i;
      const e0r = sr + ur,
        e0i = si + ui,
        e2r = sr - ur,
        e2i = si - ui;
      const e1r = tr + vi,
        e1i = ti - vr,
        e3r = tr - vi,
        e3i = ti + vr;
      // O = DFT4(a1, a3, a5, a7)
      sr = a1r + a5r;
      si = a1i + a5i;
      tr = a1r - a5r;
      ti = a1i - a5i;
      ur = a3r + a7r;
      ui = a3i + a7i;
      vr = a3r - a7r;
      vi = a3i - a7i;
      const f0r = sr + ur,
        f0i = si + ui,
        f2r = sr - ur,
        f2i = si - ui;
      const g1r = tr + vi,
        g1i = ti - vr,
        g3r = tr - vi,
        g3i = ti + vr;
      // W8¹ O1 = (1 − i)/√2 O1, W8² O2 = −i O2, W8³ O3 = −(1 + i)/√2 O3
      const f1r = sqrt12 * (g1r + g1i),
        f1i = sqrt12 * (g1i - g1r);
      const f2xr = f2i,
        f2xi = -f2r;
      const f3r = sqrt12 * (g3i - g3r),
        f3i = -sqrt12 * (g3r + g3i);
      yr[o0 + inner] = e0r + f0r;
      yi[o0 + inner] = e0i + f0i;
      {
        const er = e1r + f1r;
        const ei = e1i + f1i;
        const wr = tw[sum + 0]!;
        const wi = tw[sum + 1]!;
        yr[o0 + 1 * stride + inner] = er * wr - ei * wi;
        yi[o0 + 1 * stride + inner] = er * wi + ei * wr;
      }
      {
        const er = e2r + f2xr;
        const ei = e2i + f2xi;
        const wr = tw[sum + 2]!;
        const wi = tw[sum + 3]!;
        yr[o0 + 2 * stride + inner] = er * wr - ei * wi;
        yi[o0 + 2 * stride + inner] = er * wi + ei * wr;
      }
      {
        const er = e3r + f3r;
        const ei = e3i + f3i;
        const wr = tw[sum + 4]!;
        const wi = tw[sum + 5]!;
        yr[o0 + 3 * stride + inner] = er * wr - ei * wi;
        yi[o0 + 3 * stride + inner] = er * wi + ei * wr;
      }
      {
        const er = e0r - f0r;
        const ei = e0i - f0i;
        const wr = tw[sum + 6]!;
        const wi = tw[sum + 7]!;
        yr[o0 + 4 * stride + inner] = er * wr - ei * wi;
        yi[o0 + 4 * stride + inner] = er * wi + ei * wr;
      }
      {
        const er = e1r - f1r;
        const ei = e1i - f1i;
        const wr = tw[sum + 8]!;
        const wi = tw[sum + 9]!;
        yr[o0 + 5 * stride + inner] = er * wr - ei * wi;
        yi[o0 + 5 * stride + inner] = er * wi + ei * wr;
      }
      {
        const er = e2r - f2xr;
        const ei = e2i - f2xi;
        const wr = tw[sum + 10]!;
        const wi = tw[sum + 11]!;
        yr[o0 + 6 * stride + inner] = er * wr - ei * wi;
        yi[o0 + 6 * stride + inner] = er * wi + ei * wr;
      }
      {
        const er = e3r - f3r;
        const ei = e3i - f3i;
        const wr = tw[sum + 12]!;
        const wi = tw[sum + 13]!;
        yr[o0 + 7 * stride + inner] = er * wr - ei * wi;
        yi[o0 + 7 * stride + inner] = er * wi + ei * wr;
      }
    }
  }
};

/**
 * Any odd radix p, through conjugate pairs. `roots` holds cos and sin of
 * 2πjr/p for r, j in 1..(p − 1)/2, row by row; `matrix` is scratch of 4p.
 */
export const radixN = (
  xr: Float64Array,
  xi: Float64Array,
  yr: Float64Array,
  yi: Float64Array,
  half: number,
  stride: number,
  tw: Float64Array,
  off: number,
  radix: number,
  roots: Float64Array,
  matrix: Float64Array,
) => {
  const shifted = (radix - 1) >> 1;
  const ms = half * stride;
  for (let position = 0; position < half; position++) {
    const sum = off + 2 * (radix - 1) * position;
    for (let inner = 0; inner < stride; inner++) {
      const at = stride * position + inner;
      const offset = stride * radix * position + inner;
      const a0r = xr[at]!;
      const a0i = xi[at]!;
      let sumr = a0r;
      let sumi = a0i;
      // a[4j..4j+3] = (xⱼ + x₍ₚ₋ⱼ₎, xⱼ − x₍ₚ₋ⱼ₎).
      for (
        let column = 1, index = at + ms, variance = at + (radix - 1) * ms;
        column <= shifted;
        column++, index += ms, variance -= ms
      ) {
        const tr = xr[index]! + xr[variance]!;
        const ti = xi[index]! + xi[variance]!;
        matrix[4 * column] = tr;
        matrix[4 * column + 1] = ti;
        matrix[4 * column + 2] = xr[index]! - xr[variance]!;
        matrix[4 * column + 3] = xi[index]! - xi[variance]!;
        sumr += tr;
        sumi += ti;
      }
      yr[offset] = sumr;
      yi[offset] = sumi;
      // Rows r and r + 1 together share each pair's loads; an odd h leaves row h, done twice.
      for (let row = 1; row <= shifted; row += 2) {
        const r2 = Math.min(row + 1, shifted);
        let pr = a0r;
        let pi = a0i;
        let qr = 0;
        let qi = 0;
        let pr2 = a0r;
        let pi2 = a0i;
        let qr2 = 0;
        let qi2 = 0;
        for (
          let column = 1, product = 2 * (row - 1) * shifted, depth = 2 * (r2 - 1) * shifted;
          column <= shifted;
          column++, product += 2, depth += 2
        ) {
          const tr = matrix[4 * column]!;
          const ti = matrix[4 * column + 1]!;
          const dr = matrix[4 * column + 2]!;
          const di = matrix[4 * column + 3]!;
          pr += roots[product]! * tr;
          pi += roots[product]! * ti;
          qr += roots[product + 1]! * dr;
          qi += roots[product + 1]! * di;
          pr2 += roots[depth]! * tr;
          pi2 += roots[depth]! * ti;
          qr2 += roots[depth + 1]! * dr;
          qi2 += roots[depth + 1]! * di;
        }
        emit(yr, yi, offset, stride, radix, row, pr, pi, qr, qi, tw, sum);
        emit(yr, yi, offset, stride, radix, r2, pr2, pi2, qr2, qi2, tw, sum);
      }
    }
  }
};

/** Outputs r = P − iQ and p − r = P + iQ of a generic pass, each twiddled. */
const emit = (
  yr: Float64Array,
  yi: Float64Array,
  offset: number,
  stride: number,
  radix: number,
  realPart: number,
  pr: number,
  pi: number,
  qr: number,
  qi: number,
  tw: Float64Array,
  statistic: number,
) => {
  const sum = statistic + 2 * (realPart - 1);
  const zScore = statistic + 2 * (radix - realPart - 1);
  const er = pr + qi;
  const ei = pi - qr;
  yr[offset + stride * realPart] = er * tw[sum]! - ei * tw[sum + 1]!;
  yi[offset + stride * realPart] = er * tw[sum + 1]! + ei * tw[sum]!;
  const fr = pr - qi;
  const fi = pi + qr;
  yr[offset + stride * (radix - realPart)] = fr * tw[zScore]! - fi * tw[zScore + 1]!;
  yi[offset + stride * (radix - realPart)] = fr * tw[zScore + 1]! + fi * tw[zScore]!;
};

/** The radix-4 pass with m = 1, the last one, whose twiddles are all 1. */
export const radix4Last = (
  xr: Float64Array,
  xi: Float64Array,
  yr: Float64Array,
  yi: Float64Array,
  stride: number,
) => {
  for (let inner = 0; inner < stride; inner++) {
    const ar = xr[inner]!;
    const ai = xi[inner]!;
    const br = xr[stride + inner]!;
    const bi = xi[stride + inner]!;
    const cr = xr[2 * stride + inner]!;
    const ci = xi[2 * stride + inner]!;
    const dr = xr[3 * stride + inner]!;
    const di = xi[3 * stride + inner]!;
    const sr = ar + cr;
    const si = ai + ci;
    const tr = ar - cr;
    const ti = ai - ci;
    const ur = br + dr;
    const ui = bi + di;
    const vr = br - dr;
    const vi = bi - di;
    yr[inner] = sr + ur;
    yi[inner] = si + ui;
    yr[stride + inner] = tr + vi;
    yi[stride + inner] = ti - vr;
    yr[2 * stride + inner] = sr - ur;
    yi[2 * stride + inner] = si - ui;
    yr[3 * stride + inner] = tr - vi;
    yi[3 * stride + inner] = ti + vr;
  }
};

/** The radix-8 pass with s = 1, the first one. */
export const radix8First = (
  xr: Float64Array,
  xi: Float64Array,
  yr: Float64Array,
  yi: Float64Array,
  half: number,
  tw: Float64Array,
  off: number,
) => {
  const stride = 1;
  for (let position = 0; position < half; position++) {
    const sum = off + 14 * position;
    const i0 = stride * position;
    const ms = half * stride;
    const o0 = stride * 8 * position;
    for (let inner = 0; inner < stride; inner++) {
      const row = i0 + inner;
      const a0r = xr[row]!,
        a0i = xi[row]!;
      const a1r = xr[row + ms]!,
        a1i = xi[row + ms]!;
      const a2r = xr[row + 2 * ms]!,
        a2i = xi[row + 2 * ms]!;
      const a3r = xr[row + 3 * ms]!,
        a3i = xi[row + 3 * ms]!;
      const a4r = xr[row + 4 * ms]!,
        a4i = xi[row + 4 * ms]!;
      const a5r = xr[row + 5 * ms]!,
        a5i = xi[row + 5 * ms]!;
      const a6r = xr[row + 6 * ms]!,
        a6i = xi[row + 6 * ms]!;
      const a7r = xr[row + 7 * ms]!,
        a7i = xi[row + 7 * ms]!;
      // E = DFT4(a0, a2, a4, a6)
      let sr = a0r + a4r,
        si = a0i + a4i,
        tr = a0r - a4r,
        ti = a0i - a4i;
      let ur = a2r + a6r,
        ui = a2i + a6i,
        vr = a2r - a6r,
        vi = a2i - a6i;
      const e0r = sr + ur,
        e0i = si + ui,
        e2r = sr - ur,
        e2i = si - ui;
      const e1r = tr + vi,
        e1i = ti - vr,
        e3r = tr - vi,
        e3i = ti + vr;
      // O = DFT4(a1, a3, a5, a7)
      sr = a1r + a5r;
      si = a1i + a5i;
      tr = a1r - a5r;
      ti = a1i - a5i;
      ur = a3r + a7r;
      ui = a3i + a7i;
      vr = a3r - a7r;
      vi = a3i - a7i;
      const f0r = sr + ur,
        f0i = si + ui,
        f2r = sr - ur,
        f2i = si - ui;
      const g1r = tr + vi,
        g1i = ti - vr,
        g3r = tr - vi,
        g3i = ti + vr;
      // W8¹ O1 = (1 − i)/√2 O1, W8² O2 = −i O2, W8³ O3 = −(1 + i)/√2 O3
      const f1r = sqrt12 * (g1r + g1i),
        f1i = sqrt12 * (g1i - g1r);
      const f2xr = f2i,
        f2xi = -f2r;
      const f3r = sqrt12 * (g3i - g3r),
        f3i = -sqrt12 * (g3r + g3i);
      yr[o0 + inner] = e0r + f0r;
      yi[o0 + inner] = e0i + f0i;
      {
        const er = e1r + f1r;
        const ei = e1i + f1i;
        const wr = tw[sum + 0]!;
        const wi = tw[sum + 1]!;
        yr[o0 + 1 * stride + inner] = er * wr - ei * wi;
        yi[o0 + 1 * stride + inner] = er * wi + ei * wr;
      }
      {
        const er = e2r + f2xr;
        const ei = e2i + f2xi;
        const wr = tw[sum + 2]!;
        const wi = tw[sum + 3]!;
        yr[o0 + 2 * stride + inner] = er * wr - ei * wi;
        yi[o0 + 2 * stride + inner] = er * wi + ei * wr;
      }
      {
        const er = e3r + f3r;
        const ei = e3i + f3i;
        const wr = tw[sum + 4]!;
        const wi = tw[sum + 5]!;
        yr[o0 + 3 * stride + inner] = er * wr - ei * wi;
        yi[o0 + 3 * stride + inner] = er * wi + ei * wr;
      }
      {
        const er = e0r - f0r;
        const ei = e0i - f0i;
        const wr = tw[sum + 6]!;
        const wi = tw[sum + 7]!;
        yr[o0 + 4 * stride + inner] = er * wr - ei * wi;
        yi[o0 + 4 * stride + inner] = er * wi + ei * wr;
      }
      {
        const er = e1r - f1r;
        const ei = e1i - f1i;
        const wr = tw[sum + 8]!;
        const wi = tw[sum + 9]!;
        yr[o0 + 5 * stride + inner] = er * wr - ei * wi;
        yi[o0 + 5 * stride + inner] = er * wi + ei * wr;
      }
      {
        const er = e2r - f2xr;
        const ei = e2i - f2xi;
        const wr = tw[sum + 10]!;
        const wi = tw[sum + 11]!;
        yr[o0 + 6 * stride + inner] = er * wr - ei * wi;
        yi[o0 + 6 * stride + inner] = er * wi + ei * wr;
      }
      {
        const er = e3r - f3r;
        const ei = e3i - f3i;
        const wr = tw[sum + 12]!;
        const wi = tw[sum + 13]!;
        yr[o0 + 7 * stride + inner] = er * wr - ei * wi;
        yi[o0 + 7 * stride + inner] = er * wi + ei * wr;
      }
    }
  }
};
