// y[t][r] = W[r] . x[t] for int8 weights and int8 activations, 64 weight rows
// per workgroup (one per lane) and NT activation rows at a time.  Block sums
// are exact int32, so a row's result does not depend on NT or on which rows
// share the pass.  That is what makes tree checking lossless.
layout(constant_id = 0) const uint NT = 1;
layout(constant_id = 1) const uint MODE = 0; // 0 write, 1 add to y, 2 pick best row

layout(push_constant, scalar) uniform P {
    U32 w; F16 ws; U32 xq; F32x2 xs; RwF32 y; Best best; Pass ps;
    uint nb; uint rows; uint stride; uint groups;
} p;

// each subgroup sums its own stretch of columns
shared float part[WAVES_N * 64 * NT];

#include "noise.glsl"

void main() {
    const uint lane = gl_SubgroupInvocationID;
    const uint g = gl_WorkGroupID.y;
    const uint t0 = gl_WorkGroupID.x * NT;
    precise float acc[NT];
    [[unroll]] for (uint j = 0; j < NT; j++) acc[j] = 0.0;
    const uint wave = gl_SubgroupID;
    const uint units = p.nb / UNIT; // columns are split between subgroups in whole units
    const uint per = (units + WAVES_N - 1) / WAVES_N;
    const uint last = min(units, (wave + 1) * per);
    for (uint u = wave * per; u < last; u++) {
#ifdef Q4K
        // Super-block of 256 weights as in the file: 12 bytes of 6-bit scales
        // and offsets, two f16 factors, then 4-bit weights.  Word i of lane r
        // sits at [i * 64 + r].
        const uint at = (g * units + u) * 36 * 64 + lane;
        const uint h0 = p.w.v[at], h1 = p.w.v[at + 64], h2 = p.w.v[at + 128];
        const vec2 f = unpackHalf2x16(p.w.v[at + 192]);
        const uint sc[2] = uint[2](h0 & 0x3f3f3f3fu, (h2 & 0x0f0f0f0fu) | ((h0 >> 2) & 0x30303030u));
        const uint mn[2] = uint[2](h1 & 0x3f3f3f3fu, ((h2 >> 4) & 0x0f0f0f0fu) | ((h1 >> 2) & 0x30303030u));
        [[unroll]] for (uint q = 0; q < 4; q++) { // 64 weights: low nibbles, then high nibbles
            uint wv[8];
            [[unroll]] for (uint k = 0; k < 8; k++) wv[k] = p.w.v[at + (4 + q * 8 + k) * 64];
            const uint sh = (q & 1) * 16;
            const float s0 = f.x * float((sc[q >> 1] >> sh) & 63u), s1 = f.x * float((sc[q >> 1] >> (sh + 8)) & 63u);
            const float m0 = f.y * float((mn[q >> 1] >> sh) & 63u), m1 = f.y * float((mn[q >> 1] >> (sh + 8)) & 63u);
            [[unroll]] for (uint j = 0; j < NT; j++) {
                const uint xb = (t0 + j) * p.nb + u * 8 + q * 2;
                int d0 = 0, d1 = 0;
                [[unroll]] for (uint k = 0; k < 8; k++) {
                    d0 += dotPacked4x8EXT(int(wv[k] & 0x0f0f0f0fu), int(p.xq.v[xb * 8 + k]));
                    d1 += dotPacked4x8EXT(int((wv[k] >> 4) & 0x0f0f0f0fu), int(p.xq.v[xb * 8 + 8 + k]));
                }
                const vec2 a0 = p.xs.v[xb], a1 = p.xs.v[xb + 1];
                acc[j] = fma(float(d0) * a0.x, s0, acc[j]);
                acc[j] = fma(-a0.y, m0, acc[j]);
                acc[j] = fma(float(d1) * a1.x, s1, acc[j]);
                acc[j] = fma(-a1.y, m1, acc[j]);
            }
        }
#else
        const uint wbase = (g * p.nb + u) * 512 + lane;
        uint wv[8];
        [[unroll]] for (uint k = 0; k < 8; k++) wv[k] = p.w.v[wbase + k * 64];
        const float ws = float(p.ws.v[(g * p.nb + u) * 64 + lane]);
        [[unroll]] for (uint j = 0; j < NT; j++) {
            const uint xb = (t0 + j) * p.nb + u;
            int d = 0;
            [[unroll]] for (uint k = 0; k < 8; k++) d += dotPacked4x8EXT(int(wv[k]), int(p.xq.v[xb * 8 + k]));
            const float sc = ws * p.xs.v[xb].x;
            acc[j] = fma(float(d), sc, acc[j]);
        }
#endif
    }
    if (WAVES_N > 1) {
        [[unroll]] for (uint j = 0; j < NT; j++) part[(wave * NT + j) * 64 + lane] = acc[j];
        barrier();
        if (wave != 0) return;
        [[unroll]] for (uint j = 0; j < NT; j++)
            [[unroll]] for (uint w = 1; w < WAVES_N; w++) acc[j] += part[(w * NT + j) * 64 + lane];
    }
    const uint r = g * 64 + lane;
    if (MODE == 2) {
        [[unroll]] for (uint j = 0; j < NT; j++) {
            const uint t = t0 + j;
            float v = noisy(p.ps, acc[j], t, r);
            if (r >= p.rows) v = -3.4e38;
            const float m = subgroupMax(v);
            const uint id = subgroupMin(v == m ? r : 0xffffffffu);
            if (subgroupElect()) p.best.v[t * p.groups + g] = vec2(m, uintBitsToFloat(id));
        }
    } else if (r < p.rows) {
        [[unroll]] for (uint j = 0; j < NT; j++) {
            const uint o = (t0 + j) * p.stride + r;
            if (MODE == 1) p.y.v[o] += acc[j]; else p.y.v[o] = acc[j];
        }
    }
}
