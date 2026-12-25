// How the weights of one lane of a matrix for the matrix cores are unpacked.
// Include it after the constant TYPE.
// Weight types.  A super-block is 16 rows by 256 columns, in 16-byte words:
// first HEAD words of scales, then the low 4 bits of every weight, then the
// bits above (`interleave_wide` in weights.rs).  Q2 only has bits above.
const uint Q4K = 0, Q5K = 1, Q6K = 2, IQ4XS = 3, Q8 = 4, Q2 = 5, F16_ = 6;
const uint HEAD = TYPE == Q6K ? 18 : TYPE == IQ4XS || TYPE == Q2 ? 8 : TYPE == F16_ ? 0 : 16;
const uint UNIT = TYPE == Q4K ? 144 : TYPE == Q5K ? 176 : TYPE == Q6K ? 210 : TYPE == IQ4XS ? 136 : TYPE == Q2 ? 72 : TYPE == F16_ ? 512 : 272;

// The scales of this lane's row, as they are in the file.
// Global on purpose: handed to scale_of as an argument, the driver makes a
// kernel for 64 rows that takes 3 times as long (`magic probe` shows it).
uvec4 h;
uint d;

// Scale and offset of the 16 weights in columns 16 * c16.
f16vec2 scale_of(uint c16) {
    const uint block = c16 / 2, sh = (block & 3) * 8;
    vec2 s = vec2(0.0);
    if (TYPE == Q6K) {
        s.x = unpackHalf2x16(d).x * float(bitfieldExtract(int(h[c16 / 4]), int(c16 % 4 * 8), 8));
    } else if (TYPE == Q8) {
        s.x = unpackHalf2x16(h[block / 2])[block % 2];
    } else if (TYPE == Q2) {
        s.x = unpackHalf2x16(h[c16 / 8])[c16 / 4 % 2];
    } else if (TYPE == IQ4XS) {
        const uint ls = ((h.y >> (block * 4)) & 15u) | (((h.x >> (16 + block * 2)) & 3u) << 4);
        s.x = unpackHalf2x16(h.x).x * (float(ls) - 32.0);
    } else {
        uint sc, mn;
        if (block < 4) {
            sc = (h.x >> sh) & 63u;
            mn = (h.y >> sh) & 63u;
        } else {
            sc = ((h.z >> sh) & 15u) | ((h.x >> (sh + 2)) & 48u);
            mn = ((h.z >> (sh + 4)) & 15u) | ((h.y >> (sh + 2)) & 48u);
        }
        const vec2 f = unpackHalf2x16(h.w);
        s = vec2(f.x * float(sc), -f.y * float(mn));
    }
    return f16vec2(s);
}

// The 16 values IQ4 weights stand for, two at once and without a table: a curve
// that stays within 0.44 of each of them, then rounded to whole numbers by going
// up to 1536, where f16 has no fractions.  All of it has to be `precise`, or the
// driver leaves the rounding out.
f16vec2 codebook(uint n) {
    // 0x5800 is 128, whose last bits count in eighths
    precise const f16vec2 x = unpackFloat2x16(n | 0x58005800u) - 129.0hf;
    precise f16vec2 v = fma(f16vec2(6.484375hf), x, f16vec2(42.0hf));
    v = fma(v, x, f16vec2(-1.07421875hf));
    v = fma(v, x, f16vec2(91.5hf));
    v = fma(v, x, f16vec2(1.4326171875hf));
    v = v + 1536.0hf;
    v = v - 1536.0hf;
    return v;
}

// Bits of weight pair e of 4 (two at once, 16 bits apart) to numbers.
f16vec2 pair_of(uint low, uvec4 more, uint q, uint k, uint e) {
    uint n = TYPE == Q2 ? 0 : (low >> (e * 4)) & 0x000f000fu;
    if (TYPE == Q5K) n |= ((more[q] >> (k * 4 + e)) & 0x00010001u) << 4;
    if (TYPE == Q6K) n |= ((more[(q & 1) * 2 + k / 2] >> ((k & 1) * 8 + e * 2)) & 0x00030003u) << 4;
    if (TYPE == Q2) n = (more[(q & 1) * 2 + k / 2] >> ((k & 1) * 8 + e * 2)) & 0x00030003u;
    // 0x6400 is 1024, whose last bits count in ones
    f16vec2 v;
    if (TYPE == IQ4XS) v = codebook(n);
    else v = unpackFloat2x16(n | 0x64006400u) - f16vec2(TYPE == Q6K ? 1056.0 : TYPE == Q2 ? 1025.0 : 1024.0);
    return v;
}
