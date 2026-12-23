uint hash(uint a, uint b, uint c) {
    uint h = a * 0x9E3779B1u ^ b * 0x85EBCA77u ^ c * 0xC2B2AE3Du;
    h ^= h >> 15; h *= 0x2C1B3C6Du; h ^= h >> 12; h *= 0x297A2D39u; h ^= h >> 15;
    return h;
}

// Gumbel trick: arg max of (logit/T + noise) is an exact draw from
// softmax(logit/T), and the noise depends only on the position, so checking a
// guess gives the same token as plain decoding would.
float scaled(Pass ps, float v) {
    v *= ps.logit_scale;
    return ps.logit_cap > 0.0 ? ps.logit_cap * tanh(v / ps.logit_cap) : v;
}
float noisy(Pass ps, float v, uint t, uint r) {
    if (ps.inv_temp <= 0.0) return v;
    // 23 bits: with 24, the largest value rounds up to 1 and its noise is infinite
    const float u = (float(hash(ps.seed, ps.pos[t], r) >> 9) + 0.5) / 8388608.0;
    return fma(scaled(ps, v), ps.inv_temp, -log(-log(u)));
}
