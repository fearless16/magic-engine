// The K best experts of row t and their shares.  Include it after the
// constants K and PARTS and a `p` with `y`, `n`, `stride` and a plan.
void choice(uint t) {
    const uint lane = gl_SubgroupInvocationID;
    float v[PARTS];
    [[unroll]] for (uint i = 0; i < PARTS; i++) v[i] = lane + i * 64 < p.n ? p.y.v[t * p.stride + lane + i * 64] : -3.4e38;
    float top[K];
    precise float sum = 0.0;
    [[unroll]] for (uint k = 0; k < K; k++) {
        float m = v[0];
        [[unroll]] for (uint i = 1; i < PARTS; i++) m = max(m, v[i]);
        m = subgroupMax(m);
        uint mine = 0xffffffffu;
        [[unroll]] for (int i = int(PARTS) - 1; i >= 0; i--) if (v[i] == m) mine = lane + i * 64;
        // a score that is not a number equals nothing; its row is lost, but an
        // id past the end would count for the row of another
        const uint best = subgroupMin(mine);
        const uint id = best < p.n ? best : k;
        if (id % 64 == lane) v[id / 64] = -3.4e38;
        if (lane == 0) p.plan.id[t * K + k] = id;
        top[k] = m;
    }
    const float most = top[0];
    [[unroll]] for (uint k = 0; k < K; k++) { top[k] = exp(top[k] - most); sum += top[k]; }
    if (lane < K) p.plan.share[t * K + lane] = top[lane] / sum;
    if (lane == 0) p.plan.common_[t] = 1.0 / (1.0 + exp(-p.y.v[t * p.stride + p.n]));
}
