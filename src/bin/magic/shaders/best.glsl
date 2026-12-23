// The largest values of a row, one after the other; equal values come in the
// order of their index.  Every lane scans its own stretch once and keeps its
// few best, because reading the stretch again for every value takes longest.
// Include it after a push constant `p` with x, n.
const uint KEEP = 4;
#define NONE vec2(-3.4e38, uintBitsToFloat(0xffffffffu))
shared vec2 top[WAVES_N]; // best of each subgroup: value, index
vec2 kept[KEEP];
uint left; // how many of `kept` are still in, best first

bool before(vec2 a, vec2 b) { return a.x > b.x || a.x == b.x && floatBitsToUint(a.y) < floatBitsToUint(b.y); }

void keep(vec2 v) {
    if (!before(v, kept[KEEP - 1])) return;
    kept[KEEP - 1] = v;
    [[unroll]] for (uint i = KEEP - 1; i > 0; i--) if (before(kept[i], kept[i - 1])) { const vec2 w = kept[i]; kept[i] = kept[i - 1]; kept[i - 1] = w; }
}

// The best ones of this lane that come after `last`.
void scan(uint at, uint me, bool all, vec2 last) {
    [[unroll]] for (uint i = 0; i < KEEP; i++) kept[i] = NONE;
    uint i = me;
    for (; i + 7 * LANES_ALL < p.n; i += 8 * LANES_ALL) { // eight loads in flight
        vec2 v[8];
        [[unroll]] for (uint j = 0; j < 8; j++) v[j] = vec2(p.x.v[at + i + j * LANES_ALL], uintBitsToFloat(i + j * LANES_ALL));
        [[unroll]] for (uint j = 0; j < 8; j++) if (all || before(last, v[j])) keep(v[j]);
    }
    for (; i < p.n; i += LANES_ALL) { const vec2 v = vec2(p.x.v[at + i], uintBitsToFloat(i)); if (all || before(last, v)) keep(v); }
    left = KEEP;
}

// The best value that is still in; it is out afterwards.
vec2 take(uint at, uint me) {
    const vec2 m = kept[KEEP - left];
    const float a = subgroupMax(m.x);
    const uint id = subgroupMin(m.x == a ? floatBitsToUint(m.y) : 0xffffffffu);
    if (gl_SubgroupInvocationID == 0) top[gl_SubgroupID] = vec2(a, uintBitsToFloat(id));
    barrier();
    vec2 b = top[0];
    [[unroll]] for (uint i = 1; i < WAVES_N; i++) if (before(top[i], b)) b = top[i];
    if (floatBitsToUint(b.y) == floatBitsToUint(m.y) && floatBitsToUint(m.y) != 0xffffffffu && --left == 0) scan(at, me, false, m);
    barrier();
    return b;
}
