// Which positions far_sum.comp adds up for a row and which are left to
// attn.comp.  This depends on the row's own position only, never on how much
// of the text is committed, so guessing cannot change a result.
const uint FINE = 64;    // MAX_ROWS: a row's last FINE positions may be guesses
const uint SEG = 8192;   // positions per workgroup of far_sum.comp
// Fewer than this are not worth the extra steps: they cost a pass of one row
// 4 us per layer, 7% of the speed of a small model.
const uint LEAST = 512;

// [x, y) goes to the matrix cores; empty if x == y.  `seen` positions in all,
// those before `from` are out of the window.
uvec2 far_part(uint seen, uint window) {
    const uint from = window != 0 && seen > window ? seen - window : 0;
    const uint a = (from + FINE - 1) / FINE * FINE;
    const uint b = seen > FINE ? (seen - FINE) / FINE * FINE : 0;
    return b >= a + LEAST ? uvec2(a, b) : uvec2(0);
}

// The part of SEG positions with the first one that any row of a pass sees.
uint first_seg(uint past, uint window) {
    return window != 0 && past + 1 > window ? (past + 1 - window + FINE - 1) / FINE * FINE / SEG : 0;
}
