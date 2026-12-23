// Which positions attn_cm.comp adds up for a row and which are left to
// attn.comp.  This depends on the row's own position only, never on how much
// of the text is committed, so guessing cannot change a result.
const uint FINE = 64;    // MAX_ROWS: a row's last FINE positions may be guesses
const uint SEG = 2048;   // positions per workgroup of attn_cm.comp
const uint LEAST = 1024; // fewer than this are not worth the extra step

// [x, y) goes to the matrix cores; empty if x == y.  `seen` positions in all,
// those before `from` are out of the window.
uvec2 far_part(uint seen, uint window) {
    const uint from = window != 0 && seen > window ? seen - window : 0;
    const uint a = (from + FINE - 1) / FINE * FINE;
    const uint b = seen > FINE ? (seen - FINE) / FINE * FINE : 0;
    return b >= a + LEAST ? uvec2(a, b) : uvec2(0);
}
