// Where matmul_f16.comp reads columns c and c + 1 (c even) of row t of an
// input that is n columns wide: tiles of 16 rows by 16 columns.
uint tile(uint t, uint c, uint n) { return ((t / 16 * (n / 16) + c / 16) * 256 + (t & 15) * 16 + (c & 15)) / 2; }
