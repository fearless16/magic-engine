// Vision kernels keep everything in tiles of 16 rows by 16 columns, row after
// row inside a tile.  That is how the lanes of the matrix cores hold their
// values, so a tile is loaded and stored without moving anything around.
// `wide` is the number of tiles side by side.
uint tile(uint r, uint c, uint wide) { return ((r / 16) * wide + c / 16) * 256; }
uint place(uint r, uint c, uint wide) { return tile(r, c, wide) + r % 16 * 16 + c % 16; }

layout(buffer_reference, scalar, buffer_reference_align = 2) restrict buffer RwF16 { float16_t v[]; };
