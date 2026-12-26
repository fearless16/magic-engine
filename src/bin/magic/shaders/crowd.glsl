// The plan of a pass with more than 64 rows.  An expert gets only the rows that
// chose it, packed into batches of 16, and each batch is one run of its matrix.
layout(buffer_reference, scalar, buffer_reference_align = 4) restrict buffer Crowd {
    uint args[8];           // how often the matmuls run
    uint of[1024];          // the expert of every batch, as a place in `experts`
    uint id[512 * 16];      // what each row chose
    uint slot[512 * 16];    // and where in the batches it lies for that
    float share[512 * 16];
    float common_[512];     // gate of the expert every row uses
};
