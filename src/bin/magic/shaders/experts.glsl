layout(buffer_reference, scalar, buffer_reference_align = 8) restrict buffer RwPlan {
    uint args[8];        // how often the matmuls run; the 4th is `USED`
    uint experts[512]; uint rank[512 * 64];
    uint place[64 * 16]; // where in `experts` each choice of each row is
    uint id[64 * 16];
    float share[64 * 16];
    float common_[64];   // gate of the expert every row uses
    uint64_t at[2 * 512]; // where the first and the second matrices of `experts` lie
};
