layout(buffer_reference, scalar, buffer_reference_align = 4) restrict buffer RwPlan {
    uint args[8]; uint experts[256]; uint rank[256 * 64];
    uint place[64 * 8];  // where in `experts` each choice of each row is
    uint id[64 * 8];
    float share[64 * 8];
    float common_[64];   // gate of the expert every row uses
};
