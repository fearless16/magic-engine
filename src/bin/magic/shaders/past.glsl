// What layers with a memory of the text need to know about the rows of a pass,
// written by the CPU.  Every row leaves its values in a slot; rows of the text
// are folded into the state one pass later, when it is clear which were kept.
layout(buffer_reference, scalar, buffer_reference_align = 4) restrict readonly buffer Past {
    uint kept;           // rows of earlier passes to fold in now
    uint pad[3];
    uint keep[64];       // their slots, in text order
    uint own[64];        // slot of each row
    uint parent[64];     // row before it, or 0xffffffff for the text itself
    uint depth[64];      // rows of this pass before it on its path
    uint path[64 * 64];  // and which
    uint back[64 * 9];   // where the 9 tokens before a row are: a slot, a row
                         // of this pass + ROW, or NONE
};
const uint ROW = 0x10000, NONE = 0xffffffffu;
