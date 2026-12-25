// What layers with a memory of the text need to know about the rows of a pass,
// written by the CPU.  Every row leaves its values in a slot; rows of the text
// are folded into the state one pass later, when it is clear which were kept,
// or in the same pass if they form a chain that is sure to stay.
layout(buffer_reference, scalar, buffer_reference_align = 4) restrict readonly buffer Past {
    uint kept;           // rows of earlier passes to fold in now
    uint stay;           // all rows of this pass are text: the state takes them too
    uint pad[2];
    uint keep[64];       // their slots, in text order
    uint own[64];        // slot of each row
    uint order[64];      // rows as `walk` visits them, each after its parent
    uint from[64];       // place it goes on from, PLACES for the text, or NONE
                         // for what is carried already
    uint save[64];       // place to keep what is known after it, NONE, or
                         // PLACES if nothing follows it: then what is carried
                         // stays as it was
    uint back[64 * 9];   // where the 9 tokens before a row are: a slot, a row
                         // of this pass + ROW, or NONE
};
const uint PLACES = 4;    // as in rows.rs
const uint ROW = 0x10000, NONE = 0xffffffffu;
