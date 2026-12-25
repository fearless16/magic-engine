// Where the experts of a layer lie: some in slots on the GPU, and all others in
// cells in system memory.  Cells that are left over hold copies of experts on
// the GPU: one with a copy can go without being written back.
layout(buffer_reference, scalar, buffer_reference_align = 4) restrict buffer Held {
    uint args[4];        // how often swap.comp has to run
    uint clock;          // passes so far
    uint asked;          // experts that passes needed, since the CPU last looked
    uint missed;         // of these, brought in
    uint direct;         // of these, read where they are for want of room
    uint who[512];       // the expert in each slot
    uint used[512];      // when it was last needed
    uint copy[512];      // 1 + the cell with a copy of it, or 0
    uint place[512];     // of each expert: its slot, or CELL + its cell
    uint job[3 * 512];   // cell and slot of what comes in, and 1 + the cell that
                         // what was in the slot goes to, or 0
};
const uint CELL = 0x10000;
