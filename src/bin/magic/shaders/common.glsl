#extension GL_EXT_buffer_reference : require
#extension GL_EXT_scalar_block_layout : require
#extension GL_EXT_shader_explicit_arithmetic_types : require
#extension GL_EXT_shader_16bit_storage : require
#extension GL_EXT_control_flow_attributes : require
#extension GL_EXT_integer_dot_product : require
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_shader_subgroup_arithmetic : require
#extension GL_KHR_shader_subgroup_ballot : require

// Subgroups have 64 lanes.  A shader that sets WAVES splits one unit of work
// over several subgroups, so small matrices still fill the whole GPU.
#ifdef WAVES
layout(constant_id = 3) const uint LANES_ALL = 64;
layout(local_size_x_id = 3) in;
const uint WAVES_N = LANES_ALL / 64;
#else
layout(local_size_x = 64) in;
#endif

layout(buffer_reference, scalar, buffer_reference_align = 4) restrict readonly buffer U32 { uint v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 16) restrict readonly buffer U32x4 { uvec4 v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 4) restrict readonly buffer F32 { float v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 4) restrict readonly buffer F16x2 { f16vec2 v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 2) restrict readonly buffer F16 { float16_t v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 8) restrict readonly buffer F16x4 { f16vec4 v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 4) restrict writeonly buffer OutU32 { uint v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 4) restrict buffer RwF32 { float v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 4) restrict writeonly buffer OutF16x2 { f16vec2 v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 8) restrict buffer Best { vec2 v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 4) restrict readonly buffer F32x2 { vec2 v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 4) restrict writeonly buffer OutF32x2 { vec2 v[]; };

// Values that change every pass, written by the CPU.  Command buffers never
// change, so they can be recorded once per row count and reused.
layout(buffer_reference, scalar, buffer_reference_align = 4) restrict readonly buffer Pass {
    uint past;        // committed positions
    float inv_temp;   // 0 = greedy
    uint seed;
    float logit_scale;
    float logit_cap;  // soft limit of the logits, 0 = none
    uint top_k;       // limits for choose.comp, 0 = none
    float top_p;
    float min_p;
    uint pos[64];     // position of each row
    uint slot[64];    // KV slot each row writes
    uint nanc[64];    // in-block ancestors, itself included
    uint anc[64 * 64];// their KV slots in position order
    uint slots[];     // KV slot of every committed position
};
