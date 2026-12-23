#extension GL_KHR_cooperative_matrix : require
#extension GL_KHR_shader_subgroup_shuffle : require
#extension GL_KHR_memory_scope_semantics : require
#pragma use_vulkan_memory_model
#define WAVES
#include "common.glsl"
#include "tiles.glsl"
// 16x16 matrices over 32 lanes.  Of a left factor lane r + 16h holds row r,
// columns 8h to 8h+7; of a right factor and of a result it holds column r,
// rows 8h to 8h+7.  owner.comp checks that at start.
#define MA coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseA>
#define MB coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseB>
#define MC coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>
