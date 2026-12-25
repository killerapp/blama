// Shared by every shader. All working numbers live in one buffer, `w`, and every shader is told
// where to read and write by offsets counted in floats.
#extension GL_EXT_shader_16bit_storage : require
#ifndef WORK
#define WORK
#endif
layout(local_size_x = 64) in;
// Counts invocations through rows of workgroups, because one row can't hold enough of them.
uint nth() { return gl_GlobalInvocationID.y * gl_NumWorkGroups.x * 64 + gl_GlobalInvocationID.x; }
layout(set = 0, binding = 0) WORK buffer Work { float w[]; };
layout(set = 0, binding = 1) readonly buffer Fixed { float fixed_[]; };
