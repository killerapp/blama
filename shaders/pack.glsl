// Rounds 256 numbers of a vector to 8 bits, for pack.comp and swish.comp. All 256 share a scale, as they do
// in llama.cpp on a processor. In Glimmer most blocks have one number that stands far out and takes precision
// from the other 255. With APART the scale is made for those 255, and what is then missing of the largest one
// is kept next to the rounded numbers. With APART 2 it is not the largest one but the one in the column that
// vote.comp chose for all vectors, so that stream.comp needs to look up only one weight of a row. Numbers
// that are left and stand out make the scale coarser, as without APART.
layout(constant_id = 0) const uint APART = 0;
layout(local_size_x = 64) in;
layout(set = 0, binding = 0) buffer Work { float w[]; };
layout(set = 0, binding = 0) readonly buffer Work4 { vec4 w4[]; };
layout(set = 0, binding = 0) buffer Bits { uint u[]; };
shared vec2 peaks[64]; // the two largest of every four
shared int sums[64];

// Every invocation brings four numbers of block `block` of vector `v`. The rounded vectors go to `y`, in `cols`
// bytes each. After all `padded` of them come, for every 256 numbers, their scale and the sum of them all,
// rounded. With APART one more word for every 256 comes after all that: what the largest number lacks, with
// its place among the 256 instead of the lowest 8 bits. The sum counts that too.
void pack(vec4 a, uint cols, uint y, uint padded) {
    uint me = gl_LocalInvocationID.x;
    uint block = gl_WorkGroupID.x;
    uint v = gl_WorkGroupID.y;
    vec4 size = abs(a);
    // The invocation with the number kept apart, which writes what there is one of.
    uint who = 0;
    uint column = 0;
    if (APART == 2) {
        column = u[y + padded * (cols / 4 + cols / 256 * 3) + block];
        who = column / 4;
        if (me == who) size[column % 4] = 0.0;
    }
    float one = max(size.x, size.y);
    float two = max(size.z, size.w);
    peaks[me] = vec2(max(one, two), max(min(one, two), max(min(size.x, size.y), min(size.z, size.w))));
    barrier();
    float peak = 0.0;
    if (APART == 1) {
        float top = 0.0;
        [[unroll]] for (uint i = 0; i < 64; i++) {
            float p = peaks[i].x;
            peak = max(peak, min(p, top));
            if (p > top) {
                top = p;
                who = i;
            }
        }
        peak = max(peak, peaks[who].y);
    } else {
        [[unroll]] for (uint i = 0; i < 64; i++) peak = max(peak, peaks[i].x);
    }
    float scale = peak / 127.0;
    ivec4 q = ivec4(0);
    if (peak != 0.0) q = ivec4(round(clamp(a / scale, vec4(-127.0), vec4(127.0))));
    u[y + v * (cols / 4) + block * 64 + me] = uint(q.x & 255) | uint(q.y & 255) << 8 | uint(q.z & 255) << 16 | uint(q.w & 255) << 24;
    sums[me] = q.x + q.y + q.z + q.w;
    barrier();
    if (me == who) {
        int sum = 0;
        [[unroll]] for (uint i = 0; i < 64; i++) sum += sums[i];
        float total = scale * float(sum);
        uint nth = v * (cols / 256) + block;
        uint at = y + padded * (cols / 4);
        if (APART != 0) {
            float top = peaks[me].x;
            uint i = APART == 2 ? column % 4 : size.x == top ? 0 : size.y == top ? 1 : size.z == top ? 2 : 3;
            uint lacks = floatBitsToUint(a[i] - float(q[i]) * scale) & 0xffffff00u;
            total += uintBitsToFloat(lacks);
            u[at + padded * (cols / 256) * 2 + nth] = lacks | (me * 4 + i);
        }
        w[at + nth * 2] = scale;
        w[at + nth * 2 + 1] = total;
    }
}
