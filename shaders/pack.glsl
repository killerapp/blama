// Rounds 256 numbers of a vector to 8 bits, for pack.comp and swish.comp. All 256 share a scale, as they do
// in llama.cpp on a processor. With FINE every 32 have their own, as in llama.cpp's CUDA code: a number that
// stands far out then takes precision from 31 others, not from 255.
layout(constant_id = 0) const uint FINE = 0;
layout(local_size_x = 64) in;
layout(set = 0, binding = 0) buffer Work { float w[]; };
layout(set = 0, binding = 0) readonly buffer Work4 { vec4 w4[]; };
layout(set = 0, binding = 0) writeonly buffer Bits { uint u[]; };
shared float peaks[64];
shared int sums[64];

// Every invocation brings four numbers of block `block` of vector `v`. The rounded vectors go to `y`, in `cols`
// bytes each. After all `padded` of them come, for every 256 numbers, their scale and the sum of them all,
// rounded. With FINE that scale is 1, and the eight of every 256 numbers come after all that.
void pack(vec4 a, uint cols, uint y, uint padded) {
    uint me = gl_LocalInvocationID.x;
    uint block = gl_WorkGroupID.x;
    uint v = gl_WorkGroupID.y;
    vec4 size = abs(a);
    peaks[me] = max(max(size.x, size.y), max(size.z, size.w));
    barrier();
    uint some = FINE != 0 ? 8 : 64; // invocations that share a scale
    float peak = 0.0;
    [[unroll]] for (uint i = 0; i < 64; i++) if (i / some == me / some) peak = max(peak, peaks[i]);
    float scale = peak / 127.0;
    ivec4 q = peak == 0.0 ? ivec4(0) : ivec4(round(a / scale));
    q = clamp(q, -127, 127);
    u[y + v * (cols / 4) + block * 64 + me] = uint(q.x & 255) | uint(q.y & 255) << 8 | uint(q.z & 255) << 16 | uint(q.w & 255) << 24;
    sums[me] = q.x + q.y + q.z + q.w;
    barrier();
    uint at = y + padded * (cols / 4) + (v * (cols / 256) + block) * 2;
    if (FINE != 0) {
        uint steps = y + padded * (cols / 4 + cols / 256 * 2) + (v * (cols / 256) + block) * 8;
        if (me % 8 == 0) {
            int sum = 0;
            [[unroll]] for (uint i = 0; i < 8; i++) sum += sums[me + i];
            peaks[me / 8] = scale * float(sum);
            w[steps + me / 8] = scale;
        }
        barrier();
        if (me == 0) {
            float all = 0.0;
            [[unroll]] for (uint i = 0; i < 8; i++) all += peaks[i];
            w[at] = 1.0;
            w[at + 1] = all;
        }
    } else if (me == 0) {
        int sum = 0;
        [[unroll]] for (uint i = 0; i < 64; i++) sum += sums[i];
        w[at] = scale;
        w[at + 1] = scale * float(sum);
    }
}
