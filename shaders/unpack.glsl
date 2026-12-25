// Unpacks weights of any format, four at a time. Needs `KIND`, ggml's own number for the format, and
// the weights both as 16-bit halves, `h`, and as words, `d`. A `row` is counted in halves.
float half_at(uint i) { return unpackHalf2x16(uint(h[i])).x; }
uint byte_at(uint word, uint i) { return (d[word + (i >> 2)] >> ((i & 3) * 8)) & 255; }
vec4 signed_(uint t) { return vec4(ivec4(int(t) << 24, int(t) << 16, int(t) << 8, int(t)) >> 24); }
uint pair(uint i) { return uint(h[i]) | (uint(h[i + 1]) << 16); }
vec4 nibbles(uint t) { return vec4(t & 15, (t >> 8) & 15, (t >> 16) & 15, (t >> 24) & 15); }
// Bits 0, 1, 2 and 3 of t, each worth `worth`.
vec4 bits(uint t, float worth) { return vec4(t & 1, (t >> 1) & 1, (t >> 2) & 1, (t >> 3) & 1) * worth; }

// What weights c*32 .. c*32+32 are multiplied by, and what is then taken off.
vec2 scales(uint row, uint c) {
    if (KIND == 8) return vec2(half_at(row + c * 17), 0.0);
    if (KIND == 2) return half_at(row + c * 9) * vec2(1.0, 8.0);
    if (KIND == 3) return vec2(half_at(row + c * 10), -half_at(row + c * 10 + 1));
    if (KIND == 6) return half_at(row + c * 11) * vec2(1.0, 16.0);
    if (KIND == 12 || KIND == 13) {
        uint b = row / 2 + (c >> 3) * (KIND == 13 ? 44 : 36);
        uint g = c & 7;
        vec2 all = unpackHalf2x16(d[b]);
        b++;
        if (g < 4) return all * vec2(byte_at(b, g) & 63, byte_at(b, 4 + g) & 63);
        uint both = byte_at(b, 4 + g);
        return all * vec2((both & 15) | ((byte_at(b, g - 4) >> 6) << 4), (both >> 4) | ((byte_at(b, g) >> 6) << 4));
    }
    return vec2(1.0, 0.0);
}

// Weights c*32+j*4 .. +4, before scaling.
vec4 four(uint row, uint c, uint j) {
    if (KIND == 12) return nibbles(d[row / 2 + (c >> 3) * 36 + 4 + ((c & 7) >> 1) * 8 + j] >> ((c & 1) * 4));
    if (KIND == 13) {
        uint b = row / 2 + (c >> 3) * 44;
        uint g = c & 7;
        uint top = d[b + 4 + j] >> g;
        return nibbles(d[b + 12 + (g >> 1) * 8 + j] >> ((g & 1) * 4)) + vec4(top & 1, (top >> 8) & 1, (top >> 16) & 1, (top >> 24) & 1) * 16.0;
    }
    if (KIND == 0) {
        uint a = row / 2 + c * 32 + j * 4;
        return uintBitsToFloat(uvec4(d[a], d[a + 1], d[a + 2], d[a + 3]));
    }
    if (KIND == 1) {
        uint a = row + c * 32 + j * 4;
        return vec4(half_at(a), half_at(a + 1), half_at(a + 2), half_at(a + 3));
    }
    if (KIND == 30) {
        uint a = row + c * 32 + j * 4;
        return uintBitsToFloat(uvec4(h[a], h[a + 1], h[a + 2], h[a + 3]) << 16);
    }
    if (KIND == 8) return signed_(pair(row + c * 17 + 1 + j * 2));
    if (KIND == 2) return nibbles(pair(row + c * 9 + 1 + (j & 3) * 2) >> (j & 4));
    if (KIND == 3) return nibbles(pair(row + c * 10 + 2 + (j & 3) * 2) >> (j & 4));
    if (KIND == 6) {
        uint b = row + c * 11;
        return nibbles(pair(b + 3 + (j & 3) * 2) >> (j & 4)) + bits(pair(b + 1) >> (j * 4), 16.0);
    }
    // Q6_K has a scale for every 16 weights.
    uint b = row + (c >> 3) * 105;
    uint g = c & 7;
    uint t = pair(b + (g >> 2) * 32 + (g & 1) * 16 + j * 2) >> ((g & 2) * 2);
    uint u = pair(b + 64 + (g >> 2) * 16 + j * 2) >> ((g & 3) * 2);
    vec4 v = nibbles(t) + vec4(u & 3, (u >> 8) & 3, (u >> 16) & 3, (u >> 24) & 3) * 16.0 - 32.0;
    uint k = uint(h[b + 96 + g]) >> (j < 4 ? 0 : 8);
    return v * half_at(b + 104) * float(int(k << 24) >> 24);
}
