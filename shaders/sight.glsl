// What each of up to 16 new tokens sees, for glance.comp and glimpse.comp. Guesses may branch, so that a token
// follows another than the one right before it. `deep` has its distance from the first new token, 4 bits for
// each, and `sees` the new tokens it sees, 16 bits for each.
// `count` new tokens follow `start` others. A piece has `size` tokens, and there are `pieces`. `open` and
// `dst` are for gather.comp.
layout(push_constant) uniform P { uint heads, share, kw, start, window, q, parts, count, size, pieces, open, dst; uint deep[2]; uint sees[8]; };

// The first remembered token that new token `t` sees.
uint low_of(uint t) {
    uint at = start + ((deep[t / 8] >> (t % 8 * 4)) & 15);
    return window != 0 && at >= window ? at + 1 - window : 0;
}
uint new_of(uint t) { return (sees[t / 2] >> (t % 2 * 16)) & 0xffff; }
// Whether a token that sees `news` of the new ones, and old ones from `low` on, sees the one at `p`.
bool in_sight(uint p, uint low, uint news) { return p < start ? p >= low : ((news >> min(p - start, 31)) & 1) != 0; }
