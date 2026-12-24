// Which rows and which vectors a workgroup of a matrix step makes, counted in workgroups. Weights are the
// larger part of what is read. So all workgroups that need the same ones follow each other closely,
// while those are still in the card's own quick memory. 32 workgroups' rows take turns, or fewer
// if there are fewer. llama.cpp orders its workgroups like this too.
uvec2 turn() {
    uint downs = gl_NumWorkGroups.x;
    uint n = gl_WorkGroupID.y * downs + gl_WorkGroupID.x;
    uint lap = n / (32 * gl_NumWorkGroups.y);
    uint left = n - lap * 32 * gl_NumWorkGroups.y;
    uint some = min(downs - lap * 32, 32);
    return uvec2(lap * 32 + left % some, left / some);
}
