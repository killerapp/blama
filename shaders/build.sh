#!/bin/sh
# Compiles the shaders and writes them into spirv.blood, so building blama needs no shader tools.
# Needs glslangValidator and spirv-val (Ubuntu: glslang-tools, spirv-tools).
set -eu
cd "$(dirname "$0")"
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
out="$tmp/spirv.blood"
{
    echo "// Made by shaders/build.sh from the .comp files. Don't edit by hand."
    echo "namespace blama"
} > "$out"
for name in mul fast crowd many tensor norm join heads attend focus each lay conv best pack bytes split round bulk stream mend swish together even glance glimpse gather slim lower raise vote tidy probe level nudge stare gaze glaze pane peer; do
    glslangValidator -V --target-env vulkan1.1 -Os "$name.comp" -o "$tmp/$name.spv" > /dev/null
    spirv-val --target-env vulkan1.1 "$tmp/$name.spv"
    words=$(($(wc -c < "$tmp/$name.spv") / 4))
    upper=$(echo "$name" | tr a-z A-Z)
    {
        echo
        echo "pub const ${upper}_SPV: [u32; $words] = ["
        od -An -v -tx4 "$tmp/$name.spv" | sed 's/ \([0-9a-f]\)/ 0x\1/g; s/\([0-9a-f]\) /\1, /g; s/$/,/; s/^ */    /'
        echo "]"
    } >> "$out"
done
mv "$out" ../src/vulkan/spirv.blood
