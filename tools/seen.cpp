// Writes what llama.cpp sees of a picture, for tools/pictures.py.
// usage: seen MODEL.gguf PICTURES.gguf IMAGE MOST_TOKENS OUT
#include "llama.h"
#include "mtmd.h"
#include "mtmd-helper.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>

int main(int argc, char ** argv) {
    if (argc != 6) return 2;
    ggml_backend_load_all();
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    llama_model * model = llama_model_load_from_file(argv[1], mp);
    if (!model) return 1;
    mtmd_context_params cp = mtmd_context_params_default();
    cp.use_gpu = false;
    cp.warmup = false;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    cp.image_max_tokens = atoi(argv[4]);
    mtmd_context * ctx = mtmd_init_from_file(argv[2], model, cp);
    if (!ctx) return 1;
    auto loaded = mtmd_helper_bitmap_init_from_file(ctx, argv[3], false, mtmd_helper_init_opt_default());
    const mtmd_bitmap * bitmap = loaded.bitmap;
    if (!bitmap) return 1;
    const char * marker = mtmd_default_marker();
    mtmd_input_text text = { marker, strlen(marker), false, true };
    mtmd_input_chunks * chunks = mtmd_input_chunks_init();
    if (mtmd_tokenize(ctx, chunks, &text, &bitmap, 1)) return 1;
    FILE * out = fopen(argv[5], "wb");
    for (size_t i = 0; i < mtmd_input_chunks_size(chunks); i++) {
        const mtmd_input_chunk * c = mtmd_input_chunks_get(chunks, i);
        if (mtmd_input_chunk_get_type(c) != MTMD_INPUT_CHUNK_TYPE_IMAGE) continue;
        if (mtmd_encode_chunk(ctx, c)) return 1;
        fwrite(mtmd_get_output_embd(ctx), sizeof(float), mtmd_input_chunk_get_n_tokens(c) * llama_model_n_embd_inp(model), out);
    }
    fclose(out);
}
