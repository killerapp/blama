// Writes llama.cpp's next-token scores after every token of a prompt, as floats, for tools/nemotron.py.
// usage: scores MODEL.gguf PROMPT OUT [chunk]
#include "llama.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

int main(int argc, char ** argv) {
    if (argc < 4) return 2;
    llama_backend_init();
    llama_model * model = llama_model_load_from_file(argv[1], llama_model_default_params());
    if (!model) return 1;
    const llama_vocab * vocab = llama_model_get_vocab(model);
    std::vector<llama_token> tokens(strlen(argv[2]) + 16);
    int n = llama_tokenize(vocab, argv[2], strlen(argv[2]), tokens.data(), tokens.size(), true, true);
    llama_context_params params = llama_context_default_params();
    params.n_ctx = n + 16; params.n_batch = n; params.n_ubatch = n;
    llama_context * ctx = llama_init_from_model(model, params);
    FILE * out = fopen(argv[3], "wb");
    llama_batch batch = llama_batch_get_one(tokens.data(), n);
    std::vector<int8_t> all(n, 1);
    llama_batch b = llama_batch_init(n, 0, 1);
    for (int i = 0; i < n; i++) { b.token[i] = tokens[i]; b.pos[i] = i; b.n_seq_id[i] = 1; b.seq_id[i][0] = 0; b.logits[i] = 1; }
    b.n_tokens = n;
    if (llama_decode(ctx, b)) return 1;
    for (int i = 0; i < n; i++) fwrite(llama_get_logits_ith(ctx, i), sizeof(float), llama_vocab_n_tokens(vocab), out);
    fclose(out);
    fprintf(stderr, "%d tokens\n", n);
}
