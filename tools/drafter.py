"""Writes a small random Glimmer-style model and a DFlash 2 drafter for it, to compare blama's guesses
with llama.cpp's.

usage: PYTHONPATH=LLAMA.CPP/gguf-py python tools/drafter.py MODEL.gguf DRAFTER.gguf FORMAT [drafter's window]
"""
import sys
import numpy as np
from gguf import GGMLQuantizationType as T, GGUFWriter
from compare import tensor, write

def draft(path, t, W, H, heads, kv, head, blocks, taps, window, words=300, rank=32, seed=5):
    rng = np.random.default_rng(seed)
    w = GGUFWriter(path, 'dflash')
    w.add_block_count(blocks); w.add_embedding_length(W); w.add_feed_forward_length(H)
    w.add_head_count(heads); w.add_head_count_kv(kv); w.add_key_length(head); w.add_value_length(head)
    w.add_layer_norm_rms_eps(1e-5); w.add_context_length(8192); w.add_rope_freq_base(500000.0)
    w.add_block_size(16); w.add_target_layers(taps); w.add_conv_kernel_size(2); w.add_conv_group_size(16)
    w.add_selector_rank(rank); w.add_selector_top_k(16); w.add_mask_token_id(7)
    w.add_sliding_window(window); w.add_sliding_window_pattern([True] * blocks)
    words_of(w, words)
    def mat(name, rows, cols):
        a = tensor(rng, rows, cols, t)
        w.add_tensor(name, a, raw_dtype=None if t in (T.F32, T.F16) else t)
    def half(name, rows, cols, size):
        # BF16 is the upper half of a 32-bit float.
        a = (rng.standard_normal((rows, cols)) * size).astype(np.float32)
        w.add_tensor(name, (a.view(np.uint32) >> 16).astype(np.uint16).view(np.uint8), raw_dtype=T.BF16)
    def vec(name, k): w.add_tensor(name, (1 + 0.2 * rng.standard_normal(k)).astype(np.float32))
    mat('fc.weight', W, len(taps) * W); vec('enc.output_norm.weight', W); vec('output_norm.weight', W)
    half('selector_hidden.weight', rank, W, 0.1); half('selector_predecessor.weight', words, rank, 1); half('selector_successor.weight', words, rank, 1)
    for i in range(blocks):
        p = f'blk.{i}.'
        for q in ('attn', 'ffn'):
            w.add_tensor(p + q + '_conv_base', rng.standard_normal((2, 2, W)).astype(np.float32))
            half(p + q + '_conv_proj.weight', 4 * (W // 16), W, 0.03)
            vec(p + q + '_norm.weight', W)
        mat(p + 'attn_q.weight', heads * head, W); mat(p + 'attn_k.weight', kv * head, W); mat(p + 'attn_v.weight', kv * head, W)
        mat(p + 'attn_output.weight', W, heads * head); vec(p + 'attn_q_norm.weight', head); vec(p + 'attn_k_norm.weight', head)
        mat(p + 'ffn_up.weight', H, W); mat(p + 'ffn_gate.weight', H, W); mat(p + 'ffn_down.weight', W, H)
    w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()

def words_of(w, words):
    bs = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256)); m = {b: chr(b) for b in bs}; n = 0
    for b in range(256):
        if b not in m: m[b] = chr(256 + n); n += 1
    w.add_tokenizer_model('gpt2'); w.add_tokenizer_pre('gpt-2'); w.add_token_list([m[b] for b in range(256)] + [f'<x{i}>' for i in range(words - 256)])
    w.add_token_types([1] * words); w.add_token_merges(['a b'])

if __name__ == '__main__':
    t = T[sys.argv[3]]
    write(sys.argv[1], 'muse-glimmer', t, False, 512, 512, 4, 2, 64, 5)
    draft(sys.argv[2], t, 512, 512, 4, 2, 64, 2, [1, 2, 4], int(sys.argv[4]) if len(sys.argv) > 4 else 2048)
