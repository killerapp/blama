"""Compares blama with llama.cpp on small random hybrid Nemotron models (GGUF family nemotron_h).

usage: python tools/nemotron.py BLAMA SCORES

SCORES is tools/scores.cpp built against llama.cpp. Needs llama.cpp's gguf-py and numpy.
"""
import os, subprocess, sys, tempfile
import numpy as np
from gguf import GGMLQuantizationType as T, GGUFWriter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from compare import PROMPT, tensor

WORDS = 300

def write(path, kind, width=288, hidden=512, inner=384, heads=8, groups=2, state=32, taps=4, pattern='MM-*M-*-', seed=1, head=64, pre='gpt-2'):
    rng = np.random.default_rng(seed)
    w = GGUFWriter(path, 'nemotron_h')
    attn, kv = 4, 2
    w.add_block_count(len(pattern)); w.add_context_length(8192); w.add_embedding_length(width)
    w.add_head_count(attn); w.add_head_count_kv([kv if c == '*' else 0 for c in pattern])
    w.add_feed_forward_length([hidden if c == '-' else 0 for c in pattern])
    w.add_key_length(head); w.add_value_length(head); w.add_layer_norm_eps(1e-5); w.add_layer_norm_rms_eps(1e-5)
    w.add_ssm_conv_kernel(taps); w.add_ssm_inner_size(inner); w.add_ssm_state_size(state)
    w.add_ssm_time_step_rank(heads); w.add_ssm_group_count(groups)
    letters = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    names, n = {b: chr(b) for b in letters}, 0
    for b in range(256):
        if b not in names: names[b] = chr(256 + n); n += 1
    w.add_tokenizer_model('gpt2'); w.add_tokenizer_pre(pre)
    w.add_token_list([names[b] for b in range(256)] + [f'<x{i}>' for i in range(WORDS - 256)])
    w.add_token_types([1] * WORDS); w.add_token_merges(['a b'])
    def mat(name, rows, cols):
        # As llama.cpp quantizes: rows that don't fill blocks of 256 get Q5_0 instead of Q4_K.
        t = T.Q5_0 if kind == T.Q4_K and cols % 256 else kind
        a = tensor(rng, rows, cols, t)
        if t in (T.F32, T.F16): w.add_tensor(name, a)
        else: w.add_tensor(name, a, raw_dtype=t)
    def vec(name, x): w.add_tensor(name, np.asarray(x, np.float32))
    mat('token_embd.weight', WORDS, width); mat('output.weight', WORDS, width)
    vec('output_norm.weight', 1 + 0.2 * rng.standard_normal(width))
    mixed = inner + 2 * groups * state
    for i, c in enumerate(pattern):
        p = f'blk.{i}.'
        vec(p + 'attn_norm.weight', 1 + 0.2 * rng.standard_normal(width))
        if c == '-':
            mat(p + 'ffn_up.weight', hidden, width); mat(p + 'ffn_down.weight', width, hidden)
        elif c == '*':
            mat(p + 'attn_q.weight', attn * head, width); mat(p + 'attn_k.weight', kv * head, width)
            mat(p + 'attn_v.weight', kv * head, width); mat(p + 'attn_output.weight', width, attn * head)
        else:
            mat(p + 'ssm_in.weight', inner + mixed + heads, width); mat(p + 'ssm_out.weight', width, inner)
            vec(p + 'ssm_conv1d.weight', rng.standard_normal((mixed, taps)) / 2)
            vec(p + 'ssm_conv1d.bias', 0.3 * rng.standard_normal(mixed))
            vec(p + 'ssm_dt.bias', rng.uniform(-4, 0, heads))
            # ggml reads these as one number for each head.
            vec(p + 'ssm_a', -np.exp(rng.uniform(-1, 1, (heads, 1))))
            vec(p + 'ssm_d', rng.standard_normal((heads, 1)))
            vec(p + 'ssm_norm.weight', 1 + 0.2 * rng.standard_normal((groups, inner // groups)))
    w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()

if __name__ == '__main__':
    if len(sys.argv) != 3: sys.exit(__doc__)
    blama, scores, bad = os.path.abspath(sys.argv[1]), os.path.abspath(sys.argv[2]), 0
    with tempfile.TemporaryDirectory() as folder:
        model, ours, theirs = (os.path.join(folder, n) for n in ('m.gguf', 'ours.bin', 'theirs.bin'))
        for kind in (T.F32, T.F16, T.Q4_K, T.Q5_0, T.Q8_0):
            write(model, kind)
            for cmd in ([blama, model, '-p', PROMPT, '--raw', '-n', '1', '--dump', ours], [scores, model, PROMPT, theirs]):
                r = subprocess.run(cmd, capture_output=True)
                if r.returncode: sys.exit(f"{kind.name}: {r.stderr.decode(errors='replace')[-2000:]}")
            a, b = (np.fromfile(p, np.float32).reshape(-1, WORDS) for p in (ours, theirs))
            if a.shape != b.shape: sys.exit(f'{kind.name}: {len(a)} tokens against {len(b)}')
            off = float(abs(a - b).max() / b.std())
            same = int((a.argmax(1) == b.argmax(1)).sum())
            # With packed weights both round the vectors to 8 bits, each in its own blocks, and weights this random
            # make much of that. Only F32 and F16 show that the arithmetic is the same.
            close = off < (2e-3 if kind in (T.F32, T.F16) else 0.1)
            bad += not close
            print(f'{kind.name:6} largest difference {off:.1e} of the spread, same top choice {same}/{len(b)}{"" if close else "  TOO FAR"}', flush=True)
    sys.exit(bad > 0)
