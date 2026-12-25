"""Compares blama with itself on small random models: packed weights against the same weights unpacked,
then a LoRA against the same LoRA already added to the weights.

usage: python tools/compare.py BLAMA [blama options, such as --card 0]

Without options, the CPU is compared. The CPU rounds its vectors to 8 bits for packed formats, so
only a GPU is expected to agree closely there.
"""
import os, subprocess, tempfile
import sys
import numpy as np
from gguf import GGMLQuantizationType as T, GGUFWriter
from gguf.quants import dequantize
SPAN={T.F32:(1,4),T.F16:(1,2),T.Q8_0:(32,34),T.Q4_0:(32,18),T.Q5_0:(32,22),T.Q4_K:(256,144),T.Q5_K:(256,176),T.Q6_K:(256,210)}
SC={T.Q8_0:[(1,)],T.Q4_0:[(1,)],T.Q5_0:[(1,)],T.Q4_K:[(1,),(3,)],T.Q5_K:[(1,),(3,)],T.Q6_K:[(209,)]}
def tensor(rng,rows,cols,t):
    if t==T.F32: return (rng.standard_normal((rows,cols))/np.sqrt(cols)*1.5).astype(np.float32)
    if t==T.F16: return (rng.standard_normal((rows,cols))/np.sqrt(cols)*1.5).astype(np.float16)
    if t==T.Q4_1: # a scale, and what is added: about -7.5 times as much, so values centre on zero
        b=rng.integers(0,256,(rows,cols//32,20),dtype=np.uint8); b[:,:,1]=0x20|(b[:,:,1]&3); b[:,:,2]=b[:,:,0]; b[:,:,3]=0x80|(b[:,:,1]+0x0c)
        return b.reshape(rows,-1)
    sp,sz=SPAN[t]; n=cols//sp
    b=rng.integers(0,256,(rows,n,sz),dtype=np.uint8)
    hi={T.Q8_0:0x10,T.Q4_0:0x20,T.Q5_0:0x1c,T.Q4_K:0x10,T.Q5_K:0x0c,T.Q6_K:0x04}[t]
    for (p,) in SC[t]: b[:,:,p]=hi|(b[:,:,p]&3)
    if t in(T.Q4_K,T.Q5_K): # floor ~ half the range, so values centre on zero
        b[:,:,3]=b[:,:,1]+(0x0c if t==T.Q4_K else 0x10); b[:,:,2]=b[:,:,0]; b[:,:,8:12]=0; b[:,:,4:16]=np.concatenate([b[:,:,4:8],b[:,:,4:8],b[:,:,12:16]&0xf*0x11],2)
    return b.reshape(rows,n*sz)
def lora(path,fam,W,H,heads,kv,head,layers,rank=3,alpha=6.0):
    # Writes a LoRA for every matrix of every layer, and answers what it adds to each.
    rng=np.random.default_rng(9); w=GGUFWriter(path,fam); w.add_type('adapter'); w.add_string('adapter.type','lora'); w.add_float32('adapter.lora.alpha',alpha)
    sizes={'attn_q':(heads*head,W),'attn_k':(kv*head,W),'attn_v':(kv*head,W),'attn_output':(W,heads*head),'ffn_up':(H,W),'ffn_gate':(H,W),'ffn_down':(W,H)}
    if fam=='muse-glimmer': sizes['attn_gate']=(heads*head,W)
    adds={}
    for i in range(layers):
        for name,(rows,cols) in sizes.items():
            a=(rng.standard_normal((rank,cols))/np.sqrt(cols)).astype(np.float32); b=(rng.standard_normal((rows,rank))*0.3).astype(np.float32)
            key=f'blk.{i}.{name}.weight'; w.add_tensor(key+'.lora_a',a); w.add_tensor(key+'.lora_b',b); adds[key]=b@a*(alpha/rank)
    w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()
    return adds
def write(path,fam,t,plain,W,H,heads,kv,head,layers,seed=1,words=300,window=5,adds={},special=()):
    rng=np.random.default_rng(seed); w=GGUFWriter(path,fam)
    w.add_block_count(layers); w.add_embedding_length(W); w.add_feed_forward_length(H); w.add_head_count(heads); w.add_head_count_kv(kv)
    w.add_key_length(head); w.add_value_length(head); w.add_layer_norm_rms_eps(1e-5); w.add_context_length(8192); w.add_rope_freq_base(10000.0)
    if fam=='muse-glimmer':
        w.add_sliding_window(window); w.add_float32(fam+'.logit_scale',0.5); w.add_float32(fam+'.final_logit_softcapping',30.0)
    bs=list(range(33,127))+list(range(161,173))+list(range(174,256)); m={b:chr(b) for b in bs}; n=0
    for b in range(256):
        if b not in m: m[b]=chr(256+n); n+=1
    toks=[m[b] for b in range(256)]+[f'<x{i}>' for i in range(words-256-len(special))]+list(special)
    w.add_tokenizer_model('gpt2'); w.add_tokenizer_pre('gpt-2'); w.add_token_list(toks); w.add_token_types([1]*(words-len(special))+[3]*len(special)); w.add_token_merges(['a b'])
    def mat(name,rows,cols):
        a=tensor(rng,rows,cols,t)
        if name in adds: w.add_tensor(name,((a if t in(T.F32,T.F16) else dequantize(a,t))+adds[name]).astype(np.float32))
        elif t in(T.F32,T.F16):
            w.add_tensor(name,a.astype(np.float32) if plain else a)
        elif plain: w.add_tensor(name,dequantize(a,t).astype(np.float32))
        else: w.add_tensor(name,a,raw_dtype=t)
    def vec(name,k): w.add_tensor(name,(1+0.2*rng.standard_normal(k)).astype(np.float32))
    mat('token_embd.weight',words,W); mat('output.weight',words,W); vec('output_norm.weight',W)
    for i in range(layers):
        p=f'blk.{i}.'
        mat(p+'attn_q.weight',heads*head,W); mat(p+'attn_k.weight',kv*head,W); mat(p+'attn_v.weight',kv*head,W); mat(p+'attn_output.weight',W,heads*head)
        mat(p+'ffn_up.weight',H,W); mat(p+'ffn_gate.weight',H,W); mat(p+'ffn_down.weight',W,H); vec(p+'attn_norm.weight',W); vec(p+'ffn_norm.weight',W)
        if fam=='muse-glimmer':
            mat(p+'attn_gate.weight',heads*head,W)
            for q,k in(('post_attention_norm',W),('post_ffw_norm',W),('attn_q_norm',head),('attn_k_norm',head)): vec(p+q+'.weight',k)
    w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()

PROMPT = 'The quick brown fox jumps over the lazy dog, twice; then it naps until noon!'

def scores(blama, folder, model, options):
    out = os.path.join(folder, 'scores.bin')
    r = subprocess.run([blama, os.path.join(folder, model), '-p', PROMPT, '--raw', '-n', '1', '--dump', out, *options], capture_output=True)
    if r.returncode: sys.exit(f"{model}: {r.stderr.decode(errors='replace')}")
    return np.fromfile(out, np.float32).reshape(-1, 300), b'matrix hardware' in r.stderr

if __name__ == '__main__':
    if len(sys.argv) < 2: sys.exit(__doc__)
    blama, options, bad = sys.argv[1], sys.argv[2:], 0
    with tempfile.TemporaryDirectory() as folder:
        for fam in ('llama', 'muse-glimmer'):
            for t in SPAN:
                shape = (264, 530, 4, 2, 66, 5) if t in (T.F32, T.F16) else (256, 512, 4, 2, 64, 5)
                extra = os.path.join(folder, 'lora.gguf')
                adds = lora(extra, fam, *shape)
                write(os.path.join(folder, 'packed.gguf'), fam, t, False, *shape)
                plain = {}
                for label, more, flags in (('', {}, []), (' + LoRA', adds, ['--lora', extra])):
                    write(os.path.join(folder, 'plain.gguf'), fam, t, True, *shape, adds=more)
                    (want, _), (got, tiled) = scores(blama, folder, 'plain.gguf', []), scores(blama, folder, 'packed.gguf', options + flags)
                    plain[label] = want
                    off = float(abs(got - want).max() / want.std())
                    same = int((got.argmax(1) == want.argmax(1)).sum())
                    # Matrix hardware works on 16-bit floats. Weights this random make much of that: rounding
                    # the same numbers in the other shader moves scores by up to 0.03.
                    close = off < (0.05 if tiled else 1e-3) or not options
                    bad += not close
                    print(f'{fam:13}{t.name + label:12} largest difference {off:.1e} of the spread, same top choice {same}/{len(want)}{"" if close else "  TOO FAR"}', flush=True)
                if abs(plain[''] - plain[' + LoRA']).max() < 0.1 * plain[''].std(): sys.exit('the test LoRA changes too little to prove anything')
        # Prompts are read in batches of up to 512, too many for the check above, which wants every
        # token's scores. The width matches Glimmer's, where a batch takes the most steps.
        path, same, picks = os.path.join(folder, 'wide.gguf'), 0, set()
        write(path, 'muse-glimmer', T.Q4_K, False, 256, 19968, 4, 2, 64, 1)
        rng = np.random.default_rng(5)
        for size in (5, 210, 211, 512, 513, 1200):
            prompt = ''.join(rng.choice(list('abcdefghij klmnop,.XYZ'), size))
            pick = [subprocess.run([blama, path, '-p', prompt, '--tokens', '-n', '1', *o], capture_output=True, text=True).stdout.split()[-1:] for o in ([], options)]
            same += pick[0] == pick[1] != []
            picks.add(str(pick[0]))
        bad += same < 6 or len(picks) < 2
        print(f'long prompts: same next token for {same} of 6')
    sys.exit(bad > 0)
