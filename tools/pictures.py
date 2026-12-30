"""Checks how blama sees pictures and videos, on small random models with Glimmer's picture part.

usage: python tools/pictures.py BLAMA [--llama FOLDER] [blama options, such as --cuda]

Compares blama's processor with whatever the options choose, such as a graphics card. With --llama, also with
llama.cpp: FOLDER is its source, built in build/, and a C++ compiler is needed for tools/seen.cpp.
With --cuda, the text model is one that blama puts on an NVIDIA card, and CUDA has to look at the pictures itself.
Then asks for the same picture and video over the API, and wants the reply the command line gives. Needs ffmpeg.
"""
import base64, json, os, socket, subprocess, sys, tempfile, time, urllib.error, urllib.request
import numpy as np
from PIL import Image
from gguf import GGMLQuantizationType as T, GGUFWriter
from gguf.quants import dequantize
import compare
from compare import tensor, write

SPECIAL = ['<|start|>', '<|message|>', '<|eot|>', '<|eom|>', '<|image_start|>', '<|image_end|>', '<|vid_start|>', '<|vid_frame_separator|>', '<|vid_end|>']
# Width, feed-forward width, heads, layers, side of a window, the format of most weights, version.
SHAPES = [(256, 512, 8, 5, 4, T.F32, '-1.5'), (384, 768, 4, 9, 6, T.Q4_1, '-1.5'), (256, 512, 4, 4, 5, T.Q8_0, '')]
TEXT = 256
# Across and down in pixels: small, wide, tall, and one that is shrunk.
SIZES = [(56, 56), (300, 90), (83, 411), (900, 700)]
MOST = 160
# Videos: across, down, frames a second, frames and ending. The second is shrunk, the third has an odd rate, no
# count of its frames and few of them, and the last is one frame.
FILMS = [(224, 168, 30, 95, 'mp4'), (1280, 720, 25, 60, 'mp4'), (168, 280, '30000/1001', 44, 'mkv'), (112, 112, 10, 1, 'mp4')]

def half(a):
    # BF16 is the upper half of a 32-bit float.
    return (a.astype(np.float32).view(np.uint32) >> 16).astype(np.uint16).view(np.uint8)

def eyes(path, W, H, heads, layers, side, t, version, full=False, seed=3):
    # With `full`, the same weights, unpacked.
    rng = np.random.default_rng(seed)
    w = GGUFWriter(path, 'clip')
    w.add_bool('clip.has_vision_encoder', True); w.add_string('clip.vision.projector_type', 'muse-glimmer' + version)
    for k, v in (('image_size', side * 14), ('patch_size', 14), ('embedding_length', W), ('feed_forward_length', H), ('projection_dim', TEXT),
                 ('block_count', layers), ('attention.head_count', heads), ('spatial_merge_size', 2)): w.add_uint32('clip.vision.' + k, v)
    w.add_float32('clip.vision.attention.layer_norm_epsilon', 1e-5)
    for k in ('mean', 'std'): w.add_array('clip.vision.image_' + k, [0.5] * 3)
    def plain(name, *shape, size=1.0): w.add_tensor(name, (rng.standard_normal(shape) * size).astype(np.float32))
    def norm(name): w.add_tensor(name + '.weight', (1 + 0.2 * rng.standard_normal(W)).astype(np.float32)); plain(name + '.bias', W, size=0.1)
    def mat(name, rows, cols, t):
        a = tensor(rng, rows, cols, t)
        if full and t != T.F32: a = dequantize(a, t).astype(np.float32)
        w.add_tensor(name + '.weight', a, raw_dtype=None if a.dtype == np.float32 else t); plain(name + '.bias', rows, size=0.1)
    def join(name, rows, cols):
        a = half(rng.standard_normal((rows, cols)) / np.sqrt(cols) * 1.5)
        if full or t == T.F32: w.add_tensor(name + '.weight', dequantize(a, T.BF16).astype(np.float32))
        else: w.add_tensor(name + '.weight', a, raw_dtype=T.BF16)
    for more in ('', '.1'): plain('v.patch_embd.weight' + more, W, 3, 14, 14, size=0.05)
    plain('v.position_embd.weight', side * side, W); norm('v.pre_ln'); norm('v.post_ln')
    fine = T.F32 if t == T.F32 else T.Q8_0
    for i in range(layers):
        p = f'v.blk.{i}.'
        for q in ('attn_q', 'attn_k', 'attn_out'): mat(p + q, W, W, t)
        mat(p + 'attn_v', W, W, fine); mat(p + 'ffn_up', H, W, t); mat(p + 'ffn_down', W, H, fine); norm(p + 'ln1'); norm(p + 'ln2')
    join('mm.0', 320, 4 * W); join('mm.1', 320, 320); join('mm.2', TEXT, 320)
    w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()

def even(rng, rows, cols, t):
    # Q4_K whose blocks have one scale and one offset, as Glimmer's do and as blama's CUDA steps want them.
    if t != T.Q4_K: return tensor(rng, rows, cols, t)
    b = tensor(rng, rows, cols, t).reshape(rows, cols // 256, 144)
    s = rng.integers(20, 63, b.shape[:2] + (1,), dtype=np.uint8)
    b[:, :, 4:8] = b[:, :, 8:12] = s | (s >> 4) << 6; b[:, :, 12:16] = (s & 15) * 17
    return b.reshape(rows, -1)

def picture(path, w, h, seed):
    # Soft shapes with a little noise, so that both shrinking and stretching have something to do.
    rng = np.random.default_rng(seed); y, x = np.mgrid[0:h, 0:w] / 40.0
    a = np.stack([np.sin(x * f + y * g + p) for f, g, p in rng.uniform(0.3, 2, (3, 3))], 2) * 100 + 128 + rng.normal(0, 8, (h, w, 3))
    Image.fromarray(a.clip(0, 255).astype(np.uint8)).save(path)

def film(path, w, h, rate, frames):
    # Without loss, and with a different picture in every frame.
    run('ffmpeg', '-v', 'error', '-y', '-f', 'lavfi', '-i', f'testsrc2=s={w}x{h}:r={rate}', '-frames:v', str(frames), '-c:v', 'libx264', '-qp', '0', '-pix_fmt', 'yuv444p', path)

def run(*command):
    r = subprocess.run(command, capture_output=True)
    if r.returncode: sys.exit(f"{' '.join(command)}: {r.stderr.decode(errors='replace')}")
    return r

def off(a, b): return float(abs(a - b).max() / b.std()) if a.shape == b.shape else float('inf')

def post(port, path, body):
    r = urllib.request.Request(f'http://127.0.0.1:{port}{path}', json.dumps(body).encode(), {'Content-Type': 'application/json'})
    return json.load(urllib.request.urlopen(r))

def ask(port, *urls, text='What is this?'):
    kind = lambda u: 'video_url' if u.startswith('data:video') else 'image_url'
    body = {'messages': [{'role': 'user', 'content': [{'type': kind(u), kind(u): {'url': u}} for u in urls] + [{'type': 'text', 'text': text}]}], 'max_tokens': 12, 'temperature': 0}
    try: a = post(port, '/v1/chat/completions', body)
    except urllib.error.HTTPError as e: return e.code, json.load(e)['error']['message'], 0, 0
    m = a['choices'][0]['message']
    return 200, (m.get('reasoning_content') or '') + (m['content'] or ''), a['timings']['cache_n'], a['usage']['prompt_tokens']

def letter(port, url, text='What is this?'):
    """The same as Anthropic's messages, and how many tokens that is by the count beforehand."""
    kind, data = url.removeprefix('data:').split(';base64,')
    body = {'messages': [{'role': 'user', 'content': [{'type': 'image', 'source': {'type': 'base64', 'media_type': kind, 'data': data}}, {'type': 'text', 'text': text}]}], 'max_tokens': 12, 'temperature': 0}
    a, n = post(port, '/v1/messages', body), post(port, '/v1/messages/count_tokens', body)['input_tokens']
    return 200, ''.join(b.get('thinking') or b['text'] for b in a['content']), a['usage']['cache_read_input_tokens'], n

def served(command, use):
    with socket.socket() as s: s.bind(('127.0.0.1', 0)); port = s.getsockname()[1]
    with subprocess.Popen([*command, str(port)], stderr=subprocess.DEVNULL, stdout=subprocess.DEVNULL) as server:
        try:
            for _ in range(200):
                try: urllib.request.urlopen(f'http://127.0.0.1:{port}/health'); break
                except (urllib.error.URLError, ConnectionError): time.sleep(0.1)
            return use(port)
        finally: server.kill()

if __name__ == '__main__':
    if len(sys.argv) < 2: sys.exit(__doc__)
    blama, options, llama, bad = sys.argv[1], sys.argv[2:], None, 0
    if '--llama' in options: i = options.index('--llama'); llama = os.path.abspath(options[i + 1]); del options[i:i + 2]
    with tempfile.TemporaryDirectory() as folder:
        at = lambda name: os.path.join(folder, name)
        def check(what, right, note=''):
            global bad
            bad += not right
            print(f'{what}{note}{"" if right else "  WRONG"}', flush=True)
        if '--cuda' in options:
            compare.tensor = even
            write(at('text.gguf'), 'muse-glimmer', T.Q4_K, False, TEXT, 512, 4, 2, 128, 5, words=512, special=SPECIAL)
        else: write(at('text.gguf'), 'muse-glimmer', T.F32, False, TEXT, 512, 4, 2, 64, 5, special=SPECIAL)
        if llama:
            lib = os.path.join(llama, 'build', 'bin')
            run('c++', '-O2', '-o', at('seen'), os.path.join(os.path.dirname(os.path.abspath(__file__)), 'seen.cpp'), *('-I' + os.path.join(llama, p) for p in ('include', 'ggml/include', 'tools/mtmd', 'vendor')),
                '-L' + lib, '-lmtmd', '-lllama', '-lggml', '-lggml-base', '-Wl,-rpath,' + lib)
        for n, (w, h) in enumerate(SIZES): picture(at(f'{n}.png'), w, h, n)
        films = [f'film{n}.{f[4]}' for n, f in enumerate(FILMS)]
        for n, f in enumerate(FILMS): film(at(films[n]), *f[:4])
        # Where a file doesn't say how many frames it has, llama.cpp picks others than for the same video in a file
        # that does. blama counts them, so it is compared with that one.
        twins = [os.path.splitext(f)[0] + '-twin.mp4' for f in films]
        for f, twin in zip(films, twins): run('ffmpeg', '-v', 'error', '-y', '-i', at(f), '-c', 'copy', at(twin))
        for n, shape in enumerate(SHAPES):
            eyes(at(f'eyes{n}.gguf'), *shape); eyes(at(f'full{n}.gguf'), *shape, full=True)
            for i in range(len(SIZES) + len(FILMS)):
                still = i < len(SIZES)
                shown = f'{i}.png' if still else films[i - len(SIZES)]
                def look(*more, file='eyes'):
                    r = run(blama, at('text.gguf'), '--mmproj', at(f'{file}{n}.gguf'), '--image' if still else '--video', at(shown), '--image-max-tokens', str(MOST), '--dump', at('out'), *more)
                    if '--cuda' in more and b'Ichor looks at pictures' not in r.stderr: sys.exit(r.stderr.decode(errors='replace'))
                    return np.fromfile(at('out'), np.float32).reshape(-1, TEXT)
                w, h = SIZES[i] if still else FILMS[i - len(SIZES)][:2]
                own, name = look(), f'{shape[5].name}{shape[6]} {w}x{h}{"" if still else " video"}'
                if llama:
                    run(at('seen'), at('text.gguf'), at(f'eyes{n}.gguf'), at(shown if still else twins[i - len(SIZES)]), str(MOST), at('out'))
                    far = off(own, np.fromfile(at('out'), np.float32).reshape(-1, TEXT))
                    # ffmpeg shrinks the frames of a video for blama, and rounds a little differently.
                    check(f'{name}: {len(own)} vectors, off from llama.cpp by', far < (0.1 if shape[5] != T.F32 else 2e-3 if still else 0.05), f' {far:.1e} of the spread')
                if options:
                    # The processor rounds vectors to 8 bits before packed weights, and a card doesn't, so it gets full ones.
                    far = off(look(*options), look(file='full'))
                    check(f'{name}: {len(own)} vectors, off from the processor by', far < 5e-3, f' {far:.1e} of the spread')
        # The same reply over the API, without looking at the picture twice.
        see = ['--mmproj', at('eyes0.gguf')]
        url = lambda n: 'data:image/png;base64,' + base64.b64encode(open(at(f'{n}.png'), 'rb').read()).decode()
        def talk(port): return [ask(port, url(0)), ask(port, url(0)), ask(port, url(1)), ask(port, 'data:image/png;base64,AAAA'), ask(port, 'https://example.com/a.png'), ask(port, url(1), url(0)), ask(port, url(0), text='\U0010fffe What \U0010fffe1\U0010fffe is this?'), letter(port, url(0))]
        reel = 'data:video/mp4;base64,' + base64.b64encode(open(at(films[0]), 'rb').read()).decode()
        def watch(port): return [ask(port, reel), ask(port, url(1)), ask(port, reel), ask(port, reel, url(0)), ask(port, 'data:video/mp4;base64,AAAA'), ask(port, 'https://example.com/a.mp4')]
        one, again, other, broken, far, two, odd, claude = served([blama, at('text.gguf'), *see, *options, '--serve'], talk)
        check('API: the same picture is read once', one[0] == 200 and one[:2] == again[:2] and one[2] == 0 and again[2] > 4)
        check('API: another picture is read anew', other[0] == 200 and other[2] < again[2])
        check('API: refuses damaged and distant pictures', broken[0] == 500 and far[0] == 400, f' ({broken[1]}; {far[1]})')
        # The first picture has 4 pieces, the second 30, and each a token before and after.
        check('API: two pictures in one message', two[0] == 200 and one[3] - 6 == other[3] - 32 == two[3] - 38)
        check('API: a mark in the text is no picture', odd[0] == 200 and odd[3] < one[3] + 20)
        check('API: the same picture in one of Anthropic\'s messages', claude[:2] == one[:2] and claude[3] == one[3])
        first, _, back, both, broken, _ = served([blama, at('text.gguf'), *see, *options, '--serve'], watch)
        check('API: a video gives the same reply when it comes back', first[0] == 200 and first[:2] == back[:2])
        check('API: a video and a picture in one message', both[0] == 200 and both[3] == first[3] + 6)
        check('API: refuses a damaged video', broken[0] == 500, f' ({broken[1]})')
        blind = served([blama, at('text.gguf'), *options, '--serve'], lambda port: ask(port, url(0)))
        check('API: says how to see', blind[0] == 400 and '--mmproj' in blind[1])
        if llama:
            # Whole replies, as tokens. A picture comes first, as with --image.
            texts = ['What is this?', 'Tell me more, please.']
            mine = [run(blama, at('text.gguf'), *see, '--image', at(f'{n}.png'), '--tokens', '-n', '12', '-p', t, *options).stdout.split(b'greedy')[1].split() for n in range(len(SIZES)) for t in texts]
            mine += [run(blama, at('text.gguf'), *see, '--video', at(f), '--tokens', '-n', '12', '-p', t, *options).stdout.split(b'greedy')[1].split() for f in films for t in texts]
            def complete(port):
                marker, out = json.load(urllib.request.urlopen(f'http://127.0.0.1:{port}/props'))['media_marker'], []
                for f in [f'{n}.png' for n in range(len(SIZES))] + twins:
                    for t in texts:
                        body = {'prompt': {'prompt_string': marker + t, 'multimodal_data': [base64.b64encode(open(at(f), 'rb').read()).decode()]}, 'n_predict': 12, 'temperature': 0, 'return_tokens': True}
                        out.append(post(port, '/completion', body)['tokens'])
                return out
            theirs = served([os.path.join(llama, 'build', 'bin', 'llama-server'), '-m', at('text.gguf'), *see, '--port'], complete)
            same = sum([int(x) for x in a] == b for a, b in zip(mine, theirs))
            check(f'the same tokens as llama.cpp in {same} of {len(mine)} replies', same == len(mine) and len({str(a) for a in mine}) > 1)
    sys.exit(bad > 0)
