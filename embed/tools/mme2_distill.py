#!/usr/bin/env python3
"""Shrink one tower of Mistral-Multimodal-Embed-1B to 50-100 MB by thinning layers and distilling (Colab / GPU).

Quantizing alone cannot go below ~180 MB (image) / ~350 MB (text): see README.mme2.ja.md. Removing layers without
retraining destroys the output (cosine 0.98 -> 0.57 for 4 of 24 layers). This script keeps N layers of one tower, then
trains them so that the output vector matches the full model's vector (teacher = the original model, no labels needed:
any images / any sentences will do). The last part of the training sees Q4_0 fake-quantized weights (QAT), so the final
`mme2 quantize` costs little accuracy. The result is a bf16 model.safetensors in the original layout with renumbered
layers, which mme2 / mme2_web load directly (`mme2 -m OUT quantize Q/model.safetensors` makes the Q4 file).

  image: python mme2_distill.py HF_DIR OUT_DIR --tower image --layers 8 --images hf:timm/mini-imagenet
  text : python mme2_prune.py HF_DIR PRUNED --ascii 10000 --cjk 10000        # writes vocab_order.json + tokenizer.mm2t
         python mme2_distill.py HF_DIR OUT_DIR --tower text --layers 3 --vocab PRUNED --texts a.txt b.txt

Size (Q4_0 = 4.5 bit): image 4 MB + 9.4 MB per layer (8 layers ~80 MB); text 1 MB + 22 MB per layer + 1.0 MB per 1000
vocabulary entries (3 layers, 20k words ~87 MB).
Needs: torch (CUDA), transformers, safetensors, tokenizers, opencv-python-headless, pillow, datasets (hf: sources).
"""
import os
os.environ.setdefault('MALLOC_ARENA_MAX', '2')  # glibc keeps a heap per thread: image decoding in a thread would bloat the RSS
import argparse
import glob
import importlib
import json
import math
import os
import random
import sys
import tempfile
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import save_file, load_file

MEAN = (0.48145466, 0.4578275, 0.40821073)
STD = (0.26862954, 0.26130258, 0.27577711)
GRID = 28
HERE = os.path.dirname(os.path.abspath(__file__))


# ---- model ------------------------------------------------------------------------------------

def ram():
    try:
        import psutil
        return f'host RAM {psutil.Process().memory_info().rss / 1e9:.1f} GB'
    except Exception:
        return ''


def load_model(hf_dir, device='cuda', keep=None):
    """The original PyTorch implementation shipped with the checkpoint (as mme2_reference.py loads it), built and loaded
    directly on the GPU in float32 so that the host RAM (12 GB on Colab) never holds the 1.2 B parameters. keep = 'image' /
    'text': the other tower is dropped right after loading (its weights are not needed)."""
    pkg = tempfile.mkdtemp()
    os.makedirs(os.path.join(pkg, 'mistral_mm'))
    for f in ('configuration_mistral_contrastive.py', 'modeling_mistral_contrastive.py'):
        os.symlink(os.path.abspath(os.path.join(hf_dir, f)), os.path.join(pkg, 'mistral_mm', f))
    open(os.path.join(pkg, 'mistral_mm', '__init__.py'), 'w').close()
    sys.path.insert(0, pkg)
    cfg_mod = importlib.import_module('mistral_mm.configuration_mistral_contrastive')
    mod = importlib.import_module('mistral_mm.modeling_mistral_contrastive')
    cfg = cfg_mod.MistralContrastiveConfig(**{k: v for k, v in json.load(open(os.path.join(hf_dir, 'config.json'))).items()
                                              if k not in ('auto_map', 'model_type', 'transformers_version')})
    with torch.device(device):
        model = mod.MistralContrastiveModel(cfg)
    sd = load_file(os.path.join(hf_dir, 'model.safetensors'), device=device)
    missing, unexpected = model.load_state_dict(sd, strict=False)
    print('load: missing', len(missing), 'unexpected', len(unexpected), ram(), flush=True)
    del sd
    if keep:
        other = model.text_model if keep == 'image' else model.vision_model
        for p in other.parameters():
            p.data = p.data.new_empty(0)
    torch.cuda.empty_cache()
    return model.eval()


def tower_of(model, tower):
    return model.vision_model if tower == 'image' else model.text_model


def default_keep(total, n):
    """n layers spread evenly over `total`, always including the first and the last."""
    if n >= total:
        return list(range(total))
    return sorted({round(i * (total - 1) / (n - 1)) for i in range(n)}) if n > 1 else [total - 1]


# ---- Q4_0 fake quantization (same scale rule as cats_q4_0_quantize_row without the refine search) -------------

def fake_q4_0(w):
    shape = w.shape
    b = w.float().reshape(-1, 32)
    mx = b.gather(1, b.abs().argmax(1, keepdim=True))
    d = (mx / -8.0).half().float()
    inv = torch.where(d != 0, 1.0 / d, torch.zeros_like(d))
    q = torch.clamp(torch.floor(b * inv + 8.5), 0, 15)
    wq = ((q - 8) * d).reshape(shape)
    return w + (wq.to(w.dtype) - w).detach()  # straight-through estimator


def fake_q3_0(w):
    """Q3_0 as cats_q3_0_quantize_row: levels -4..3, scale from max/-4, then the least-squares scale for those levels."""
    shape = w.shape
    b = w.float().reshape(-1, 32)
    mx = b.gather(1, b.abs().argmax(1, keepdim=True))
    d0 = mx / -4.0
    inv = torch.where(d0 != 0, 1.0 / d0, torch.zeros_like(d0))
    v = torch.clamp(torch.round(b * inv), -4, 3)
    sqq = (v * v).sum(1, keepdim=True)
    d = torch.where(sqq > 0, (b * v).sum(1, keepdim=True) / sqq.clamp(min=1), d0).half().float()
    wq = (v * d).reshape(shape)
    return w + (wq.to(w.dtype) - w).detach()


def fake_q2_0(w):
    """Q2_0 as cats_q2_0_quantize_row: levels (q - 1.5) * d, the scale searched over 23 candidates (0.5 .. 1.6 of max/1.5)
    with the least-squares scale for each, keeping the one with the smallest block error."""
    shape = w.shape
    b = w.detach().float().reshape(-1, 32)
    amax = b.abs().amax(1, keepdim=True)
    best_err = torch.full_like(amax, float('inf'))
    best = torch.zeros_like(b)
    for t in range(23):
        d0 = (amax / 1.5 * (0.5 + 0.05 * t)).clamp(min=1e-12)
        lv = torch.clamp(torch.floor(b / d0 + 2.0), 0, 3) - 1.5
        sqq = (lv * lv).sum(1, keepdim=True)
        d = ((b * lv).sum(1, keepdim=True) / sqq.clamp(min=1e-12)).half().float()
        q = lv * d
        err = ((q - b) ** 2).sum(1, keepdim=True)
        m = err < best_err
        best_err = torch.where(m, err, best_err)
        best = torch.where(m, q, best)
    return w + (best.reshape(shape).to(w.dtype) - w).detach()


FQ = {4: fake_q4_0, 3: fake_q3_0, 2: fake_q2_0}


class QAT:
    on = False


def patch_qat(module, bits, mlp_bits):
    """Linear / Embedding weights whose input dim is a multiple of 32 are what `mme2 quantize` turns into Q4_0 / Q3_0 / Q2_0.
    The MLP matrices (gate / up / down) may use fewer bits than the rest (mme2 quantize -Z mlp)."""
    n = 0
    for name, m in module.named_modules():
        if isinstance(m, (nn.Linear, nn.Embedding)) and m.weight.shape[1] % 32 == 0:
            fq = FQ[mlp_bits if '.mlp.' in '.' + name + '.' else bits]
            if isinstance(m, nn.Linear):
                m.forward = (lambda mm, f: lambda x: F.linear(x, f(mm.weight) if QAT.on else mm.weight, mm.bias))(m, fq)
            else:
                m.forward = (lambda mm, f: lambda ids: F.embedding(ids, f(mm.weight) if QAT.on else mm.weight))(m, fq)
            n += 1
    return n


# ---- data -------------------------------------------------------------------------------------

def preprocess_image(img, size, crop):
    import cv2
    img = np.asarray(img.convert('RGB'), dtype=np.float32) / 255.0
    h, w = img.shape[:2]
    if crop and random.random() < 0.5:
        s = random.uniform(0.6, 1.0)
        ch, cw = max(int(h * s), 1), max(int(w * s), 1)
        y, x = random.randint(0, h - ch), random.randint(0, w - cw)
        img = img[y:y + ch, x:x + cw]
        h, w = ch, cw
    scale = size / max(h, w)
    nh, nw = max(round(h * scale), 1), max(round(w * scale), 1)
    nh, nw = ((nh - 1) // GRID + 1) * GRID, ((nw - 1) // GRID + 1) * GRID
    img = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)
    t = torch.from_numpy(img).permute(2, 0, 1).contiguous()
    return (t - torch.tensor(MEAN)[:, None, None]) / torch.tensor(STD)[:, None, None]


class ImageStream(torch.utils.data.IterableDataset):
    def __init__(self, source, size, skip=0, limit=None):
        self.source, self.size, self.skip, self.limit = source, size, skip, limit

    def __iter__(self):
        from PIL import Image
        info = torch.utils.data.get_worker_info()
        wid, nw = (info.id, info.num_workers) if info else (0, 1)
        random.seed(time.time_ns() % 2**31 + wid)
        n = 0
        if self.source.startswith('hf:'):
            # downloaded once to disk and memory-mapped (hf:NAME[:SPLIT]); hfs:NAME streams instead (slow, big RAM)
            from datasets import load_dataset
            name, _, split = self.source[3:].partition(':')
            ds = load_dataset(name, split=split or 'train')
            perm = random.Random(0).sample(range(len(ds)), len(ds))  # fixed: the first 128 are the evaluation set
            pool = perm[:128] if self.limit else perm[128:]
            while True:
                if not self.limit:
                    random.shuffle(pool)
                for i in pool[wid::nw]:
                    ex = ds[i]
                    try:
                        yield preprocess_image(ex.get('image') or ex.get('img'), self.size, self.limit is None)
                    except Exception as e:  # a broken sample must not stop a long run
                        print('skip image:', e)
                    n += 1
                    if self.limit and n >= self.limit:
                        return
        elif self.source.startswith('hfs:'):
            from datasets import load_dataset
            name, _, split = self.source[4:].partition(':')
            ds = load_dataset(name, split=split or 'train', streaming=True)
            ds = ds.shuffle(seed=wid, buffer_size=200)
            for i, ex in enumerate(ds):
                if i % nw != wid or i < self.skip:
                    continue
                img = ex.get('image') or ex.get('img')
                try:
                    yield preprocess_image(img, self.size, self.limit is None)
                except Exception as e:
                    print('skip image:', e)
                n += 1
                if self.limit and n >= self.limit:
                    return
        else:
            files = sorted(f for ext in ('jpg', 'jpeg', 'png', 'webp', 'bmp')
                           for f in glob.glob(os.path.join(self.source, '**', f'*.{ext}'), recursive=True))
            if not files:
                raise SystemExit(f'no images in {self.source}')
            while True:
                random.shuffle(files)
                for i, f in enumerate(files):
                    if i % nw != wid:
                        continue
                    try:
                        yield preprocess_image(Image.open(f), self.size, self.limit is None)
                    except Exception as e:
                        print('skip', f, e)
                    n += 1
                    if self.limit and n >= self.limit:
                        return
                if self.limit:
                    return


class Prefetch:
    """Batches from an ImageStream made by one background thread. (DataLoader worker processes fork the whole process,
    which already holds both models in RAM: Colab's OOM killer ends them. A streamed dataset has one shard anyway.)"""

    def __init__(self, stream, bs, depth=3):
        import queue
        import threading
        self.q = queue.Queue(depth)

        def run():
            try:
                batch = []
                for x in stream:
                    batch.append(x)
                    if len(batch) == bs:
                        self.q.put(batch)
                        batch = []
                self.q.put(None)
            except BaseException as e:  # hand the error to the training loop
                self.q.put(e)
        threading.Thread(target=run, daemon=True).start()

    def __next__(self):
        b = self.q.get()
        if isinstance(b, BaseException):
            raise b
        if b is None:
            raise SystemExit('the image source ran out')
        return b


class TextBatches:
    """Token id lists of equal length per batch (no padding: pooling and causal attention then need no mask)."""

    def __init__(self, files, tokenizer_json, max_tokens=64, max_lines=400000):
        from tokenizers import Tokenizer
        self.tk = Tokenizer.from_file(tokenizer_json)
        lines = []
        for f in files:
            for line in open(f, encoding='utf8'):
                line = line.strip()
                if 2 <= len(line) <= 400:
                    lines.append(line)
        random.shuffle(lines)
        lines = lines[:max_lines]
        self.groups = {}
        for line in lines:
            ids = self.tk.encode(line).ids
            if 2 in ids and ids.index(2) == len(ids) - 1 and len(ids) <= max_tokens:
                self.groups.setdefault(len(ids), []).append(ids)
        self.sizes = [(n, len(g)) for n, g in self.groups.items()]
        print(f'text: {sum(len(g) for g in self.groups.values())} sentences, {len(self.groups)} lengths')

    def batch(self, bs):
        n = random.choices([s for s, _ in self.sizes], weights=[c for _, c in self.sizes])[0]
        g = self.groups[n]
        return [random.choice(g) for _ in range(bs)]


def load_mapper(vocab_dir, tokenizer_json):
    """old token id -> list of new ids (a token that was pruned away falls back to its bytes, like the C tokenizer does
    with shorter pieces; close enough for training)."""
    sys.path.insert(0, HERE)
    import mme2_tokenizer as mt
    tokens, _ = mt.load_hf(tokenizer_json)
    order_file = os.path.join(vocab_dir, 'vocab_order.json')
    if os.path.exists(order_file):
        order = json.load(open(order_file))
    else:  # an older mme2_prune.py: recover new id -> old id from the pruned tokenizer's token bytes
        import struct
        data = open(os.path.join(vocab_dir, 'tokenizer.mm2t'), 'rb').read()
        assert data[:4] == b'MM2T'
        n_vocab = struct.unpack_from('<I', data, 4)[0]
        pos, new_tokens = 16, []
        for _ in range(n_vocab):
            ln = struct.unpack_from('<H', data, pos)[0]
            new_tokens.append(data[pos + 2:pos + 2 + ln])
            pos += 2 + ln
        by_bytes = {t: i for i, t in enumerate(tokens) if t}
        order = [0, 1, 2] + [by_bytes[t] for t in new_tokens[3:]]
        print('vocab_order.json not found: rebuilt from tokenizer.mm2t', len(order), flush=True)
    new_id = {o: i for i, o in enumerate(order)}
    byte_new = {}
    for i, t in enumerate(tokens):
        if len(t) == 1 and i in new_id:
            byte_new[t[0]] = new_id[i]
    cache = {}

    def mapper(ids):
        out = []
        for t in ids:
            if t in new_id:
                out.append(new_id[t])
            else:
                if t not in cache:
                    cache[t] = [byte_new[b] for b in tokens[t]] or [new_id[1]]
                out.extend(cache[t])
        return out
    return order, mapper


# ---- training ---------------------------------------------------------------------------------

def features(model, tower, batch, device):
    if tower == 'image':
        return model.get_image_features([x.to(device, non_blocking=True) for x in batch])
    return model.get_text_features(torch.tensor(batch, device=device))


def loss_fn(s, t):
    s, t = F.normalize(s.float(), dim=-1), F.normalize(t.float(), dim=-1)
    cos = (s * t).sum(-1)
    gram = F.mse_loss(s @ s.T, t @ t.T)  # keep the neighbour structure of the batch (what a search ranks by)
    return (1 - cos).mean() + gram, cos.mean().item()


@torch.no_grad()
def evaluate(teacher, student, tower, batches, device, amp, tdtype):
    cs, ts, ss = [], [], []
    for b in batches:
        with torch.autocast('cuda', dtype=amp):
            ss.append(F.normalize(features(student, tower, b[1], device).float(), dim=-1))
            ts.append(F.normalize(features(teacher, tower, b[0], device).float(), dim=-1))
    s, t = torch.cat(ss), torch.cat(ts)
    cos = (s * t).sum(-1)
    # does the student rank like the teacher? (top-1 neighbour agreement among the evaluation items)
    a = (s @ s.T).fill_diagonal_(-2).argmax(1)
    b = (t @ t.T).fill_diagonal_(-2).argmax(1)
    return cos.mean().item(), cos.min().item(), (a == b).float().mean().item()


def export(student, model_ref_file, tower, kept, out_dir, step=None, done=False, extra=None):
    """bf16 tensors with the original names (layers renumbered 0..n-1); checked against the original file."""
    prefix = 'vision_model.' if tower == 'image' else 'text_model.'
    sd = {k: v for k, v in student.state_dict().items() if k.startswith(prefix)}
    out = {}
    with safe_open(model_ref_file, 'pt') as f:
        orig = set(f.keys())
        shapes = {k: f.get_slice(k).get_shape() for k in f.keys()}
    inv = {i: o for i, o in enumerate(kept)}
    for k, v in sd.items():
        o = k
        parts = k.split('.')
        if len(parts) > 2 and parts[1] == 'layers':
            o = '.'.join([parts[0], 'layers', str(inv[int(parts[2])])] + parts[3:])
        if o not in orig:
            print('  (not in the original, not exported)', k)
            continue
        if not (tower == 'text' and k == 'text_model.embed_tokens.weight') and list(v.shape) != shapes[o]:
            raise SystemExit(f'shape mismatch {k}: {list(v.shape)} vs {shapes[o]}')
        out[k] = v.detach().to(torch.bfloat16).cpu().contiguous()
    if tower == 'image':
        ls = 'logit_scale'
        with safe_open(model_ref_file, 'pt') as f:
            if ls in f.keys():
                out[ls] = f.get_tensor(ls).to(torch.float32)
    os.makedirs(out_dir, exist_ok=True)
    json.dump({'tower': tower, 'kept_layers': kept, 'step': step, 'finished': done, **(extra or {})}, open(os.path.join(out_dir, 'distill.json'), 'w'))
    path = os.path.join(out_dir, 'model.safetensors')
    save_file(out, path, metadata={'format': 'pt'})
    n = sum(v.numel() for k, v in out.items() if v.ndim == 2 and v.shape[1] % 32 == 0)
    rest = sum(v.numel() * 2 for k, v in out.items() if not (v.ndim == 2 and v.shape[1] % 32 == 0))
    print(f'exported {path}: {os.path.getsize(path) / 1e6:.0f} MB bf16; Q4_0 will be about {(n * 18 / 32 + rest) / 1e6:.0f} MB, Q3_0 {(n * 14 / 32 + rest) / 1e6:.0f} MB, Q2_0 {(n * 10 / 32 + rest) / 1e6:.0f} MB (see --bits, --mlp-bits)')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('hf_dir')
    ap.add_argument('out_dir')
    ap.add_argument('--tower', choices=('image', 'text'), default='image')
    ap.add_argument('--layers', type=int, default=8, help='layers to keep (image: 8 ~80 MB at Q4, text: 3 ~87 MB)')
    ap.add_argument('--keep', default='', help='explicit layer numbers to keep, e.g. 0,3,6,9,12,15,19,23 (default: evenly spread)')
    ap.add_argument('--images', default='hf:timm/mini-imagenet', help='folder of images, hf:DATASET[:SPLIT] (downloaded to disk once) or hfs:DATASET (streamed)')
    ap.add_argument('--texts', nargs='*', default=[], help='text files, one sentence per line (tower text)')
    ap.add_argument('--vocab', default='', help='mme2_prune.py output folder (vocab_order.json) for the text tower')
    ap.add_argument('--init', default='', help='continue from an earlier OUT_DIR (its model.safetensors and distill.json); optimizer state is not kept')
    ap.add_argument('--size', type=int, default=224, help='image long side while training (the web page default)')
    ap.add_argument('--steps', type=int, default=4000)
    ap.add_argument('--bs', type=int, default=32)
    ap.add_argument('--lr', type=float, default=1e-4)
    ap.add_argument('--qat', type=float, default=0.3, help='the last fraction of the steps trains with Q4_0 fake quantization (0 = off)')
    ap.add_argument('--bits', type=int, choices=(2, 3, 4), default=4, help='weight format the QAT phase imitates: 4 = Q4_0 (4.5 bit), 3 = Q3_0 (3.5 bit; mme2 -3), 2 = Q2_0 (2.5 bit; mme2 -2)')
    ap.add_argument('--mlp-bits', type=int, choices=(2, 3, 4), default=0, help='bits of the MLP matrices if different (e.g. --bits 3 --mlp-bits 2 = mme2 -3 -Z mlp); default: same as --bits')
    ap.add_argument('--eval-every', type=int, default=250)
    a = ap.parse_args()

    print('mme2_distill rev 11 (--bits 3, disk dataset, RAM log, vocab order fallback, --init, distill.json step)', flush=True)
    dev = 'cuda'
    assert torch.cuda.is_available(), 'needs a GPU (Colab: Runtime > Change runtime type > T4 or better)'
    bf16_ok = torch.cuda.get_device_capability()[0] >= 8
    amp = torch.bfloat16 if bf16_ok else torch.float16
    print('autocast', amp)
    mlp_bits = a.mlp_bits or a.bits
    os.makedirs(a.out_dir, exist_ok=True)
    orig_file = os.path.join(a.hf_dir, 'model.safetensors')

    teacher = load_model(a.hf_dir, dev, a.tower)   # float32 weights, run under autocast
    for p in teacher.parameters():
        p.requires_grad = False
    student = load_model(a.hf_dir, dev, a.tower)
    tw = tower_of(student, a.tower)
    total = len(tw.layers)
    init_json = os.path.join(a.init, 'distill.json') if a.init else ''
    if a.init and not a.keep and os.path.exists(init_json):
        kept = json.load(open(init_json))['kept_layers']
    else:
        kept = [int(x) for x in a.keep.split(',')] if a.keep else default_keep(total, a.layers)
    print(f'{a.tower}: keeping layers {kept} of {total}')
    tw.layers = nn.ModuleList([tw.layers[i] for i in kept])

    mapper = None
    init_sd = load_file(os.path.join(a.init, 'model.safetensors'), device=dev) if a.init else None
    if a.tower == 'text':
        if not a.vocab or not a.texts:
            raise SystemExit('--tower text needs --vocab PRUNED_DIR and --texts FILE...')
        order, mapper = load_mapper(a.vocab, os.path.join(a.hf_dir, 'tokenizer.json'))
        emb = tw.embed_tokens
        new = nn.Embedding(len(order), emb.weight.shape[1], device=dev)
        new.weight.data = emb.weight.data[torch.tensor(order, device=dev)].clone()
        tw.embed_tokens = new
        print('vocabulary', emb.weight.shape[0], '->', len(order))
    if init_sd:
        prefix = 'vision_model.' if a.tower == 'image' else 'text_model.'
        own = student.state_dict()
        mine = {k: v for k, v in init_sd.items() if k in own and k.startswith(prefix)}
        bad = [k for k in mine if tuple(mine[k].shape) != tuple(own[k].shape)]
        if bad or not mine:
            raise SystemExit(f'--init does not match this setup (layers / vocabulary): {bad[:3]}')
        student.load_state_dict(mine, strict=False)
        print(f'continuing from {a.init}: {len(mine)} tensors', flush=True)
        del init_sd, mine
    for p in student.parameters():
        p.requires_grad = False
    for p in tw.parameters():
        p.requires_grad = True
    student.to(dev).train()
    print('fake-quant patched modules:', patch_qat(tw, a.bits, mlp_bits))
    params = [p for p in tw.parameters() if p.requires_grad]
    print(f'trainable {sum(p.numel() for p in params) / 1e6:.0f} M parameters', flush=True)
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0, betas=(0.9, 0.98))
    scaler = torch.amp.GradScaler('cuda', enabled=(amp == torch.float16))

    # evaluation set: fixed, never trained on (images: the first samples of the stream with no augmentation)
    if a.tower == 'image':
        print('loading 128 evaluation images (the first read of the dataset takes a while)...', flush=True)
        ev = [x for x in ImageStream(a.images, a.size, 0, 128)]
        print('evaluation images:', len(ev), flush=True)
        ev_batches = [(ev[i:i + 16], ev[i:i + 16]) for i in range(0, len(ev), 16)]
        loader = Prefetch(ImageStream(a.images, a.size, 128), a.bs)
        print('waiting for the first batch...', flush=True)
    else:
        tb = TextBatches(a.texts, os.path.join(a.hf_dir, 'tokenizer.json'))
        random.seed(0)
        ev_batches = []
        for _ in range(8):
            b = [x for x in tb.batch(32) if len(mapper(x)) == len(x)][:16]
            ev_batches.append((b, [mapper(x) for x in b]))
        random.seed()

    t0 = time.time()
    print('training starts', flush=True)
    qat_from = int(a.steps * (1 - a.qat)) if a.qat > 0 else a.steps + 1
    warm = min(100, a.steps // 10)
    ema = None
    wait = 0.0  # seconds spent waiting for data (the rest is GPU work)
    for step in range(1, a.steps + 1):
        lr = a.lr * min(1.0, step / warm) * (0.5 * (1 + math.cos(math.pi * step / a.steps)) * 0.95 + 0.05)
        for g in opt.param_groups:
            g['lr'] = lr
        QAT.on = step > qat_from
        if a.tower == 'image':
            tw0 = time.time()
            batch = next(loader)
            wait += time.time() - tw0
            sbatch = batch
        else:
            batch = tb.batch(a.bs)
            sbatch = [mapper(x) for x in batch]
            if len({len(x) for x in sbatch}) != 1:  # a pruned token expanded into bytes: lengths differ, so run one at a time
                sbatch = None
        with torch.no_grad(), torch.autocast('cuda', dtype=amp):
            t = features(teacher, a.tower, batch, dev)
        if sbatch is None:
            # equal-length groups are the common case; for a mixed one train on the sentences that kept their length
            keep_i = [i for i, x in enumerate(batch) if len(mapper(x)) == len(batch[i])]
            if len(keep_i) < 4:
                continue
            sbatch = [mapper(batch[i]) for i in keep_i]
            t = t[keep_i]
        with torch.autocast('cuda', dtype=amp):
            s = features(student, a.tower, sbatch, dev)
        loss, cos = loss_fn(s, t)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        scaler.step(opt)
        scaler.update()
        ema = cos if ema is None else 0.98 * ema + 0.02 * cos
        if step % 25 == 0 or step <= 5:
            print(f'step {step}/{a.steps} loss {loss.item():.4f} cos(ema) {ema:.4f} lr {lr:.2e} {"QAT " if QAT.on else ""}'
                  f'{(time.time() - t0) / step:.2f} s/step (waiting for data {wait / step:.2f}), {ram()}, GPU {torch.cuda.max_memory_allocated() / 1e9:.1f} GB', flush=True)
        if step % a.eval_every == 0 or step == a.steps:
            student.eval()
            m, lo, nn1 = evaluate(teacher, student, a.tower, ev_batches, dev, amp, amp)
            print(f'== eval step {step}: cosine to the original mean {m:.4f} min {lo:.4f}, nearest neighbour agrees {nn1:.2f}', flush=True)
            student.train()
            export(student, orig_file, a.tower, kept, a.out_dir, step, step == a.steps, {'bits': a.bits, 'mlp_bits': mlp_bits})
    if a.tower == 'text':
        import shutil
        shutil.copy(os.path.join(a.vocab, 'tokenizer.mm2t'), os.path.join(a.out_dir, 'tokenizer.mm2t'))
    print('done; next: mme2 -m', a.out_dir, 'quantize Q4/model.safetensors')


if __name__ == '__main__':
    main()
