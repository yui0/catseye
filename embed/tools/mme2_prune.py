#!/usr/bin/env python3
"""Shrink Mistral-Multimodal-Embed-1B for small deployments (browser / WASM): prune the vocabulary and drop the
video encoder. The token table is 131072 x 1792 (235M weights, 19% of the model) and most rows are never used by a
Japanese / English application. Output: a bf16 model.safetensors plus a matching .mm2t tokenizer; quantize the
result with `mme2 -m OUT_DIR [-3] quantize Q_DIR/model.safetensors`.

  vocabulary : keeps <unk>, <s>, </s> (ids 0..2), the 256 single-byte tokens, the results of BPE merges (in merge
               order, which is roughly frequency order) whose text is made of allowed characters (a token may
               start or end in the middle of one: byte-level BPE cuts most Japanese characters), up to --ascii
               / --cjk tokens of each kind, every token the optional --corpus files need, and the parts those
               tokens are built from. Other words fall back to shorter pieces or single bytes (the embedding
               still works, a little less sharply). The other ~1000 special tokens are dropped. Tokens are
               renumbered densely.
  allowed    : ASCII, kana, full-width forms, general punctuation, and the ideographs that exist in Shift_JIS
               (--all-latin also keeps accented Latin / Cyrillic / Greek).

Usage: python mme2_prune.py HF_DIR OUT_DIR [--ascii 30000] [--cjk 30000] [--all-latin] [--corpus FILE ...]
Needs: pip install safetensors torch tokenizers
"""
import argparse
import json
import os
import re
import sys

import torch
from safetensors import safe_open
from safetensors.torch import save_file

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mme2_tokenizer as mt  # noqa: E402


def jis(c):
    try:
        c.encode('shift_jis')
        return True
    except UnicodeEncodeError:
        return False


def char_ok(c, all_latin):
    o = ord(c)
    if o < 128:
        return True
    return (0x3000 <= o <= 0x30ff or 0xff00 <= o <= 0xffef or 0x2010 <= o <= 0x206f or o in (0xa0, 0xb7, 0xd7, 0xf7)
            or (0x4e00 <= o <= 0x9fff and jis(c))
            or (all_latin and (0xc0 <= o <= 0x24f or 0x370 <= o <= 0x52f)))


def allowed_fragments(all_latin):
    """Byte strings that can start (prefixes) or end (suffixes) a token inside an allowed character: byte-level BPE
    cuts most Japanese characters into pieces, and those pieces are what the tokenizer is made of."""
    pre, suf = set(), set()
    ranges = [(0x80, 0x24f), (0x370, 0x52f), (0x2010, 0x206f), (0x3000, 0x30ff), (0x4e00, 0x9fff), (0xff00, 0xffef)]
    for lo, hi in ranges:
        for o in range(lo, hi + 1):
            c = chr(o)
            if not char_ok(c, all_latin):
                continue
            b = c.encode('utf8')
            for k in range(1, len(b)):
                pre.add(b[:k])
                suf.add(b[k:])
    return pre, suf


def kind(tok, frags, all_latin):
    """'ascii', 'cjk' or None (not allowed) for a token's bytes. A token may begin / end in the middle of an allowed character."""
    pre, suf = frags
    i, n = 0, len(tok)
    while i < n and 0x80 <= tok[i] < 0xc0:
        i += 1
    if i and tok[:i] not in suf:
        return None
    while i < n:
        c = tok[i]
        ln = 1 if c < 0x80 else 2 if c >> 5 == 6 else 3 if c >> 4 == 14 else 4 if c >> 3 == 30 else 0
        if not ln:
            return None
        if i + ln > n:
            if tok[i:] not in pre:
                return None
            i = n
            break
        try:
            ch = tok[i:i + ln].decode('utf8')
        except UnicodeDecodeError:
            return None
        if not char_ok(ch, all_latin):
            return None
        i += ln
    if all(b < 128 for b in tok):
        # ASCII: words (optionally with a leading space) and short symbol / digit pieces; the long identifiers,
        # indentation runs and URL fragments of code are what fills the rest of the vocabulary
        return 'ascii' if re.fullmatch(rb' ?[A-Za-z]+', tok) or len(tok) <= 4 else None
    return 'cjk'


def renumber(name, prefix, drop):
    """Layer tensors of a thinned tower are renumbered densely; 'drop' marks a removed layer; None = not a layer tensor."""
    if not name.startswith(prefix):
        return None
    idx, rest = name[len(prefix):].split('.', 1)
    idx = int(idx)
    if idx in drop:
        return 'drop'
    return f'{prefix}{idx - sum(1 for d in drop if d < idx)}.{rest}'


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('hf_dir')
    ap.add_argument('out_dir')
    ap.add_argument('--ascii', type=int, default=30000, help='merge results made of ASCII only to keep')
    ap.add_argument('--cjk', type=int, default=30000, help='merge results with Japanese / extra characters to keep')
    ap.add_argument('--all-latin', action='store_true', help='also allow accented Latin, Greek and Cyrillic')
    ap.add_argument('--drop-text', default='', help='comma separated text layers to remove, e.g. 3,7,11 (accuracy drops, size -1/14 each)')
    ap.add_argument('--drop-vision', default='', help='comma separated vision layers to remove (size -1/24 each)')
    ap.add_argument('--corpus', nargs='*', default=[], help='text files whose tokens must stay in the vocabulary')
    a = ap.parse_args()

    tokens, merges = mt.load_hf(os.path.join(a.hf_dir, 'tokenizer.json'))
    n_old = len(tokens)
    keep = {0, 1, 2}
    by_bytes = {t: i for i, t in enumerate(tokens) if t}
    for b in range(256):
        keep.add(by_bytes[bytes([b])])
    counts = {'ascii': 0, 'cjk': 0}
    limit = {'ascii': a.ascii, 'cjk': a.cjk}
    frags = allowed_fragments(a.all_latin)
    for left, right, res in merges:
        if res in keep:
            continue  # several merges can lead to the same token: count it once
        k = kind(tokens[res], frags, a.all_latin)
        if k and counts[k] < limit[k]:
            counts[k] += 1
            keep.add(res)
    if a.corpus:
        from tokenizers import Tokenizer
        tk = Tokenizer.from_file(os.path.join(a.hf_dir, 'tokenizer.json'))
        for path in a.corpus:
            for line in open(path, encoding='utf8'):
                keep.update(tk.encode(line.rstrip('\n')).ids)
    # closure: every kept merge result needs both of its parts
    made = {res: (l, r) for l, r, res in merges}
    stack = list(keep)
    while stack:
        t = stack.pop()
        if t in made:
            for p in made[t]:
                if p not in keep:
                    keep.add(p)
                    stack.append(p)
    order = sorted(keep)
    new_id = {old: i for i, old in enumerate(order)}
    new_tokens = [tokens[o] if o > 2 else b'' for o in order]
    new_merges = [(new_id[l], new_id[r], new_id[res]) for l, r, res in merges if l in new_id and r in new_id and res in new_id]
    print(f'vocabulary {n_old} -> {len(order)} tokens, merges {len(merges)} -> {len(new_merges)}')

    drop_text = {int(x) for x in a.drop_text.split(',') if x}
    drop_vision = {int(x) for x in a.drop_vision.split(',') if x}
    os.makedirs(a.out_dir, exist_ok=True)
    tensors = {}
    with safe_open(os.path.join(a.hf_dir, 'model.safetensors'), 'pt') as f:
        for key in f.keys():
            name = key
            if name.startswith('temporal_encoder.'):
                continue
            name = renumber(name, 'text_model.layers.', drop_text) or renumber(name, 'vision_model.layers.', drop_vision) or name
            if name == 'drop':
                continue
            t = f.get_tensor(key)
            if name == 'text_model.embed_tokens.weight':
                t = t[torch.tensor(order)].contiguous()
            tensors[name] = t
    save_file(tensors, os.path.join(a.out_dir, 'model.safetensors'), metadata={'format': 'pt'})
    mt.write_tokenizer(os.path.join(a.out_dir, 'tokenizer.mm2t'), new_tokens, new_merges)
    json.dump(order, open(os.path.join(a.out_dir, 'vocab_order.json'), 'w'))  # new id i = old id order[i] (mme2_distill.py)
    size = os.path.getsize(os.path.join(a.out_dir, 'model.safetensors'))
    print(f'wrote {a.out_dir}/model.safetensors ({size / 1e6:.0f} MB) and tokenizer.mm2t')


if __name__ == '__main__':
    main()
