#!/usr/bin/env python3
"""Convert the Mistral-Multimodal-Embed tokenizer.json (byte-level BPE, Tekken style) to a compact binary for C.

Layout (little endian):  "MM2T", u32 n_vocab, u32 n_merges, u32 n_ranges
  n_vocab  x { u16 length, raw bytes }                    token id = index (length 0: special token, never matched)
  n_merges x { u32 left_id, u32 right_id, u32 result_id } merge rank = index
  n_ranges x { u32 first, u32 last, u8 flags }            Unicode classes for the pre-tokenizer regex
      flags: 1 = [\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]   2 = [\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]   4 = \\p{L}   8 = \\p{N}   16 = \\s

Usage: python mme2_tokenizer.py MODEL_DIR/tokenizer.json OUT.mm2t
(mme2_prune.py writes the same format for a pruned vocabulary, using write_tokenizer() below.)
"""
import json
import struct
import sys
import unicodedata


def bytes_to_unicode():
    """GPT-2 byte <-> printable character table (the ByteLevel pre-tokenizer alphabet)."""
    bs = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, map(chr, cs)))


WHITE_SPACE = [(9, 13), (32, 32), (0x85, 0x85), (0xA0, 0xA0), (0x1680, 0x1680), (0x2000, 0x200A),
               (0x2028, 0x2029), (0x202F, 0x202F), (0x205F, 0x205F), (0x3000, 0x3000)]


def class_ranges():
    flags_of = {}
    for cat, fl in (('Lu', 1 | 4), ('Lt', 1 | 4), ('Lm', 1 | 2 | 4), ('Lo', 1 | 2 | 4), ('Ll', 2 | 4),
                    ('Mn', 1 | 2), ('Mc', 1 | 2), ('Me', 1 | 2), ('Nd', 8), ('Nl', 8), ('No', 8)):
        flags_of[cat] = fl
    out = []
    cur, start = 0, 0
    for cp in range(0x110000):
        fl = flags_of.get(unicodedata.category(chr(cp)), 0)
        for a, b in WHITE_SPACE:
            if a <= cp <= b:
                fl |= 16
        if fl != cur:
            if cur:
                out.append((start, cp - 1, cur))
            cur, start = fl, cp
    if cur:
        out.append((start, 0x10FFFF, cur))
    return out


def write_tokenizer(dst, tokens, merges):
    """tokens: list of bytes (b'' for specials); merges: list of (left_id, right_id, result_id)."""
    ranges = class_ranges()
    with open(dst, 'wb') as f:
        f.write(b'MM2T' + struct.pack('<III', len(tokens), len(merges), len(ranges)))
        for tok in tokens:
            f.write(struct.pack('<H', len(tok)) + tok)
        for m in merges:
            f.write(struct.pack('<III', *m))
        for a, b, fl in ranges:
            f.write(struct.pack('<IIB', a, b, fl))


def load_hf(path):
    t = json.load(open(path, encoding='utf8'))
    model = t['model']
    if model['type'] != 'BPE':
        raise SystemExit('expected a BPE tokenizer')
    vocab = model['vocab']
    u2b = {c: b for b, c in bytes_to_unicode().items()}
    special = {a['id'] for a in t['added_tokens'] if a.get('special')}
    tokens = [b''] * len(vocab)
    for tok, i in vocab.items():
        tokens[i] = b'' if i in special else bytes(u2b[c] for c in tok)
    merges = []
    for m in model['merges']:
        a, b = m if isinstance(m, list) else m.split(' ')
        merges.append((vocab[a], vocab[b], vocab[a + b]))
    return tokens, merges


def main():
    tokens, merges = load_hf(sys.argv[1])
    write_tokenizer(sys.argv[2], tokens, merges)
    print(f'{len(tokens)} tokens, {len(merges)} merges -> {sys.argv[2]}')


if __name__ == '__main__':
    main()
