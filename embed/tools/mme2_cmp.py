#!/usr/bin/env python3
"""Compares the vectors of two mme2 model dirs (e.g. the Q4_0 one and a trellis-coded one) on the same inputs.
   python3 tools/mme2_cmp.py MME2_BIN BASE_DIR TEST_DIR [--images f1 f2 ...] [--texts "a" "b" ...] [-k TOK] [-j N]
Prints the cosine of every test vector with its baseline vector, the correlation of the pairwise similarities, and how many
nearest neighbours agree (the numbers that matter for search)."""
import argparse, os, struct, subprocess, tempfile
import numpy as np

def image_vecs(exe, model, files, j):
    cache = tempfile.mktemp(suffix=".mm2c")
    subprocess.run([exe, "-m", model, "-C", cache, "-j", str(j), "index"] + files, check=True, stderr=subprocess.DEVNULL)
    d = open(cache, "rb").read(); os.unlink(cache)
    n = struct.unpack_from("<i", d, 4)[0]; o = 8; out = {}
    for _ in range(n):
        ln = struct.unpack_from("<i", d, o)[0]; o += 4; p = d[o:o + ln].decode(); o += ln + 8 + 8 + 4
        out[p] = np.frombuffer(d, dtype="<f4", count=1024, offset=o).copy(); o += 4096
    return [out[f] for f in files]

def text_vecs(exe, model, texts, tok, j):
    out = []
    for t in texts:
        r = subprocess.run([exe, "-m", model, "-k", tok, "-j", str(j), "-t", "vec", t], capture_output=True, text=True, check=True)
        out.append(np.array(r.stdout.split(), dtype=np.float32))
    return out

def report(name, a, b):
    a = np.array(a); b = np.array(b)
    cos = (a * b).sum(1) / np.linalg.norm(a, axis=1) / np.linalg.norm(b, axis=1)
    sa = a @ a.T; sb = b @ b.T; iu = np.triu_indices(len(a), 1)
    corr = np.corrcoef(sa[iu], sb[iu])[0, 1]
    np.fill_diagonal(sa, -9); np.fill_diagonal(sb, -9)
    nn = int((sa.argmax(1) == sb.argmax(1)).sum())
    print(f"{name}: cosine to baseline mean {cos.mean():.4f} min {cos.min():.4f} | pairwise-similarity correlation {corr:.4f} | nearest neighbour same {nn}/{len(a)}")
    print("   per item:", " ".join(f"{c:.3f}" for c in cos))

ap = argparse.ArgumentParser()
ap.add_argument("exe"); ap.add_argument("base"); ap.add_argument("test")
ap.add_argument("--images", nargs="*", default=[]); ap.add_argument("--texts", nargs="*", default=[])
ap.add_argument("-k", default=None); ap.add_argument("-j", type=int, default=12)
a = ap.parse_args()
if a.images: report("images", image_vecs(a.exe, a.base, a.images, a.j), image_vecs(a.exe, a.test, a.images, a.j))
if a.texts: report("texts ", text_vecs(a.exe, a.base, a.texts, a.k, a.j), text_vecs(a.exe, a.test, a.texts, a.k, a.j))
