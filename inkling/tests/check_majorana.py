#!/usr/bin/env python3
"""Compares tests/mj_test output with decode.py (the reference decoder shipped with Majorana-1).
   python3 -I tests/check_majorana.py DECODE_PY PACKED_DIR LAYER proj code idx PREFIX"""
import sys, importlib.util, numpy as np, torch
from safetensors import safe_open
dec_py, packed, L, proj, code, idx, prefix = sys.argv[1:8]
spec = importlib.util.spec_from_file_location("decode", dec_py); d = importlib.util.module_from_spec(spec); spec.loader.exec_module(d)
idx = int(idx)
dev = torch.device("cpu")
cb = d.load_file(f"{packed}/packed/experts/codebook.safetensors", device="cpu")
lut = d._build_v4cc_lut(cb["v4cc.t256"], dev) if code.startswith("v4") else d._build_v1_lut(cb[f"v1.e.k{int(code[3:])//100}"], int(code[3:])//100, dev)
with safe_open(f"{packed}/packed/experts/L{int(L):02d}.safetensors", "pt") as f:
    g = lambda s: f.get_tensor(f"{proj}.{code}.{s}")[idx:idx+1]
    rb = __import__("json").loads(f.metadata()["rot_blocks"])[proj]
    m, n = d.PROJ_SHAPE[proj]
    bpw = d.V4_RATES[code] if code.startswith("v4") else float(d.V1_RATES[code])
    W = d._decode_batch(g("trellis"), g("wave_gamma"), g("wscale"), g("su_bits"), g("sv_bits"), lut, matrix_shape=(m, n),
                        bits_per_weight=bpw, vector_size=4 if code.startswith("v4") else 1, rot_in_blk=rb[0], rot_out_blk=rb[1])[0].numpy()
Wc = np.fromfile(prefix + ".W.f32", dtype=np.float32).reshape(m, n)
x = np.fromfile(prefix + ".x.f32", dtype=np.float32).reshape(-1, n)
y = np.fromfile(prefix + ".y.f32", dtype=np.float32).reshape(-1, m)
rel = lambda a, b: float(np.linalg.norm(a - b) / np.linalg.norm(b))
print(f"{proj}.{code}[{idx}]  |W|={np.linalg.norm(W):.4f}  W rel err {rel(Wc, W):.3e}   matmul rel err {rel(y, x @ W.T):.3e}")
