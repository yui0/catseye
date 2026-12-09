#!/usr/bin/env python3
"""Compares the dense tensors written by `majorana_quantize --dense-only -a f16 -e f16` with the reference decoder
   (decode.py of Majorana-1) on a sample of every kind of tensor: attention matrices, MXFP8 controllers, spine trellis
   matrices, embedding rows of each bit width, and output-head rows (incl. the per-256 gains and the chat rows).
   python3 -P tests/check_majorana_dense.py DECODE_PY PACKED_DIR OUT.safetensors"""
import sys, json, importlib.util, numpy as np, torch
from safetensors import safe_open
dec_py, packed, outp = sys.argv[1:4]
spec = importlib.util.spec_from_file_location("decode", dec_py); d = importlib.util.module_from_spec(spec); spec.loader.exec_module(d)
dev = torch.device("cpu")
out = safe_open(outp, "pt")
cb = d.load_file(f"{packed}/packed/experts/codebook.safetensors", device="cpu")
ne_luts = {K: d._build_v1_lut(cb[f"v1.s.k{K}"], K, dev) for K in (1, 2, 3, 4)}
rel = lambda a, b: float(np.linalg.norm(a.astype(np.float64) - b.astype(np.float64)) / max(np.linalg.norm(b.astype(np.float64)), 1e-30))
worst = 0.0
def report(name, got, ref):
    global worst
    e = rel(got, ref); worst = max(worst, e)
    print(f"  {name:48s} rel err {e:.3e}{'   <-- BAD' if e > 5e-3 else ''}")

short = {"gate_attn": "wgate", "wk_dv": "wk", "wv_dv": "wv", "wo_ud": "wo", "wq_du": "wq", "wr_du": "wr"}
print("attention (ne/attn.safetensors)")
with safe_open(f"{packed}/packed/ne/attn.safetensors", "pt") as fh:
    meta = fh.metadata(); data = {k: fh.get_tensor(k) for k in fh.keys()}
for spec_ in json.loads(meta["entries"]):
    key = spec_["key"]; l = int(key.split(".")[3]); nm = key.split(".")[-2]
    if l not in (0, 7, 23): continue
    pfx = spec_["pfx"]
    base = d._decode_batch(data[f"{pfx}.trellis"], data[f"{pfx}.wave_gamma"], data[f"{pfx}.wscale"], data[f"{pfx}.su_bits"], data[f"{pfx}.sv_bits"],
                           ne_luts[4], matrix_shape=(spec_["m"], spec_["n"]), bits_per_weight=4.0, vector_size=1,
                           rot_in_blk=spec_["rot_in"], rot_out_blk=spec_["rot_out"], output_scale_fp16=True)[0].to(torch.bfloat16)
    if spec_["has_rc"]:
        r = d._dequant_u8(data[f"{pfx}.r_u8"], data[f"{pfx}.r_lo"], data[f"{pfx}.r_hi"]); c = d._dequant_u8(data[f"{pfx}.c_u8"], data[f"{pfx}.c_lo"], data[f"{pfx}.c_hi"])
        base = (base.float() * r[:, None] * c.repeat_interleave(16)[None, :]).to(torch.bfloat16)
    report(f"blk.{l}.{short[nm]}", out.get_tensor(f"blk.{l}.{short[nm]}").float().numpy(), base.float().numpy())

print("spine (ne/spine.safetensors)")
with safe_open(f"{packed}/packed/ne/spine.safetensors", "pt") as fh:
    meta = fh.metadata(); data = {k: fh.get_tensor(k) for k in fh.keys()}
cn = {"attn": "q", "k": "k", "v": "v", "mlp": "m"}
n_ok = 0
for spec_ in json.loads(meta["mxfp8"]):
    p = spec_["key"].split("."); l = int(p[3])
    if l not in (10, 17): continue
    ref = d._mxfp8_dequant_bf16(data[f"{spec_['pfx']}.v"], data[f"{spec_['pfx']}.s"]).float().numpy()
    report(f"blk.{l}.ctrl_{cn[p[5]]}_{p[6].split('_')[0]}", out.get_tensor(f"blk.{l}.ctrl_{cn[p[5]]}_{p[6].split('_')[0]}").float().numpy(), ref)
for spec_ in json.loads(meta["trellis"]):
    p = spec_["key"].split("."); l = int(p[3]); pfx = spec_["pfx"]
    ref = d._decode_batch(data[f"{pfx}.trellis"], data[f"{pfx}.wave_gamma"], data[f"{pfx}.wscale"], data[f"{pfx}.su_bits"], data[f"{pfx}.sv_bits"], ne_luts[4],
                          matrix_shape=(spec_["m"], spec_["n"]), bits_per_weight=4.0, vector_size=1, rot_in_blk=spec_["rot_in"], rot_out_blk=spec_["rot_out"],
                          output_scale_fp16=True)[0].to(torch.bfloat16).float().numpy()
    nm = f"blk.{l}.{'k' if p[5] == 'k_sconv' else 'v'}_wproj"
    report(nm, out.get_tensor(nm).float().numpy(), ref)

print("embedding rows")
with safe_open(f"{packed}/packed/ne/embed.safetensors", "pt") as fh: edata = {k: fh.get_tensor(k) for k in fh.keys()}
signs_e = d._unpack_signs(edata["signs_bits"], d.HIDDEN, dev); dct9 = d._dct9(dev)
row_fmt = edata["row_format"].to(torch.int64); row_sc = edata["row_scale"].to(torch.float16)
emb_out = out.get_tensor("embed")
for K in (1, 2, 3, 4):
    rows_idx = torch.nonzero(row_fmt == K).squeeze(-1)
    sel = torch.cat([rows_idx[:800], rows_idx[-200:]]) if len(rows_idx) > 1000 else rows_idx
    pos = torch.cat([torch.arange(0, min(800, len(rows_idx))), torch.arange(max(0, len(rows_idx) - 200), len(rows_idx))]) if len(rows_idx) > 1000 else torch.arange(len(rows_idx))
    st = d._unpack_states(edata[f"pk.k{K}"].reshape(-1, 16 * K)[0:0] if False else edata[f"pk.k{K}"].reshape(len(rows_idx), 9, 16 * K)[pos].reshape(-1, 16 * K), steps=256, bits_per_weight=float(K), vector_size=1)
    hat = ne_luts[K].squeeze(-1)[st.to(torch.int64)].reshape(len(pos), d.HIDDEN) * row_sc[sel].float()[:, None]
    y = torch.einsum("ij,rid->rjd", dct9, hat.reshape(len(pos), 9, 256))
    ref = (d._fwht(y).reshape(len(pos), d.HIDDEN) * signs_e[None, :]).to(torch.bfloat16).float().numpy()
    if emb_out.dim() == 2 and sel.max() < emb_out.shape[0]:
        report(f"embed rows with {K} bit ({len(pos)} rows)", emb_out[sel.numpy()].float().numpy(), ref)
    else:
        print(f"  K={K}: rows beyond V ({sel.max()} >= {emb_out.shape[0]}), partial"); keep = sel < emb_out.shape[0]
        report(f"embed rows with {K} bit ({int(keep.sum())} rows)", emb_out[sel[keep].numpy()].float().numpy(), ref[keep.numpy()])

print("output head rows")
with safe_open(f"{packed}/packed/head/unembed.safetensors", "pt") as fh: hmeta = fh.metadata(); hdata = {k: fh.get_tensor(k) for k in fh.keys()}
rot_blk_h = int(hmeta["rot_blk"]); n_rows = int(hmeta["n_rows"]); signs_h = d._unpack_signs(hdata["signs_bits"], d.HIDDEN, dev)
order = hdata["active_order"].to(torch.int64); k_grp = hdata["k_grp"].to(torch.int64); sv = hdata["sv_f16"].to(torch.float16); nb = d.HIDDEN // 16
un = out.get_tensor("unembed")
for K in (2, 3, 4):
    g_idx = torch.nonzero(k_grp == K).squeeze(-1)[:64]
    gam = hdata[f"col_gammas.k{K}"].to(torch.float16).float().clamp_min(1e-7)
    st = d._unpack_states(hdata[f"pk.k{K}"][:64].reshape(len(g_idx) * nb, -1), steps=256, bits_per_weight=float(K), vector_size=1)
    hat_r = (ne_luts[K].squeeze(-1)[st.to(torch.int64)].reshape(len(g_idx), nb, 16, 16) * gam.view(1, nb, 1, 1)).permute(0, 2, 1, 3).reshape(len(g_idx) * 16, d.HIDDEN)
    r_rows = (g_idx[:, None] * 16 + torch.arange(16)[None, :]).reshape(-1)
    W = (d._rot_inv(hat_r, rot_blk_h) * signs_h[None, :] * sv[r_rows].float()[:, None]).to(torch.bfloat16)
    vid = order[r_rows]
    if "hgs_u8" in hdata:
        gq = d._dequant_u8(hdata["hgs_u8"][vid], hdata["hgs_lo"][vid][:, None], hdata["hgs_hi"][vid][:, None])
        W = (W.float() * gq.repeat_interleave(int(hmeta["hgs_group"]), 1)).to(torch.bfloat16)
    report(f"unembed rows of {K}-bit groups ({len(r_rows)} rows)", un[vid.numpy()].float().numpy(), W.float().numpy())
report("unembed chat rows 200000..200057", un[200000:200058].float().numpy(), hdata["chat_bf16"].float().numpy())
print(f"worst relative error {worst:.3e}  (F16 + bf16 rounding of the reference: ~1e-3 expected)")
