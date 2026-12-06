#!/usr/bin/env python3
"""Reference embeddings from the original Hugging Face implementation (float32, CPU) to check the C port.

  python mme2_reference.py HF_DIR OUT_DIR --text "a cat" "iconic windmill" --image a.png b.png

HF_DIR is the Hugging Face model folder (model.safetensors, config.json, tokenizer.json, modeling_*.py,
configuration_*.py). Its modeling code is loaded as a package, so review those two files first (they are
plain PyTorch). Writes OUT_DIR/text_N.txt and OUT_DIR/image_N.txt (1024 floats, one line) plus OUT_DIR/index.txt.
Image preprocessing follows image_transforms.py `keep_ratio` with cv2.INTER_AREA (the training resize).
Needs: torch, transformers, safetensors, tokenizers, opencv-python-headless, pillow
Compare: mme2 -m HF_DIR -k tok.mm2t vec "a cat"   against   OUT_DIR/text_0.txt
"""
import argparse
import importlib
import json
import os
import sys
import tempfile

import numpy as np
import torch
from PIL import Image
from safetensors.torch import load_file
from tokenizers import Tokenizer

MEAN = (0.48145466, 0.4578275, 0.40821073)
STD = (0.26862954, 0.26130258, 0.27577711)
GRID = 28


def load_model(hf_dir):
    # expose the two plain-PyTorch files as a package (their import is relative)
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
    model = mod.MistralContrastiveModel(cfg)
    sd = load_file(os.path.join(hf_dir, 'model.safetensors'))
    missing, unexpected = model.load_state_dict(sd, strict=False)
    print('missing', missing, 'unexpected', unexpected)
    return model.float().eval()


def preprocess(path, size=448):
    import cv2
    img = np.asarray(Image.open(path).convert('RGB'), dtype=np.float32) / 255.0
    h, w = img.shape[:2]
    scale = size / max(h, w)
    nh, nw = max(round(h * scale), 1), max(round(w * scale), 1)
    nh = ((nh - 1) // GRID + 1) * GRID
    nw = ((nw - 1) // GRID + 1) * GRID
    img = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)
    t = torch.from_numpy(img).permute(2, 0, 1).contiguous()
    return (t - torch.tensor(MEAN)[:, None, None]) / torch.tensor(STD)[:, None, None]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('hf_dir')
    ap.add_argument('out_dir')
    ap.add_argument('--text', nargs='*', default=[])
    ap.add_argument('--image', nargs='*', default=[])
    ap.add_argument('--size', type=int, default=448)
    ap.add_argument('--first-image', type=int, default=0, help='number of the first --image file (to add to a finished run)')
    ap.add_argument('--threads', type=int, default=os.cpu_count())
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    os.makedirs(a.out_dir, exist_ok=True)
    model = load_model(a.hf_dir)
    tok = Tokenizer.from_file(os.path.join(a.hf_dir, 'tokenizer.json'))
    index = []
    with torch.no_grad():
        for i, s in enumerate(a.text):
            ids = torch.tensor([tok.encode(s).ids])
            v = model.get_text_features(ids)[0]
            np.savetxt(os.path.join(a.out_dir, f'text_{i}.txt'), v[None].numpy(), fmt='%.8g')
            index.append(f'text_{i}\t{s}')
        for i, p in enumerate(a.image, a.first_image):
            v = model.get_image_features([preprocess(p, a.size)])[0]
            np.savetxt(os.path.join(a.out_dir, f'image_{i}.txt'), v[None].numpy(), fmt='%.8g')
            index.append(f'image_{i}\t{p}')
    open(os.path.join(a.out_dir, 'index.txt'), 'a' if a.first_image else 'w').write('\n'.join(index) + '\n')
    print('\n'.join(index))


if __name__ == '__main__':
    main()
