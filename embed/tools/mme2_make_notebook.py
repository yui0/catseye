#!/usr/bin/env python3
"""Refresh the sources embedded in mme2_small.ipynb (step 1 unpacks them, so the notebook runs on its own).

  python tools/mme2_make_notebook.py [NOTEBOOK]      (default: ../mme2_small.ipynb)

Packs the C sources and Python tools listed in FILES into a tar.xz, base64-encodes it, and replaces the _B64 block of
the notebook's first code cell. Run it after changing any of those files. Nothing else in the notebook is touched.
"""
import base64
import io
import json
import os
import re
import sys
import tarfile

HERE = os.path.dirname(os.path.abspath(__file__))
EMBED = os.path.dirname(HERE)
ROOT = os.path.dirname(EMBED)
# archive path -> source file
FILES = {
    'catseye.h': f'{ROOT}/catseye.h',
    'catseye_data.h': f'{ROOT}/catseye_data.h',
    'stb_image.h': f'{ROOT}/stb_image.h',
    'embed/mme2.c': f'{EMBED}/mme2.c',
    'embed/mme2_embed.h': f'{EMBED}/mme2_embed.h',
    'embed/mme2_tokenizer.h': f'{EMBED}/mme2_tokenizer.h',
    **{f'embed/tools/{n}': f'{HERE}/{n}' for n in
       ('mme2_distill.py', 'mme2_prune.py', 'mme2_reference.py', 'mme2_tokenizer.py')},
}


def pack():
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode='w:xz', preset=9) as t:
        for arc, src in FILES.items():
            t.add(src, arcname=arc, filter=lambda i: (setattr(i, 'uid', 0), setattr(i, 'gid', 0), setattr(i, 'uname', ''),
                                                       setattr(i, 'gname', ''), setattr(i, 'mtime', 0), i)[-1])
    b = base64.b64encode(buf.getvalue()).decode()
    return '\n'.join(b[i:i + 120] for i in range(0, len(b), 120)), len(buf.getvalue())


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(EMBED, 'mme2_small.ipynb')
    nb = json.load(open(path, encoding='utf8'))
    b64, n = pack()
    pat = re.compile(r'(_B64 = """\n).*?(\n""")', re.S)
    for c in nb['cells']:
        s = ''.join(c['source'])
        if c['cell_type'] == 'code' and pat.search(s):
            c['source'] = pat.sub(lambda m: m.group(1) + b64 + m.group(2), s, count=1).splitlines(True)
            break
    else:
        sys.exit('no _B64 block in the notebook')
    json.dump(nb, open(path, 'w', encoding='utf8'), ensure_ascii=False, indent=1)
    print(f'{path}: {len(FILES)} files, {n / 1000:.0f} KB packed')


if __name__ == '__main__':
    main()
