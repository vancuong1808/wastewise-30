"""Dedup agy round-3 and WaRP candidates against all existing images, build two train manifests.
v2r3  = dataset v2 + agy round 3 (no WaRP);  v2r3w = v2r3 + WaRP.  Local only; val/test untouched."""
import csv, hashlib, json, shutil, sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from PIL import Image, ImageOps
sys.path.insert(0, str(Path(__file__).parent))
from prepare_coarse_external import thumb, normalized

ROOT = Path(__file__).resolve().parents[1]
READY = Path('E:/cnntention-data/dataset-v2/ready')
AUDIT = Path('E:/cnntention-data/dataset-v2/audit')
OUT = Path('E:/cnntention-data/dataset-v2-r3')
THR = 0.97


def rows(p):
    with Path(p).open(encoding='utf-8-sig', newline='') as f: return list(csv.DictReader(f))


def write(p, data):
    p.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(k for r in data for k in r))
    with p.open('w', encoding='utf-8', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction='ignore'); w.writeheader(); w.writerows(data)


def views(path):
    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im).convert('RGB')
        return thumb(im), thumb(ImageOps.fit(im, (256, 256), Image.Resampling.LANCZOS))


def sha(p):
    with open(p, 'rb') as f: return hashlib.file_digest(f, 'sha256').hexdigest()


def main():
    cands = []
    for name, tag in [('r3', 'r3'), ('warp', 'warp')]:
        for r in rows(ROOT / f'decisions/dataset_v2_agy_{name}_manifest.csv'):
            r['batch'] = tag; cands.append(r)
    print('candidates', len(cands), Counter(r['batch'] for r in cands))
    # reference: all of v2 ready (train+val+test) + old reference views
    ready = rows(READY / 'manifest.csv')
    ref_known = {r['sha256'] for r in ready}
    ref_views = np.load(AUDIT / 'v2-reference-views.npy', mmap_mode='r')
    ref_sha = {r['sha256'] for r in rows(AUDIT / 'v2-reference-index.csv')}
    ready_v = np.stack([np.stack(views(READY / r['path'])) for r in ready])
    print('ready views', ready_v.shape, 'old refs', ref_views.shape)
    cv = np.stack([np.stack(views(r['path'])) for r in cands])  # n,2,64,64
    x = normalized(cv.reshape(-1, 64, 64)); n = len(cands)
    best = np.full(n, -1., np.float32); ref_of = ['' for _ in range(n)]

    def scan(block, label):
        b = block.reshape(-1, 64, 64)
        for arr in (b, b[:, :, ::-1]):
            m = (x @ normalized(np.ascontiguousarray(arr)).T).reshape(n, 2, -1, 2).max(axis=(1, 3))
            val = m.max(1)
            for i in np.nonzero(val > best)[0]: best[i] = val[i]; ref_of[i] = label
    scan(ready_v, 'ready')
    for s in range(0, len(ref_views), 2048): scan(np.asarray(ref_views[s:s + 2048]), 'oldref')
    reason = [''] * n
    for i, r in enumerate(cands):
        if r['sha256'] in ref_known or r['sha256'] in ref_sha: reason[i] = 'exact_existing'
        elif best[i] >= THR: reason[i] = 'near_existing'
    # internal duplicates (keep first), also same parent cap already applied by agy
    xc = normalized(cv[:, 1]); xf = normalized(np.ascontiguousarray(cv[:, 1][:, :, ::-1]))
    sim = np.maximum(xc @ xc.T, xc @ xf.T)
    for i in range(n):
        if reason[i]: continue
        for j in np.nonzero(sim[i] >= THR)[0]:
            if j < i and not reason[j]: reason[i] = 'duplicate_new'; break
    for i, r in enumerate(cands): r['dedup_reason'] = reason[i]; r['nearest_corr'] = f'{best[i]:.3f}'
    write(OUT / 'dedup_audit.csv', cands)
    acc = [r for i, r in enumerate(cands) if not reason[i]]
    print('accepted', len(acc), Counter((r['batch'], r['label15']) for r in acc))
    print('rejected', Counter((r['batch'], r['dedup_reason']) for r in cands if r['dedup_reason']))
    base = rows(ROOT / 'decisions/dataset_v2_manifest.csv')
    for r in acc:
        fl = r['fine_class']; cp = f'package/v2r3/{r["label15"]}/{r["id"]}.png'
        dest = READY / cp
        dest.parent.mkdir(parents=True, exist_ok=True)
        if not dest.exists(): shutil.copy2(r['path'], dest)
        assert sha(dest) == r['sha256']
        r.update(canonical_path=cp, asset_path=str(dest), fine_label=fl, origin='external_v2r3', split='train', split_policy='train_only')
    for tag, batches in [('v2r3', {'r3'}), ('v2r3w', {'r3', 'warp'})]:
        add = [r for r in acc if r['batch'] in batches]
        write(OUT / f'dataset_{tag}_manifest.csv', base + add)
        print(tag, len(base) + len(add), dict(sorted(Counter(r['label15'] for r in base + add).items())))
    json.dump({'accepted': len(acc)}, open(OUT / 'summary.json', 'w'))


if __name__ == '__main__': main()
