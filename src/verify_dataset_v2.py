"""Verify published local dataset and frozen heldout, read-only except audit JSON."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image,ImageOps

import build_dataset_v2 as b


def main():
    b.guard()
    data=b.rows(b.DATASET/'manifest.csv');train=b.rows(b.OUT)
    assert len({r['id'] for r in data})==len(data)==len({r['path'] for r in data})
    assert train==[r for r in data if r['split']=='train']
    assert set(r['label15'] for r in train)==set(b.MAP.values())
    old=b.rows(b.SPLIT);legacy={r['path']:r for r in data if r['origin']=='legacy'}
    assert len(legacy)==len(old)==10445
    for r in old:
        q=legacy[r['path']]
        assert q['fine_label']==r['class'] and q['split']==r['split']
    held=[f'{r["path"]},{r["split"]}' for r in data if r['split']!='train']
    fp=hashlib.sha256('\n'.join(sorted(held)).encode()).hexdigest()[:12]
    assert fp=='66e614e382c1'
    new=[r for r in data if r['origin']!='legacy']
    assert all(r['split']=='train' and r['bbox'] and r['license'] and r['license_url'] and r['source_url'] for r in new)
    assert all(r['label15']==b.MAP[r['fine_label']] for r in data)
    caps=Counter((r['source'],r.get('object_proxy') or r.get('object_id') or r['parent_id'] or r['id']) for r in new)
    assert max(caps.values())<=3
    def verify_file(r):
        p=b.DATASET/r['path'];assert p.is_relative_to(b.DATASET)
        assert b.sha(p)==r['sha256']
        if r['origin']=='legacy':assert b.sha(b.BASE/r['path'].removeprefix('package/'))==r['sha256']
        else:
            assert b.sha(Path(r['input_path']))==r['input_sha256']
            assert not r['duplicate_reason'] and float(r['nearest_existing_corr'])<.97
            with Image.open(p) as im:
                assert min(im.size)>=96 and b.blur_score(im)>=20
                actual=np.asarray(im.convert('RGB'))
            with Image.open(r['input_path']) as im:
                im=ImageOps.exif_transpose(im).convert('RGB')
                if r['bbox_format']=='prepared_existing':expected=ImageOps.fit(im,(256,256),Image.Resampling.LANCZOS)
                else:expected=im.crop(json.loads(r['bbox']))
                assert np.array_equal(actual,np.asarray(expected)),r['id']
        return True
    with ThreadPoolExecutor(max_workers=4) as pool:assert all(pool.map(verify_file,data))
    physical={p.relative_to(b.DATASET).as_posix() for p in (b.DATASET/'package').rglob('*') if p.is_file()}
    assert physical=={r['path'] for r in data},'Published folder contains unmanifested or missing assets'
    refs=b.rows(b.AUDIT/'v2-reference-index.csv');keys={str(Path(r['path']).resolve()).lower() for r in refs}
    def verify_ref(r):return b.sha(Path(r['path']))==r['sha256']
    with ThreadPoolExecutor(max_workers=4) as pool:assert all(pool.map(verify_ref,refs)),'Reference cache became stale'
    core=b.rows(b.BASE/'manifest.csv')
    assert len(core)==10448 and all(str((b.BASE/r['path']).resolve()).lower() in keys for r in core)
    assert sum('/data/raw/images/images/' in r['path'].replace('\\','/') for r in refs)==15000
    for r in b.rows(b.ROOT/'decisions/coarse_external_manifest.csv'):
        assert all(str(Path(r[k]).resolve()).lower() in keys for k in ['path','local_path'])
    oid=b.rows(b.AUDIT/'oid-v2-candidates.csv');review=b.rows(b.AUDIT/'oid-v2-review.csv')
    assert {r['id'] for r in oid}=={r['id'] for r in review} and len(review)==len({r['id'] for r in review})
    assert all(r['reason'] and r['decision'] in ['accept','reject'] for r in review)
    b.guard()
    info=dict(status='PASS',split_sizes=dict(Counter(r['split'] for r in data)),new_train=len(new),labels=15,
              heldout_fingerprint=fp,files_byte_verified=len(data),new_crops_pixel_verified=len(new),references=len(refs),
              raw_core_coverage=15000,packaged_core_coverage=10448,oid_individual_decisions=len(review),
              accepted_folder_contains_only_manifested_files=True,protected_original_hashes_unchanged=True,
              limitations='SHA/NCC does not prove absence of strong geometric transforms or unidentified physical-object repetition')
    (b.AUDIT/'v2-final-verification.json').write_text(json.dumps(info,indent=2),encoding='utf-8')
    print(json.dumps(info,indent=2))


if __name__=='__main__':main()
