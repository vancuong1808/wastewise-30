"""Embedded after the original frozen split; no model or optimizer code here."""


def prepare_group6(data,extra_manifest=None,expected_extra=4827):
    import csv
    from collections import Counter
    import hashlib
    from pathlib import Path
    from concurrent.futures import ThreadPoolExecutor
    import numpy as np
    from PIL import Image

    original_classes=list(data['classes'])
    mapping={name:{'paper':'paper_cardboard','cardboard':'paper_cardboard','styrofoam':'plastic'}.get(group,group)
             for name,group in data['CLASS_GROUPS'].items()}
    assert set(mapping)==set(original_classes)
    assert Counter(mapping.values())=={'plastic':11,'paper_cardboard':6,'metal':4,'organic':4,'glass':3,'clothes_shoes':2}
    classes=sorted(set(mapping.values()));index={name:i for i,name in enumerate(classes)}
    remap=np.asarray([index[mapping[c]] for c in original_classes],dtype=np.int64)
    labels=remap[data['labels']]
    records=[dict(r,label=int(labels[i]),fine_class=original_classes[int(data['labels'][i])]) for i,r in enumerate(data['records'])]
    images,domains,train_only=data['images'],data['domains'],data['train_only']
    splits={k:list(v) for k,v in data['splits'].items()};frozen={k:len(v) for k,v in splits.items()}
    extras=[];extra_manifest_sha=None
    if extra_manifest is not None:
        manifest=Path(extra_manifest);base=manifest.parent.resolve()
        extra_manifest_sha=hashlib.sha256(manifest.read_bytes()).hexdigest()
        with manifest.open(encoding='utf-8-sig',newline='') as stream:extras=list(csv.DictReader(stream))
        assert len(extras)==expected_extra
        assert len({r['id'] for r in extras})==len(extras)
        def load(r):
            assert r['split']=='train' and r['split_policy']=='train_only'
            group={'paper':'paper_cardboard','cardboard':'paper_cardboard','styrofoam':'plastic'}.get(r['group'],r['group'])
            assert group in index
            path=(base/r['path']).resolve();assert path.is_relative_to(base)
            assert hashlib.sha256(path.read_bytes()).hexdigest()==r['sha256']
            with Image.open(path) as image:
                assert image.size==(data['NATIVE_SIZE'],data['NATIVE_SIZE'])
                pixels=np.asarray(image.convert('RGB'),dtype=np.uint8)
            return pixels,index[group],path
        with ThreadPoolExecutor(max_workers=4) as pool:loaded=list(pool.map(load,extras))
        start=len(records)
        images=np.concatenate([images,np.stack([r[0] for r in loaded])])
        labels=np.concatenate([labels,np.asarray([r[1] for r in loaded],dtype=np.int64)])
        domains=np.concatenate([domains,np.asarray(['external']*len(extras))])
        train_only=np.concatenate([train_only,np.ones(len(extras),dtype=bool)])
        for offset,(r,(_,label,path)) in enumerate(zip(extras,loaded)):
            records.append(dict(path=path,rel='package/group6-extra/'+r['path'],label=label,domain='external',
                group='group6-'+r['parent_id'],train_only=True,source='coarse_'+r['source'],fine_class='',coarse_group=r['group']))
            splits['train'].append(start+offset)
    assert splits['val']==data['splits']['val'] and splits['test']==data['splits']['test']
    return dict(classes=classes,class_index=index,NUM_CLASSES=6,records=records,images=images,labels=labels,
        domains=domains,train_only=train_only,splits=splits,GROUP_NAMES=classes,CLASS_TO_GROUP=list(range(6)),
        CLASS_GROUPS={name:name for name in classes},GROUP6_MAPPING=mapping,GROUP6_FROZEN_SPLIT_SIZES=frozen,
        GROUP6_EXTRA_ROWS=len(extras),GROUP6_EXTRA_MANIFEST_SHA256=extra_manifest_sha,
        GROUP6_REVIEW_STATUSES=dict(Counter(r.get('review_status','unspecified') for r in extras)))
