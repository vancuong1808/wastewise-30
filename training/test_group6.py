"""Local CPU-only mapping, data append, six-logit model and frozen-split checks."""
import ast
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image
import torch

from arch import create_model
from group6 import make_mapping,mapped_metrics
from group6_runtime import prepare_group6

ROOT=Path(__file__).resolve().parents[1]


def main():
    torch.set_num_threads(2)
    with (ROOT/'decisions/class_groups.csv').open(encoding='utf-8') as f:groups={r['class']:r['group'] for r in csv.DictReader(f)}
    mapping=make_mapping(groups);classes=sorted(groups)
    assert len(mapping)==30 and len(set(mapping.values()))==6
    inputs=dict(classes=classes,CLASS_GROUPS=groups,labels=np.arange(30),
        images=np.zeros((30,256,256,3),dtype=np.uint8),NATIVE_SIZE=256,
        records=[dict(label=i,rel=f'base/{i}.png',domain='default',source='alistairking') for i in range(30)],
        domains=np.asarray(['default']*30),train_only=np.zeros(30,dtype=bool),
        splits=dict(train=list(range(24)),val=[24,25,26],test=[27,28,29]))
    a=prepare_group6(inputs)
    assert a['NUM_CLASSES']==6 and a['images'] is inputs['images'] and a['GROUP6_EXTRA_ROWS']==0
    assert inputs['labels'].tolist()==list(range(30)) and 'fine_class' not in inputs['records'][0]
    expected=[a['class_index'][mapping[c]] for c in classes]
    assert a['labels'].tolist()==expected and a['splits']['val']==[24,25,26] and a['splits']['test']==[27,28,29]
    fixture=Path('E:/cnntention-data/w30-group6/selfcheck');fixture.mkdir(parents=True,exist_ok=True)
    extra=[]
    for i,group in enumerate(['paper','styrofoam']):
        path=fixture/f'extra{i}.png';Image.new('RGB',(256,256),'red').save(path)
        extra.append(dict(id=str(i),parent_id=str(i),path=path.name,group=group,sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            source='unit_fixture',split='train',split_policy='train_only',review_status='pending_user_visual_review'))
    manifest=fixture/'manifest.csv'
    with manifest.open('w',encoding='utf-8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(extra[0]));writer.writeheader();writer.writerows(extra)
    b=prepare_group6(inputs,manifest,expected_extra=2)
    assert len(b['splits']['train'])==26 and len(b['records'])==32 and b['train_only'][-2:].all()
    assert b['splits']['val']==inputs['splits']['val'] and b['splits']['test']==inputs['splits']['test']
    assert [b['classes'][x] for x in b['labels'][-2:]]==['paper_cardboard','plastic']
    assert b['GROUP6_REVIEW_STATUSES']=={'pending_user_visual_review':2}
    nb=json.loads((ROOT/'training/waste30-group6-resnet.ipynb').read_text(encoding='utf-8'))
    clean=json.loads((ROOT/'training/waste30-clean-resnet.ipynb').read_text(encoding='utf-8'))
    assert nb['cells'][5]['source']==clean['cells'][5]['source'] and nb['cells'][10]['source']==clean['cells'][10]['source']
    node=next(n for n in ast.parse(''.join(nb['cells'][8]['source'])).body if isinstance(n,ast.FunctionDef) and n.name=='class_weights')
    scope=dict(np=np,NUM_CLASSES=6,CLASS_WEIGHTING='sqrt_inv',labels=b['labels'])
    exec(compile(ast.Module(body=[node],type_ignores=[]),'weights','exec'),scope)
    counts=np.bincount(b['labels'][b['splits']['train']],minlength=6);weights=1/np.sqrt(np.maximum(counts,1))
    np.testing.assert_allclose(scope['class_weights'](b['splits']['train']),weights/weights.mean())
    model=create_model('resnet50',6)
    assert sum(p.numel() for p in model.parameters())==23520326
    output=model(torch.randn(2,3,64,64));assert output.shape==(2,6)
    torch.nn.functional.cross_entropy(output,torch.tensor([0,5])).backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    for seed in [42,123,777]:
        with (ROOT/f'results/baseline-3models-wd01/r50/predictions-resnet50-seed{seed}.csv').open(encoding='utf-8') as f:predictions=list(csv.DictReader(f))
        result=mapped_metrics(predictions,mapping)
        assert .84<result['accuracy']<.86 and 0<result['macro_f1']<=1
        print('MAPPED_BASELINE',seed,result['accuracy'],result['macro_f1'])
    print('PASS mapping 30->6, train-only append, unchanged heldout/model source, six-class weights, 23520326 params, forward/backward and mapped baseline metrics; no Colab calls')


if __name__=='__main__':main()
