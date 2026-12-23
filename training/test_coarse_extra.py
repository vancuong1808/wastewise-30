"""Offline C2 checks; no training loop, GPU or runtime allocation."""
import ast
import csv
import json
import math
import os
from pathlib import Path
import types

import torch
from torch import nn
from torch.nn import functional as F
from PIL import Image

from coarse_extra import MaskedHierarchicalLoss,CoarseBatchSampler,FineCoarseDataset,load_coarse_manifest
from experiment_helpers import HierarchicalLoss,grouped_logits


def main():
    torch.manual_seed(4);mapping=[i//4 for i in range(28)]+[7,7]
    criterion=nn.CrossEntropyLoss(weight=torch.linspace(.3,2,30),label_smoothing=.1)
    logits=torch.randn(8,30,requires_grad=True);targets=torch.tensor([0,4,8,12,16,20,-100,-100]);groups=torch.tensor([0,1,2,3,4,5,6,7])
    masked=MaskedHierarchicalLoss(criterion,mapping,.5)
    got=masked(logits,targets,groups)
    expected=criterion(logits[:6],targets[:6])+.5*F.cross_entropy(grouped_logits(logits,mapping),groups,label_smoothing=.1)
    torch.testing.assert_close(got,expected)
    got.backward();assert torch.isfinite(logits.grad).all() and logits.grad[-2:].abs().sum()>0
    zero=MaskedHierarchicalLoss(criterion,mapping,0)(logits,targets,groups)
    gradient=torch.autograd.grad(zero,logits)[0];assert torch.count_nonzero(gradient[-2:])==0
    fine_targets=torch.arange(8)
    assert torch.equal(masked(logits,fine_targets),HierarchicalLoss(criterion,mapping,.5)(logits,fine_targets))
    only_coarse=MaskedHierarchicalLoss(criterion,mapping,.5)(logits,torch.full((8,),-100),groups)
    torch.testing.assert_close(only_coarse,.5*F.cross_entropy(grouped_logits(logits,mapping),groups,label_smoothing=.1))
    try:masked(logits,targets)
    except ValueError:pass
    else:raise AssertionError('Missing coarse targets accepted')
    a=CoarseBatchSampler(8071,100,128,.2,42);b=CoarseBatchSampler(8071,100,128,.2,42)
    first=list(a);assert first==list(b) and len(first)==78
    fine_seen=[]
    for batch in first:
        assert len(batch)==128 and sum(i>=8071 for i in batch)==25
        assert max(batch)<8171;fine_seen.extend(i for i in batch if i<8071)
    assert len(fine_seen)==len(set(fine_seen)) and first!=list(a)
    for fraction in [.20001,0,-.1]:
        try:CoarseBatchSampler(1000,10,fraction=fraction)
        except ValueError:pass
        else:raise AssertionError('Invalid coarse quota accepted')
    p=Path('E:/cnntention-data/coarse-external/audit/c2-selfcheck');p.mkdir(parents=True,exist_ok=True)
    Image.new('RGB',(256,256),'red').save(p/'sample.png')
    manifest=p/'manifest.csv'
    with manifest.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=['path','group','split','split_policy']);w.writeheader();w.writerow(dict(path='sample.png',group='metal',split='train',split_policy='train_only'))
    records=load_coarse_manifest(manifest,['metal'])
    ds=FineCoarseDataset([(torch.zeros(3,256,256,dtype=torch.uint8),0)],records,lambda x:x,[0])
    assert ds[0][1:]==(0,0) and ds[1][1:]==(-100,0) and ds[1][0].shape==(3,256,256)
    assert next(iter(torch.utils.data.DataLoader(ds,batch_size=2)))[1].tolist()==[0,-100]
    root=Path(__file__).parent
    clean=json.loads((root/'waste30-clean-resnet.ipynb').read_text(encoding='utf-8'))
    candidate=json.loads((root/'waste30-coarse-resnet.ipynb').read_text(encoding='utf-8'))
    assert clean['cells'][5]['source']==candidate['cells'][5]['source']
    assert clean['cells'][10]['source']==candidate['cells'][10]['source']
    config=''.join(candidate['cells'][1]['source'])
    for enabled in [False,True]:
        scope=dict(os=types.SimpleNamespace(environ={'WASTE30_COARSE_EXTRA':str(int(enabled)),'WASTE30_HIER':str(int(enabled))}),math=math)
        for node in ast.parse(config).body:
            if isinstance(node,ast.Assign) and any(isinstance(t,ast.Name) and t.id in ['COARSE_EXTRA','COARSE_MANIFEST','COARSE_FRACTION','HIER','HIER_LAMBDA'] for t in node.targets):
                exec(compile(ast.Module(body=[node],type_ignores=[]),'config','exec'),scope)
        assert scope['COARSE_EXTRA']==enabled and scope['HIER']==enabled
    print('PASS masked/manual loss, all-fine equivalence, coarse-only gradients, <=20% batches, deterministic epoch sampling, manifest/dataset/collation, unchanged split/model; C2 NOT RUN')


if __name__=='__main__':main()
