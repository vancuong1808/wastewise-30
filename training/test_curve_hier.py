"""CPU-only checks; clean-env/python -X utf8 training/test_curve_hier.py."""
import ast
from collections import Counter
import csv
import json
from pathlib import Path
import random

import torch
from torch import nn
from torch.nn import functional as F

from experiment_helpers import stratified_subset, grouped_logits, HierarchicalLoss, hierarchy_metrics

ROOT=Path(__file__).resolve().parents[1]


def main():
    rows=list(csv.DictReader((ROOT/'results/baseline-3models-wd01/r50/split.csv').open(encoding='utf-8')))
    classes=sorted({r['class'] for r in rows})
    paths=[r['path'] for r in rows];labels=[classes.index(r['class']) for r in rows]
    train=[i for i,r in enumerate(rows) if r['split']=='train']
    held={i for i,r in enumerate(rows) if r['split']!='train'}
    assert len(train)==8071
    random.seed(9);rng_before=random.getstate()
    for seed in [42,123]:
        previous=set()
        for fraction in [.25,.5,.75,1.]:
            selected=stratified_subset(train,labels,paths,fraction,seed)
            assert previous<=set(selected)<=set(train) and not held&set(selected)
            assert len(selected)==len(set(selected))
            assert len(Counter(labels[i] for i in selected))==30
            assert selected==stratified_subset(list(reversed(train)),labels,paths,fraction,seed) if fraction<1 else selected is train
            previous=set(selected)
            print('SUBSET',seed,fraction,len(selected))
    assert stratified_subset(train,labels,paths,.25,42)!=stratified_subset(train,labels,paths,.25,123)
    assert random.getstate()==rng_before, 'Subsampling must not consume the augmentation RNG'
    mapping_rows=list(csv.DictReader((ROOT/'decisions/class_groups.csv').open(encoding='utf-8')))
    groups={r['class']:r['group'] for r in mapping_rows}
    names=sorted(set(groups.values()));mapping=[names.index(groups[c]) for c in classes]
    assert len(groups)==len(classes)==30 and len(names)==8 and set(groups)==set(classes)
    torch.manual_seed(1)
    logits=torch.randn(7,30,requires_grad=True);targets=torch.arange(7)
    criterion=nn.CrossEntropyLoss(weight=torch.linspace(.4,1.5,30),label_smoothing=.1)
    old=criterion(logits,targets)
    zero=HierarchicalLoss(criterion,mapping,0)(logits,targets)
    assert torch.equal(old,zero)
    assert torch.equal(torch.autograd.grad(old,logits,retain_graph=True)[0],torch.autograd.grad(zero,logits,retain_graph=True)[0])
    aggregate=grouped_logits(logits,mapping)
    expected=torch.stack([logits.softmax(1)[:,torch.tensor(mapping)==g].sum(1) for g in range(8)],1)
    torch.testing.assert_close(aggregate.softmax(1),expected)
    combined=HierarchicalLoss(criterion,mapping,.5)(logits,targets)
    manual=old+.5*F.cross_entropy(aggregate,torch.tensor(mapping)[targets],label_smoothing=.1)
    torch.testing.assert_close(combined,manual)
    combined.backward();assert torch.isfinite(logits.grad).all() and logits.grad.abs().sum()>0
    report=hierarchy_metrics(logits.detach(),targets,mapping)
    assert report['within_group_errors']+report['between_group_errors']==int((logits.argmax(1)!=targets).sum())
    extreme=torch.randn(4,30)*10000
    assert torch.isfinite(grouped_logits(extreme,mapping)).all()
    nb=json.loads((ROOT/'training/waste30-clean-resnet.ipynb').read_text(encoding='utf-8'))
    scope=dict(nn=nn,F=F,torch=torch,HIER=False,NUM_CLASSES=30)
    node=next(n for n in ast.parse(''.join(nb['cells'][12]['source'])).body if isinstance(n,ast.FunctionDef) and n.name=='metrics')
    exec(compile(ast.Module(body=[node],type_ignores=[]),'metrics','exec'),scope)
    assert set(scope['metrics'](logits.detach(),targets)[0])=={'accuracy','macro_f1','loss'}
    scope.update(HIER=True,hierarchy_metrics=hierarchy_metrics,CLASS_TO_GROUP=mapping)
    assert 'group_accuracy' in scope['metrics'](logits.detach(),targets)[0]
    print('PASS nested/reproducible/disjoint subsets; 30->8 mapping; probability sum; lambda=0 loss and gradient; stable loss; metrics gating')


if __name__=='__main__':main()
