"""Check frozen membership and source selection without training or network."""
import ast
import csv
import hashlib
import importlib.util
import json
from pathlib import Path
import types

ROOT=Path(__file__).resolve().parents[1]


def main():
    with (ROOT/'results/upgrade-resnet50/cosine100-seed42-123/split.csv').open(encoding='utf-8-sig') as f:
        rows=list(csv.DictReader(f))
    nb=json.loads((ROOT/'training/waste30-clean-resnet.ipynb').read_text(encoding='utf-8'))
    with (ROOT/'decisions/external_source_groups.csv').open(encoding='utf-8') as f:
        group_rows=list(csv.DictReader(f))
    groups={r['source']:r['group'] for r in group_rows}
    assert len(groups)==13
    sampled=list(csv.DictReader((ROOT/'decisions/external_source_sample_review.csv').open(encoding='utf-8')))
    assert len(sampled)==185 and len({r['path'] for r in sampled})==185
    for r in group_rows:
        assert sum(x['source']==r['source'] for x in sampled)==min(15,int(r['train_images']))
    scope=dict(VARIANTS={'resnet50':('resnet50',('external','stylized','worn','restored'))},
        splits={k:[i for i,r in enumerate(rows) if r['split']==k] for k in ['train','val','test']},
        train_only=[r['source']!='alistairking' for r in rows],domains=[r['domain'] for r in rows],
        records=[dict(source=r['source'], rel=r['path']) for r in rows],EXTERNAL_SOURCE_GROUPS=groups,
        TRAIN_FRACTION=1.0, ACTIVE_TRAIN_SEED=42, labels=[r['class'] for r in rows],
        stratified_subset=lambda indices,*args:indices)
    node=next(n for n in ast.parse(''.join(nb['cells'][8]['source'])).body if isinstance(n,ast.FunctionDef) and n.name=='variant_train')
    exec(compile(ast.Module(body=[node],type_ignores=[]),'variant_train','exec'),scope)
    selected={}
    for mode,count in {'full':8071,'core':5592,'core+real':6555,'core+studio':6744}.items():
        scope['TRAIN_SOURCES']=mode
        got=scope['variant_train']('resnet50');selected[mode]=set(got)
        assert len(got)==count
        assert not set(got)&set(scope['splits']['val']+scope['splits']['test'])
        if mode!='full':
            assert not any(rows[i]['source'] in ['alistairking_restored','alistairking_worn_crop'] for i in got)
        print(mode,count)
    assert selected['core+real']&selected['core+studio']==selected['core']
    assert len(selected['core+real']|selected['core+studio'])==7707
    before=''.join(nb['cells'][5]['source'])
    assert 'TRAIN_SOURCES' not in before, 'Source selection must not change the split cell'
    lines=[f'{r["path"]},{r["split"]}' for r in sorted(rows,key=lambda r:r['path']) if r['split']!='train']
    assert hashlib.sha256('\n'.join(lines).encode()).hexdigest()[:12]=='66e614e382c1'
    prior=ROOT/'training/colab/generated/w30-batch-r50-wd01-a1.py'
    if prior.exists():
        tree=ast.parse(prior.read_text(encoding='utf-8'))
        old=next(n.args[0].value for n in ast.walk(tree) if isinstance(n,ast.Call) and
                 isinstance(n.func,ast.Name) and n.func.id=='compile' and len(n.args)>1 and
                 isinstance(n.args[1],ast.Constant) and n.args[1].value=='notebook-cell-5')
        assert old.startswith(before), 'Split logic changed from actual previous Colab baseline'
    # Generator and all embedded model sources still compile.
    for c in nb['cells']:
        if c['cell_type']=='code':compile(''.join(c['source']),'notebook','exec')
    spec=importlib.util.spec_from_file_location('kernel_maker',ROOT/'training/make_kernels.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    target=ROOT/'runs/source-split-selfcheck/kernels'
    target.mkdir(parents=True,exist_ok=True)
    (target/'waste30-clean-resnet.ipynb').write_text(json.dumps(nb),encoding='utf-8')
    module.__file__=str(target/'make_kernels.py');module.make_kernels()
    print('PASS disjoint source groups, frozen held-out membership, restored exclusion, generator compilation and make_kernels smoke')


if __name__=='__main__':main()
