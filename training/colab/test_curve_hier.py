"""Offline checks for curve jobs, seed isolation and the validation gate."""
import ast
import math
import types
from pathlib import Path
from unittest.mock import patch

import curve_hier as c


def main():
    c.configure()
    curve=[n for n,j in c.JOBS.items() if j['phase']=='curve']
    group6=[n for n,j in c.JOBS.items() if j['phase']=='group6']
    primary=['w30-batch-group6-a-s42','w30-batch-group6-b-s42']
    assert len(curve)==6 and len(group6)==4 and c.eligible_jobs({})==curve+primary
    baseline_job=c.JOBS[primary[0]]
    for seed in [123,777]:
        job=c.JOBS[f'w30-batch-group6-a-s{seed}']
        assert {k:v for k,v in job.items() if k not in ('seed','artifact_dir')}=={k:v for k,v in baseline_job.items() if k not in ('seed','artifact_dir')}
        assert job['seed']==seed and job['train_images']==8071 and not job['group6_extra']
    assert [c.JOBS[n]['seed'] for n in curve]==[42]*3+[123]*3
    assert [c.JOBS[n]['train_images'] for n in curve]==[2006,4028,6045]*2
    for name,job in c.JOBS.items():
        c.configure(name)
        assert c.batch.SEEDS==[job['seed']]
        cells=c.batch.model_cells(name,c.batch.SEEDS)
        scope=dict(os=types.SimpleNamespace(environ={}),math=math)
        names={'TRAIN_FRACTION','HIER','HIER_LAMBDA','TRAIN_SOURCES','TRAIN_SEEDS','GROUP6_EXTRA'}
        for node in ast.parse(cells[1]).body:
            call=isinstance(node,ast.Expr) and isinstance(node.value,ast.Call) and ast.unparse(node.value.func) in ['os.environ.update','os.environ.pop']
            assignment=isinstance(node,ast.Assign) and any(isinstance(t,ast.Name) and t.id in names for t in node.targets)
            if call or assignment:exec(compile(ast.Module(body=[node],type_ignores=[]),'config','exec'),scope)
        assert scope['TRAIN_FRACTION']==job['train_fraction'] and scope['HIER']==job['hier']
        assert scope['TRAIN_SEEDS']==(job['seed'],) and scope['TRAIN_SOURCES']=='full'
        assert job['selected_sha256'] in cells[8]
        if job.get('group6'):
            assert scope['GROUP6_EXTRA']==job['group6_extra'] and 'prepare_group6' in cells[8]
            assert job['train_images'] in [8071,12898] and not scope['HIER']
            assert bool(job['extra_parts'])==job['group6_extra']
        for index,source in cells.items():compile(source,f'{name}:{index}','exec')
    state={n:{'completed_seeds':{str(c.JOBS[n]['seed']):{'row':{}}}} for n in curve}
    initial='w30-batch-hier-l05-s42'
    assert c.eligible_jobs(state)==primary
    state.update({n:{'completed_seeds':{'42':{'row':{}}}} for n in primary})
    assert c.eligible_jobs(state)==group6
    state.update({n:{'completed_seeds':{str(c.JOBS[n]['seed']):{'row':{}}}} for n in group6})
    assert c.eligible_jobs(state)==[initial]
    baseline=float(next(r for r in c.rows(c.BASE/'results.csv') if int(r['seed'])==42)['val_macro_f1'])
    state[initial]={'completed_seeds':{'42':{'row':{'val_macro_f1':baseline+.009999}}}}
    assert c.eligible_jobs(state)==[initial]
    state[initial]['completed_seeds']['42']['row']['val_macro_f1']=baseline+.01
    assert len(c.eligible_jobs(state))==3
    state.pop(group6[-1])
    assert c.eligible_jobs(state)==group6
    state.pop(curve[0])
    assert c.eligible_jobs(state)==curve+primary
    registry={n:j for n,j in c.JOBS.items() if j['phase']=='group6'}
    fixture=Path('E:/cnntention-data/w30-group6/selfcheck/report-seeds');(fixture/'handoff').mkdir(parents=True,exist_ok=True)
    fake=dict(best_epoch=1,train_minutes=1,**{k:1. for k in ['train_accuracy','val_accuracy','val_macro_f1','test_accuracy','test_macro_f1','test_default_accuracy','test_real_world_accuracy']})
    fake.update({'test_f1_'+label:1. for label in set(baseline_job['group6_mapping'].values())})
    current={'w30-batch-group6-a-s123':{'completed_seeds':{'123':{'row':fake}}}}
    with patch.object(c.group6_jobs,'ROOT',fixture):c.group6_jobs.report(current,'unit_fixture',registry)
    report=(fixture/'handoff/colab-group6-report.md').read_text(encoding='utf-8')
    assert '| G6-A | 123 | 8071 | 63 | 1 |' in report and '| G6-A / 123 | 100.000' in report
    print('PASS 6 curves +4 G6 jobs, B -> baseline123/777 -> hierarchy, identical G6-A configs except seed, env/hash/notebook compilation and exact val gate; no Colab calls')


if __name__=='__main__':main()
