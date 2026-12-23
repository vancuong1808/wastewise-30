"""Two owned T4 slots: nested data curve, then validation-gated hierarchy."""
import argparse
import ast
from collections import Counter
import csv
import ctypes
import hashlib
import json
import os
from pathlib import Path
import random
import shutil
import subprocess
import sys
import time

import psutil
import batch
import group6_jobs

ROOT=batch.ROOT
BASE=ROOT/'results/baseline-3models-wd01/r50'
STATE=ROOT/'handoff/colab-curve-state.json'
HIER_STATE=ROOT/'handoff/colab-hier-state.json'
ARTIFACTS=Path('E:/cnntention-data/w30-curve-hier')


def rows(path):
    with path.open(encoding='utf-8-sig',newline='') as stream:return list(csv.DictReader(stream))


def make_jobs():
    # Use the exact embedded pure-Python selector without importing torch in the CLI env.
    tree=ast.parse((ROOT/'training/experiment_helpers.py').read_text(encoding='utf-8'))
    node=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='stratified_subset')
    scope=dict(random=random)
    exec(compile(ast.Module(body=[node],type_ignores=[]),'selector','exec'),scope)
    split=rows(BASE/'split.csv');classes=sorted({r['class'] for r in split})
    labels=[classes.index(r['class']) for r in split];paths=[r['path'] for r in split]
    train=[i for i,r in enumerate(split) if r['split']=='train']
    mapping={r['class']:r['group'] for r in rows(ROOT/'decisions/class_groups.csv')}
    assert len(train)==8071 and set(mapping)==set(classes)
    jobs={}
    for phase,seed,fraction in [('curve',s,f) for s in [42,123] for f in [.25,.5,.75]]+ [('hier',s,1.) for s in [42,123,777]]:
        name=f'w30-batch-curve-p{round(fraction*100)}-s{seed}' if phase=='curve' else f'w30-batch-hier-l05-s{seed}'
        selected=scope['stratified_subset'](train,labels,paths,fraction,seed)
        jobs[name]=dict(model='resnet50',wd=.1,hours=3,phase=phase,seed=seed,train_sources='full',
            artifact_dir=str(ARTIFACTS/name),
            train_fraction=fraction,train_images=len(selected),hier=phase=='hier',hier_lambda=.5,
            class_groups=mapping,selected_sha256=hashlib.sha256('\n'.join(sorted(paths[i] for i in selected)).encode()).hexdigest(),
            per_class=dict(sorted(Counter(split[i]['class'] for i in selected).items())))
    jobs.update(group6_jobs.jobs())
    # Approved resume: wait indefinitely for capacity; retry pre-training I/O.
    for name,job in jobs.items():
        if job['phase'] in ('hier','group6'):
            job.update(patient_infrastructure=True,upload_attempts=8,upload_workers=1)
    return jobs


JOBS=make_jobs()


def state_path(name):return ROOT/'handoff'/(name.replace('w30-','colab-')+'.json')


def states():return {n:json.loads(state_path(n).read_text(encoding='utf-8')) for n in JOBS if state_path(n).exists()}


def complete(name,current):return str(JOBS[name]['seed']) in current.get(name,{}).get('completed_seeds',{})


def item_for(name,current):return current.get(name,{}).get('completed_seeds',{}).get(str(JOBS[name]['seed']))


def eligible_jobs(current):
    curve=[n for n,j in JOBS.items() if j['phase']=='curve']
    group6=[n for n,j in JOBS.items() if j['phase']=='group6']
    primary=['w30-batch-group6-a-s42','w30-batch-group6-b-s42']
    if not all(complete(n,current) for n in curve):return curve+primary
    if not all(complete(n,current) for n in primary):return primary
    if not all(complete(n,current) for n in group6):return group6
    initial='w30-batch-hier-l05-s42'
    hierarchy=[initial]
    if complete(initial,current):
        baseline=next(r for r in rows(BASE/'results.csv') if int(r['seed'])==42)
        passed=float(item_for(initial,current)['row']['val_macro_f1'])>=float(baseline['val_macro_f1'])+.01
        if passed:hierarchy=[n for n,j in JOBS.items() if j['phase']=='hier']
    return hierarchy


def live_worker(name,s):
    try:
        p=psutil.Process(s.get('pid') or -1);command=p.cmdline()
        return p.is_running() and '--job' in command and command[command.index('--job')+1]==name and any(
            Path(x).resolve()==Path(__file__).resolve() for x in command if x.endswith('curve_hier.py'))
    except (psutil.Error,ValueError,IndexError,OSError):return False


def export_result(name,item):
    target=ROOT/'results'/{'curve':'data-curve','hier':'hierarchical','group6':'group6'}[JOBS[name]['phase']]/name
    target.mkdir(parents=True,exist_ok=True)
    for source in Path(item['source_dir']).iterdir():
        if source.is_file() and source.suffix in ('.csv','.json','.png'):
            dest=target/source.name
            if not dest.exists() or source.stat().st_mtime_ns!=dest.stat().st_mtime_ns:shutil.copy2(source,dest)


def baseline_groups(seed,mapping):
    predictions=rows(BASE/f'predictions-resnet50-seed{seed}.csv')
    wrong=[r for r in predictions if r['y_true']!=r['y_pred']]
    within=sum(mapping[r['y_true']]==mapping[r['y_pred']] for r in wrong)
    between=len(wrong)-within
    return (len(predictions)-between)/len(predictions),within,between


def reports(current,status):
    metrics=['val_macro_f1','test_accuracy','test_macro_f1','train_accuracy','test_default_accuracy','test_real_world_accuracy']
    lines=['# Đường cong dữ liệu R50','',f'Trạng thái: {status}. Điểm theo phần trăm; không tự kết luận.','',
        '| Tỉ lệ | Seed | Ảnh train | Val F1 | Test acc | Test F1 | Train acc | Default acc | Real-world acc | Best epoch |',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    baseline=rows(BASE/'results.csv')
    for seed in [42,123]:
        for fraction in [.25,.5,.75,1.]:
            if fraction==1:r=next(r for r in baseline if int(r['seed'])==seed)
            else:
                name=f'w30-batch-curve-p{round(fraction*100)}-s{seed}';item=item_for(name,current);r=item['row'] if item else None
            values=[f'{100*float(r[k]):.3f}' for k in metrics] if r else ['—']*len(metrics)
            count=r['train_images'] if r else JOBS[name]['train_images']
            lines.append('| '+' | '.join([f'{fraction:.0%}',str(seed),str(count),*values,str(r['best_epoch']) if r else '—'])+' |')
    lines+=['','100% lấy kết quả đã có, không train lại. Full gồm 8071 ảnh; val/test 1193/1181, fingerprint `66e614e382c1`. Tập con lồng nhau trong từng seed, floor theo lớp, tối thiểu 1 ảnh/lớp; seed 42 và 123 có thứ tự riêng.',
        'Tối đa 100 epoch, patience 20 cho mọi tỉ lệ: ít ảnh hơn có ít batch/bước cập nhật mỗi epoch, không phải so sánh cùng số bước optimizer. Batch 128, drop_last như baseline. Trọng số lớp tính lại từ tập train được chọn theo công thức cũ.',
        'Train accuracy là EMA tại best val epoch trên mẫu tối đa 1193 ảnh thực sự thuộc tập train được chọn; 100% dùng mẫu core cũ. Hai phép đo train không có cùng danh sách ảnh. Không lấy train accuracy trên ảnh đã bị bỏ khỏi tập con.',
        'Chỉ chọn checkpoint và điều kiện chạy tiếp bằng val macro-F1; test chỉ báo cáo. Recipe khác giữ nguyên baseline. Bản sao kết quả không .pt/.zip ở `results/data-curve/`.']
    hierarchy_status=status if all(complete(n,current) for n,j in JOBS.items() if j['phase'] in ('curve','group6')) else 'waiting_for_group6_baseline'
    hierarchy=['# Loss phân cấp R50','',f'Trạng thái: {hierarchy_status}; ưu tiên G6-B rồi G6-A đủ seed42/123/777; phân cấp chạy sau các lượt G6.','',
        '| Cấu hình | Seed | Val F1 | Test acc | Test F1 | Val group acc | Test group acc | Mapped top1 group acc (test) | Lỗi trong nhóm | Lỗi giữa nhóm |',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    mapping=next(iter(JOBS.values()))['class_groups']
    for seed in [42,123,777]:
        r=next(r for r in baseline if int(r['seed'])==seed)
        acc,within,between=baseline_groups(seed,mapping)
        hierarchy.append('| '+' | '.join(['baseline',str(seed),*[f'{100*float(r[k]):.3f}' for k in metrics[:3]],'—','—',f'{100*acc:.3f}',str(within),str(between)])+' |')
        name=f'w30-batch-hier-l05-s{seed}';item=item_for(name,current)
        if item:
            r=item['row'];keys=metrics[:3]+['val_group_accuracy','test_group_accuracy','test_mapped_top1_group_accuracy']
            values=[f'{100*float(r[k]):.3f}' for k in keys]+[str(r['test_within_group_errors']),str(r['test_between_group_errors'])]
        else:values=['—']*8
        hierarchy.append('| '+' | '.join(['hier λ=0.5',str(seed),*values])+' |')
    gate=float(next(r for r in baseline if int(r['seed'])==42)['val_macro_f1'])+.01
    hierarchy+=['',f'Gate đã chốt: seed 42 lambda 0.5 có val macro-F1 >= **{100*gate:.6f}%** mới chạy seed 123 và 777; dùng số baseline chính xác, không cộng vào số đã làm tròn. Không chạy lambda 1.0 tùy chọn.',
        'Loss = weighted/smoothed CE30 + 0.5 × CE8 (smoothing 0.1, không class weight nhóm). Logit nhóm = logsumexp logit lớp trong nhóm; softmax nhóm bằng tổng xác suất lớp. Vẫn 30 logit, cùng số tham số, dự đoán lớp bằng argmax30.',
        '`group_accuracy` dùng argmax tổng xác suất 8 nhóm. `mapped_top1_group_accuracy` ánh xạ lớp argmax30 sang nhóm; hai số có thể khác. Baseline chỉ có CSV top1 nên cột tổng xác suất để trống; chỉ so sánh mapped top1 giữa baseline/hier. Lỗi trong/giữa nhóm tính trên dự đoán 30 lớp, tổng bằng số lỗi 30 lớp.',
        'History ghi group accuracy và lỗi mỗi epoch; results ghi checkpoint chọn theo val macro-F1. Loss trong metrics/history vẫn CE30 không trọng số như baseline, train_objective mới là loss tối ưu. Kết quả không .pt/.zip ở `results/hierarchical/`.']
    initial=item_for('w30-batch-hier-l05-s42',current)
    if initial:
        passed=float(initial['row']['val_macro_f1'])>=gate
        hierarchy+=['', 'Gate: ĐẠT, chạy thêm seed 123/777.' if passed else 'Gate: KHÔNG ĐẠT, dừng sau seed 42; seed 123/777 không chạy.']
    for name,s in current.items():
        if JOBS[name]['phase']=='group6':
            item=item_for(name,current)
            if item:export_result(name,item)
            continue
        destination=lines if JOBS[name]['phase']=='curve' else hierarchy
        destination+=['',f'- {name}: {s.get("status")}, epoch={s.get("epoch")}, owned={s.get("owned")}, stopped={s.get("stopped")}.']
        if s.get('last_error'):destination.append('  '+str(s['last_error'])[-700:].replace('\n',' '))
        item=item_for(name,current)
        if item:export_result(name,item)
    (ROOT/'handoff/colab-curve-report.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    (ROOT/'handoff/colab-hier-report.md').write_text('\n'.join(hierarchy)+'\n',encoding='utf-8')
    group6_jobs.report(current,status,{n:j for n,j in JOBS.items() if j['phase']=='group6'})


def configure(name=None):
    batch.JOBS=JOBS
    if name:batch.SEEDS=[JOBS[name]['seed']]


def supervise():
    kernel=ctypes.windll.kernel32;kernel.CreateMutexW.restype=ctypes.c_void_p
    handle=kernel.CreateMutexW(None,False,'Local\\Waste30CurveHierSupervisor')
    if not handle:raise ctypes.WinError()
    if kernel.GetLastError()==183:return
    assert kernel.SetThreadExecutionState(0x80000001)
    ARTIFACTS.mkdir(parents=True,exist_ok=True)
    assert shutil.disk_usage(ARTIFACTS).free>3_000_000_000, 'Need >3GB free; never delete automatically'
    assert shutil.disk_usage(ROOT).free>100_000_000, 'Need >100MB for reports; never delete automatically'
    previous=json.loads(STATE.read_text(encoding='utf-8')) if STATE.exists() else {}
    before=previous.get('usage_before') or batch.usage()
    processes={};started=set()
    for name,s in states().items():
        if complete(name,states()):
            batch.validate_seed(Path(item_for(name,states())['source_dir']),'resnet50',JOBS[name]['seed'])
        if live_worker(name,s):started.add(name)
        elif s.get('owned'):
            batch.cli('stop','-s',name,timeout=90)
            _,output=batch.cli('status','-s',name,timeout=60)
            assert 'not found' in output.lower() or 'no active' in output.lower()
            s.update(owned=False,stopped=True,status='interrupted',updated=time.time());batch.save_json(state_path(name),s)
    while True:
        current=states()
        active={n for n in started if live_worker(n,current.get(n,{})) or (n in processes and processes[n].poll() is None)}
        eligible=eligible_jobs(current)
        for name in [n for n in eligible if n not in started and not complete(n,current)][:max(0,2-len(active))]:
            log=(ROOT/'handoff'/(name+'-controller.log')).open('a',encoding='utf-8')
            processes[name]=subprocess.Popen([sys.executable,'-X','utf8','-u',str(Path(__file__).resolve()),'--job',name],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
            log.close();started.add(name);active.add(name)
        for name in started:
            s=current.get(name,{})
            expired=s.get('owned') and s.get('deadline_at') and time.time()>s['deadline_at']
            if (expired or name not in active) and s.get('owned'):
                if expired and name in processes:batch.kill_cli(processes[name])
                batch.cli('stop','-s',name,timeout=90);_,output=batch.cli('status','-s',name,timeout=60)
                absent='not found' in output.lower() or 'no active' in output.lower()
                s.update(owned=not absent,stopped=absent,status='timed_out' if expired else s.get('status','failed'),updated=time.time())
                batch.save_json(state_path(name),s)
        current=states();eligible=eligible_jobs(current)
        done=all(complete(n,current) or n in started for n in eligible) and not active and not any(s.get('owned') for s in current.values())
        failed=done and not all(complete(n,current) for n in eligible)
        status='finished_with_errors' if failed else 'completed' if done else 'running'
        phase=('curve' if any(not complete(n,current) for n,j in JOBS.items() if j['phase']=='curve') else
               'group6' if any(not complete(n,current) for n,j in JOBS.items() if j['phase']=='group6') else 'hier')
        central=dict(status=status,phase=phase,pid=os.getpid(),updated=time.time(),max_parallel=2,
            active_sessions=sorted(active),sessions=current,usage_before=before,usage_after=batch.usage() if done else None)
        batch.save_json(STATE,central)
        hierarchy_released=all(complete(n,current) for n,j in JOBS.items() if j['phase'] in ('curve','group6'))
        batch.save_json(HIER_STATE,dict(central,status=status if hierarchy_released else 'waiting_for_group6_baseline'))
        batch.save_json(ROOT/'handoff/colab-group6-state.json',dict(central,
            sessions={n:s for n,s in current.items() if JOBS[n]['phase']=='group6'}))
        reports(current,status)
        if done:kernel.SetThreadExecutionState(0x80000000);return
        time.sleep(15)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--job',choices=JOBS);args=parser.parse_args()
    configure(args.job)
    if args.job:batch.worker(args.job)
    else:supervise()
