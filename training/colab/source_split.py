"""Two-slot R50 source ablation; reuses batch worker and its immutable backups."""
import argparse
import csv
import ctypes
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import batch

ROOT=batch.ROOT
STATE=ROOT/'handoff/colab-source-split-state.json'
REPORT=ROOT/'handoff/colab-source-split-report.md'
JOBS={
    'w30-batch-src-core-s42':dict(model='resnet50',wd=.1,hours=3,train_sources='core',train_images=5592),
    'w30-batch-src-real-s42':dict(model='resnet50',wd=.1,hours=3,train_sources='core+real',train_images=6555),
    'w30-batch-src-studio-s42':dict(model='resnet50',wd=.1,hours=3,train_sources='core+studio',train_images=6744),
}
BASELINE=ROOT/'results/baseline-3models-wd01/r50/results.csv'


def load_rows(path):
    with path.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))


def configure():
    batch.JOBS=JOBS
    batch.SEEDS=[42]
    original=batch.model_cells
    groups_path=ROOT/'decisions/external_source_groups.csv'
    group_digest=hashlib.sha256(groups_path.read_bytes()).hexdigest()
    source_groups={r['source']:r['group'] for r in load_rows(groups_path)}
    def cells(name,seeds):
        result=original(name,seeds)
        assert seeds==[42]
        result[8]+=f'\nassert EXTERNAL_SOURCE_GROUPS == {source_groups!r}\n'
        result[8]+='''
selected_indices=variant_train('resnet50')
selected_sources=dict(Counter(records[i]['source'] for i in selected_indices))
print('SELECTED_SOURCE_COUNTS', json.dumps(selected_sources, sort_keys=True), flush=True)
with (out/'selected-train.csv').open('w',encoding='utf-8',newline='') as stream:
    writer=csv.writer(stream);writer.writerow(['path','class','domain','source'])
    for i in selected_indices:
        writer.writerow([records[i]['rel'],classes[labels[i]],domains[i],records[i]['source']])
assert not any(records[i]['source'] in ('alistairking_restored','alistairking_worn_crop') for i in selected_indices)
'''
        result[13]=result[13].replace('manifest=str(manifest_path),',f'source_groups_sha256={group_digest!r}, manifest=str(manifest_path),',1)
        return result
    batch.model_cells=cells


def states():
    result={}
    for name in JOBS:
        p=ROOT/'handoff'/(name.replace('w30-','colab-')+'.json')
        if p.exists():result[name]=json.loads(p.read_text(encoding='utf-8'))
    return result


def write_report(current,status):
    full=next(r for r in load_rows(BASELINE) if r['model']=='resnet50' and r['seed']=='42')
    records=[('full (đối chứng đã có)',full)]
    for name,job in JOBS.items():
        item=current.get(name,{}).get('completed_seeds',{}).get('42')
        records.append((job['train_sources'],item['row'] if item else None))
    metrics=['val_macro_f1','test_accuracy','test_macro_f1','test_default_accuracy','test_default_macro_f1','test_real_world_accuracy','test_real_world_macro_f1']
    lines=['# R50 seed 42 — tách nguồn ảnh ngoài','',f'Trạng thái: {status}. Các chỉ số dưới đây là phần trăm.','',
        '| Cấu hình | Train | Best epoch | Val F1 | Test acc | Test F1 | Default acc | Default F1 | Real-world acc | Real-world F1 |',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for label,r in records:
        values=[f'{100*float(r[k]):.3f}' for k in metrics] if r else ['—']*len(metrics)
        lines.append('| '+ ' | '.join([label,str(r['train_images']) if r else '—',str(r['best_epoch']) if r else '—',*values])+' |')
    for name,s in current.items():
        lines += ['',f'- {name}: {s.get("status")}, seed={s.get("seed")}, epoch={s.get("epoch")}, stopped={s.get("stopped")}; output `{s.get("local_dir")}`.']
        if s.get('errors'):lines.append('  Errors: '+json.dumps(s['errors'],ensure_ascii=False))
    lines += ['', 'Recipe cố định: R50 từ đầu, seed 42, AdamW LR 1e-3, WD 0.1, batch 128, warmup 5, cosine tối đa 100 epoch, patience 20, EMA 0.998, label smoothing 0.1, fp16, workers 4, ARCH rỗng, SAM/MIX tắt.',
        'Val/test giữ nguyên 1193/1181 và fingerprint `66e614e382c1`. `split.csv` vẫn mô tả toàn bộ split gốc; `selected-train.csv` mới là danh sách thật được đưa vào loader trong mỗi lượt.',
        'Ba lượt mới đều bỏ stylized/worn/restored. Full có thêm 364 ảnh phục hồi/crop sau leak guard; chỉ dùng làm đối chứng tham khảo, không coi là phép so sánh cô lập riêng phong cách nguồn.',
        'Chỉ một seed: chưa kết luận mạnh; real_world có sai số thăm dò khoảng ±2 điểm (không phải khoảng tin cậy đã ước lượng cho chênh lệch). Hai nhóm khác số ảnh, cơ cấu lớp và nguồn; mixed được gán studio_like theo quy tắc trước chạy. default/real_world là miền thư mục core, không phải nhãn studio/scene thuần nhất.',
        'Chọn checkpoint theo val macro-F1. Test và hai lát miền chỉ báo cáo, không dùng để đổi phân nhóm hoặc chọn checkpoint. Xem `docs/external-source-split.md` và `decisions/external_source_groups.csv`.','']
    REPORT.write_text('\n'.join(lines),encoding='utf-8')


def live_worker(name, state):
    import psutil
    try:
        process=psutil.Process(state.get('pid') or -1)
        command=process.cmdline()
        return (process.is_running() and '--job' in command
                and command[command.index('--job')+1]==name
                and any(Path(x).resolve()==Path(__file__).resolve() for x in command if x.endswith('source_split.py')))
    except (psutil.Error, ValueError, IndexError, OSError):
        return False


def planned_starts(current, active, started, limit=2):
    available=max(0,limit-len(active))
    return [name for name in JOBS if name not in started
            and '42' not in current.get(name,{}).get('completed_seeds',{})][:available]


def supervise():
    kernel=None
    if os.name=='nt':
        kernel=ctypes.windll.kernel32;kernel.CreateMutexW.restype=ctypes.c_void_p
        handle=kernel.CreateMutexW(None,False,'Local\\Waste30SourceSplitSupervisor')
        if not handle:raise ctypes.WinError()
        if kernel.GetLastError()==183:return
        assert kernel.SetThreadExecutionState(0x80000001)
    previous=json.loads(STATE.read_text(encoding='utf-8')) if STATE.exists() else {}
    current=states()
    started=set()
    processes={}
    for name,s in current.items():
        for seed,item in s.get('completed_seeds',{}).items():
            folder=Path(item['source_dir'])
            checked=batch.validate_seed(folder,'resnet50',int(seed))
            config=json.loads((folder/'run-config.json').read_text(encoding='utf-8'))
            assert config['train_sources']==JOBS[name]['train_sources']
            assert int(checked['row']['train_images'])==JOBS[name]['train_images']
        if live_worker(name,s):
            started.add(name)  # Adopt its monitor; never interrupt live training.
        elif s.get('owned'):
            batch.cli('stop','-s',name,timeout=90)
            _,output=batch.cli('status','-s',name,timeout=60)
            assert 'not found' in output.lower() or 'no active' in output.lower()
            s.update(owned=False,stopped=True,status='interrupted',updated=time.time())
            batch.save_json(ROOT/'handoff'/(name.replace('w30-','colab-')+'.json'),s)
    before=previous.get('usage_before') or batch.usage()
    while True:
        current=states()
        active={name for name in started if live_worker(name,current.get(name,{}))
                or (name in processes and processes[name].poll() is None)}
        for name in planned_starts(current,active,started):
            log=(ROOT/'handoff'/(name+'-controller.log')).open('a',encoding='utf-8')
            processes[name]=subprocess.Popen([sys.executable,'-X','utf8','-u',str(Path(__file__).resolve()),'--job',name],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
            log.close();started.add(name);active.add(name)
        for name in started:
            s=current.get(name,{})
            expired=s.get('owned') and s.get('deadline_at') and time.time()>s['deadline_at']
            crashed=name not in active
            if (expired or crashed) and s.get('owned'):
                if expired and name in processes:batch.kill_cli(processes[name])
                batch.cli('stop','-s',name,timeout=90)
                _,output=batch.cli('status','-s',name,timeout=60)
                absent='not found' in output.lower() or 'no active' in output.lower()
                s.update(owned=not absent,stopped=absent,status='timed_out' if expired else s.get('status','failed'),updated=time.time())
                batch.save_json(ROOT/'handoff'/(name.replace('w30-','colab-')+'.json'),s)
        current=states()
        finished=all(name in started or '42' in current.get(name,{}).get('completed_seeds',{}) for name in JOBS) and not active and not any(s.get('owned') for s in current.values())
        status=('completed' if all('42' in current.get(n,{}).get('completed_seeds',{}) for n in JOBS) else 'finished_with_errors') if finished else 'running'
        batch.save_json(STATE,dict(status=status,pid=os.getpid(),updated=time.time(),max_parallel=2,
            active_sessions=sorted(active),usage_before=before,usage_after=batch.usage() if finished else None,sessions=current))
        write_report(current,status)
        if finished:
            if kernel:kernel.SetThreadExecutionState(0x80000000)
            return
        time.sleep(15)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--job',choices=JOBS);args=parser.parse_args()
    configure()
    if args.job:batch.worker(args.job)
    else:supervise()
