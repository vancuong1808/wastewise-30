"""Package only public coarse inputs and define the two authorized six-label jobs."""
from collections import Counter
import csv
import hashlib
import io
import json
from pathlib import Path
import sys
import zipfile

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'training'))
from group6 import make_mapping,collapse_group,mapped_metrics

ARTIFACTS=Path('E:/cnntention-data/w30-group6')
MANIFEST=ROOT/'decisions/coarse_external_manifest.csv'
BASE=ROOT/'results/baseline-3models-wd01/r50'


def rows(path):
    with path.open(encoding='utf-8-sig',newline='') as stream:return list(csv.DictReader(stream))


def digest(path,algorithm='sha256'):
    with path.open('rb') as stream:return hashlib.file_digest(stream,algorithm).hexdigest()


def prepare_bundle():
    ARTIFACTS.mkdir(parents=True,exist_ok=True)
    metadata=ARTIFACTS/'extra-part.json';source_sha=digest(MANIFEST)
    if metadata.exists():
        old=json.loads(metadata.read_text(encoding='utf-8'))
        if old['source_manifest_sha256']==source_sha and Path(old['path']).exists() and digest(Path(old['path']),'md5')==old['md5']:
            print('Reused group6 coarse bundle',old['images'],old['bytes'],flush=True);return old
    data=rows(MANIFEST);assert len(data)==4827
    fields=['id','path','source','upstream_source','original_class','group','bbox','parent_id','sha256',
            'review_status','split','split_policy','source_url','license','license_url','revision']
    public=[]
    for r in data:
        assert r['split']=='train' and r['split_policy']=='train_only'
        assert digest(Path(r['path']))==r['sha256']
        record={k:r[k] for k in fields};record['path']='images/'+r['id']+'.png'
        assert all(':\\' not in value and ':/Users/' not in value for value in record.values())
        public.append(record)
    text=io.StringIO(newline='');writer=csv.DictWriter(text,fieldnames=fields);writer.writeheader();writer.writerows(public)
    manifest_bytes=text.getvalue().encode('utf-8')
    target=ARTIFACTS/'group6-extra-v1.zip';temp=target.with_suffix('.pending')
    with zipfile.ZipFile(temp,'w',compression=zipfile.ZIP_STORED) as archive:
        archive.writestr('group6-extra/manifest.csv',manifest_bytes)
        for original,record in zip(data,public):archive.write(original['path'],'group6-extra/'+record['path'])
    temp.replace(target)
    info=dict(path=str(target),name=target.name,md5=digest(target,'md5'),bytes=target.stat().st_size,images=len(data),
        source_manifest_sha256=source_sha,archive_manifest_sha256=hashlib.sha256(manifest_bytes).hexdigest())
    metadata.write_text(json.dumps(info,indent=2),encoding='utf-8')
    print('Prepared group6 coarse bundle',info['images'],info['bytes'],flush=True);return info


def jobs():
    groups={r['class']:r['group'] for r in rows(ROOT/'decisions/class_groups.csv')};mapping=make_mapping(groups)
    base=[r for r in rows(BASE/'split.csv') if r['split']=='train'];extra=rows(MANIFEST)
    part=json.loads((ARTIFACTS/'extra-part.json').read_text(encoding='utf-8'))
    assert part['source_manifest_sha256']==digest(MANIFEST) and len(extra)==4827 and len(base)==8071
    result={}
    for extra_enabled,suffix,seed in [(False,'a',42),(True,'b',42),(False,'a',123),(False,'a',777)]:
        name=f'w30-batch-group6-{suffix}-s{seed}';selected=[r['path'] for r in base]
        counts=Counter(mapping[r['class']] for r in base)
        if extra_enabled:
            selected+=['package/group6-extra/images/'+r['id']+'.png' for r in extra]
            counts.update(collapse_group(r['group']) for r in extra)
        result[name]=dict(model='resnet50',wd=.1,hours=4 if extra_enabled else 3,phase='group6',seed=seed,
            artifact_dir=str(ARTIFACTS/name),train_sources='full',train_fraction=1.,hier=False,hier_lambda=.5,
            class_groups=groups,group6_mapping=mapping,group6=True,group6_extra=extra_enabled,
            notebook='training/waste30-group6-resnet.ipynb',train_images=len(selected),per_class=dict(sorted(counts.items())),
            selected_sha256=hashlib.sha256('\n'.join(sorted(selected)).encode()).hexdigest(),
            extra_parts=part.get('parts',[{k:part[k] for k in ['path','name','md5']}]) if extra_enabled else [],
            extra_manifest_sha256=part['archive_manifest_sha256'] if extra_enabled else None,
            source_manifest_sha256=part['source_manifest_sha256'] if extra_enabled else None)
    return result


def split_bundle(max_bytes=64*1024*1024):
    """Independent ZIPs: transport changes only, identical member bytes and paths."""
    metadata=ARTIFACTS/'extra-part.json';info=json.loads(metadata.read_text(encoding='utf-8'))
    parts=[];archive=None;size=0;index=0
    with zipfile.ZipFile(info['path']) as original:
        for member in original.infolist():
            if archive is None or size+member.file_size>max_bytes:
                if archive:archive.close()
                index+=1;path=ARTIFACTS/f'group6-extra-part{index:02d}.zip'
                archive=zipfile.ZipFile(path,'w',compression=zipfile.ZIP_STORED)
                parts.append(dict(path=str(path),name=path.name));size=0
            archive.writestr(member.filename,original.read(member.filename));size+=member.file_size
        if archive:archive.close()
    for p in parts:p.update(md5=digest(Path(p['path']),'md5'),bytes=Path(p['path']).stat().st_size)
    info['parts']=parts;metadata.write_text(json.dumps(info,indent=2),encoding='utf-8')
    print('Transport split:',len(parts),'parts; source image/manifest bytes unchanged',flush=True)
    return parts


def report(current,status,registry):
    mapping=next(iter(registry.values()))['group6_mapping'];names=sorted(set(mapping.values()))
    lines=['# Phân loại 6 nhãn — G6-A ba seed / G6-B seed 42','',f'Trạng thái: {status}. **Bài toán đã chọn: 6 nhãn, head 6 logit; không so trực tiếp với điểm 30 lớp.** Không tự kết luận lợi ích.','',
        '| Lượt | Seed | Train | Bước/epoch | Best epoch | Train acc | Val acc | Val F1 | Test acc | Test F1 | Default acc | Real-world acc | Giờ train |',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    per_class=[]
    for seed in [42,123,777]:
        predictions=rows(BASE/f'predictions-resnet50-seed{seed}.csv');metrics=mapped_metrics(predictions,mapping)
        domains={d:mapped_metrics([r for r in predictions if r['domain']==d],mapping)['accuracy'] for d in ['default','real_world']}
        lines.append(f'| Baseline 30→6 (map top1) | {seed} | 8071 | 63 | — | — | — | — | {100*metrics["accuracy"]:.3f} | {100*metrics["macro_f1"]:.3f} | {100*domains["default"]:.3f} | {100*domains["real_world"]:.3f} | — |')
        per_class.append((f'map top1 / {seed}',metrics['per_class_f1']))
    for name,job in registry.items():
        state=current.get(name,{});item=state.get('completed_seeds',{}).get(str(job['seed']));row=item['row'] if item else None
        label='G6-B' if job['group6_extra'] else 'G6-A'
        keys=['train_accuracy','val_accuracy','val_macro_f1','test_accuracy','test_macro_f1','test_default_accuracy','test_real_world_accuracy']
        values=[f'{100*float(row[k]):.3f}' for k in keys] if row else ['—']*len(keys)
        lines.append('| '+' | '.join([label,str(job['seed']),str(job['train_images']),str(job['train_images']//128),str(row['best_epoch']) if row else '—',*values,f'{float(row["train_minutes"])/60:.3f}' if row else '—'])+' |')
        if row:per_class.append((f'{label} / {job["seed"]}',{c:float(row['test_f1_'+c]) for c in names}))
    lines+=['','## F1 từng nhãn trên test','', '| Lượt | '+' | '.join(names)+' |','|---|'+'---:|'*len(names)]
    for label,values in per_class:lines.append('| '+label+' | '+' | '.join(f'{100*values[c]:.3f}' for c in names)+' |')
    lines+=['','## Thiết lập và giới hạn','',
        '- Từ `class_groups.csv`: cardboard+paper → paper_cardboard; styrofoam → plastic. Số lớp gốc: plastic 11, paper_cardboard 6, metal 4, organic 4, glass 3, clothes_shoes 2. Head có 6 logit; class weight sqrt-inverse tính lại trên 6 nhãn của đúng train loader.',
        '- R50 từ đầu, AdamW LR1e-3 WD0.1; warmup5/cosine100, patience20; smoothing0.1; EMA0.998; batch128; fp16; workers4; ARCH/SAM/MIX/HIER tắt. G6-A: seed42/123/777, cùng 8071 ảnh cũ và cấu hình, chỉ thay seed. G6-B: seed42. Chọn checkpoint theo val macro-F1 6 nhãn.',
        '- Ưu tiên đã duyệt: hoàn tất G6-B, rồi G6-A seed123/777 để có baseline 6 nhãn đủ ba seed; phân cấp chạy sau toàn bộ các lượt G6. Không chạy lại G6-A seed42 đã hoàn tất.',
        '- G6-A: train8071. G6-B: train12898 =8071+4827 crop mới; **4827 crop vẫn pending_user_visual_review**, người dùng đã duyệt chạy thử dù chưa duyệt mắt từng ảnh. Dữ liệu mới chỉ vào train; không dùng mask C2.',
        '- A có 63 bước/epoch, B có 100; tối đa 6300/10000 bước nếu đủ 100 epoch. Không cân bằng số bước, thời gian và số ảnh; đây là khác biệt ngân sách cần giữ khi phân tích. Train accuracy đo trên cùng mẫu core1193, không augmentation; không phải toàn bộ train B.',
        '- Val1193/test1181 giữ nguyên đường dẫn và fingerprint `66e614e382c1`, chỉ ánh xạ nhãn. `split.csv` giữ split/nhãn gốc để audit; `split-group6.csv` ghi nhãn thực dùng và train bổ sung. Norm giữ thống kê core cũ.',
        '- Baseline tham chiếu được tính lại từ CSV dự đoán 30 lớp của từng seed bằng ánh xạ **lớp top1**, không phải cộng xác suất 30 lớp. Macro-F1 dùng đúng 6 nhãn. Đây là tham chiếu khác cách train; không coi là ablation thêm dữ liệu. Chỉ G6-A so với G6-B mới tách tác động thêm crop trong cùng nhiệm vụ.',
        '- F1 từng nhãn val/test được lưu trong results.csv; ma trận nhầm và biểu đồ trong PNG/CSV. Bản sao không .pt/.zip: `results/group6/`; weights/archives trên E. C2 mask không được bật hay chạy trong hai lượt này.','',
        '## Số ảnh train theo nhãn','', '| Nhãn | G6-A | G6-B |','|---|---:|---:|']
    a=registry['w30-batch-group6-a-s42'];b=registry['w30-batch-group6-b-s42']
    for c in names:lines.append(f'| {c} | {a["per_class"][c]} | {b["per_class"][c]} |')
    for name in registry:
        s=current.get(name,{})
        lines+=['',f'- {name}: {s.get("status","waiting_turn")}, epoch={s.get("epoch")}, owned={s.get("owned",False)}, stopped={s.get("stopped",False)}.']
        if s.get('last_error'):lines.append('  '+str(s['last_error'])[-700:].replace('\n',' '))
    (ROOT/'handoff/colab-group6-report.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')


if __name__=='__main__':prepare_bundle()
