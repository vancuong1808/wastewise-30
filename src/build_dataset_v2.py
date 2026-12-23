"""CPU-only 15-label dataset, with immutable legacy heldout and audited train additions."""
import argparse
from collections import Counter,defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import json
import os
from pathlib import Path
import random
import re
import shutil
import time

for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[key]='2'
import numpy as np
from PIL import Image,ImageOps,ImageDraw
from prepare_coarse_external import normalized,thumb,UnionFind,blur_score

ROOT=Path(__file__).resolve().parents[1]
WORK=Path('E:/cnntention-data/dataset-v2')
DATASET=WORK/'ready'
AUDIT=WORK/'audit'
BASE=ROOT/'data/final/waste30-clean'
SPLIT=ROOT/'results/baseline-3models-wd01/r50/split.csv'
OUT=ROOT/'decisions/dataset_v2_manifest.csv'
MAP={r['class']:r['label15'] for r in csv.DictReader((ROOT/'decisions/class_groups15.csv').open(encoding='utf-8'))}


def rows(path):
    if not path.exists():return []
    with path.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))


def write_csv(path,data,fields=None):
    path.parent.mkdir(parents=True,exist_ok=True)
    fields=fields or list(dict.fromkeys(k for r in data for k in r)) or ['id','reason']
    tmp=path.with_suffix('.pending')
    with tmp.open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore');w.writeheader();w.writerows(data)
    tmp.replace(path)


def sha(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def progress(stage,**values):
    record=dict(stage=stage,updated=time.time(),**values)
    (ROOT/'handoff/dataset-v2-progress.json').write_text(json.dumps(record,indent=2),encoding='utf-8')
    print(json.dumps(record),flush=True)


def guard():
    assert len(MAP)==30 and len(set(MAP.values()))==15 and MAP['coffee_grounds']=='food_waste'
    names=['data/final/waste30-clean/manifest.csv','data/clean/manifest.csv','data/external/external_manifest_v2.csv',
           'data/external/external2_manifest.csv','decisions/coarse_external_manifest.csv',
           'results/baseline-3models-wd01/r50/split.csv']
    now={name:sha(ROOT/name) for name in names};p=AUDIT/'v2-protected-hashes.json'
    if p.exists():assert json.loads(p.read_text())==now,'Existing dataset changed; inspect before continuing'
    else:p.write_text(json.dumps(now,indent=2),encoding='utf-8')
    policy={name:sha(ROOT/name) for name in ['decisions/class_groups15.csv','decisions/labels15_vi.csv']}
    policy_file=AUDIT/'v2-mapping-hashes.json'
    if policy_file.exists():assert json.loads(policy_file.read_text())==policy,'15-label mapping changed during build'
    else:policy_file.write_text(json.dumps(policy,indent=2),encoding='utf-8')
    original=rows(SPLIT)
    lines=[f'{r["path"]},{r["split"]}' for r in original if r['split']!='train']
    assert hashlib.sha256('\n'.join(lines).encode()).hexdigest()[:12]=='66e614e382c1'


def candidates():
    result=[];exclusions=[]
    # Already individually reviewed in round2; retain exact file and provenance.
    for r in rows(ROOT/'data/external/external2_manifest.csv'):
        if r['decision'] not in ('keep','relabel'):continue
        fine=r['final_label'];path=ROOT/'data/external'/r['path'];parent=ROOT/r['input_path']
        with Image.open(parent) as im:
            im=ImageOps.exif_transpose(im);w,h=im.size;side=min(w,h)
        # Existing reviewed asset is ImageOps.fit(...,256x256), centered square.
        box=[(w-side)/2,(h-side)/2,(w+side)/2,(h+side)/2]
        result.append(dict(id='v2_'+r['id'],source=r['source'],fine_label=fine,path=str(path),input_path=str(parent),
            bbox=json.dumps(box),bbox_format='prepared_existing',bbox_coordinate_space='EXIF-oriented original pixels; centered crop resized256',parent_id=r['group_id'],object_proxy=r['group_id'],
            license=r.get('license') or r['license_note'],license_url=r.get('license_url',''),author=r.get('author',''),
            source_url=r.get('source_url') or r['source_ref'],origin='external2_reuse',
            allowed_reference_paths=json.dumps([str(path.resolve()),str(parent.resolve())]),decision='accept',evidence=r['reason']))
    for r in rows(AUDIT/'coarse-refinement.csv'):
        if r['decision']!='accept':
            exclusions.append(dict(id=r['coarse_id'],source='coarse_refinement',reason=r['reason'],stage='coarse_review'));continue
        parent=Path(r['input_path']);path=Path(r['path'])
        result.append(dict(id='v2_c_'+r['coarse_id'],source='coarse_'+r['upstream_source'],fine_label=r['fine_label'],
            path=str(path),input_path=str(parent),bbox=r['bbox'],bbox_format='xyxy_pixels',parent_id=r['parent_id'],
            object_proxy=r['object_proxy'],license=r['license'],license_url=r['license_url'],author='',
            source_url=r['source_url'],origin='coarse_relabel',allowed_reference_paths=json.dumps([str(path.resolve()),str(parent.resolve())]),
            decision='accept',evidence=r['reason']))
    for filename in ['bower-v2-candidates.csv','lvis-v2-candidates.csv','lvis-train-v2-candidates.csv']:
        for r in rows(AUDIT/filename):
            result.append(dict(r,origin='fine_source',decision='accept',input_path=r.get('local_path') or r['path'],
                               evidence=r.get('review_status','source_specific_visual_review')))
    for filename,source in [('floatwaste/selected.csv','floatwaste'),('commons/selected.csv','commons_v2'),('commons/selected-extra.csv','commons_v2')]:
        for r in rows(WORK/filename):
            if r.get('fine_label')=='eggshells' and source=='commons_v2':
                exclusions.append(dict(id=r['id'],source=source,reason='wild_bird_shell_scene_outside_food_waste_domain',stage='fine_review'));continue
            result.append(dict(r,source=source,origin='fine_source',decision='accept',
                source_url=r.get('source_url') or r.get('url',''),evidence=r.get('visual_reason') or r.get('reason') or 'agent_visual_review'))
    reviews={r['id']:r for r in rows(AUDIT/'oid-v2-review.csv')}
    for r in rows(AUDIT/'oid-v2-candidates.csv'):
        review=reviews.get(r['id'])
        if not review or review['decision']!='accept':
            exclusions.append(dict(id=r['id'],source=r['source'],reason=review['reason'] if review else 'not_individually_reviewed',stage='oid_review'));continue
        r.update({k:v for k,v in review.items() if v and k not in ('id','decision')})
        result.append(dict(r,origin='fine_source',decision='accept',input_path=r['local_path'],evidence=r['reason']))
    write_csv(AUDIT/'v2-source-exclusions.csv',exclusions)
    return result


def prepare():
    guard();data=candidates();accepted=[];rejected=[];objects=Counter()
    final_review={r['id']:r for r in rows(AUDIT/'v2-final-visual-overrides.csv')}
    for number,r in enumerate(data):
        r={k:('' if v is None else str(v)) for k,v in r.items()};fine=r.get('fine_label','')
        if r.get('id') in final_review and final_review[r['id']]['decision']=='reject':
            rejected.append(dict(r,reason='final_visual_'+final_review[r['id']]['reason']));continue
        if fine not in MAP:rejected.append(dict(r,reason='unverified_fine_label'));continue
        if any(x in json.dumps(r).lower() for x in ('pexels','pixabay','unsplash')):
            rejected.append(dict(r,reason='stock_source_excluded'));continue
        if not r.get('license') or not r.get('license_url'):
            rejected.append(dict(r,reason='license_evidence_missing'));continue
        rights=(r['license']+' '+r['license_url']).lower()
        if any(x in rights for x in ['research and educational','by-nc','by-nd','noncommercial','no derivatives']):
            rejected.append(dict(r,reason='restricted_or_unspecified_license'));continue
        if not any(x in rights for x in ['cc0','publicdomain','public domain','licenses/by/','licenses/by-sa/','mit']):
            rejected.append(dict(r,reason='license_not_verified_usable'));continue
        parent=Path(r.get('input_path') or r.get('local_path') or r['path'])
        prepared=r.get('bbox_format') in ('prepared_existing','existing_coarse_crop')
        image_path=Path(r['path']) if prepared else parent
        try:
            with Image.open(image_path) as im:
                if not prepared and r.get('bbox') and im.getexif().get(274,1)!=1:
                    rejected.append(dict(r,reason='bbox_orientation_uncertain'));continue
                im=ImageOps.exif_transpose(im).convert('RGB')
                if not prepared and r.get('bbox'):
                    box=json.loads(r['bbox'])
                    if r.get('bbox_format')=='xywh':box=[box[0],box[1],box[0]+box[2],box[1]+box[3]]
                    box=[round(v) for v in box];box=[max(0,box[0]),max(0,box[1]),min(im.width,box[2]),min(im.height,box[3])]
                    im=im.crop(box)
                else:box=[0,0,im.width,im.height]
        except (OSError,ValueError):rejected.append(dict(r,reason='unreadable_or_invalid_bbox'));continue
        if min(im.size)<96:rejected.append(dict(r,reason='short_edge_below_96'));continue
        score=blur_score(im)
        if score<20:rejected.append(dict(r,reason='laplacian_variance_below_20',blur_score=score));continue
        ident=r.get('id') or 'v2_'+hashlib.sha256((str(parent)+r.get('bbox','')+fine).encode()).hexdigest()[:24]
        proxy=r.get('object_proxy') or r.get('object_id') or r.get('parent_id') or ident
        key=(r['source'],proxy)
        if objects[key]>=3:rejected.append(dict(r,reason='object_or_parent_cap_3'));continue
        objects[key]+=1
        relative=Path('package/external_v2')/fine/(ident+'.png');dest=WORK/'staging'/fine/(ident+'.png');dest.parent.mkdir(parents=True,exist_ok=True)
        if prepared:
            if not dest.exists():shutil.copy2(image_path,dest)
        else:im.save(dest)
        accepted.append(dict(r,id=ident,path=relative.as_posix(),asset_path=str(dest),fine_label=fine,label15=MAP[fine],
            bbox=r.get('bbox') if prepared else json.dumps(box),bbox_format=r.get('bbox_format') if prepared else 'xyxy_pixels',
            width=im.width,height=im.height,blur_score=score,input_path=str(parent),input_sha256=sha(parent),sha256=sha(dest),
            split='train',split_policy='train_only',review_status='individual_visual_review_passed_pending_duplicate_guard'))
        if number%100==0:progress('preparing_v2',processed=number,total=len(data),accepted=len(accepted))
    write_csv(AUDIT/'v2-candidates.csv',accepted);write_csv(AUDIT/'v2-preparation-exclusions.csv',rejected)
    progress('v2_prepared',candidates=len(accepted),rejected=len(rejected));guard()


def reference_index():
    index=AUDIT/'v2-reference-index.csv';feature_path=AUDIT/'v2-reference-views.npy'
    if index.exists() and feature_path.exists():return rows(index),np.load(feature_path,mmap_mode='r')
    old_root=Path('E:/cnntention-data/coarse-external/audit')
    refs=rows(old_root/'reference_index.csv');old=np.load(old_root/'reference_views.npy',mmap_mode='r')
    paths={str(Path(r['path']).resolve()) for r in refs}
    coarse=rows(ROOT/'decisions/coarse_external_manifest.csv');new=set()
    for r in coarse:new.update([str(Path(r['path']).resolve()),str(Path(r['local_path']).resolve())])
    new=sorted(new-paths)
    views=np.lib.format.open_memmap(feature_path,mode='w+',dtype=np.uint8,shape=(len(refs)+len(new),2,64,64))
    views[:len(refs)]=old
    def read(path):
        with Image.open(path) as im:
            im=ImageOps.exif_transpose(im).convert('RGB');a=np.stack([thumb(im),thumb(ImageOps.fit(im,(256,256),Image.Resampling.LANCZOS))])
        return dict(path=path,sha256=sha(Path(path))),a
    offset=len(refs)
    with ThreadPoolExecutor(max_workers=4) as pool:
        for k,(record,features) in enumerate(pool.map(read,new)):
            refs.append(record);views[offset+k]=features
            if k%500==0:progress('v2_reference_index',additional=k,total=len(new))
    views.flush();write_csv(index,refs);return refs,np.load(feature_path,mmap_mode='r')


def dedup():
    guard();data=rows(AUDIT/'v2-candidates.csv');refs,rt=reference_index()
    allowed=[set(json.loads(r.get('allowed_reference_paths') or '[]')) for r in data]
    reference_keys=[os.path.normcase(str(Path(r['path']).resolve())) for r in refs]
    by_path=defaultdict(list)
    for j,key in enumerate(reference_keys):by_path[key].append(j)
    allowed_indices=[{j for path in ignore for j in by_path[os.path.normcase(str(Path(path).resolve()))]} for ignore in allowed]
    parents={};images=[]
    for r in data:
        if r['input_path'] not in parents:
            with Image.open(r['input_path']) as im:parents[r['input_path']]=thumb(ImageOps.exif_transpose(im))
        with Image.open(r['asset_path']) as im:
            images.append([thumb(im),thumb(ImageOps.fit(im,(256,256),Image.Resampling.LANCZOS)),parents[r['input_path']]])
    views=np.stack(images);x=normalized(views.reshape(-1,64,64));best=np.full(len(data),-1.,np.float32);bestj=np.zeros(len(data),int)
    for start in range(0,len(refs),256):
        block=np.asarray(rt[start:start+256]).reshape(-1,64,64)
        for b in (block,block[:,:,::-1]):
            matrix=x@normalized(b).T;matrix=matrix.reshape(len(data),3,len(block)//2,2).max(axis=(1,3))
            for i,ignore in enumerate(allowed_indices):
                if ignore:
                    for j in ignore:
                        if start<=j<start+len(block)//2:matrix[i,j-start]=-1
            idx=matrix.argmax(1);value=matrix[np.arange(len(data)),idx];mask=value>best
            best[mask]=value[mask];bestj[mask]=start+idx[mask]
        if start%2048==0:progress('v2_dedup_reference',checked=start,total=len(refs),candidates=len(data))
    dup=UnionFind(len(data));leak=UnionFind(len(data));parents_seen={};hashes={};known=defaultdict(list)
    for j,r in enumerate(refs):known[r['sha256']].append(j)
    for i,r in enumerate(data):
        r.update(duplicate_reason='',nearest_existing_corr=float(best[i]),duplicate_reference=refs[bestj[i]]['path'])
        exact=[j for value in [r['sha256'],r['input_sha256']] for j in known[value]
               if j not in allowed_indices[i]]
        if exact:r.update(duplicate_reason='exact_existing_nonself',duplicate_reference=refs[exact[0]]['path'])
        elif best[i]>=.97:r['duplicate_reason']='near_existing_nonself'
        keys=[('parent_id',r['parent_id']),('parent_hash',r['input_sha256']),
              ('parent_path',os.path.normcase(str(Path(r['input_path']).resolve())))]
        for key in keys:
            if not key[1]:continue
            if key in parents_seen:leak.union(i,parents_seen[key])
            else:parents_seen[key]=i
        if r['sha256'] in hashes:dup.union(i,hashes[r['sha256']]);leak.union(i,hashes[r['sha256']])
        else:hashes[r['sha256']]=i
    # Internal matches compare only crop views: shared parents may contain distinct objects.
    crop=normalized(views[:,:2].reshape(-1,64,64));flipped=normalized(views[:,:2,...,::-1].reshape(-1,64,64))
    for a in range(0,len(data),128):
        end=min(a+128,len(data))
        for b in range(a,len(data),256):
            stop=min(b+256,len(data));sim=np.maximum(crop[2*a:2*end]@crop[2*b:2*stop].T,crop[2*a:2*end]@flipped[2*b:2*stop].T)
            sim=sim.reshape(end-a,2,stop-b,2).max(axis=(1,3));ii,jj=np.nonzero(sim>=.97)
            for i,j in zip(ii+a,jj+b):
                if i<j:dup.union(int(i),int(j));leak.union(int(i),int(j))
    tainted={leak.find(i) for i,r in enumerate(data) if r['duplicate_reason']};groups=defaultdict(set);fine_groups=defaultdict(set)
    for i,r in enumerate(data):groups[dup.find(i)].add(r['label15']);fine_groups[dup.find(i)].add(r['fine_label'])
    for i,r in enumerate(data):
        if r['duplicate_reason']:continue
        if leak.find(i) in tainted:r['duplicate_reason']='connected_parent_or_duplicate_to_existing'
        elif len(groups[dup.find(i)])>1:r['duplicate_reason']='conflicting_label15'
        elif len(fine_groups[dup.find(i)])>1:r['duplicate_reason']='conflicting_fine_label'
        elif dup.find(i)!=i:r.update(duplicate_reason='duplicate_new_crop',duplicate_reference=data[dup.find(i)]['id'])
    for r in data:r['review_status']='rejected_duplicate_guard' if r['duplicate_reason'] else 'accepted_visual_and_duplicate_guard'
    write_csv(AUDIT/'v2-dedup.csv',data);guard()
    progress('v2_deduplicated',candidates=len(data),accepted=sum(not r['duplicate_reason'] for r in data),references=len(refs))


def assemble():
    guard();base_manifest={f'package/{r["path"]}':r for r in rows(BASE/'manifest.csv')};old=rows(SPLIT);data=[]
    def copy_original(r):
        source=BASE/r['path'].removeprefix('package/');dest=DATASET/r['path'];dest.parent.mkdir(parents=True,exist_ok=True)
        if not dest.exists():shutil.copy2(source,dest)
        assert sha(source)==sha(dest)
        meta=base_manifest[r['path']]
        return dict(id='legacy_'+hashlib.sha256(r['path'].encode()).hexdigest()[:20],path=r['path'],canonical_path=r['path'],
            source=r['source'],fine_label=r['class'],label15=MAP[r['class']],license=meta.get('license_note') or 'inherited_legacy_dataset_not_per_image_reaudited',
            license_url='',author='',source_url='',parent_id='legacy_'+r['group'] if r['group'] else 'legacy_'+r['path'],
            bbox='',split=r['split'],split_policy='frozen_legacy',sha256=sha(dest),origin='legacy',review_status='inherited_legacy_decisions')
    with ThreadPoolExecutor(max_workers=4) as pool:
        for r in pool.map(copy_original,old):data.append(r)
    accepted=[r for r in rows(AUDIT/'v2-dedup.csv') if not r['duplicate_reason']]
    for r in accepted:
        dest=DATASET/r['path'];dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(r['asset_path'],dest)
        assert sha(dest)==r['sha256']
        data.append(dict(r,asset_path=str(dest),canonical_path=r['path'],split='train',split_policy='train_only'))
    assert len([r for r in data if r['split']=='val'])==1193 and len([r for r in data if r['split']=='test'])==1181
    held=sorted((r for r in data if r['split']!='train'),key=lambda r:r['canonical_path'])
    fingerprint=hashlib.sha256('\n'.join(f'{r["canonical_path"]},{r["split"]}' for r in held).encode()).hexdigest()[:12]
    assert fingerprint=='66e614e382c1'
    write_csv(DATASET/'manifest.csv',data);write_csv(OUT,[r for r in data if r['split']=='train'])
    for split in ['train','val','test']:write_csv(DATASET/'splits'/f'{split}.csv',[r for r in data if r['split']==split])
    (DATASET/'dataset-info.json').write_text(json.dumps(dict(labels=sorted(set(MAP.values())),mapping=MAP,heldout_fingerprint=fingerprint,
        split_sizes=dict(Counter(r['split'] for r in data)),new_train=len(accepted),legacy_train=8071,
        permission_scope='new additions verified separately; inherited legacy license scope unchanged',training_run=False),indent=2),encoding='utf-8')
    guard();progress('v2_assembled',split_sizes=dict(Counter(r['split'] for r in data)),new_train=len(accepted),fingerprint=fingerprint)


def sheets():
    data=rows(DATASET/'manifest.csv');out=ROOT/'docs/report/dataset-v2';out.mkdir(parents=True,exist_ok=True)
    sampled=[]
    for label in sorted(set(MAP.values())):
        candidates=[r for r in data if r['label15']==label and r['origin']!='legacy']
        if not candidates:candidates=[r for r in data if r['label15']==label and r['split']=='train']
        if not candidates:continue
        sample=random.Random('v2:20261220:'+label).sample(candidates,min(40,len(candidates)))
        canvas=Image.new('RGB',(1000,150*((len(sample)+7)//8)),'#eeeeee');draw=ImageDraw.Draw(canvas)
        for k,r in enumerate(sample):
            with Image.open(r.get('asset_path') or DATASET/r['path']) as im:canvas.paste(ImageOps.contain(im.convert('RGB'),(120,120)),((k%8)*125,(k//8)*150))
            draw.text(((k%8)*125,(k//8)*150+122),str(k)+' '+r['id'][-12:],fill='black');sampled.append(dict(r,sheet=label+'.jpg',position=k))
        canvas.save(out/(label+'.jpg'),quality=90)
    write_csv(AUDIT/'v2-visual-samples.csv',sampled);progress('v2_sheets',samples=len(sampled))


def report():
    data=rows(DATASET/'manifest.csv');before=Counter(MAP[r['class']] for r in rows(SPLIT) if r['split']=='train')
    after=Counter(r['label15'] for r in data if r['split']=='train');new=[r for r in data if r['origin']!='legacy']
    exclusions=rows(AUDIT/'v2-source-exclusions.csv')+rows(AUDIT/'v2-preparation-exclusions.csv')
    duplist=rows(AUDIT/'v2-dedup.csv');references=rows(AUDIT/'v2-reference-index.csv')
    lines=['# Dataset v2 — 15 nhãn','', '**Chỉ dựng dữ liệu cục bộ, chưa train. Không thay dataset/split mà Colab đang dùng.**','',
        'Mapping chuẩn: `decisions/class_groups15.csv`; coffee_grounds/eggshells vào food_waste; glass_bottles tách glass_jars. Không dùng bảng mô tả cũ để ghi đè mapping.','',
        '## Tồn kho train trước/sau','', '| Nhãn 15 | Train cũ | Bổ sung sạch | Train v2 | So mốc 800 |','|---|---:|---:|---:|---|']
    for label in sorted(set(MAP.values())):lines.append(f'| {label} | {before[label]} | {after[label]-before[label]} | {after[label]} | {"đạt" if after[label]>=800 else "còn thiếu "+str(800-after[label])} |')
    lines+=['',f'Train **{sum(after.values())}** =8071 cũ +**{len(new)}** bổ sung. Val **1193**, test **1181** giữ nguyên ảnh byte-identical và đường dẫn canonical; chỉ ánh xạ nhãn30→15. Fingerprint **66e614e382c1**. Mốc800–1500 là mục tiêu tham khảo, không nhân ảnh hay nới điều kiện nhãn/quyền để đạt số.','',
        '## Nguồn và cách đếm','', '| Nguồn bổ sung | Crop nhận | Ảnh cha |','|---|---:|---:|']
    for source in sorted({r['source'] for r in new}):
        group=[r for r in new if r['source']==source];lines.append(f'| {source} | {len(group)} | {len({r["parent_id"] for r in group})} |')
    origins=Counter(r['origin'] for r in new)
    lines+=['',f'“Bổ sung” được tính so với8071 train baseline: **{origins["external2_reuse"]}** từ external2 đã duyệt, **{origins["coarse_relabel"]}** từ coarse cũ phân loại lại, **{origins["fine_source"]}** từ các nguồn mịn thu trong đợt này. Không cộng các ảnh/crop bị loại vào kích thước dataset.']
    lines+=['','## Kiểm chứng và giới hạn','',
        '- Kho cũ8071 train được giữ nguyên theo split đã chốt, gồm cả các domain/style cũ. Quyền nguồn legacy kế thừa hồ sơ hiện có, không tự biến thành giấy phép mới hay khẳng định đã audit từng ảnh web trong lõi. Các ảnh bổ sung được lưu nguồn/URL/giấy phép/nhãn mịn/bbox riêng; ảnh stock từ Pexels/Pixabay/Unsplash bị chặn. Không nâng giấy phép compilation thành quyền từng ảnh.',
        '- External2: kiểm tra lại315 ảnh đã duyệt trước đó qua guard v2; số thực nhận ở bảng nguồn, không đếm là ảnh vừa tải từ Internet. Crop coarse chỉ dùng các trường hợp được xác nhận riêng trong coarse-refinement.csv: không gán toàn bộ plastic thành bottle, không gán caps thành cans, bỏ paper và nguồn SWiM3 chưa có quyền đủ rõ. Lon lặp được cap3 theo proxy/bối cảnh, không khẳng định proxy là ID vật lý.',
        '- Bower MIT theo card gốc, không có tên photographer cấp ảnh thì để trống. LVIS annotation không tự cấp quyền COCO/Flickr: chỉ giữ ảnh có license phù hợp theo metadata gốc; nhiều caption MDETR là âm, chỉ đếm bbox dương. FloatWaste nước/mờ/nhãn-vật liệu mâu thuẫn bị lọc chặt; Fashionpedia không có CC BY chung cho mọi ảnh, nhánh stock/quyền chưa rõ không nhận.',
        f'- Guard so với **{len(references)} file reference** core/external/external2/coarse và ảnh cha coarse: SHA256 + NCC xám64×64 chuẩn hóa >=0.97, kể cả lật; so full ảnh cha, full bbox và center crop. Chỉ miễn đúng ảnh coarse/external2 đang cố ý tái dùng và ảnh cha xác định của nó; vẫn so với các reference khác. Không blanket-exempt cả nguồn. Cụm nối tới ảnh cũ và nhãn15 mâu thuẫn bị loại; các crop khác nhau trong một ảnh vẫn có parent_id chung. Guard không chứng minh vắng mọi bản xoay/cắt/phối cảnh mạnh.',
        '- Ảnh mới cạnh ngắn>=96, Laplacian variance>=20 (heuristic cố định), tối đa3 crop mỗi parent/object proxy. Crop tải mới và coarse được cắt lại từ ảnh cha theo native bbox để giữ dáng vật. External2 giữ PNG256 đã duyệt trước, ghi bbox/kiểu biến đổi riêng; ảnh legacy được chép nguyên byte. Lưới là mẫu để duyệt tiếp, không phải tuyên bố mọi nguồn hoàn hảo.','',
        '## Các loại trừ','']
    counts=Counter((r.get('source','unknown'),r.get('reason','')) for r in exclusions)
    counts.update((r['source'],r['duplicate_reason']) for r in duplist if r['duplicate_reason'])
    for (source,reason),n in sorted(counts.items()):lines.append(f'- {source}: {reason}: {n}.')
    lines+=['','## Kiểm chứng nguồn gốc (đợt 1)','',
        '- **Open Images v7:** quét toàn bộ CSV nhãn người xác nhận (Confidence=1), đối chiếu metadata CC BY +author của tập train dense chính thức; không tải cả9triệu ảnh. [Trang tải chính thức](https://storage.googleapis.com/openimages/web/download_v7.html), [CVDF công bố mirror1.743.042 ảnh train dense](https://github.com/cvdfoundation/open-images-dataset). Metadata đầy đủ image_ids được cache nhưng tuyển ảnh chỉ trên dense có trong mirror; không suy số trong tập con này thành tổng số ảnh khả dụng trên Internet. MID/category lưu trong oid_classes.csv; ảnh-level label có thể sai hoặc vật quá nhỏ, nên phải duyệt từng ảnh và bbox.',
        '- **Bower:** [card và licensing MIT](https://huggingface.co/datasets/BowerApp/bower-waste-annotations#licensing-information), revision d76ea26fd69100d6ceac985721e4e1aba2ebc4cd. Card nói1440ảnh nhưng parquet thực có1578 ảnh/2546 bbox. 44crop mới đủ điều kiện sơ bộ được duyệt,34candidate trước guard. Dataset card là bằng chứng quyền cấp dataset; không có per-image photographer/URL thì để trống, không bịa attribution.',
        '- **LVIS/COCO:** [TensorFlow LVIS builder](https://www.tensorflow.org/datasets/catalog/lvis), [GLIP artefact phát hành](https://huggingface.co/GLIPModel/GLIP/tree/main/mdetr_annotations), [COCO](https://cocodataset.org/#download). Chỉ giữ license4(CC BY2)/5(CC BY-SA2) từ metadata COCO gốc; giấy phép annotation không thay giấy phép ảnh. Minival:4candidate; bản MDETR train:62crop kiểm mắt →42candidate (36chai,6cốc giấy), không coi caption âm là bbox dương. Bản derived chưa chứng minh bao phủ100% annotation LVIS gốc. Host FB gốc có robots Disallow nên không tải ở đó; dùng artefact do GLIP phát hành độc lập, không đổi host để né từ chối truy cập.',
        '- **FloatWaste:** [card gốc CC BY4](https://huggingface.co/datasets/OliviaWuYJ/sc-floatwaste), revision1e45b63020f811f07c158e3d63cdb9a4d5da649b. Metadata7906ảnh/27583bbox/25lớp; không map theo tên P_foodcontainer/P_cardboard vì attributes vật liệu có thể khác trực giác. 24ảnh được tải/duyệt,8candidate trước guard; nền nước và mờ vẫn là domain gap.',
        '- **Fashionpedia:** [điều khoản gốc](https://fashionpedia.github.io/home/data_license.html) phân biệt quyền annotation và ảnh; không có CC BY chung cho mọi ảnh. 386bbox có metadata CC/size sơ bộ được cách ly vì chưa đủ attribution/nguồn từng ảnh và có nhánh stock. Không nhận ảnh ở đợt này; clothing_shoes đã có nguồn cũ/external2.',
        '- **Wikimedia Commons:** [quy tắc tái sử dụng](https://commons.wikimedia.org/wiki/Commons:Reusing_content_outside_Wikimedia); URL File, tác giả và license từng ảnh được ghi trong manifest. Đợt đầu20ảnh→6candidate; sau429đã chờ đủ Retry-After600giây, retry cùng UA/host,1stream>=3giây/request,14ảnh→4candidate, không429lần hai. Main loại3vỏ trứng chim ngoài thiên nhiên vì khác miền food_waste; ảnh lab cutlery/tea mới chưa phải rác bẩn. Không API/path bị robots cấm, không đổi danh tính để né giới hạn.',
        '- **Coarse cũ:** đã ghi quyết định cho cả4827crop;62candidate gồm36glass (26chai,10lọ),19bao bì cardboard,7lon cócapđa dạng. Nhựa1869 không có fine subtype đáng tin nên không nhận; SWiM3 metal722 cách ly vì quyền/per-image provenance chưa đủ; paper34 loại. Đây là lựa chọn bảo thủ sau duyệt, không tuyên bố các crop còn lại đều sai.',
        '', 'Các số candidate là **trước** blur/native-size/SHA/NCC của builder; số nhận cuối ở bảng nguồn. CC BY/SA giữ license URL/author nếu nguồn cung cấp; đây không phải đợt tái cấp phép dataset thành một giấy phép chung.']
    oid=rows(AUDIT/'oid-v2-candidates.csv');review=rows(AUDIT/'oid-v2-review.csv')
    if oid:
        lines+=['',f'Open Images: tải **{len(oid)} ảnh** chọn lọc, quyết định mắt **{len(review)}**, nhận qua mắt **{sum(r["decision"]=="accept" for r in review)}** trước guard. Thống kê MID chính xác ở `audit/oid-v2-counts.json`, từng ảnh ở `oid-v2-review.csv`; không nhận ảnh chỉ vì nguồn gắn nhãn.', '', '| Nhóm OID dự kiến | Ảnh tải |', '|---|---:|']
        for label,n in sorted(Counter(r['fine_label'] for r in oid).items()):lines.append(f'| {label} | {n} |')
    lines+=['','## Hồ sơ kiểm chứng nguồn','']
    for name in ['bower-v2-report.md','lvis-v2-report.md','lvis-train-v2-report.md','source-research-float-fashion.md','commons-v2-report.md','commons-v2-extra-report.md','coarse-refinement.md','oid-review-glass.md','oid-review-bottle-cup-notes.md']:
        if (AUDIT/name).exists():lines.append(f'- `{AUDIT/name}`')
    lines+=['','## Lưới nhãn mới','']
    lines+=['Mỗi lưới lấy tối đa40 ảnh bổ sung; nếu nhãn chưa có ảnh bổ sung (ví dụ paper), hiển thị mẫu train cũ và ghi origin=legacy trong audit/v2-visual-samples.csv. Các chỉ số vị trí liên kết tới ID đầy đủ trong CSV này.','']
    for label in sorted(set(MAP.values())):lines.append(f'- [{label}](report/dataset-v2/{label}.jpg)')
    lines+=['','## File bàn giao','',
        '- `decisions/dataset_v2_manifest.csv`: **chỉ train**, có nhãn mịn30 +nhãn15, provenance và split=train. Đường dẫn tương đối theo E:/cnntention-data/dataset-v2/ready/.',
        '- `E:/cnntention-data/dataset-v2/ready/manifest.csv`: đủ train/val/test; assets trong package/, heldout trong splits/val.csv và test.csv; dataset-info.json ghi mapping/fingerprint/count. Chỉ thư mục ready/ là gói bàn giao. staging/, audit/, openimages/ và package/ tạm ở cấp trên giữ cả ảnh loại, tuyệt đối không quét chúng làm train.',
        '- Audit giữ metadata gốc, quyết định từng mẫu, hashes/source exclusions, duplicate evidence và lưới. Giữ nguyên file nguồn/candidate bị loại để kiểm tra; không xóa dataset cũ. Không upload/train/commit/push.','']
    lines+=['## Phạm vi kết luận','',
        'Dataset v2 chưa được train/đánh giá nên **chưa có bằng chứng cải thiện accuracy hay giảm overfit**. Số lượng chưa cân bằng15nhãn và ảnh sản phẩm sạch/nền nước/studio/lab có thể lệch miền lõi. Không nhân bản hay oversample vào số ảnh báo cáo. Val/test giữ nguyên ảnh giúp so sánh các phiên bản dữ liệu trên cùng bài toán15nhãn; kết quả6nhãn/30nhãn cũ không thể so trực tiếp với accuracy15nhãn.',
        'Chạy kiểm tra cục bộ: `src/test_build_dataset_v2.py` kiểm mapping, hai định dạng bbox, min-size, license/stock filter, miễn đúng self reference và bắt ảnh lật bằng NCC. Audit final verification kiểm file/hash, coverage reference, train-only additions, cap, mapping và heldout fingerprint. Bộ lọc ảnh tự động là heuristic; bản xoay/phối cảnh và cùng vật khác góc không có ID vẫn có thể sót.', '']
    document='\n'.join(lines)
    # Readable Vietnamese units without changing IDs, URLs or fingerprints.
    document=re.sub(r'(\d)(?=(?:ảnh|bbox|crop|candidate|triệu|lớp|nhãn|giây|stream|file|chai|cốc|vỏ|lon|lần|bao bì))',r'\1 ',document)
    for old_text,new_text in [('3vỏ','3 vỏ'),('3tea','3 tea'),('20ảnh','20 ảnh'),('metadata7906','metadata 7906'),
                    ('license4','license 4'),('license5','license 5'),('giây/request','giây/request'),
                    ('cũ8071','cũ 8071'),('trước315','trước 315'),('thể15','thể 15')]:document=document.replace(old_text,new_text)
    (ROOT/'docs/dataset-v2-report.md').write_text(document,encoding='utf-8');guard()
    progress('completed',train=sum(after.values()),new_train=len(new),val=1193,test=1181,labels=15)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--stage',choices=['prepare','dedup','assemble','sheets','report','all'],default='all');args=p.parse_args()
    AUDIT.mkdir(parents=True,exist_ok=True)
    for stage in ['prepare','dedup','assemble','sheets','report'] if args.stage=='all' else [args.stage]:globals()[stage]()
