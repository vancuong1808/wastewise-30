"""Local CPU-only coarse-label preparation. Never touches a training runtime."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import random
import subprocess
import time

for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[key]='2'
import numpy as np
from PIL import Image, ImageDraw, ImageOps

ROOT=Path(__file__).resolve().parents[1]
WORK=Path('E:/cnntention-data/coarse-external')
AUDIT=WORK/'audit'
MANIFEST=ROOT/'decisions/coarse_external_manifest.csv'
GREEN_NAMES=['Glass','Glassware','Cardboard','Paper','Tissue','Plastic','Can']
GREEN_MAP={0:'glass',1:'glass',2:'cardboard',3:'paper',5:'plastic',6:'metal'}
SWIM_NAMES=['Plastic','Paper','Metal']
SWIM_MAP={2:'metal'}  # IDs are from actual data.yaml, not the incompatible classes.txt.
EXT={'.png','.jpg','.jpeg','.webp','.bmp'}


def rows(path):
    with path.open(encoding='utf-8-sig',newline='') as stream:return list(csv.DictReader(stream))


def write_csv(path,data,fields=None):
    path.parent.mkdir(parents=True,exist_ok=True)
    fields=fields or list(dict.fromkeys(k for row in data for k in row)) or ['id','reason']
    temp=path.with_suffix('.pending')
    with temp.open('w',encoding='utf-8',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=fields,extrasaction='ignore');writer.writeheader();writer.writerows(data)
    temp.replace(path)


def sha(path):
    with path.open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()


def progress(stage,**kw):
    record=dict(stage=stage,updated=time.time(),**kw)
    (ROOT/'handoff/coarse-external-progress.json').write_text(json.dumps(record,indent=2),encoding='utf-8')
    print(json.dumps(record),flush=True)


def guard():
    protected=['data/final/waste30-clean/manifest.csv','data/clean/manifest.csv',
               'data/external/external_manifest_v2.csv','results/baseline-3models-wd01/r50/split.csv']
    now={name:sha(ROOT/name) for name in protected}
    p=AUDIT/'protected_hashes.json'
    if p.exists():assert json.loads(p.read_text())==now,'Protected manifests or held-out split changed'
    else:p.write_text(json.dumps(now,indent=2),encoding='utf-8')
    held=rows(ROOT/protected[-1]);lines=[f'{r["path"]},{r["split"]}' for r in held if r['split']!='train']
    assert hashlib.sha256('\n'.join(lines).encode()).hexdigest()[:12]=='66e614e382c1'


def box_pixels(values,width,height):
    x,y,w,h=values
    if not all(math.isfinite(v) for v in values) or min(w,h)<=0:return None
    return (max(0,math.floor((x-w/2)*width)),max(0,math.floor((y-h/2)*height)),
            min(width,math.ceil((x+w/2)*width)),min(height,math.ceil((y+h/2)*height)))


def blur_score(image):
    a=np.asarray(ImageOps.fit(image.convert('L'),(256,256),Image.Resampling.BILINEAR),dtype=np.float32)
    lap=-4*a[1:-1,1:-1]+a[:-2,1:-1]+a[2:,1:-1]+a[1:-1,:-2]+a[1:-1,2:]
    return float(lap.var())


def thumb(image):return np.asarray(image.convert('L').resize((64,64),Image.Resampling.BILINEAR),dtype=np.uint8)


def normalized(a):
    a=a.reshape(len(a),-1).astype(np.float32);a-=a.mean(1,keepdims=True)
    return a/(np.linalg.norm(a,axis=1,keepdims=True)+1e-6)


def plans():
    hf=json.loads((AUDIT/'hf_info.txt').read_text(encoding='utf-8'))
    tree=json.loads((AUDIT/'swim_tree.txt').read_text(encoding='utf-8'))
    swim_commit=subprocess.check_output(['git','-C',str(WORK/'swim-repo'),'rev-parse','HEAD'],text=True).strip()
    assert tree['sha'] in (swim_commit,subprocess.check_output(['git','-C',str(WORK/'swim-repo'),'rev-parse','HEAD^{tree}'],text=True).strip())
    assert subprocess.check_output(['git','-C',str(WORK/'greensnap-repo'),'rev-parse','HEAD'],text=True).strip()==hf['sha']
    assert not tree['truncated']
    planned=[];excluded=[]
    manual_file=AUDIT/'manual_parent_exclusions.csv'
    manual={r['image']:r['reason'] for r in rows(manual_file)} if manual_file.exists() else {}
    for f in hf['siblings']:
        name=f['rfilename'];p=Path(name)
        if p.suffix.lower() not in EXT:continue
        prefix=p.stem.split('_')[0]
        reason={'taco':'taco_source','synth':'synthetic','zoom':'derived_zoom'}.get(prefix)
        if prefix not in ('dw','bower'):reason=reason or 'source_or_per_image_rights_unverified'
        if reason:excluded.append(dict(source='greensnap',image=name,reason=reason));continue
        planned.append(dict(source='greensnap',upstream_source='drinking_waste' if prefix=='dw' else 'bower',
            local_path=str(WORK/'greensnap-repo'/name),image_path=name,
            annotation_path=str(WORK/'greensnap-repo'/Path(*('labels' if part=='images' else part for part in p.with_suffix('.txt').parts))),
            source_url='https://huggingface.co/datasets/AhmedKhaled391/GreenSnap-7class-waste/blob/'+hf['sha']+'/'+name,
            license='CC0-1.0 (upstream claim)' if prefix=='dw' else 'MIT (upstream dataset card)',
            license_url='https://www.kaggle.com/datasets/arkadiyhacks/drinking-waste-classification' if prefix=='dw' else 'https://huggingface.co/datasets/BowerApp/bower-waste-annotations',
            revision=hf['sha'],upstream_split=p.parts[0]))
    for f in tree['tree']:
        name=f['path'];p=Path(name)
        if not name.startswith('Dataset/Images/') or p.suffix.lower() not in EXT:continue
        if '_aug' in p.stem.lower():excluded.append(dict(source='swim3',image=name,reason='explicit_augmentation'));continue
        if name in manual:excluded.append(dict(source='swim3',image=name,reason=manual[name]));continue
        planned.append(dict(source='swim3',upstream_source='swim3',local_path=str(WORK/'swim-repo'/name),
            image_path=name,annotation_path=str(WORK/'swim-repo/Dataset/Labels'/p.with_suffix('.txt').name),
            source_url='https://github.com/Burhan-Ahmed/SWiM3-Dataset/blob/'+swim_commit+'/'+name,
            license='Research and educational purposes; no standalone LICENSE',
            license_url='https://github.com/Burhan-Ahmed/SWiM3-Dataset#license',revision=swim_commit,upstream_split='unsplit'))
    write_csv(AUDIT/'image_plan.csv',planned);write_csv(AUDIT/'metadata_exclusions.csv',excluded)
    return planned


def prepare():
    guard();planned=plans();accepted=[];rejected=[]
    before=Counter()
    for number,parent in enumerate(planned):
        path=Path(parent['local_path']);annotation=Path(parent['annotation_path'])
        if not path.is_file() or not annotation.is_file():raise FileNotFoundError(str(path))
        with path.open('rb') as stream:
            if stream.read(43).startswith(b'version https://git-lfs.github.com/spec/v1'):raise RuntimeError('LFS pointer, download unfinished: '+str(path))
        try:
            with Image.open(path) as im:
                if im.getexif().get(274,1)!=1:
                    rejected.append(dict(**parent,reason='exif_orientation_bbox_uncertain'));continue
                image=im.convert('RGB')
        except OSError:
            rejected.append(dict(**parent,reason='unreadable_image'));continue
        names=GREEN_NAMES if parent['source']=='greensnap' else SWIM_NAMES
        mapping=GREEN_MAP if parent['source']=='greensnap' else SWIM_MAP
        boxes=[]
        for line in annotation.read_text(encoding='utf-8').splitlines():
            if not line.strip():continue
            values=line.split();assert len(values)==5,(annotation,line)
            label=int(values[0]);assert 0<=label<len(names),(annotation,label)
            boxes.append((label,box_pixels(list(map(float,values[1:])),*image.size)))
        original_sha=sha(path)
        for k,(label,box) in enumerate(boxes):
            group=mapping.get(label)
            row=dict(**parent,original_class=names[label],group=group or '',box_index=k,bbox=json.dumps(box),
                     parent_id=hashlib.sha256((parent['source']+':'+parent['image_path']).encode()).hexdigest()[:20],
                     input_sha256=original_sha,split='train')
            if not group:
                rejected.append(dict(**row,reason='tissue_unmapped' if parent['source']=='greensnap' else 'ambiguous_3class_material_mapping'));continue
            before[parent['source'],group]+=1
            if box is None or min(box[2]-box[0],box[3]-box[1])<96:
                rejected.append(dict(**row,reason='crop_short_edge_below_96'));continue
            area=(box[2]-box[0])*(box[3]-box[1]);mixed=False
            for other,(lab,b) in enumerate(boxes):
                if k==other or b is None or mapping.get(lab)==group:continue
                overlap=max(0,min(b[2],box[2])-max(b[0],box[0]))*max(0,min(b[3],box[3])-max(b[1],box[1]))
                if overlap/area>=.1:mixed=True;break
            if mixed:rejected.append(dict(**row,reason='overlapping_other_material'));continue
            crop=image.crop(box);score=blur_score(crop)
            if score<20:rejected.append(dict(**row,reason='laplacian_variance_below_20',blur_score=score));continue
            delivered=ImageOps.fit(crop,(256,256),Image.Resampling.LANCZOS)
            ident=hashlib.sha256((parent['source']+':'+parent['image_path']+':'+str(k)).encode()).hexdigest()[:24]
            target=WORK/'crops'/parent['source']/group/(ident+'.png');target.parent.mkdir(parents=True,exist_ok=True)
            if not target.exists():delivered.save(target)
            accepted.append(dict(**row,id=ident,path=str(target),crop_width=crop.width,crop_height=crop.height,
                blur_score=score,sha256=sha(target),review_status='pending_user_visual_review',split_policy='train_only'))
        if number%250==0:progress('preparing',images=number,total=len(planned),crops=len(accepted))
    write_csv(AUDIT/'candidates.csv',accepted);write_csv(AUDIT/'preparation_exclusions.csv',rejected)
    (AUDIT/'before_counts.json').write_text(json.dumps({f'{s}/{g}':v for (s,g),v in before.items()},indent=2),encoding='utf-8')
    guard();progress('prepared',images=len(planned),crops=len(accepted),excluded_regions_or_images=len(rejected))


def reference_index():
    index=AUDIT/'reference_index.csv';features=AUDIT/'reference_views.npy'
    if index.exists() and features.exists():return rows(index),np.load(features,mmap_mode='r')
    old=rows(ROOT/'data/external/external2_audit/reference_index.csv')
    paths={ROOT/r['path'] for r in old}
    # Include round2 inputs as well as accepted images, conservatively guarding all old material.
    for sub in ['data/external/external2','data/external/external2_audit/inputs']:
        paths.update(p for p in (ROOT/sub).rglob('*') if p.is_file() and p.suffix.lower() in EXT)
    def read(p):
        with Image.open(p) as im:
            im=ImageOps.exif_transpose(im).convert('RGB')
            views=np.stack([thumb(im),thumb(ImageOps.fit(im,(256,256),Image.Resampling.LANCZOS))])
        return dict(path=str(p),sha256=sha(p)),views
    refs=[];views=[]
    with ThreadPoolExecutor(max_workers=4) as pool:
        for record,view in pool.map(read,sorted(paths)):
            refs.append(record);views.append(view)
            if len(refs)%2000==0:progress('reference_index',references=len(refs))
    np.save(features,np.stack(views));write_csv(index,refs)
    return refs,np.load(features,mmap_mode='r')


class UnionFind:
    def __init__(self,n):self.parent=list(range(n))
    def find(self,x):
        while self.parent[x]!=x:self.parent[x]=self.parent[self.parent[x]];x=self.parent[x]
        return x
    def union(self,a,b):
        a,b=self.find(a),self.find(b)
        if a!=b:self.parent[max(a,b)]=min(a,b)


def dedup():
    guard();data=rows(AUDIT/'candidates.csv');refs,rt=reference_index()
    for ref in refs:
        p=Path(ref['path'])
        if p.is_relative_to(ROOT):ref['path']=p.relative_to(ROOT).as_posix()
    parent_views={};view_rows=[]
    for r in data:
        if r['local_path'] not in parent_views:
            with Image.open(r['local_path']) as image:parent_views[r['local_path']]=thumb(image)
        with Image.open(r['local_path']) as im:
            crop=im.convert('RGB').crop(json.loads(r['bbox']));full=thumb(crop)
        with Image.open(r['path']) as im:center=thumb(im)
        view_rows.append((full,center))
    views=np.stack(view_rows);x=normalized(views.reshape(-1,64,64))
    parents=list(parent_views);px=normalized(np.stack([parent_views[p] for p in parents]));parent_index={p:i for i,p in enumerate(parents)}
    probe=np.concatenate([x,px]);best=np.full(len(probe),-1.,np.float32);bestj=np.zeros(len(probe),int)
    for start in range(0,len(refs),256):
        block=np.asarray(rt[start:start+256]).reshape(-1,64,64)
        for block_view in (block,block[:,:,::-1]):
            ref=normalized(block_view)
            for a in range(0,len(probe),512):
                sim=probe[a:a+512]@ref.T;j=sim.argmax(1);v=sim[np.arange(len(j)),j];mask=v>best[a:a+len(j)]
                best[a:a+len(j)][mask]=v[mask];bestj[a:a+len(j)][mask]=start+j[mask]//2
        if start%2048==0:progress('dedup_reference',references=start,total=len(refs),crops=len(data))
    known={r['sha256']:r['path'] for r in refs};duplicates=UnionFind(len(data));leaks=UnionFind(len(data))
    parents_seen={};hashes={}
    for i,r in enumerate(data):
        r.update(duplicate_reason='',duplicate_reference='',nearest_corr='0')
        k=max([2*i,2*i+1,len(x)+parent_index[r['local_path']]],key=lambda k:best[k])
        r['nearest_corr']=float(best[k]);r['duplicate_reference']=refs[bestj[k]]['path']
        if r['input_sha256'] in known or r['sha256'] in known:r['duplicate_reason']='exact_existing'
        elif best[k]>=.97:r['duplicate_reason']='near_existing_corr'
        if r['parent_id'] in parents_seen:leaks.union(i,parents_seen[r['parent_id']])
        else:parents_seen[r['parent_id']]=i
        if r['sha256'] in hashes:duplicates.union(i,hashes[r['sha256']]);leaks.union(i,hashes[r['sha256']])
        else:hashes[r['sha256']]=i
    # Blocked all-pairs comparison: no quadratic matrix is retained in RAM.
    flipped=normalized(views[:,:,:,::-1].reshape(-1,64,64))
    for a in range(0,len(data),128):
        end=min(a+128,len(data));left=x[2*a:2*end]
        for b in range(a,len(data),256):
            stop=min(b+256,len(data))
            sim=np.maximum(left@x[2*b:2*stop].T,left@flipped[2*b:2*stop].T).reshape(end-a,2,stop-b,2).max(axis=(1,3))
            ii,jj=np.nonzero(sim>=.97)
            for i,j in zip(ii+a,jj+b):
                if i<j:duplicates.union(int(i),int(j));leaks.union(int(i),int(j))
        if a%1024==0:progress('dedup_internal',crops=a,total=len(data))
    tainted={leaks.find(i) for i,r in enumerate(data) if r['duplicate_reason']}
    for i,r in enumerate(data):
        if r['duplicate_reason']:continue
        if leaks.find(i) in tainted:r['duplicate_reason']='connected_to_existing_parent_or_crop'
        elif duplicates.find(i)!=i:r.update(duplicate_reason='duplicate_new_crop',duplicate_reference=data[duplicates.find(i)]['id'])
    write_csv(AUDIT/'dedup.csv',data)
    accepted=[r for r in data if not r['duplicate_reason']]
    write_csv(MANIFEST,accepted)
    (AUDIT/'dedup_summary.json').write_text(json.dumps(dict(references=len(refs),candidates=len(data),accepted=len(accepted),
        rejected=len(data)-len(accepted),methods='SHA256 + all-pairs gray64 centered NCC >=0.97; full parent, bbox and delivered crop vs both reference views; horizontal flips; connected-parent leakage propagation'),indent=2),encoding='utf-8')
    guard();progress('deduplicated',accepted=len(accepted),rejected=len(data)-len(accepted))


def sheets():
    data=rows(MANIFEST);grouped=defaultdict(list)
    for r in data:grouped[r['source'],r['group']].append(r)
    out=ROOT/'docs/report/coarse-external';out.mkdir(parents=True,exist_ok=True)
    sampled=[]
    for (source,group),items in sorted(grouped.items()):
        sample=random.Random(f'20261220:{source}:{group}').sample(items,min(40,len(items)))
        canvas=Image.new('RGB',(1000,math.ceil(len(sample)/8)*150),'#eeeeee');draw=ImageDraw.Draw(canvas)
        for k,r in enumerate(sample):
            with Image.open(r['path']) as image:canvas.paste(ImageOps.contain(image,(120,120)),((k%8)*125,(k//8)*150))
            draw.text(((k%8)*125,(k//8)*150+121),r['id'][:12],fill='black')
            sampled.append(dict(**r,sample_position=k,sheet=f'{source}-{group}.jpg'))
        canvas.save(out/f'{source}-{group}.jpg',quality=90)
    write_csv(AUDIT/'visual_samples.csv',sampled)
    progress('sheets',sheets=len(grouped),samples=len(sampled))


def labels():
    """Do not choose an arbitrary material for connected duplicate crops."""
    data=rows(AUDIT/'dedup.csv');by_id={r['id']:i for i,r in enumerate(data)};uf=UnionFind(len(data))
    for i,r in enumerate(data):
        r['nearest_existing_corr']=r.pop('nearest_corr',r.get('nearest_existing_corr',''))
        if r['duplicate_reason'] in ('duplicate_new_crop','conflicting_coarse_labels') and r['duplicate_reference'] in by_id:
            uf.union(i,by_id[r['duplicate_reference']])
    groups=defaultdict(set)
    for i,r in enumerate(data):groups[uf.find(i)].add(r['group'])
    conflicts={k for k,v in groups.items() if len(v)>1}
    for i,r in enumerate(data):
        if uf.find(i) in conflicts:r['duplicate_reason']='conflicting_coarse_labels'
    write_csv(AUDIT/'dedup.csv',data);accepted=[r for r in data if not r['duplicate_reason']];write_csv(MANIFEST,accepted)
    p=AUDIT/'dedup_summary.json';summary=json.loads(p.read_text());summary.update(accepted=len(accepted),rejected=len(data)-len(accepted),conflicting_components=len(conflicts))
    p.write_text(json.dumps(summary,indent=2),encoding='utf-8');guard();progress('label_conflicts',accepted=len(accepted),conflicting_components=len(conflicts))


def visual():
    data=rows(AUDIT/'dedup.csv');review=AUDIT/'visual_review.csv'
    rejected={r['id']:r['reason'] for r in rows(review) if r['decision']=='reject'} if review.exists() else {}
    for r in data:
        if r['id'] in rejected:r.update(review_status='rejected_visual',visual_reason=rejected[r['id']])
    accepted=[r for r in data if not r['duplicate_reason'] and r['review_status']!='rejected_visual']
    write_csv(AUDIT/'dedup.csv',data);write_csv(MANIFEST,accepted)
    summary=dict(guard_accepted=sum(not r['duplicate_reason'] for r in data),
                 visual_rejected=sum(not r['duplicate_reason'] and r['review_status']=='rejected_visual' for r in data),
                 final_accepted=len(accepted),parents=len({(r['source'],r['image_path']) for r in accepted}))
    (AUDIT/'final_summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    guard();progress('visual_filter',**summary)


def report():
    data=rows(MANIFEST);before=json.loads((AUDIT/'before_counts.json').read_text());prep=rows(AUDIT/'preparation_exclusions.csv')
    dedup_rows=rows(AUDIT/'dedup.csv');meta=rows(AUDIT/'metadata_exclusions.csv');summary=json.loads((AUDIT/'dedup_summary.json').read_text())
    after=Counter((r['source'],r['group']) for r in data);dups=Counter((r['source'],r['group']) for r in dedup_rows if r['duplicate_reason'])
    visual_rejections=Counter((r['source'],r['group']) for r in dedup_rows if not r['duplicate_reason'] and r['review_status']=='rejected_visual')
    lines=['# Ảnh ngoài chỉ có nhãn nhóm — C1','', 'Ngày kiểm tra: 20/12/2026. **Chưa nhập vào train, chưa chạy C2.** Đây là ứng viên qua bộ lọc kỹ thuật, còn chờ người dùng duyệt lưới ảnh; không giả định mọi ảnh đã được duyệt mắt. Tất cả `split=train`, `split_policy=train_only`; không gán nhãn 30 lớp.','',
        '## Kiểm chứng nguồn gốc','',
        '- [GreenSnap](https://huggingface.co/datasets/AhmedKhaled391/GreenSnap-7class-waste): cây file gốc có **14571 ảnh**, train 10268 / valid 2153 / test 2150; số lớp/crop không phải số ảnh độc lập. Card và LICENSE là giấy phép tổng hợp, không phải giấy phép chung cho mọi ảnh. Chỉ nhận prefix `dw_` (3733 ảnh, nguồn Drinking Waste CC0 theo [tác giả gốc](https://www.kaggle.com/datasets/arkadiyhacks/drinking-waste-classification)) và `bower_` (1300 ảnh, [card Bower MIT](https://huggingface.co/datasets/BowerApp/bower-waste-annotations)). Không bịa tác giả/URL cấp ảnh khi nguồn không cung cấp; manifest giữ URL file upstream, revision và nhánh nguồn.',
        '- GreenSnap: Glass/Glassware → glass; Cardboard → cardboard; Paper → paper; Plastic → plastic; Can → metal; Tissue bỏ. Glassware gộp theo vật liệu, không khẳng định có thể tái chế chung với chai lọ. Loại TACO, synthetic, zoom dẫn xuất và nhánh không xác minh được nguồn/quyền từng ảnh (COCO/LVIS/Openverse/team/Roboflow gốc). Không coi ảnh nền đời thực là ảnh rác đã dùng.',
        '- [SWiM3 gốc](https://github.com/Burhan-Ahmed/SWiM3-Dataset): README công bố 6429 nhưng cây `Dataset/Images` thực có **6363 ảnh**, **3253 `_aug`**, còn **3110** tên không có `_aug`; không cộng `Old_version` và `Splitted_Dataset` lặp. Annotation gốc chỉ có ID 0/1/2, khớp `data.yaml` Plastic/Paper/Metal, **không khớp classes.txt 10 lớp**. Vì Plastic mô tả cả cốc giấy và Paper gồm wood/carton, chỉ ID2 Metal → metal; loại ID0/1 vì thiếu nhãn con. Không suy ra Cup/Carton/Wood từ tên ảnh.',
        '- SWiM3 cho phép nghiên cứu/giáo dục trong README, **không có LICENSE chuẩn, không có nguồn/tác giả từng ảnh**. Không gọi là CC0/MIT hay nguồn mở không hạn chế. Mẫu đầu có ảnh chai nền trắng và ảnh nén nặng, nên chưa xác nhận tuyên bố tất cả là ảnh smartphone tự chụp. Loại `_aug` không chứng minh mọi biến đổi không ghi tên đã biến mất; các crop có nguồn mơ hồ cần tiếp tục duyệt.',
        '', '## Số crop theo nhóm','', '| Nguồn | Nhóm | Bbox ánh xạ trước lọc ảnh | Sau size/blur/overlap | Loại trùng | Loại duyệt mẫu | Còn lại chờ duyệt |','|---|---|---:|---:|---:|---:|---:|']
    pre=Counter((r['source'],r['group']) for r in dedup_rows)
    for key in sorted(set(pre)|set(after)|{tuple(k.split('/')) for k in before}):
        s,g=key;lines.append(f'| {s} | {g} | {before.get(s+"/"+g,0)} | {pre[key]} | {dups[key]} | {visual_rejections[key]} | {after[key]} |')
    lines+=['',f'Tổng **{len(data)} crop**, từ **{len({(r["source"],r["image_path"]) for r in data})} ảnh cha**. Không diễn giải crop là ảnh chụp độc lập. Organic/clothes_shoes/styrofoam không được bổ sung trong lần này.','',
        '| Nguồn | Ảnh cha có crop trước dedup | Ảnh cha có crop còn lại | Ảnh cha mất toàn bộ crop vì guard/duyệt mẫu | Crop trùng bị loại |',
        '|---|---:|---:|---:|---:|']
    for source in ['greensnap','swim3']:
        old_parents={r['image_path'] for r in dedup_rows if r['source']==source}
        new_parents={r['image_path'] for r in data if r['source']==source}
        lines.append(f'| {source} | {len(old_parents)} | {len(new_parents)} | {len(old_parents-new_parents)} | {sum(r["source"]==source and bool(r["duplicate_reason"]) for r in dedup_rows)} |')
    lines+=['',
        '## Quy tắc và kiểm tra','',
        '- Crop bbox YOLO, clip theo biên; cạnh ngắn trước resize >=96 px. Chuẩn bị RGB 256×256 bằng resize giữ tỉ lệ + center crop như pipeline. Loại EXIF có thể làm lệch bbox, lớp không khớp, bbox có >=10% diện tích thuộc annotation vật liệu khác và Laplacian variance <20 trên ảnh xám 256×256. Ngưỡng mờ là heuristic cố định, không bảo đảm phát hiện mọi ảnh mờ/synthetic.',
        f'- Guard đối chiếu **{summary["references"]} file cũ**: toàn bộ raw core, package active (gồm val/test), external trước và external2. SHA-256 file và NCC xám 64×64 đã trừ trung bình, chuẩn hóa L2 >=0.97, kể cả lật ngang; so full parent/bbox/delivered crop với full FOV/center crop reference. So toàn bộ ứng viên với nhau theo block CPU, không dùng CLIP để cắt trước các cặp.',
        '- Nếu một crop/ảnh cha nối tới reference cũ, loại cả nhóm crop cùng cha và nhóm gần trùng nối với nó. Các crop khác nhau cùng ảnh cha không bị coi tự động là cùng một crop; parent_id được giữ để không chia qua các tập. Nhóm crop gần trùng có nhãn vật liệu mâu thuẫn bị loại cả nhóm, không chọn tùy tiện nhãn đầu tiên. `nearest_existing_corr` chỉ là điểm với kho cũ; duplicate_new_crop trỏ tới đại diện thành phần liên thông, có thể nối gián tiếp. Guard không chứng minh vắng mọi bản cắt/xoay/phối cảnh mạnh.',
        '- SHA các manifest active và split trước/sau không đổi; fingerprint val/test **66e614e382c1**, không sửa val/test hay đóng gói dataset đang train. Chỉ xử lý cục bộ CPU, không gọi Colab.',
        '', '### Loại ở bước metadata (ảnh)', '']
    for (source,reason),count in sorted(Counter((r['source'],r['reason']) for r in meta).items()):lines.append(f'- {source}: {reason}: {count}.')
    lines+=['','### Loại ở bước crop/ảnh','']
    for (source,reason),count in sorted(Counter((r['source'],r['reason']) for r in prep).items()):lines.append(f'- {source}: {reason}: {count}.')
    lines+=['','### Loại trùng (crop)','']
    for (source,reason),count in sorted(Counter((r['source'],r['duplicate_reason']) for r in dedup_rows if r['duplicate_reason']).items()):lines.append(f'- {source}: {reason}: {count}.')
    by_id={r['id']:r for r in dedup_rows}
    shared=sum(r['source']=='swim3' and r['duplicate_reason']=='duplicate_new_crop' and
               by_id[r['duplicate_reference']]['source']=='greensnap' and
               by_id[r['duplicate_reference']]['upstream_source']=='drinking_waste' for r in dedup_rows)
    lines+=['',f'**Có {shared} crop SWiM3 nối gần trùng với nhánh Drinking Waste của GreenSnap.** Vì vậy nhận định trong khảo sát cũ rằng SWiM3 độc lập hoàn toàn là không được dữ liệu này ủng hộ. Các bản GreenSnap nguồn CC0 được ưu tiên giữ trước trong cùng thành phần trùng; không cộng hai bản làm quan sát mới. Không tìm thấy match kho cũ ở ngưỡng guard trong lần này không chứng minh mọi bản cắt/xoay mạnh đã được phát hiện.']
    lines+=['','### Duyệt mẫu trực tiếp','',
        'Đã xem 6 lưới, 240 crop đầu ra, cùng 18 ảnh cha SWiM3 ở bước thăm dò. Mẫu cho thấy nhiều vật còn mới, crop gần nhãn hàng và nhiều góc của cùng kiểu lon; không kết luận mọi ảnh là rác đã dùng hay quan sát độc lập. Nhãn paper có một số bao bì khó phân biệt giấy/bìa; metal SWiM3 có ít nhất một crop chai nhựa bị gán nhãn sai. Các mẫu không chắc được loại, lý do từng ID ở `audit/visual_review.csv`. Mẫu không phát hiện rõ ảnh dựng không chứng minh toàn bộ kho không còn synthetic không ghi tên. Cần duyệt tiếp trước C2.','']
    for (source,reason),count in sorted(Counter((r['source'],r.get('visual_reason','')) for r in dedup_rows if r['review_status']=='rejected_visual').items()):lines.append(f'- {source}: {reason}: {count}.')
    lines+=['','## Lưới để duyệt mắt','', 'Mỗi lưới lấy mẫu tái lập tối đa 40 crop/nguồn/nhóm; CSV mẫu đầy đủ có ID và vị trí. Không coi kiểm tra mẫu là duyệt toàn bộ kho. C2 mặc định tắt và chưa chạy.','']
    for s,g in sorted(after):lines.append(f'- [{s} / {g}](report/coarse-external/{s}-{g}.jpg)')
    lines+=['','## C2 — đã viết mã/test, chưa chạy','',
        '`training/make_coarse_notebook.py` tạo **riêng** `training/waste30-coarse-resnet.ipynb`; không đổi notebook clean mà bộ điều phối A/B đang đọc. Model và cell chia val/test giống bản clean. Cờ `WASTE30_COARSE_EXTRA` mặc định 0; bật cần `WASTE30_HIER=1`, lambda >0, cosine, không SAM/MIX. `WASTE30_COARSE_MANIFEST` chọn manifest; loader hỗ trợ đường dẫn tương đối theo vị trí manifest và chỉ nhận split=train/train_only thuộc 8 nhóm. Chưa đóng gói/upload nguồn này lên Colab.',
        'Loss lớp weighted/smoothed CE30 chỉ tính trên hàng có nhãn lớp hợp lệ; hàng nhãn nhóm dùng sentinel -100 và không có gradient từ CE30. CE8 tính trên cả fine/coarse, nhân lambda. Các nhãn nhóm của ảnh fine phải khớp mapping. Batch toàn coarse cũng có loss hữu hạn và gradient nhóm; lambda=0 khôi phục loss fine-only.',
        'Sampler mặc định 25 coarse +103 fine /128 =19,53% (không vượt 20% ở bất kỳ batch nào), coarse lấy có hoàn lại, fine xáo trộn không lặp trong epoch và bỏ phần dư. Với 8071 fine, có **78 bước/epoch thay vì 63** của baseline; cần tính khác biệt ngân sách này khi thiết kế ablation C2 sau. Norm/class weight/val/test chỉ dùng fine như cũ. Config ghi số ảnh coarse, SHA manifest, quota và steps/epoch.',
        'Test cục bộ: `clean-env/python -X utf8 training/test_coarse_extra.py` kiểm mask, loss thủ công, gradient, all-fine bằng loss cũ, batch quota, sampler tái lập, manifest và collation. Đây là test tensor/dataloader CPU, không train mô hình. C2 chưa có kết quả accuracy.',
        '', 'Manifest: `decisions/coarse_external_manifest.csv`. Ảnh và audit: `E:/cnntention-data/coarse-external/` (không vào git). Audit giữ image_plan, metadata/preparation exclusions, candidates, reference_index/views, dedup.csv, số liệu, revision, giấy phép và visual_samples. Replay: `clean-env/python -X utf8 src/prepare_coarse_external.py --stage all` sau khi tải các file trong image_plan bằng sparse checkout/LFS. Không commit/push.','']
    (ROOT/'docs/coarse-external-report.md').write_text('\n'.join(lines),encoding='utf-8')
    guard();progress('completed',accepted=len(data),parents=len({(r['source'],r['image_path']) for r in data}),summary=summary)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--stage',choices=['prepare','dedup','labels','visual','sheets','report','all'],default='all');args=parser.parse_args()
    AUDIT.mkdir(parents=True,exist_ok=True)
    for stage in ['prepare','dedup','labels','visual','sheets','report'] if args.stage=='all' else [args.stage]:globals()[stage]()
