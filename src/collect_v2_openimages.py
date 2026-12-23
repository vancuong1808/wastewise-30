"""Public Open Images metadata and selected photos only; local dataset-v2 inputs."""
import argparse
from collections import Counter,defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import json
from pathlib import Path
import random
import time
import threading
from urllib.parse import urlsplit,urljoin
from urllib.robotparser import RobotFileParser

import requests

ROOT=Path(__file__).resolve().parents[1]
WORK=Path('E:/cnntention-data/dataset-v2/openimages')
AUDIT=WORK.parent/'audit'
UA='waste30-research/2.0'
FILES={
    'human.csv':('https://storage.googleapis.com/openimages/v7/oidv7-train-annotations-human-imagelabels.csv',2735816020),
    'images.csv':('https://storage.googleapis.com/openimages/2018_04/image_ids_and_rotation.csv',3348497077),
    'dense.csv':('https://storage.googleapis.com/openimages/2018_04/train/train-images-boxable-with-rotation.csv',638407721),
}
TARGETS={
    '/m/01fgyj':('tea_bags',100),'/m/0f52bd':('eggshells',70),
    '/m/07x6ml':('plastic_detergent_bottles',100),'/m/030l0j':('plastic_detergent_bottles',60),
    '/m/02p74bx':('food_waste',100),'/m/075nhf':('cardboard_boxes',100),
    '/m/033rv2':('cardboard_packaging',60),'/m/05lw7z':('plastic_trash_bags',80),
    '/m/05gqfk':('plastic_shopping_bags',80),'/m/03v5tg':('plastic_straws',80),
    '/m/05w9t9':('aerosol_cans',100),'/m/07mcwg':('aerosol_cans',80),
    '/m/02lfqj':('plastic_food_containers',80),'/m/01w53b':('plastic_food_containers',50),
    '/m/044gvx':('glass_beverage_bottles',250),'/m/020p1v':('glass_beverage_bottles',250),
    '/m/03hftql':('glass_food_jars',70),'/m/0x181c6':('glass_food_jars',50),
    '/m/02rlncx':('plastic_water_bottles',150),
    '/m/02p5f1q':('paper_cups',100),
}


def write_csv(path,data):
    path.parent.mkdir(parents=True,exist_ok=True)
    fields=list(dict.fromkeys(k for r in data for k in r)) or ['id','reason']
    with path.open('w',encoding='utf-8',newline='') as stream:
        w=csv.DictWriter(stream,fieldnames=fields);w.writeheader();w.writerows(data)


def session():
    s=requests.Session();s.auth=lambda r:r;s.headers['User-Agent']=UA;return s


def check_origin(s,url):
    p=urlsplit(url);assert p.scheme=='https' and not p.username and not p.password
    if any(x in url.lower() for x in ['pexels','pixabay','unsplash']):raise PermissionError('Stock source excluded')
    cache=AUDIT/('robots-'+p.netloc+'.txt')
    if cache.exists():text=cache.read_text(encoding='utf-8')
    else:
        r=s.get(p.scheme+'://'+p.netloc+'/robots.txt',timeout=45)
        if r.status_code in (429,503) or r.status_code>=500:raise RuntimeError(f'robots unavailable {r.status_code}')
        # RFC9309 2.3.1.3: 4xx robots is unavailable, not an explicit Disallow.
        text=r.text if r.status_code==200 else ''
        cache.write_text(text,encoding='utf-8')
        cache.with_suffix('.json').write_text(json.dumps(dict(url=p.scheme+'://'+p.netloc+'/robots.txt',status=r.status_code,rule='RFC9309-2.3.1.3')),encoding='utf-8')
    robot=RobotFileParser();robot.parse(text.splitlines())
    if not robot.can_fetch(UA,url):raise PermissionError('robots Disallow: '+url)


def download_metadata(item):
    name,(url,size)=item;target=WORK/name
    if target.exists() and target.stat().st_size==size:return name
    partial=target.with_suffix('.partial');offset=partial.stat().st_size if partial.exists() else 0
    s=session();check_origin(s,url)
    r=s.get(url,headers={'Range':f'bytes={offset}-'} if offset else {},stream=True,timeout=(30,120))
    assert r.status_code==(206 if offset else 200),(r.status_code,url)
    started=time.monotonic();written=0
    with partial.open('ab' if offset else 'wb') as stream:
        for block in r.iter_content(1024*1024):
            stream.write(block);written+=len(block)
            delay=written/(4*1024*1024)-(time.monotonic()-started)
            if delay>0:time.sleep(delay)
    assert partial.stat().st_size==size
    partial.replace(target);print('METADATA_READY',name,size,flush=True);return name


def metadata():
    with ThreadPoolExecutor(max_workers=2) as pool:list(pool.map(download_metadata,FILES.items()))


def select():
    import pyarrow as pa
    import pyarrow.csv as pcsv
    import pyarrow.compute as pc
    pa.set_cpu_count(2)
    labels=defaultdict(set)
    reader=pcsv.open_csv(WORK/'human.csv',read_options=pcsv.ReadOptions(block_size=8*1024*1024,use_threads=False),parse_options=pcsv.ParseOptions(newlines_in_values=True),
        convert_options=pcsv.ConvertOptions(include_columns=['ImageID','LabelName','Confidence'],column_types={'ImageID':pa.string(),'LabelName':pa.string(),'Confidence':pa.float64()}))
    for number,batch in enumerate(reader):
        mask=pc.and_(pc.is_in(batch.column('LabelName'),value_set=pa.array(list(TARGETS))),pc.equal(batch.column('Confidence'),1.))
        for r in batch.filter(mask).to_pylist():labels[r['LabelName']].add(r['ImageID'])
        if number%40==0:print('LABELS_SCAN',number,{k:len(v) for k,v in labels.items()},flush=True)
    wanted=defaultdict(list)
    for mid,ids in labels.items():
        for ident in ids:wanted[ident].append(mid)
    matches=[]
    # The official CVDF mirror holds this dense subset, not every 9M URL.
    reader=pcsv.open_csv(WORK/'dense.csv',read_options=pcsv.ReadOptions(block_size=8*1024*1024,use_threads=False),parse_options=pcsv.ParseOptions(newlines_in_values=True),
        convert_options=pcsv.ConvertOptions(include_columns=['ImageID','Subset','OriginalURL','OriginalLandingURL','License','AuthorProfileURL','Author','Title','Thumbnail300KURL'],column_types={'ImageID':pa.string()}))
    wanted_values=pa.array(list(wanted))
    for number,batch in enumerate(reader):
        for r in batch.filter(pc.is_in(batch.column('ImageID'),value_set=wanted_values)).to_pylist():
            if r['Subset']!='train' or not r['License'] or not r['Author']:continue
            if not r['License'].startswith(('https://creativecommons.org/licenses/by/','http://creativecommons.org/licenses/by/')):continue
            if any(term in json.dumps(r).lower() for term in ['pexels','pixabay','unsplash']):continue
            for mid in wanted[r['ImageID']]:matches.append(dict(**r,mid=mid,fine_label=TARGETS[mid][0]))
        if number%60==0:print('LICENSE_SCAN',number,len(matches),flush=True)
    counts=Counter(r['mid'] for r in matches)
    (AUDIT/'oid-v2-counts.json').write_text(json.dumps(dict(positive_ids={k:len(v) for k,v in labels.items()},licensed_cvdf_train_ids=dict(counts),scan='full human labels, joined official dense CVDF image metadata; confidence1, CC BY and author, no known stock; other 9M URLs not fetched'),indent=2),encoding='utf-8')
    selected=[];seen=set()
    for mid,(fine,cap) in TARGETS.items():
        pool=sorted((r for r in matches if r['mid']==mid),key=lambda r:r['ImageID']);random.Random('20261220:'+mid).shuffle(pool)
        for r in pool:
            if r['ImageID'] in seen:continue
            selected.append(r);seen.add(r['ImageID'])
            if sum(x['mid']==mid for x in selected)>=cap:break
    write_csv(AUDIT/'oid-v2-selected-metadata.csv',selected)
    print('SELECTED',len(selected),Counter(r['fine_label'] for r in selected),flush=True)


def photos():
    with (AUDIT/'oid-v2-selected-metadata.csv').open(encoding='utf-8') as f:data=list(csv.DictReader(f))
    output=[];errors=[]
    # At most three public mirror requests; no original Flickr bulk crawl.
    s=session();check_origin(s,'https://open-images-dataset.s3.amazonaws.com/train/example.jpg')
    stopped=threading.Event();local=threading.local()
    def fetch(r):
        ident=r['ImageID'];path=WORK/'images'/(ident+'.jpg');path.parent.mkdir(exist_ok=True)
        url='https://open-images-dataset.s3.amazonaws.com/train/'+ident+'.jpg'
        if not path.exists():
            if stopped.is_set():return None,dict(id=ident,status='not_requested_after_rate_limit')
            if not hasattr(local,'session'):local.session=session()
            try:response=local.session.get(url,timeout=60)
            except requests.RequestException as exc:return None,dict(id=ident,status=type(exc).__name__)
            if response.status_code in (429,503):
                stopped.set()
                write_csv(AUDIT/'oid-v2-network-stop.csv',[dict(url=url,status=response.status_code,retry_after=response.headers.get('Retry-After',''))])
                return None,dict(id=ident,status=response.status_code)
            if response.status_code!=200:return None,dict(id=ident,status=response.status_code)
            path.write_bytes(response.content)
        return dict(id='oid_'+ident,source='openimages_v7_train',fine_label=r['fine_label'],mid=r['mid'],
            local_path=str(path),bbox='',license=r['License'],license_url=r['License'],author=r['Author'],author_url=r['AuthorProfileURL'],
            source_url=r['OriginalLandingURL'],image_url=url,title=r['Title'],parent_id='oid_'+ident,
            decision='pending_visual_review',evidence='human_positive_image_label_not_bbox'),None
    with ThreadPoolExecutor(max_workers=3) as pool:
        for number,(record,error) in enumerate(pool.map(fetch,data)):
            if record:output.append(record)
            if error:errors.append(error)
            if number%50==0:
                write_csv(AUDIT/'oid-v2-candidates.csv',output)
                print('PHOTOS',number,len(output),flush=True)
    write_csv(AUDIT/'oid-v2-candidates.csv',output);write_csv(AUDIT/'oid-v2-download-errors.csv',errors)
    print('PHOTOS_READY',len(output),'requires visual label/crop review',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--stage',choices=['metadata','select','photos','all'],default='all');args=p.parse_args()
    WORK.mkdir(parents=True,exist_ok=True);AUDIT.mkdir(parents=True,exist_ok=True)
    for stage in ['metadata','select','photos'] if args.stage=='all' else [args.stage]:globals()[stage]()
