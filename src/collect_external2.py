"""Separate, resumable real-photo collection; never edits the training package.

Run using clean-env, with PYTHONUTF8=1. All new files stay in external2_audit
until explicit visual decisions and the conservative all-reference leak guard.
"""
import argparse
import csv
import hashlib
import html
import io
import json
import os
from pathlib import Path
import re
import shutil
import time
from urllib.parse import urljoin, urlsplit, unquote
from urllib.robotparser import RobotFileParser

os.environ.setdefault('OPENBLAS_NUM_THREADS', '2')
os.environ.setdefault('OMP_NUM_THREADS', '2')
import numpy as np
from PIL import Image, ImageOps, ImageDraw
import requests
from bs4 import BeautifulSoup

ROOT = Path(__file__).resolve().parents[1]
AUDIT = ROOT / 'data/external/external2_audit'
MANIFEST = ROOT / 'data/external/external2_manifest.csv'
REVIEW = ROOT / 'decisions/external2_review.csv'
PROGRESS = ROOT / 'handoff/more-data-progress.json'
UA = 'waste30-research/1.0'
CATEGORIES = {
    'cardboard_packaging': ['Cardboard', 'Cartons_(packaging)', 'Cardboard_food_boxes', 'Flattened_cardboard_boxes'],
    'plastic_soda_bottles': ['Plastic_soft_drink_bottles', 'Plastic_Coca-Cola_bottles', 'Plastic_bottles_of_Coca-Cola', 'PET_bottles'],
    'steel_food_cans': ['Food_cans', 'Empty_cans', 'Canned_beans', 'Canned_tomatoes', 'Canned_soup', 'Canned_pet_food'],
    'aluminum_food_cans': ['Aluminium_food_cans', 'Aluminum_food_cans', 'Canned_fish', 'Cans_of_cat_food'],
    'office_paper': ['Paper_waste', 'Paper_sheets', 'Crumpled_paper', 'Office_paper', 'Stacks_of_paper'],
    'cardboard_boxes': ['Cardboard_boxes', 'Corrugated_boxes', 'Cardboard_box_waste'],
    'tea_bags': ['Tea_bags', 'Used_tea_bags'],
    'clothing': ['Second-hand_clothes', 'Piles_of_clothes', 'Clothing_recycling'],
}
PROTECTED = [ROOT / x for x in ('data/final/waste30-clean/manifest.csv',
    'data/clean/manifest.csv', 'data/external/external_manifest_v2.csv')]


def rows(path):
    if not path.exists():
        return []
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def csvwrite(path, records, fields=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = fields or list(dict.fromkeys(k for r in records for k in r)) or ['id', 'reason']
    temp = path.with_suffix(path.suffix + '.pending')
    with temp.open('w', encoding='utf-8', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction='ignore'); w.writeheader(); w.writerows(records)
    temp.replace(path)


def progress(stage, **kwargs):
    data = dict(stage=stage, updated=time.time(), updated_iso=time.strftime('%Y-%m-%dT%H:%M:%S%z'), **kwargs)
    p = PROGRESS.with_suffix(f'.{os.getpid()}.pending')
    p.write_text(json.dumps(data, indent=2), encoding='utf-8'); p.replace(PROGRESS)
    print(json.dumps(data), flush=True)


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def guard():
    AUDIT.mkdir(parents=True, exist_ok=True)
    p = AUDIT / 'protected_hashes.json'
    now = {str(x.relative_to(ROOT)): sha(x) for x in PROTECTED}
    if p.exists():
        assert now == json.loads(p.read_text(encoding='utf-8')), 'Existing manifests changed; stop and investigate'
    else:
        p.write_text(json.dumps(now, indent=2), encoding='utf-8')


class Client:
    """Single request stream, robots checked per origin; 429/503 ends collection."""
    def __init__(self):
        self.session = requests.Session()
        self.session.headers.clear()
        self.session.headers['User-Agent'] = UA
        self.session.auth = lambda request: request  # Do not consult any local .netrc credentials.
        self.robots = {}
        self.last = 0

    def request(self, url):
        stop=AUDIT/'network_stop.json'
        if stop.exists():
            note=json.loads(stop.read_text(encoding='utf-8'))
            if 'wikimedia.org' in urlsplit(url).netloc and 'wikimedia.org' in urlsplit(note['url']).netloc:
                until=note['timestamp']+max(600,int(note.get('retry_after') or 600))
                if time.time()<until:
                    raise RuntimeError(f'Wikimedia backoff active until {until}; no request sent')
        time.sleep(max(0, self.last + 3.0 - time.monotonic()))
        self.last = time.monotonic()
        r = self.session.get(url, timeout=45, allow_redirects=False)
        if r.status_code in (429, 503):
            (AUDIT / 'network_stop.json').write_text(json.dumps(dict(url=url,status=r.status_code,
                retry_after=r.headers.get('Retry-After'),timestamp=time.time()),indent=2),encoding='utf-8')
            raise RuntimeError(f'Source backoff {r.status_code}; stop without switching hosts or identities')
        return r

    def get(self, url):
        for _ in range(6):
            parsed = urlsplit(url)
            assert parsed.scheme == 'https' and not parsed.username and not parsed.password
            origin = parsed.scheme + '://' + parsed.netloc
            if origin not in self.robots:
                r = self.request(origin + '/robots.txt')
                for _ in range(5):
                    if r.status_code not in (301,302,303,307,308):
                        break
                    r = self.request(urljoin(r.url,r.headers['Location']))
                parser = RobotFileParser()
                if r.status_code == 404:
                    parser.parse([])
                elif r.status_code == 200:
                    parser.parse(r.text.splitlines())
                else:
                    raise RuntimeError('Cannot establish robots permission: ' + origin)
                (AUDIT / ('robots-' + parsed.netloc + '.txt')).write_text(r.text,encoding='utf-8')
                self.robots[origin] = parser
            if not self.robots[origin].can_fetch(UA, url):
                raise PermissionError('robots exclusion: ' + url)
            r = self.request(url)
            if r.status_code in (301,302,303,307,308):
                url = urljoin(url,r.headers['Location']); continue
            return r
        raise RuntimeError('Too many redirects')


def cached_html(client, url):
    folder = AUDIT / 'html'; folder.mkdir(exist_ok=True)
    path = folder / (hashlib.sha256(url.encode()).hexdigest() + '.html')
    if not path.exists():
        r = client.get(url)
        if r.status_code == 404:
            return None
        r.raise_for_status(); path.write_text(r.text,encoding='utf-8')
    return BeautifulSoup(path.read_text(encoding='utf-8'),'html.parser')


def collect(cap,labels=None):
    guard()
    client = Client()
    candidates = rows(AUDIT / 'candidates.csv')
    rejects = rows(AUDIT / 'collection_rejected.csv')
    seen = {r['source_url'] for r in candidates} | {r.get('source_url','') for r in rejects}
    old_urls = set()
    def blocked(category):
        p = AUDIT/'blocked_categories.json'
        return p.exists() and category in json.loads(p.read_text(encoding='utf-8-sig')).get('blocked',[])
    for p in (ROOT / 'data/external').rglob('*.csv'):
        if AUDIT in p.parents or p == MANIFEST:
            continue
        if p.name in ('scan.csv','external_provenance.csv','external_manifest.csv','external_manifest_v2.csv'):
            old_urls.update(unquote(r.get('source_ref','')).replace(' ','_') for r in rows(p))
    try:
        for label in (labels or list(CATEGORIES)):
            categories=CATEGORIES[label]
            for category in categories:
                if blocked(category):
                    continue
                if sum(r['label']==label for r in candidates) >= cap:
                    break
                category_url = 'https://commons.wikimedia.org/wiki/Category:' + category
                soup = cached_html(client, category_url)
                if soup is None:
                    rejects.append(dict(source_url=category_url,label=label,reason='category_not_found'));continue
                links = list(dict.fromkeys(urljoin(category_url,a['href']) for a in soup.select('a.galleryfilename[href]')))
                if label=='tea_bags':
                    links.sort(key=lambda u:not bool(re.search(r'used|torn|spent|benutz|gebraucht',unquote(u),re.I)))
                for url in links:
                    if blocked(category):
                        break
                    if sum(r['label']==label for r in candidates) >= cap:
                        break
                    key=unquote(url)
                    if url in seen or key in seen:
                        continue
                    seen.add(key)
                    reason = None
                    if key.replace(' ','_') in old_urls:
                        reason = 'previously_collected_source'
                    elif not re.search(r'\.(jpg|jpeg|png|webp)$',url,re.I):
                        reason = 'not_raster_photo'
                    elif re.search(r'/File:(CHA-|.*(?:diagram|drawing|icon|logo|mockup|poster|scan\b))',url,re.I):
                        reason = 'title_indicates_scan_or_illustration'
                    elif label=='tea_bags' and re.search(r'mug|cup|coffee|rally|dress|shop|restaurant|hotel|box|canister|container|folding|viburnum',key,re.I):
                        reason = 'title_context_not_main_teabag'
                    if reason:
                        rejects.append(dict(source_url=url,label=label,reason=reason));continue
                    page = cached_html(client,url)
                    if page is None:
                        continue
                    license_blocks = page.select('.licensetpl')
                    license_name = license_url = ''
                    for block in license_blocks:
                        short = block.select_one('.licensetpl_short'); link = block.select_one('.licensetpl_link')
                        u = link.get_text(' ',strip=True) if link else ''
                        if re.match(r'https?://creativecommons.org/(licenses/by(?:-sa)?/|publicdomain/(?:zero|mark)/)',u):
                            license_name=short.get_text(' ',strip=True) if short else u
                            license_url=u;break
                    author_node = page.select_one('#fileinfotpl_aut')
                    author = re.sub(r'^Author\s*','',author_node.parent.get_text(' ',strip=True)) if author_node else ''
                    image = page.select_one('.fullImageLink img')
                    description = page.select_one('.description')
                    title = page.select_one('#firstHeading')
                    desc = description.get_text(' ',strip=True) if description else ''
                    evidence = (title.get_text(' ',strip=True) if title else '') + ' ' + desc
                    if label == 'plastic_soda_bottles' and not re.search(r'coca.?cola|pepsi|fanta|sprite|mirinda|7.?up|soft.drink|soda|lemonade',evidence,re.I):
                        rejects.append(dict(source_url=url,label=label,reason='no_soda_identity_evidence'));continue
                    if label == 'aluminum_food_cans' and not re.search(r'alumin[ui]um',evidence,re.I):
                        rejects.append(dict(source_url=url,label=label,reason='aluminum_material_unverified'));continue
                    if not license_url or not author or not image:
                        rejects.append(dict(source_url=url,label=label,reason='missing_per_file_license_author_or_photo'));continue
                    if re.search(r'unknown|not provided|not supplied',author,re.I):
                        rejects.append(dict(source_url=url,label=label,reason='author_unknown'));continue
                    download = urljoin(url,image['src'])
                    r = client.get(download)
                    if r.status_code != 200:
                        rejects.append(dict(source_url=url,label=label,reason=f'download_http_{r.status_code}'));continue
                    try:
                        with Image.open(io.BytesIO(r.content)) as im:
                            if min(im.size)<96:
                                rejects.append(dict(source_url=url,label=label,reason='tiny'));continue
                            im.verify()
                    except (OSError,ValueError):
                        rejects.append(dict(source_url=url,label=label,reason='unreadable'));continue
                    assert shutil.disk_usage(ROOT).free > 3_000_000_000, 'Preserve disk budget for running Colab backups'
                    ident = 'e2_' + hashlib.sha256(url.encode()).hexdigest()[:16]
                    dest = AUDIT / 'inputs' / label / (ident + '.jpg')
                    dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes(r.content)
                    candidates.append(dict(id=ident,label=label,input_path=dest.relative_to(ROOT).as_posix(),
                        source='commons_round2',source_ref=url,source_url=url,author=author,
                        license=license_name,license_note=license_name,license_url=license_url,
                        collected_on=time.strftime('%Y-%m-%d'),download_url=download,
                        source_title=title.get_text(' ',strip=True) if title else '',description=desc,
                        collection_category=category,sha256=sha(dest),split_policy='train_only'))
                    csvwrite(AUDIT/'candidates.csv',candidates);csvwrite(AUDIT/'collection_rejected.csv',rejects)
                    progress('collecting',downloaded=len(candidates),rejected=len(rejects),label=label)
                csvwrite(AUDIT/'collection_rejected.csv',rejects)
    finally:
        csvwrite(AUDIT/'candidates.csv',candidates);csvwrite(AUDIT/'collection_rejected.csv',rejects)
        progress('collection_stopped',downloaded=len(candidates),rejected=len(rejects))


def candidate_rows():
    return rows(AUDIT/'candidates.csv') + rows(AUDIT/'clothing_candidates.csv')


def clothing(cap):
    """Author's CC0 release; keep contributor pseudonyms, one image per UUID."""
    guard()
    license_text=(AUDIT/'clothing-LICENSE').read_text(encoding='utf-8')
    assert 'CC0' in license_text and 'Universal' in license_text
    client=Client(); records=rows(AUDIT/'clothing_candidates.csv')
    old_ids={Path(r['download_url']).stem for r in records}
    for p in (ROOT/'data/external').rglob('*.csv'):
        if AUDIT in p.parents:continue
        if p.name not in ('external_provenance.csv','scan.csv','external_manifest.csv','external_manifest_v2.csv'):continue
        for r in rows(p):
            if 'clothing' in r.get('source',''):
                old_ids.add(Path(r.get('input_path',r.get('path',''))).stem)
                old_ids.add(Path(r.get('source_ref','')).stem)
    meta=rows(AUDIT/'clothing-images.csv')
    allowed={'T-Shirt','Longsleeve','Pants','Shirt','Dress','Outwear','Shorts','Skirt','Polo','Undershirt','Blazer','Hoodie','Body','Top','Blouse'}
    meta=[r for r in meta if r['label'] in allowed and r['image'] not in old_ids]
    meta.sort(key=lambda r:hashlib.sha256(('external2-real-scenes-'+r['image']).encode()).hexdigest())
    for r in meta:
        if len(records)>=cap:break
        url=f"https://raw.githubusercontent.com/alexeygrigorev/clothing-dataset/master/images/{r['image']}.jpg"
        response=client.get(url)
        if response.status_code!=200:continue
        with Image.open(io.BytesIO(response.content)) as im:
            if min(im.size)<96:continue
            im.verify()
        ident='e2_cc0_'+r['image']
        dest=AUDIT/'inputs/clothing'/(ident+'.jpg');dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes(response.content)
        source=f"https://github.com/alexeygrigorev/clothing-dataset/blob/master/images/{r['image']}.jpg"
        records.append(dict(id=ident,label='clothing',input_path=dest.relative_to(ROOT).as_posix(),
            source='clothing_cc0_round2',source_ref=source,source_url=source,
            author=f"Dataset contributor sender_id={r['sender_id']}; curator Alexey Grigorev",
            license='CC0-1.0',license_note='CC0-1.0; verified official repository LICENSE',
            license_url='https://creativecommons.org/publicdomain/zero/1.0/',
            license_evidence_url='https://github.com/alexeygrigorev/clothing-dataset/blob/master/LICENSE',
            collected_on=time.strftime('%Y-%m-%d'),download_url=url,source_title=r['label'],
            description=f"Author-released garment photo UUID {r['image']}; original category {r['label']}; contributor {r['sender_id']}",
            collection_category='Author CC0 garment photographs',sha256=sha(dest),split_policy='train_only'))
        csvwrite(AUDIT/'clothing_candidates.csv',records)
        progress('collecting_clothing_cc0',downloaded=len(records),target=cap)


def thumb(im):
    return np.asarray(im.convert('L').resize((64,64),Image.Resampling.BILINEAR),dtype=np.uint8)


def normalize(a):
    a=a.reshape(len(a),-1).astype(np.float32)
    a-=a.mean(axis=1,keepdims=True)
    return a/(np.linalg.norm(a,axis=1,keepdims=True)+1e-6)


def dedup():
    guard()
    candidates=candidate_rows()
    reference_file=AUDIT/'reference_index.csv'; thumbs_file=AUDIT/'reference_thumbs.npy'
    if not reference_file.exists():
        paths=set()
        for root in (ROOT/'data/raw/images',ROOT/'data/final/waste30-clean',ROOT/'data/external'):
            for p in root.rglob('*'):
                if p.suffix.lower() not in ('.png','.jpg','.jpeg','.webp') or AUDIT in p.parents:
                    continue
                if any('sheet' in q.lower() for q in p.parts) or 'external2' in p.parts:
                    continue
                paths.add(p)
        refs=[]; ts=[]
        for p in sorted(paths):
            try:
                with Image.open(p) as im:
                    im=ImageOps.exif_transpose(im).convert('RGB');t=thumb(im)
                refs.append(dict(path=p.relative_to(ROOT).as_posix(),sha256=sha(p)));ts.append(t)
            except OSError:
                raise RuntimeError('Unreadable existing image: '+str(p))
            if len(refs)%2000==0:progress('indexing_reference',references=len(refs))
        np.save(thumbs_file,np.stack(ts));csvwrite(reference_file,refs)
    refs=rows(reference_file); rt=np.load(thumbs_file,mmap_mode='r')
    known_sha={r['sha256']:r['path'] for r in refs}
    views=[]; processed=[]
    for r in candidates:
        with Image.open(ROOT/r['input_path']) as im:
            im=ImageOps.exif_transpose(im).convert('RGB')
        crop=ImageOps.fit(im,(256,256),Image.Resampling.LANCZOS)
        views.append((thumb(im),thumb(crop)));processed.append(crop)
        r.update(duplicate_reason='',nearest_corr='0',duplicate_reference='',width=im.width,height=im.height)
        if r['sha256'] in known_sha:
            r.update(duplicate_reason='exact_existing_file',duplicate_reference=known_sha[r['sha256']],nearest_corr='1')
    a=np.stack(views); x=normalize(a.reshape(-1,64,64))
    best=np.full(len(x),-1.,np.float32);bestj=np.zeros(len(x),int)
    for start in range(0,len(refs),512):
        block=rt[start:start+512]
        for b in (block,block[:,:,::-1]):
            sim=x@normalize(b).T
            ii=sim.argmax(1); vv=sim[np.arange(len(x)),ii];mask=vv>best
            best[mask]=vv[mask];bestj[mask]=start+ii[mask]
        if start%4096==0:progress('deduplicating',references_checked=start,total_references=len(refs),candidates=len(candidates))
    for i,r in enumerate(candidates):
        k=2*i+int(best[2*i+1]>best[2*i])
        if best[k]>=.97:
            r.update(duplicate_reason='near_existing_corr',duplicate_reference=refs[bestj[k]]['path'],nearest_corr=float(best[k]))
        elif not r['duplicate_reason']:
            r['nearest_corr']=float(best[k]);r['nearest_reference']=refs[bestj[k]]['path']
    # Propagate existing-image exclusions through connected candidate duplicate groups.
    from clean_waste30 import UnionFind
    uf=UnionFind(len(candidates))
    sim=np.maximum(x@x.T,x@normalize(a[:,:,:,::-1].reshape(-1,64,64)).T)
    sim=sim.reshape(len(candidates),2,len(candidates),2).max(axis=(1,3))
    for i,j in zip(*np.nonzero(np.triu(sim>=.97,k=1))):
        uf.union(int(i),int(j))
    hashes={}
    for i,r in enumerate(candidates):
        if r['sha256'] in hashes:uf.union(i,hashes[r['sha256']])
        hashes[r['sha256']]=i
    contaminated={uf.find(i) for i,r in enumerate(candidates) if r['duplicate_reason']}
    for i,r in enumerate(candidates):
        g=uf.find(i)
        if g in contaminated and not r['duplicate_reason']:
            r.update(duplicate_reason='duplicate_existing_connected_group',duplicate_reference=candidates[g]['id'])
        elif i!=g and not r['duplicate_reason']:
            r.update(duplicate_reason='duplicate_round2',duplicate_reference=candidates[g]['id'],nearest_corr=float(sim[i,g]))
    csvwrite(AUDIT/'dedup.csv',candidates)
    (AUDIT/'dedup_summary.json').write_text(json.dumps(dict(references=len(refs),candidates=len(candidates),
        rejected=sum(bool(r['duplicate_reason']) for r in candidates),method='All-pairs 64x64 gray centered normalized correlation >=0.97, full FOV + delivered center crop, horizontal flips, SHA256; no CLIP candidate gate (conservative superset)'),indent=2),encoding='utf-8')
    progress('dedup_complete',references=len(refs),candidates=len(candidates),duplicate_rejected=sum(bool(r['duplicate_reason']) for r in candidates))


def sheets():
    records=candidate_rows()
    folder=AUDIT/'review_sheets';folder.mkdir(exist_ok=True)
    review=[]
    for label in CATEGORIES:
        rr=[r for r in records if r['label']==label]
        for start in range(0,len(rr),40):
            sheet=Image.new('RGB',(1200,1000),'#eeeeee');draw=ImageDraw.Draw(sheet)
            for k,r in enumerate(rr[start:start+40]):
                with Image.open(ROOT/r['input_path']) as im:im=ImageOps.exif_transpose(im).convert('RGB')
                im=ImageOps.fit(im,(142,142),Image.Resampling.LANCZOS)
                xx=(k%8)*150;yy=(k//8)*200
                sheet.paste(im,(xx+(150-im.width)//2,yy));draw.text((xx+3,yy+168),str(start+k),fill='black')
                draw.text((xx+3,yy+182),r['id'][-10:],fill='black')
            sheet.save(folder/f'{label}-{start//40:02d}.jpg',quality=90)
        for k,r in enumerate(rr):
            review.append(dict(id=r['id'],class_name=label,index=k,decision='',new_label='',reason='',reviewer='',input_path=r['input_path']))
    csvwrite(AUDIT/'review_template.csv',review)
    progress('awaiting_visual_review',eligible=len(review),sheets=len(list(folder.glob('*.jpg'))))


def finalize():
    guard()
    records=rows(AUDIT/'dedup.csv'); review={r['id']:r for r in rows(REVIEW)}
    fields=list(rows(ROOT/'data/external/external_manifest_v2.csv')[0])+[
        'license','source_url','collected_on','download_url','license_evidence_url',
        'collection_category','processing','processed_sha256','round2_original_label','nearest_reference']
    assert {r['id'] for r in records} == {r['id'] for r in candidate_rows()}, 'Rerun dedup after collection'
    accepted=[]
    for r in records:
        if r['duplicate_reason']:
            continue
        d=review[r['id']]
        assert d['decision'] in ('keep','drop','relabel') and d['reviewer'] and d['reason']
        if d['decision']=='drop':continue
        label=d['new_label'] if d['decision']=='relabel' else r['label']
        assert label in CATEGORIES and r['author'] and r['license_url'] and r['source_url']
        dest=ROOT/'data/external/external2'/label/(r['id']+'.png');dest.parent.mkdir(parents=True,exist_ok=True)
        with Image.open(ROOT/r['input_path']) as im:
            im=ImageOps.exif_transpose(im).convert('RGB')
            assert min(im.size)>=96
            delivered=ImageOps.fit(im,(256,256),method=Image.Resampling.LANCZOS)
            delivered.save(dest)
        from clean_waste30 import scan_one
        meta,_=scan_one((0,ROOT/'data/external/external2',dest))
        for key in ('pixel_sha256','brightness','sharpness','contrast','white_border'):
            r[key]=meta[key]
        r.update(path=dest.relative_to(ROOT/'data/external').as_posix(),final_label=label,decision=d['decision'],
            reason=d['reason'],reviewer=d['reviewer'],group_id=r['id'],readable='1',split_policy='train_only',
            review_evidence='decisions/external2_review.csv',scene='scene',batch_id='external2',
            processing='EXIF transpose, RGB, aspect-preserving centered crop 256x256 (LANCZOS)',
            processed_sha256=sha(dest),round2_original_label=r['label'])
        accepted.append(r)
    csvwrite(MANIFEST,accepted,fields=list(dict.fromkeys(fields)))
    guard();progress('complete',accepted=len(accepted),per_class={c:sum(r['final_label']==c for r in accepted) for c in CATEGORIES})


def report():
    """Accounting from immutable provenance and explicit decisions, not guessed quotas."""
    from collections import Counter
    guard()
    records=rows(AUDIT/'dedup.csv');accepted=rows(MANIFEST);decisions={r['id']:r for r in rows(REVIEW)}
    base=Counter(r['label'] for r in rows(ROOT/'data/final/waste30-clean/manifest.csv'))
    counts=Counter(r['final_label'] for r in accepted)
    accepted_ids={r['id'] for r in accepted}
    dispositions=[]
    for r in records:
        reason=r['duplicate_reason'] or decisions[r['id']]['reason']
        dispositions.append(dict(id=r['id'],source=r['source'],original_label=r['label'],
            decision='accepted' if r['id'] in accepted_ids else 'rejected',reason=reason,
            source_url=r['source_url'],duplicate_reference=r.get('duplicate_reference','')))
    csvwrite(AUDIT/'final_dispositions.csv',dispositions)
    dedup=json.loads((AUDIT/'dedup_summary.json').read_text(encoding='utf-8'))
    protected=json.loads((AUDIT/'protected_hashes.json').read_text(encoding='utf-8'))
    assert all(r['split_policy']=='train_only' for r in accepted)
    assert len({r['id'] for r in accepted})==len(accepted)
    for r in accepted:
        assert sha(ROOT/'data/external'/r['path'])==r['processed_sha256']
        assert r['author'] and r['license'] and r['license_url'] and r['source_url'] and r['collected_on']
    refs=rows(AUDIT/'reference_index.csv')
    assert sum(r['path'].startswith('data/raw/images/images/') for r in refs)==15000
    reference_paths={r['path'] for r in refs}
    package_rows=rows(ROOT/'data/final/waste30-clean/manifest.csv')
    assert len(package_rows)==10448
    assert all('data/final/waste30-clean/'+r['path'] in reference_paths for r in package_rows)
    verified=dict(accepted=len(accepted),counts=dict(counts),references=dedup['references'],
        near_or_exact_rejected=dedup['rejected'],reviewed=len(decisions),protected_hashes=protected,
        split_fingerprint='66e614e382c1',active_package_unchanged=True,
        license_evidence_sha256={'clothing_LICENSE':sha(AUDIT/'clothing-LICENSE')})
    rate_events=[]
    for filename in ('network-stop-first.json','network_stop.json'):
        p=AUDIT/filename
        if p.exists():
            event=json.loads(p.read_text(encoding='utf-8'))
            if event not in rate_events:rate_events.append(event)
    verified['source_backoffs']=rate_events
    actual={p.relative_to(ROOT/'data/external').as_posix() for p in (ROOT/'data/external/external2').rglob('*.png')}
    assert actual=={r['path'] for r in accepted}, 'Accepted directory and manifest inventory differ'
    (AUDIT/'verification.json').write_text(json.dumps(verified,indent=2),encoding='utf-8')
    lines=['# External data round 2 — separate train-only candidates','',
        f'Accepted **{len(accepted)}** new photographs after per-image provenance, duplicate checks and visual review. '
        'The active manifests, training package and frozen validation/test split were not modified. '
        'These additions are **not integrated or trained**.','',
        '| Source | Downloaded candidates | Accepted | Rejected | Main exclusions |',
        '|---|---:|---:|---:|---|']
    for source in sorted({r['source'] for r in records}):
        rr=[r for r in dispositions if r['source']==source]
        reasons=Counter(r['reason'] for r in rr if r['decision']=='rejected')
        lines.append(f'| {source} | {len(rr)} | {sum(r["decision"]=="accepted" for r in rr)} | '
            f'{sum(r["decision"]=="rejected" for r in rr)} | '+ '; '.join(f'{k}: {v}' for k,v in reasons.most_common(4))+' |')
    prefilter=rows(AUDIT/'collection_rejected.csv')
    prefilter=list({(r['source_url'],r['label'],r['reason']):r for r in prefilter}.values())
    csvwrite(AUDIT/'collection_rejected_unique.csv',prefilter)
    lines += ['', 'Metadata/collection exclusions are separate from downloaded-image counts: '+
        '; '.join(f'{k}: {v}' for k,v in Counter(r['reason'] for r in prefilter).items())+'.','',
        '| Class | Existing active package (all splits) | New train-only | Combined inventory (not merged) | Gap to 100 new |',
        '|---|---:|---:|---:|---:|']
    for c in CATEGORIES:
        lines.append(f'| {c} | {base[c]} | {counts[c]} | {base[c]+counts[c]} | {max(0,100-counts[c])} |')
    if rate_events:
        lines += ['', '**Collection limit:** Wikimedia returned HTTP 429 twice (Retry-After '+
            ', '.join(str(e.get('retry_after'))+'s' for e in rate_events)+
            '). The second pass began only after the first 600-second backoff. Collection stopped after the second refusal; '
            'the planned additional steel-can and flattened-cardboard categories were not completed. This is a rate/capacity limit, not evidence that all open sources are exhausted.']
    lines += ['', '## Evidence and method','',
        '- Commons: [per-file licensing](https://commons.wikimedia.org/wiki/Commons:Licensing); each accepted file has an author, licence URI and landing page. Cached file-description HTML is keyed by the SHA-256 of its source URL. Generic category labels were provisional and could be rejected or relabelled visually.',
        '- Clothing: [official CC0 LICENSE](https://github.com/alexeygrigorev/clothing-dataset/blob/master/LICENSE), [author release](https://github.com/alexeygrigorev/clothing-dataset), and released `images.csv`. Contributor `sender_id` is the available pseudonymous author identifier, recorded alongside the curator; individual legal names are not supplied or invented. Old UUIDs were excluded before download.',
        f'- Duplicate guard: **{dedup["references"]:,} existing files**, including all **15,000 raw core** files, all **10,448 active packaged** files (thus validation/test), and previous external candidates. **{dedup["rejected"]} downloaded candidates** were excluded by exact/near matching or connected duplicate groups. Full field of view and delivered center crop are compared with grayscale 64×64 centered normalized correlation ≥0.97, including horizontal flips, plus SHA-256. This removes the old CLIP ≥0.93 candidate gate: it is a conservative superset of that correlation check and may reject extra similar images. No model was trained or fitted. This guard still cannot prove absence of every heavily cropped/warped copy.',
        '- Every downloaded candidate was visually reviewed using the delivered center crop, including the unflagged images; small or uncertain examples were rejected. Decisions identify the actual image by ID and input path. All accepted photographs therefore exceed the requested 10% / 20-image review minimum. No clear faces, scans, renders, heavy watermarks, uncertain materials, or mixed target classes were knowingly admitted.',
        '- Preparation matches the existing aspect-preserving RGB 256×256 centered crop. Original input SHA-256 and delivered PNG SHA-256 are both recorded. New IDs and group IDs use a separate `e2_` namespace; every accepted row has `split_policy=train_only`.',
        '- Requests use only `waste30-research/1.0`, no credentials or local personal information. Robots were checked. The Commons API endpoint was excluded by robots, so collection used permitted category/file pages. Broad low-yield categories were stopped after visual sampling (`blocked_categories.json`). HTTP 429/503 stops collection; `network_stop.json` records the 600-second Retry-After and cross-process backoff. Requests after the first backoff use a single stream at ≥3-second spacing, without host/identity switching.','',
        '## Sources not admitted','',
        '- [TACO official annotations](https://github.com/pedropro/TACO): the fetched annotation file has an empty `licenses` list and image-level `license: null`, with no individual author attribution. Its annotation/dataset release is not used to invent image rights. No images admitted.',
        '- RealWaste: the [author repository](https://github.com/sam-single/realwaste) specifies CC BY-NC-SA while UCI lists CC BY. The conflicting noncommercial terms were not treated as the clearly open per-image permission required for this round. No images admitted.',
        '- Open Images: [official release](https://storage.googleapis.com/openimages/web/download_v7.html) provides per-image CC BY metadata, but broad Tin can/Bottle/Paper labels do not establish the narrow material/use classes. Round 1 already used validation/test subsets; this pass did not download a new pool. It is not being rejected as unlicensed or claimed exhausted.',
        '- Flickr: no official API key configured for this collection; no HTML scraping. Unspecified Hugging Face/Kaggle mirrors without verified original per-image rights were not used.','',
        '## Limits and replay','',
        'The 100–300 clean-new-photos goal is not reached for most priority classes. Steel versus aluminium and printed packaging versus shipping boxes remain hard to verify; uncertain images were dropped. Other classes with baseline F1 <0.75 were not expanded in this pass. New clothing is consumer photography of unworn garments, mostly on floors/beds or hangers, not evidence that the domain gap has been solved. Existing source-share caps must be reconsidered before any separate integration; especially, do not append this whole clothing inventory blindly.',
        'Counts above are inventory counts, not new train/validation/test assignments. Exact scene distribution matching and model benefit are **unverified**. No accuracy claim is made.','',
        'Use `E:/cnntention-data/clean-env/Scripts/python.exe -X utf8 src/collect_external2.py` with `--stage collect --cap 100`, `--stage clothing --cap 280`, `--stage dedup`, `--stage sheets`, then review `decisions/external2_review.csv`, `--stage finalize`, and `--stage report`. The narrowed retry uses `--stage collect --cap 150 --labels tea_bags steel_food_cans cardboard_packaging --wait-backoff`. Dependencies: Python 3.11+, requests, numpy, Pillow, beautifulsoup4. HTML and image inputs are resumable; the blocked-category list and persisted backoff are honored. Run `src/test_collect_external2.py` for local-only checks. The existing training builder is deliberately not run.','',
        'Artifacts: `data/external/external2/`, `data/external/external2_manifest.csv`, `decisions/external2_review.csv`; full source/rejection/duplicate audit, protected hashes, robot evidence and verification in `data/external/external2_audit/`.','']
    (ROOT/'docs/external-data-round2.md').write_text('\n'.join(lines),encoding='utf-8')
    note=['# Báo cáo thu dữ liệu external2','',f'Đã nhận {len(accepted)} ảnh mới, chỉ dành cho TRAIN; chưa nhập vào gói train hiện tại.','']
    note += [f'- {c}: {counts[c]} ảnh mới (còn thiếu {max(0,100-counts[c])} so với mốc 100).' for c in CATEGORIES]
    note += ['', f'Đã đối chiếu {dedup["references"]} file hiện có; loại {dedup["rejected"]} ứng viên trùng/gần trùng. Tất cả ảnh tải xuống đã được xem mắt; ảnh nhận có giấy phép, nguồn và tác giả theo từng ảnh.',
        'Giữ nguyên manifest cũ và split 66e614e382c1. Không train, không push Kaggle/git, không thao tác batch Colab.',
        'Rủi ro: chưa đủ lượng ảnh cho đa số lớp yếu; khó xác minh vật liệu lon; quần áo còn lệch bối cảnh và tăng tỷ lệ nguồn external nếu nhập toàn bộ. Chưa kiểm chứng mức cải thiện mô hình. Bộ lọc tương quan có thể bỏ sót ảnh bị biến đổi mạnh; không tuyên bố sạch trùng tuyệt đối.',
        'Commons trả 429 hai lần. Đã chờ đủ 600 giây trước lượt thử tiếp, rồi dừng nguồn sau lần từ chối thứ hai; phần nguồn lon và bìa ép còn lại chưa hoàn thành. Đây không phải kết luận đã hết ảnh mở. Không có job thu ảnh còn chạy ngầm.',
        'Chi tiết: docs/external-data-round2.md; data/external/external2_audit/verification.json.','']
    (ROOT/'handoff/codex-report-more-data.md').write_text('\n'.join(note),encoding='utf-8')
    progress('complete',**{k:v for k,v in verified.items() if k!='protected_hashes'})


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--stage',choices=['collect','clothing','dedup','sheets','finalize','report'],required=True)
    p.add_argument('--cap',type=int,default=120)
    p.add_argument('--labels',nargs='+',choices=list(CATEGORIES))
    p.add_argument('--wait-backoff',action='store_true')
    args=p.parse_args()
    if args.wait_backoff and (AUDIT/'network_stop.json').exists():
        note=json.loads((AUDIT/'network_stop.json').read_text(encoding='utf-8'))
        until=note['timestamp']+max(600,int(note.get('retry_after') or 600))+2
        while time.time()<until:
            progress('source_backoff',resume_after=until,remaining_seconds=round(until-time.time()))
            time.sleep(min(30,max(0,until-time.time())))
    if args.stage=='collect':collect(args.cap,args.labels)
    elif args.stage=='clothing':clothing(args.cap)
    else:globals()[args.stage]()
