"""Local-only checks; run with clean-env. Never sends network requests."""
import json
import time
from unittest.mock import patch

import numpy as np
import requests
from PIL import Image, ImageOps

import collect_external2 as c


def main():
    rng=np.random.default_rng(42)
    im=Image.fromarray(rng.integers(0,256,(128,190,3),dtype=np.uint8))
    z=c.normalize(np.stack([c.thumb(im),c.thumb(ImageOps.mirror(im))]))
    flipped=c.normalize(np.stack([c.thumb(im)[:,::-1]]))
    assert abs(float(z[1]@flipped[0])-1)<1e-5
    assert abs(float(z[0]@z[0])-1)<1e-5
    assert np.isfinite(c.normalize(np.zeros((2,64,64),dtype=np.uint8))).all()
    client=c.Client()
    assert dict(client.session.headers)=={'User-Agent':'waste30-research/1.0'}
    fixture=c.AUDIT/'selfcheck';fixture.mkdir(exist_ok=True)
    note=dict(url='https://upload.wikimedia.org/test.jpg',timestamp=time.time(),retry_after='600')
    (fixture/'network_stop.json').write_text(json.dumps(note),encoding='utf-8')
    with patch.object(c,'AUDIT',fixture),patch.object(client.session,'get',side_effect=AssertionError('No network allowed')):
        try:client.request('https://commons.wikimedia.org/wiki/Category:Tea_bags')
        except RuntimeError as error:assert 'backoff active' in str(error)
        else:raise AssertionError('Backoff was not enforced before request')
    urls=[]
    def robots(url):
        urls.append(url)
        r=requests.Response();r.status_code=200;r.encoding='utf-8';r.url=url
        r._content=b'User-agent: *\nDisallow: /blocked\n'
        return r
    with patch.object(c,'AUDIT',fixture),patch.object(client,'request',side_effect=robots):
        try:client.get('https://unit.invalid/blocked')
        except PermissionError:pass
        else:raise AssertionError('Robots exclusion was not enforced')
    assert urls==['https://unit.invalid/robots.txt']
    c.guard()
    if (c.AUDIT/'reference_index.csv').exists():
        refs=c.rows(c.AUDIT/'reference_index.csv')
        assert sum(r['path'].startswith('data/raw/images/images/') for r in refs)==15000
        paths={r['path'] for r in refs}
        package=c.rows(c.ROOT/'data/final/waste30-clean/manifest.csv')
        assert len(package)==10448 and all('data/final/waste30-clean/'+r['path'] in paths for r in package)
    print('PASS normalized flip matching, constant images, generic headers, persisted cross-host Wikimedia backoff, robots exclusion and protected inventories; no network')


if __name__=='__main__':main()
