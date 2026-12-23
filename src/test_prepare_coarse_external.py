"""Local helper checks, no downloads, training, runtime calls or cleanup."""
import numpy as np
from PIL import Image
from pathlib import Path
from unittest.mock import patch

import prepare_coarse_external as c


def main():
    assert c.box_pixels([.5,.5,.5,.5],640,480)==(160,120,480,360)
    assert c.box_pixels([0,0,.5,.5],640,480)==(0,0,160,120)
    assert c.box_pixels([.5,.5,0,.5],640,480) is None
    assert c.box_pixels([float('nan'),.5,.5,.5],640,480) is None
    assert 4 not in c.GREEN_MAP and c.GREEN_MAP[1]=='glass'
    assert c.SWIM_MAP=={2:'metal'}
    a=np.random.default_rng(9).integers(0,255,(64,64),dtype=np.uint8)
    feature=c.normalized(np.stack([a,a[:,::-1],np.full((64,64),4,dtype=np.uint8)]))
    flipped=c.normalized(np.stack([a[:,::-1],a,np.full((64,64),4,dtype=np.uint8)]))
    assert float(feature[0]@flipped[1])>=.999 and float(feature[0]@feature[1])<.97
    assert np.isfinite(feature).all() and np.all(feature[2]==0)
    assert c.blur_score(Image.new('RGB',(256,256),'gray'))==0
    assert c.blur_score(Image.fromarray(np.tile(a,(4,4))))>20
    duplicates=c.UnionFind(4);leaks=c.UnionFind(4)
    duplicates.union(0,1);leaks.union(0,1);leaks.union(1,2)
    assert duplicates.find(0)==duplicates.find(1)!=duplicates.find(2)
    assert leaks.find(0)==leaks.find(2)!=leaks.find(3)
    fixture=Path('E:/cnntention-data/coarse-external/audit/c1-selfcheck');fixture.mkdir(parents=True,exist_ok=True)
    image=Image.fromarray(np.random.default_rng(11).integers(0,255,(256,256,3),dtype=np.uint8))
    image.save(fixture/'input.png');(fixture/'input.txt').write_text('0 0.5 0.5 0.8 0.8\n0 0.5 0.5 0.02 0.02\n')
    parent=dict(source='greensnap',image_path='input.png',local_path=str(fixture/'input.png'),annotation_path=str(fixture/'input.txt'))
    with patch.object(c,'WORK',fixture),patch.object(c,'AUDIT',fixture),patch.object(c,'MANIFEST',fixture/'manifest.csv'),patch.object(c,'guard'),patch.object(c,'progress'),patch.object(c,'plans',return_value=[parent]):
        c.prepare();candidates=c.rows(fixture/'candidates.csv')
        assert len(candidates)==1 and candidates[0]['group']=='glass'
        assert c.rows(fixture/'preparation_exclusions.csv')[0]['reason']=='crop_short_edge_below_96'
        with Image.open(candidates[0]['path']) as delivered:view=c.thumb(delivered)
        refs=[dict(path=candidates[0]['path'],sha256=candidates[0]['sha256'])]
        with patch.object(c,'reference_index',return_value=(refs,np.stack([[view,view]]))):c.dedup()
        assert not c.rows(fixture/'manifest.csv')
        assert c.rows(fixture/'dedup.csv')[0]['duplicate_reason']=='exact_existing'
        first=dict(candidates[0],duplicate_reason='',duplicate_reference='unrelated-reference')
        second=dict(first,id='copy',group='metal',duplicate_reason='duplicate_new_crop',duplicate_reference=first['id'])
        c.write_csv(fixture/'dedup.csv',[first,second]);c.labels();c.labels()
        assert not c.rows(fixture/'manifest.csv')
        assert all(r['duplicate_reason']=='conflicting_coarse_labels' for r in c.rows(fixture/'dedup.csv'))
        c.write_csv(fixture/'dedup.csv',[dict(first,review_status='pending_user_visual_review')])
        c.write_csv(fixture/'visual_review.csv',[dict(id=first['id'],decision='reject',reason='test_material_uncertain')])
        c.visual();c.visual()
        assert not c.rows(fixture/'manifest.csv') and c.rows(fixture/'dedup.csv')[0]['review_status']=='rejected_visual'
    print('PASS YOLO crop clipping, conservative mappings, blur and flip NCC, separate duplicate/leak components; no network/runtime calls')


if __name__=='__main__':main()
