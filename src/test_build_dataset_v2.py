"""Deterministic local checks; fixtures persist on E:, no downloads or cleanup."""
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image

import build_dataset_v2 as b


def main():
    assert len(b.MAP)==30 and len(set(b.MAP.values()))==15
    assert b.MAP['coffee_grounds']=='food_waste'
    assert b.MAP['glass_beverage_bottles']=='glass_bottles'
    assert b.MAP['glass_food_jars']=='glass_jars'
    fixture=Path('E:/cnntention-data/dataset-v2/audit/selfcheck')
    fixture.mkdir(parents=True,exist_ok=True)
    image=Image.fromarray(np.random.default_rng(71).integers(0,255,(240,320,3),dtype=np.uint8))
    original=fixture/'input.png';image.save(original)
    basic=dict(source='fixture',fine_label='aerosol_cans',path=str(original),input_path=str(original),
        license='CC BY 4.0',license_url='https://creativecommons.org/licenses/by/4.0/',
        source_url='https://example.org/photo',parent_id='parent')
    cases=[dict(basic,id='xywh',bbox='[20, 30, 160, 120]',bbox_format='xywh'),
           dict(basic,id='xyxy',bbox='[20, 30, 180, 150]',bbox_format='xyxy_pixels'),
           dict(basic,id='small',bbox='[0, 0, 20, 20]',bbox_format='xyxy_pixels'),
           dict(basic,id='nc',license='CC BY-NC 4.0'),
           dict(basic,id='stock',source_url='https://pexels.com/photo/example'),
           dict(basic,id='unknown',fine_label='unverified'),
           dict(basic,id='rights',license_url='')]
    with patch.object(b,'WORK',fixture),patch.object(b,'AUDIT',fixture),patch.object(b,'guard'),patch.object(b,'progress'):
        with patch.object(b,'candidates',return_value=cases):b.prepare()
        prepared=b.rows(fixture/'v2-candidates.csv')
        assert len(prepared)==2 and prepared[0]['sha256']==prepared[1]['sha256']
        assert (prepared[0]['width'],prepared[0]['height'])==('160','120')
        reasons={r['id']:r['reason'] for r in b.rows(fixture/'v2-preparation-exclusions.csv')}
        assert reasons==dict(small='short_edge_below_96',nc='restricted_or_unspecified_license',
            stock='stock_source_excluded',unknown='unverified_fine_label',rights='license_evidence_missing')
        # The intended reused file is exempt; the identical unrelated reference is not.
        same=fixture/'unrelated.png';image.save(same)
        ref=[dict(path=str(original),sha256=b.sha(original))]
        view=b.thumb(image);feature=np.stack([[view,view]])
        row=dict(basic,id='self',asset_path=str(original),sha256=b.sha(original),input_sha256=b.sha(original),
                 label15='aerosol_cans',allowed_reference_paths=json.dumps([str(original.resolve())]))
        b.write_csv(fixture/'v2-candidates.csv',[row])
        with patch.object(b,'reference_index',return_value=(ref,feature)):b.dedup()
        assert b.rows(fixture/'v2-dedup.csv')[0]['duplicate_reason']==''
        with patch.object(b,'reference_index',return_value=(ref+[dict(path=str(same),sha256=b.sha(same))],np.concatenate([feature,feature]))):b.dedup()
        assert b.rows(fixture/'v2-dedup.csv')[0]['duplicate_reason']=='exact_existing_nonself'
        # Re-encode a mirrored image: byte hashes differ, flip NCC must still catch it.
        mirror=fixture/'mirror.png';image.transpose(Image.Transpose.FLIP_LEFT_RIGHT).save(mirror)
        b.write_csv(fixture/'v2-candidates.csv',[dict(row,asset_path=str(mirror),input_path=str(mirror),
            sha256=b.sha(mirror),input_sha256=b.sha(mirror),allowed_reference_paths='[]')])
        with patch.object(b,'reference_index',return_value=(ref,feature)):b.dedup()
        found=b.rows(fixture/'v2-dedup.csv')[0]
        assert found['duplicate_reason']=='near_existing_nonself' and float(found['nearest_existing_corr'])>.999
        # Same parent bytes under different IDs must transmit a leak decision.
        alias=dict(row,id='alias',parent_id='other-source-id',asset_path=prepared[0]['asset_path'],sha256=prepared[0]['sha256'])
        b.write_csv(fixture/'v2-candidates.csv',[dict(row,allowed_reference_paths='[]'),alias])
        with patch.object(b,'reference_index',return_value=(ref,feature)):b.dedup()
        assert b.rows(fixture/'v2-dedup.csv')[1]['duplicate_reason']=='connected_parent_or_duplicate_to_existing'
        # Conflicting fine labels are rejected even when they map to the same15 label.
        cups=[dict(row,id='cup-paper',fine_label='paper_cups',label15='disposable_cups',allowed_reference_paths='[]'),
              dict(row,id='cup-foam',fine_label='styrofoam_cups',label15='disposable_cups',allowed_reference_paths='[]')]
        b.write_csv(fixture/'v2-candidates.csv',cups)
        unrelated=[dict(path=str(fixture/'flat.png'),sha256='not-a-candidate-hash')]
        with patch.object(b,'reference_index',return_value=(unrelated,np.zeros_like(feature))):b.dedup()
        assert all(r['duplicate_reason']=='conflicting_fine_label' for r in b.rows(fixture/'v2-dedup.csv'))
    print('PASS mapping, bbox, size/rights/stock filters, exact self mask, flip NCC, parent aliases and fine-label conflicts')


if __name__=='__main__':main()
