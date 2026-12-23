"""A separate six-logit notebook; does not edit the active curve/hierarchy notebook."""
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent
nb=json.loads((HERE/'waste30-clean-resnet.ipynb').read_text(encoding='utf-8'))


def text(i):return ''.join(nb['cells'][i]['source'])


def put(i,value):
    compile(value,f'group6:{i}','exec');nb['cells'][i]['source']=value.splitlines(keepends=True)
    nb['cells'][i].update(outputs=[],execution_count=None)


def sub(i,old,new):
    value=text(i);assert value.count(old)==1,(i,old)
    put(i,value.replace(old,new))


sub(1,'TRAIN_FRACTION = float(',
    'GROUP6_EXTRA = os.environ.get("WASTE30_GROUP6_EXTRA", "0") == "1"\nTRAIN_FRACTION = float(')
sub(1,'+ ("-smoke" if SMOKE else "")',
    '+ ("-group6-b" if GROUP6_EXTRA else "-group6-a") + ("-smoke" if SMOKE else "")')
runtime=(HERE/'group6_runtime.py').read_text(encoding='utf-8')
sub(8,'core_train = [i for i in splits["train"] if not train_only[i]]',runtime+'''
assert not HIER and not SAM and not MIX and SCHEDULE == 'cosine' and TRAIN_FRACTION == 1 and TRAIN_SOURCES == 'full'
globals().update(prepare_group6(globals(), manifest_path.parent/'group6-extra/manifest.csv' if GROUP6_EXTRA else None))
assert len(splits['train']) == (12898 if GROUP6_EXTRA else 8071)
assert NUM_CLASSES == 6 and len(splits['val']) == 1193 and len(splits['test']) == 1181
with (out/'split-group6.csv').open('w',encoding='utf-8',newline='') as stream:
    writer=csv.writer(stream);writer.writerow(['path','class','original_class','domain','source','split'])
    for split,indices in splits.items():
        for i in indices:
            writer.writerow([records[i]['rel'],classes[labels[i]],records[i]['fine_class'],domains[i],records[i]['source'],split])
print('GROUP6', classes, len(splits['train']), 'extra', GROUP6_EXTRA_ROWS, 'review', GROUP6_REVIEW_STATUSES, flush=True)
core_train = [i for i in splits["train"] if not train_only[i]]''')
sub(12,'    row.update({f"val_f1_{c}": val_f1[class_index[c]].item() for c in ("clothing", "newspaper")})',
    '    row.update({f"val_f1_{c}": val_f1[class_index[c]].item() for c in classes})\n'
    '    test_f1 = 2 * full_confusion.diag() / (full_confusion.sum(0) + full_confusion.sum(1)).clamp_min(1)\n'
    '    row.update({f"test_f1_{c}": test_f1[class_index[c]].item() for c in classes})\n'
    '    row.update(group6=True, group6_extra=GROUP6_EXTRA, extra_images=GROUP6_EXTRA_ROWS, steps_per_epoch=steps)')
sub(13,'    manifest=str(manifest_path),',
    '    group6=True, group6_extra=GROUP6_EXTRA, group6_mapping=GROUP6_MAPPING,\n'
    '    frozen_split_sizes=GROUP6_FROZEN_SPLIT_SIZES, extra_images=GROUP6_EXTRA_ROWS, extra_review_statuses=GROUP6_REVIEW_STATUSES,\n'
    '    extra_manifest_sha256=GROUP6_EXTRA_MANIFEST_SHA256,\n'
    '    optimizer_steps_per_epoch={name:len(variant_train(name)) // BATCH_SIZE for name in MODELS},\n'
    '    manifest=str(manifest_path),')
sub(13,'        if TRAIN_FRACTION != 1 or HIER:', '        if NUM_CLASSES == 6:  # G6 saves every selected train path')
target=HERE/'waste30-group6-resnet.ipynb';target.write_text(json.dumps(nb,ensure_ascii=False,indent=1),encoding='utf-8')
print('Prepared',target.name)
