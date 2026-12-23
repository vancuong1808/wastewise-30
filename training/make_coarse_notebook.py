"""Prepare C2 separately; active A/B controllers keep reading the clean notebook."""
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent
source=HERE/'waste30-clean-resnet.ipynb'
target=HERE/'waste30-coarse-resnet.ipynb'
nb=json.loads(source.read_text(encoding='utf-8'))


def text(i):return ''.join(nb['cells'][i]['source'])


def put(i,value):
    compile(value,f'coarse-cell-{i}','exec')
    nb['cells'][i]['source']=value.splitlines(keepends=True)
    nb['cells'][i].update(outputs=[],execution_count=None)


def sub(i,old,new):
    value=text(i);assert value.count(old)==1,(i,old)
    put(i,value.replace(old,new))


sub(1,'TRAIN_FRACTION = float(',
    'COARSE_EXTRA = os.environ.get("WASTE30_COARSE_EXTRA", "0") == "1"\n'
    'COARSE_MANIFEST = os.environ.get("WASTE30_COARSE_MANIFEST", "decisions/coarse_external_manifest.csv")\n'
    'COARSE_FRACTION = float(os.environ.get("WASTE30_COARSE_FRACTION", "0.2"))\n'
    'assert 0 < COARSE_FRACTION <= 0.2\n'
    'TRAIN_FRACTION = float(')
sub(1,'assert math.isfinite(HIER_LAMBDA) and HIER_LAMBDA >= 0',
    'assert math.isfinite(HIER_LAMBDA) and HIER_LAMBDA >= 0\n'
    'assert not COARSE_EXTRA or (HIER and HIER_LAMBDA > 0), "coarse loss requires hierarchy"')
sub(1,'+ ("-smoke" if SMOKE else "")',
    '+ ("-coarse-" + format(COARSE_FRACTION, ".2g") if COARSE_EXTRA else "") + ("-smoke" if SMOKE else "")')
helpers=(HERE/'coarse_extra.py').read_text(encoding='utf-8').replace('from experiment_helpers import grouped_logits\n','')
sub(8,'core_train = [i for i in splits["train"] if not train_only[i]]',
    helpers+'\nassert not COARSE_EXTRA or (not MIX and not SAM and SCHEDULE == "cosine"), "coarse experiment uses cosine without MIX/SAM"\n'
    'COARSE_RECORDS = load_coarse_manifest(COARSE_MANIFEST, GROUP_NAMES) if COARSE_EXTRA else []\n'
    'core_train = [i for i in splits["train"] if not train_only[i]]')
sub(8,'    def make(indices, transform, train):\n        return DataLoader(',
    '    def make(indices, transform, train):\n'
    '        if train and COARSE_EXTRA:\n'
    '            combined = FineCoarseDataset(ArrayDataset(indices, transform), COARSE_RECORDS, transform, CLASS_TO_GROUP, NATIVE_SIZE)\n'
    '            sampler = CoarseBatchSampler(len(indices), len(COARSE_RECORDS), BATCH_SIZE, COARSE_FRACTION, seed)\n'
    '            return DataLoader(combined, batch_sampler=sampler, generator=torch.Generator().manual_seed(seed),\n'
    '                              num_workers=workers, persistent_workers=workers > 0, pin_memory=cuda)\n'
    '        return DataLoader(')
sub(12,'        criterion = HierarchicalLoss(criterion, CLASS_TO_GROUP, HIER_LAMBDA, LABEL_SMOOTHING).to(device)',
    '        criterion_class = MaskedHierarchicalLoss if COARSE_EXTRA else HierarchicalLoss\n'
    '        criterion = criterion_class(criterion, CLASS_TO_GROUP, HIER_LAMBDA, LABEL_SMOOTHING).to(device)')
sub(12,'        for x, y in data["train"]:\n',
    '        for batch in data["train"]:\n'
    '            x, y = batch[:2]\n'
    '            group_y = batch[2].to(device, non_blocking=True) if COARSE_EXTRA else None\n')
sub(12,'                    return criterion(logits, y)\n',
    '                    return criterion(logits, y, group_y) if COARSE_EXTRA else criterion(logits, y)\n')
sub(13,'    train_fraction=TRAIN_FRACTION,',
    '    coarse_extra=COARSE_EXTRA, coarse_manifest=COARSE_MANIFEST if COARSE_EXTRA else None,\n'
    '    coarse_manifest_sha256=hashlib.sha256(Path(COARSE_MANIFEST).read_bytes()).hexdigest() if COARSE_EXTRA else None,\n'
    '    coarse_fraction=COARSE_FRACTION if COARSE_EXTRA else 0, coarse_images=len(COARSE_RECORDS),\n'
    '    coarse_per_batch=math.floor(BATCH_SIZE * COARSE_FRACTION) if COARSE_EXTRA else 0,\n'
    '    fine_per_batch=BATCH_SIZE - math.floor(BATCH_SIZE * COARSE_FRACTION) if COARSE_EXTRA else BATCH_SIZE,\n'
    '    optimizer_steps_per_epoch={name:len(variant_train(name)) // (BATCH_SIZE - math.floor(BATCH_SIZE * COARSE_FRACTION) if COARSE_EXTRA else BATCH_SIZE) for name in MODELS},\n'
    '    coarse_sampling="fine_without_replacement_coarse_with_replacement_drop_last",\n'
    '    train_fraction=TRAIN_FRACTION,')
for c in nb['cells']:
    if c['cell_type']=='code':compile(''.join(c['source']),'coarse-notebook','exec')
target.write_text(json.dumps(nb,ensure_ascii=False,indent=1),encoding='utf-8')
print('Prepared',target.name,'(not executed; COARSE_EXTRA defaults off)')
