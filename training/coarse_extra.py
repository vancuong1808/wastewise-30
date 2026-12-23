"""Opt-in coarse-only examples; no model changes and no training on import."""
import csv
import math
from pathlib import Path
import random

import torch
from torch import nn
from torch.nn import functional as F
from PIL import Image, ImageOps

from experiment_helpers import grouped_logits


class MaskedHierarchicalLoss(nn.Module):
    def __init__(self, class_criterion, class_to_group, coefficient=0.5, smoothing=0.1):
        super().__init__()
        self.class_criterion=class_criterion
        self.register_buffer('class_to_group',torch.as_tensor(class_to_group,dtype=torch.long))
        self.coefficient,self.smoothing=coefficient,smoothing

    def forward(self,logits,targets,group_targets=None):
        fine=targets>=0
        if not bool(((targets==-100)|fine).all()):raise ValueError('Only -100 marks coarse-only samples')
        fine_loss=self.class_criterion(logits[fine],targets[fine]) if bool(fine.any()) else logits.sum()*0
        if self.coefficient==0:return fine_loss
        if group_targets is None:
            if not bool(fine.all()):raise ValueError('Coarse-only samples require explicit group targets')
            group_targets=self.class_to_group[targets]
        if bool(fine.any()) and not torch.equal(group_targets[fine],self.class_to_group[targets[fine]]):
            raise ValueError('Fine/group labels disagree')
        coarse=F.cross_entropy(grouped_logits(logits,self.class_to_group),group_targets,label_smoothing=self.smoothing)
        return fine_loss+self.coefficient*coarse


def load_coarse_manifest(path,group_names):
    path=Path(path)
    with path.open(encoding='utf-8-sig',newline='') as stream:records=list(csv.DictReader(stream))
    if not records:raise ValueError('Coarse manifest is empty')
    seen=set()
    for record in records:
        if record['group'] not in group_names or record['split']!='train' or record['split_policy']!='train_only':
            raise ValueError('Coarse examples must be mapped, train-only records')
        image=Path(record['path'])
        if not image.is_absolute():image=path.parent/image
        if not image.is_file():raise FileNotFoundError(image)
        if str(image.resolve()) in seen:raise ValueError('Repeated coarse image path')
        seen.add(str(image.resolve()))
        record['path']=str(image);record['group_target']=group_names.index(record['group'])
    return records


class FineCoarseDataset(torch.utils.data.Dataset):
    def __init__(self,fine_dataset,coarse_records,transform,class_to_group,native_size=256):
        self.fine,self.coarse,self.transform=fine_dataset,coarse_records,transform
        self.mapping,self.native_size=class_to_group,native_size

    def __len__(self):return len(self.fine)+len(self.coarse)

    def __getitem__(self,index):
        if index<len(self.fine):
            image,target=self.fine[index]
            return image,target,self.mapping[target]
        record=self.coarse[index-len(self.fine)]
        with Image.open(record['path']) as image:
            image=ImageOps.fit(image.convert('RGB'),(self.native_size,self.native_size),Image.Resampling.BICUBIC)
            image=torch.frombuffer(bytearray(image.tobytes()),dtype=torch.uint8).reshape(self.native_size,self.native_size,3).permute(2,0,1).contiguous()
        return self.transform(image),-100,record['group_target']


class CoarseBatchSampler(torch.utils.data.Sampler):
    """Shuffle fine examples once per epoch; draw <=20% coarse with replacement."""
    def __init__(self,fine_count,coarse_count,batch_size=128,fraction=.2,seed=42):
        if not 0<fraction<=.2:raise ValueError('Coarse fraction must be in (0, 0.2]')
        self.coarse_per_batch=math.floor(batch_size*fraction)
        self.fine_per_batch=batch_size-self.coarse_per_batch
        if coarse_count<1 or self.coarse_per_batch<1 or fine_count<self.fine_per_batch:raise ValueError('Not enough examples/batch slots')
        self.fine_count,self.coarse_count=fine_count,coarse_count
        self.seed,self.epoch=seed,0

    def __len__(self):return self.fine_count//self.fine_per_batch

    def __iter__(self):
        rng=random.Random(f'waste30-coarse:{self.seed}:{self.epoch}');self.epoch+=1
        order=list(range(self.fine_count));rng.shuffle(order)
        for start in range(0,len(self)*self.fine_per_batch,self.fine_per_batch):
            batch=order[start:start+self.fine_per_batch]+[
                self.fine_count+rng.randrange(self.coarse_count) for _ in range(self.coarse_per_batch)]
            rng.shuffle(batch);yield batch
