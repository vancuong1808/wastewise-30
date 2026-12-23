"""Small pure-selection and differentiable hierarchy helpers, embedded in notebooks."""
import random

import torch
from torch import nn
from torch.nn import functional as F


def stratified_subset(indices, labels, paths, fraction, seed):
    if fraction == 1.0:
        return indices  # Preserve the original full-data ordering and RNG stream.
    assert 0 < fraction < 1
    by_class = {}
    for index in indices:
        by_class.setdefault(int(labels[index]), []).append(index)
    selected = []
    for label, members in sorted(by_class.items()):
        members = sorted(members, key=lambda i: paths[i])
        random.Random(f"waste30-subset:{seed}:{label}").shuffle(members)
        selected.extend(members[:max(1, int(len(members) * fraction))])
    return sorted(selected)


def grouped_logits(logits, class_to_group):
    # log(sum(exp(z))) per group; softmax then sums the original probabilities.
    mapping = torch.as_tensor(class_to_group, device=logits.device)
    return torch.stack([logits.float()[:, mapping == group].logsumexp(dim=1)
                        for group in range(int(mapping.max().item()) + 1)], dim=1)


class HierarchicalLoss(nn.Module):
    def __init__(self, class_criterion, class_to_group, coefficient=0.5, smoothing=0.1):
        super().__init__()
        self.class_criterion = class_criterion
        self.register_buffer("class_to_group", torch.as_tensor(class_to_group, dtype=torch.long))
        self.coefficient, self.smoothing = coefficient, smoothing

    def forward(self, logits, targets):
        fine = self.class_criterion(logits, targets)
        if self.coefficient == 0:
            return fine
        coarse = F.cross_entropy(grouped_logits(logits, self.class_to_group),
                                 self.class_to_group[targets], label_smoothing=self.smoothing)
        return fine + self.coefficient * coarse


def hierarchy_metrics(logits, targets, class_to_group):
    mapping = torch.as_tensor(class_to_group, device=logits.device)
    predicted = logits.argmax(1)
    same_group = mapping[predicted] == mapping[targets]
    wrong = predicted != targets
    return dict(group_accuracy=(grouped_logits(logits, mapping).argmax(1) == mapping[targets]).float().mean().item(),
                mapped_top1_group_accuracy=same_group.float().mean().item(),
                within_group_errors=int((wrong & same_group).sum().item()),
                between_group_errors=int((wrong & ~same_group).sum().item()))
