"""Six-label mapping and top1-mapped baseline metrics (stdlib only)."""
from collections import Counter


def collapse_group(group):
    return {'paper':'paper_cardboard','cardboard':'paper_cardboard','styrofoam':'plastic'}.get(group,group)


def make_mapping(class_groups):
    mapping={name:collapse_group(group) for name,group in class_groups.items()}
    expected={'plastic':11,'paper_cardboard':6,'metal':4,'organic':4,'glass':3,'clothes_shoes':2}
    assert Counter(mapping.values())==expected
    return mapping


def mapped_metrics(predictions,mapping):
    names=sorted(set(mapping.values()));index={name:i for i,name in enumerate(names)}
    confusion=[[0]*len(names) for _ in names]
    for r in predictions:confusion[index[mapping[r['y_true']]]][index[mapping[r['y_pred']]]]+=1
    f1={name:2*confusion[k][k]/max(1,sum(confusion[k])+sum(row[k] for row in confusion)) for k,name in enumerate(names)}
    return dict(accuracy=sum(confusion[i][i] for i in range(len(names)))/len(predictions),
                macro_f1=sum(f1.values())/len(names),per_class_f1=f1,confusion=confusion)
