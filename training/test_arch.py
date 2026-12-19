"""One command: python training/test_arch.py (timm is used only by this test)."""
import argparse
import ast
import gc
import json
import math
import time
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from arch import create_model
from arch.resnet_parts import Bottleneck, GeM, drop_path
from arch.cvt import CvTAttention


CASES = [
    ("plain", "resnet50", ""), ("r18", "resnet18", ""), ("r34", "resnet34", ""),
    ("A1", "resnet50", "d"), ("A2", "resnet50", "eca"),
    ("A3", "resnet50", "dropout,droppath"),
    ("A4", "resnet50", "d,eca,gem,ms,dropout"), ("H1", "resnet50", "gem,ms"),
    ("gem", "resnet50", "gem"), ("ms", "resnet50", "ms"),
    ("all", "resnet50", "d,eca,gem,ms,dropout,droppath"),
    ("B", "regnety4gf", ""), ("C1", "inceptionnext_tiny", ""), ("C2", "cvt13", "")]


def baseline_regression(device):
    snapshot = Path("C:/Users/ADMIN/AppData/Local/Temp/claude/s/746459391043/scratchpad/codex-base/waste30-clean-resnet.ipynb")
    if not snapshot.exists():
        snapshot = Path(__file__).with_name("waste30-resnet-baselines.ipynb")
    code = "".join(json.loads(snapshot.read_text(encoding="utf-8"))["cells"][10]["source"])
    scope = dict(torch=torch, nn=nn, F=F, math=math, ARCH=frozenset(), NUM_CLASSES=30,
                 DROP_PATH_MAX=0.1, FC_DROPOUT=0.2, ARCHS=(), MODELS=())
    exec(code, scope)
    torch.manual_seed(42)
    before = scope["build_model"]("resnet50").eval().to(device)
    torch.manual_seed(42)
    after = create_model("resnet50").eval().to(device)
    assert sum(p.numel() for p in after.parameters()) == 23_569_502
    assert before.state_dict().keys() == after.state_dict().keys()
    for key, value in before.state_dict().items():
        assert torch.equal(value, after.state_dict()[key]), key
    x = torch.randn(2, 3, 224, 224, device=device)
    with torch.no_grad():
        torch.testing.assert_close(before(x), after(x), rtol=0, atol=0)
    return str(snapshot)


def reference_checks():
    import timm
    checks = {}
    for name, ref, expected in [("regnety4gf", "regnety_040", 20_646_656),
                                 ("inceptionnext_tiny", "inception_next_tiny", 28_055_680)]:
        ours = create_model(name, 1000)
        official = timm.create_model(ref, pretrained=False, num_classes=1000)
        count = sum(p.numel() for p in ours.parameters())
        assert count == sum(p.numel() for p in official.parameters()) == expected, (name, count)
        # Both implementations must produce the same spatial shapes and class count.
        stages_ours, stages_ref = [], []
        if name == "inceptionnext_tiny":
            for block in ours.stages:
                block.register_forward_hook(lambda m, i, o: stages_ours.append(list(o.shape)))
            for block in official.stages:
                block.register_forward_hook(lambda m, i, o: stages_ref.append(list(o.shape)))
        else:
            for index in (2, 8, 20, 22):
                ours.features[index].register_forward_hook(lambda m, i, o: stages_ours.append(list(o.shape)))
            for stage in (official.s1, official.s2, official.s3, official.s4):
                stage.register_forward_hook(lambda m, i, o: stages_ref.append(list(o.shape)))
        x = torch.randn(1, 3, 224, 224)
        with torch.no_grad():
            assert ours.eval()(x).shape == official.eval()(x).shape == (1, 1000)
        assert stages_ours == stages_ref, (name, stages_ours, stages_ref)
        ours30 = create_model(name)
        ref30 = timm.create_model(ref, pretrained=False, num_classes=30)
        count30 = sum(p.numel() for p in ours30.parameters())
        assert count30 == sum(p.numel() for p in ref30.parameters())
        checks[name] = dict(reference=ref, params1000=count, params30=count30, stages=stages_ours)
    assert not timm.list_models("*cvt*"), "A timm CvT is now available; add a direct comparison"
    cvt = create_model("cvt13", 1000)
    count = sum(p.numel() for p in cvt.parameters())
    assert count == 19_997_480  # ~20M in the official README; not an independent exact-count oracle.
    shapes = []
    for stage in cvt.stages:
        stage.register_forward_hook(lambda m, i, o: shapes.append(list(o[0].shape)))
    with torch.no_grad():
        assert cvt.eval()(torch.randn(1, 3, 224, 224)).shape == (1, 1000)
    assert shapes == [[1, 64, 56, 56], [1, 192, 28, 28], [1, 384, 14, 14]]
    assert cvt.stages[-1].cls_token.ndim == 1
    checks["cvt13"] = dict(reference="official README ~20M; no timm CvT", params1000=count, stages=shapes)
    return dict(timm=timm.__version__, models=checks)


def attention_check():
    # Explicit official equations verify SDPA scaling, projection and cls-token handling.
    module = CvTAttention(64, 2, True).eval()
    tokens = torch.randn(2, 17, 64)
    image = tokens[:, 1:].transpose(1, 2).reshape(2, 64, 4, 4)
    projected = []
    for conv, linear in zip(module.conv, module.linear):
        spatial = conv(image).flatten(2).transpose(1, 2)
        value = linear(torch.cat((tokens[:, :1], spatial), 1))
        projected.append(value.reshape(2, -1, 2, 32).transpose(1, 2))
    q, k, v = projected
    weights = ((q @ k.transpose(-2, -1)) * (64 ** -0.5)).softmax(-1)
    expected = module.proj((weights @ v).transpose(1, 2).reshape(2, 17, 64))
    torch.testing.assert_close(module(tokens, 4, 4), expected, atol=1e-6, rtol=1e-5)


def probe(label, name, flags, batch, device):
    torch.manual_seed(42)
    model = create_model(name, arch=flags.split(",") if flags else (), drop_path_max=0.05).to(device)
    count = sum(p.numel() for p in model.parameters())
    x = torch.randn(batch, 3, 224, 224, device=device)
    target = torch.arange(batch, device=device) % 30
    optimizer = torch.optim.AdamW([
        {"params": [p for p in model.parameters() if p.ndim > 1], "weight_decay": 0.05},
        {"params": [p for p in model.parameters() if p.ndim <= 1], "weight_decay": 0.0}], lr=1e-3)
    scaler = torch.amp.GradScaler(device.type, enabled=device.type == "cuda")

    def step(allow_overflow=False, validate=True):
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
            out = model(x)
            loss = F.cross_entropy(out, target, label_smoothing=0.1)
        if validate:
            assert out.shape == (batch, 30) and torch.isfinite(out).all() and torch.isfinite(loss)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        bad = []
        if validate:
            missing = [key for key, p in model.named_parameters() if p.grad is None]
            assert not missing, (label, missing)
            bad = [key for key, p in model.named_parameters() if not torch.isfinite(p.grad).all()]
            assert not bad or allow_overflow, (label, bad)
        scaler.step(optimizer)
        scaler.update()
        return not bad

    model.train()
    skipped = 0
    while not step(allow_overflow=True):
        skipped += 1
        assert skipped <= 12, (label, "GradScaler failed to find a finite scale")
    if device.type == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    for _ in range(2):
        step(validate=False)
    if device.type == "cuda":
        torch.cuda.synchronize()
    ms = (time.perf_counter() - start) * 500
    peak = torch.cuda.max_memory_allocated() / 2**20 if device.type == "cuda" else None
    model.eval()
    with torch.no_grad(), torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
        a, b = model(x[:2]), model(x[:2])
    assert torch.equal(a, b) and torch.isfinite(a).all(), label
    stochastic = None
    if "droppath" in flags or name == "cvt13":
        # Residual BNs start at zero; expose paths explicitly to test stochastic depth itself.
        for m in model.modules():
            if isinstance(m, Bottleneck):
                nn.init.ones_(m.last_bn.weight)
        model.train()
        with torch.no_grad():
            a, b = model(x[:2]), model(x[:2])
        stochastic = not torch.equal(a, b)
        assert stochastic
    row = dict(case=label, model=name, arch=flags, batch=batch, params=count, shape=[batch, 30],
               finite_grad_all=True, eval_deterministic=True, stochastic=stochastic, ms_step=ms, peak_mib=peak,
               scaler_warmup_skips=skipped, scaler_scale=scaler.get_scale())
    del optimizer, model, x
    return row


def notebook_checks():
    root = Path(__file__).resolve().parent
    nb = json.loads((root / "waste30-clean-resnet.ipynb").read_text(encoding="utf-8"))
    source = "\n\n".join("\n".join(line for line in (root / "arch" / name).read_text(encoding="utf-8").splitlines()
        if not line.startswith("from .")) for name in
        ("resnet_parts.py", "regnety.py", "inceptionnext.py", "cvt.py", "__init__.py"))
    assert "".join(nb["cells"][10]["source"]).startswith(source)
    for cell in nb["cells"]:
        if cell["cell_type"] == "code":
            code = "".join(cell["source"])
            tree = ast.parse(code)
            compile(tree, "notebook", "exec")
            for node in ast.walk(tree):
                if isinstance(node, (ast.Import, ast.ImportFrom)):
                    module = getattr(node, "module", "") or ""
                    assert not module.startswith(("timm", "torchvision.models", "arch"))
    # Execute the embedded model cell without any dataset or local model imports.
    scope = dict(ARCHS=(), NUM_CLASSES=30, ARCH=frozenset(), DROP_PATH_MAX=0.1,
                 MODEL_DROP_PATH=None, FC_DROPOUT=0.2)
    exec("".join(nb["cells"][10]["source"]), scope)
    for name in ("resnet50", "regnety4gf", "inceptionnext_tiny", "cvt13"):
        assert sum(p.numel() for p in scope["build_model"](name).parameters()) == sum(
            p.numel() for p in create_model(name).parameters())
    return "all cells compile; embedded source current; four builders match; no model-library imports"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--output", type=Path, default=Path("handoff/test_arch_results.json"))
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark = False
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    baseline = baseline_regression(device)
    refs = reference_checks()
    attention_check()
    notebook = notebook_checks()
    # Numerical edge of GeM: zeros, negatives and large fp16 values; p must receive a gradient.
    gem = GeM().to(device)
    z = torch.tensor([-1., 0., 1000.], device=device).reshape(1, 1, 1, 3)
    with torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
        gem(z).sum().backward()
    assert torch.isfinite(gem.p.grad).all() and gem.p.grad[1:].abs().sum() == 0
    assert not torch.equal(drop_path(torch.ones(64, 1, 1, 1), 0.5, True), torch.ones(64, 1, 1, 1))
    assert drop_path(torch.ones(4, 197, 384), 0.1, True).shape == (4, 197, 384)
    rows = []
    print("case  params       batch  ms/step  peakMiB  time/plain", flush=True)
    for label, name, flags in CASES:
        batch = args.batch
        while True:
            try:
                row = probe(label, name, flags, batch, device)
                break
            except torch.cuda.OutOfMemoryError:
                gc.collect()
                torch.cuda.empty_cache()
                batch //= 2
                if batch < 2:
                    raise
        rows.append(row)
        row["time_ratio_per_image"] = (row["ms_step"] / batch) / (rows[0]["ms_step"] / rows[0]["batch"])
        row["memory_ratio"] = row["peak_mib"] / rows[0]["peak_mib"] if row["peak_mib"] else None
        print(f"{label:5} {row['params']:11,d} {batch:5} {row['ms_step']:8.1f} {str(round(row['peak_mib'] or 0)):>8} {row['time_ratio_per_image']:8.2f}", flush=True)
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(dict(torch=torch.__version__, device=str(device),
        gpu=torch.cuda.get_device_name() if device.type == "cuda" else None,
        baseline_source=baseline, notebook=notebook, references=refs, results=rows), indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
