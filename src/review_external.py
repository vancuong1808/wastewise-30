"""Record explicit contact-sheet decisions after visually inspecting the named sheets."""

import argparse
import shutil
from decimal import Decimal
from pathlib import Path

import clean_waste30 as clean
from ingest_external import write_rows

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--audit", type=Path, required=True)
p.add_argument("--sheets", help="Comma-separated reviewed sheet numbers")
p.add_argument("--decisions-csv", type=Path, help="Import explicit decisions keyed by batch/local id")
p.add_argument("--reviewer", default="codex_visual")
p.add_argument("--keep", default="", help="Explicit ids or all; all other reviewed ids drop")
p.add_argument("--drop", default="", help="Explicit exclusions when using --keep all")
p.add_argument("--relabel", default="", help="Comma-separated id:class pairs")
p.add_argument("--reason", default="wrong_object_or_content")
a = p.parse_args()
candidates = clean.load_csv(a.audit / "candidates.csv")
if a.decisions_csv:
    assert not a.sheets, "Choose sheet review or CSV import"
    dest = a.audit / "review.csv"
    previous = {r["id"]: r for r in clean.load_csv(dest)}
    positions = {r["id"]: i for i, r in enumerate(candidates)}
    scored = {r["id"]: r for r in clean.load_csv(a.audit / "scored.csv")}
    updates = {}
    for row in clean.load_csv(a.decisions_csv):
        if row["batch_id"] != a.audit.parent.name:
            continue
        local = Decimal(row["batch_local_id"])
        assert local == local.to_integral_value()
        ident = str(int(local))
        assert ident in previous and ident in positions and ident not in updates
        assert row["decision"] in ("drop", "keep", "relabel") and row["reason"]
        assert row["decision"] != "relabel" or row["new_label"] in clean.CLASS_TEXT
        decision, reason = row["decision"], row["reason"]
        if scored[ident]["reason"].startswith("duplicate_"):
            assert decision == "drop", "Cannot override hard duplicate exclusions"
        updates[ident] = {
            **previous[ident],
            "decision": decision,
            "new_label": row["new_label"] if decision == "relabel" else "",
            "reason": reason,
            "reviewer": a.reviewer,
            "evidence_sheet": f"review_sheets/sheet_{positions[ident] // 24:03d}.jpg",
            "review_source": str(a.decisions_csv),
            "review_source_id": row["id"],
        }
    assert updates, "No decisions for this batch"
    backup = a.audit / f"review_before_{a.reviewer}.csv"
    if not backup.exists():
        shutil.copyfile(dest, backup)
    previous.update(updates)
    write_rows(dest, sorted(previous.values(), key=lambda r: int(r["id"])))
    print(f"Imported {len(updates)} decisions by {a.reviewer}; {len(previous)} reviewed total")
    raise SystemExit(0)
assert a.sheets, "--sheets or --decisions-csv is required"
chosen_sheets = {int(s) for s in a.sheets.split(",")}
selected = [(i, r) for i, r in enumerate(candidates) if i // 24 in chosen_sheets]
ids = {r["id"] for _, r in selected}
keeps = ids if a.keep == "all" else set(a.keep.split(",")) - {""}
keeps -= set(a.drop.split(",")) - {""}
relabels = dict(item.split(":", 1) for item in a.relabel.split(",") if item)
assert keeps <= ids and set(relabels) <= ids, (
    "Decision references an image outside the inspected sheets"
)
assert all(c in clean.CLASS_TEXT for c in relabels.values())
dest = a.audit / "review.csv"
previous = {r["id"]: r for r in clean.load_csv(dest)} if dest.exists() else {}
for i, r in selected:
    decision = "relabel" if r["id"] in relabels else "keep" if r["id"] in keeps else "drop"
    reason = (
        f"ok_visible_{r['label']}"
        if decision == "keep"
        else f"visual_correction_to_{relabels[r['id']]}"
        if decision == "relabel"
        else a.reason
    )
    if r["reason"].startswith("duplicate_"):
        decision, reason = "drop", r["reason"]
    previous[r["id"]] = {
        "id": r["id"],
        "decision": decision,
        "new_label": relabels.get(r["id"], ""),
        "reason": reason,
        "reviewer": a.reviewer,
        "evidence_sheet": f"review_sheets/sheet_{i // 24:03d}.jpg",
    }
write_rows(dest, sorted(previous.values(), key=lambda r: int(r["id"])))
print(f"Recorded {len(selected)} visual decisions; {len(previous)} reviewed total")
