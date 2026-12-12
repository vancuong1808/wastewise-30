"""Compare our cleaning manifest with WasteNet v3 decisions on the same raw alistairking images.

Usage: python src/compare_wastenet.py <clean_out_dir> <wastenet_split.csv>
WasteNet keeps raw relative paths (images/images/<class>/<domain>/<file>), so rows match by path.
"""

import csv
import json
import sys
from collections import Counter
from pathlib import Path

out, wn_split = Path(sys.argv[1]), Path(sys.argv[2])
man = list(csv.DictReader(open(out / "manifest.csv", encoding="utf-8")))
wn = {
    r["path"].removeprefix("images/images/"): r
    for r in csv.DictReader(open(wn_split, encoding="utf-8"))
    if r["source"] == "alistairking"
}
dups = {r["id"]: r for r in csv.DictReader(open(out / "dups.csv", encoding="utf-8"))}

res = {"ours_kept": 0, "wn_kept": 0, "both_kept": 0, "only_ours_kept": 0, "only_wn_kept": 0, "both_dropped": 0}
wn_drop_profile = Counter()
only_wn_kept_flags = Counter()
rows_out = []
for r in man:
    ours = r["decision"] in ("keep", "relabel")
    w = wn.get(r["path"])
    wk = w is not None
    res["ours_kept"] += ours
    res["wn_kept"] += wk
    key = {(True, True): "both_kept", (True, False): "only_ours_kept", (False, True): "only_wn_kept",
           (False, False): "both_dropped"}[(ours, wk)]
    res[key] += 1
    if not wk:
        d = dups[r["id"]]
        dup = "in_dup_group" if int(d["group_size"]) > 1 else "unique"
        wn_drop_profile[(r["domain"], dup, r["flags"].split("|")[0] if r["flags"] else "no_flag")] += 1
    if key == "only_wn_kept":
        only_wn_kept_flags[r["reason"] or r["flags"]] += 1
    rows_out.append({"id": r["id"], "path": r["path"], "label": r["label"], "domain": r["domain"],
                     "ours": r["decision"], "ours_label": r["final_label"], "flags": r["flags"],
                     "wastenet": "keep" if wk else "drop", "wn_label": w["label"] if w else "",
                     "group_size": dups[r["id"]]["group_size"], "agree": int(ours == wk)})
with open(out / "compare_wastenet.csv", "w", newline="", encoding="utf-8") as f:
    wr = csv.DictWriter(f, fieldnames=list(rows_out[0]))
    wr.writeheader()
    wr.writerows(rows_out)
res["agreement"] = round(sum(r["agree"] for r in rows_out) / len(rows_out), 4)
res["wastenet_dropped_profile"] = {"|".join(k): v for k, v in wn_drop_profile.most_common(15)}
res["only_wn_kept_by_our_reason"] = dict(only_wn_kept_flags.most_common(10))
print(json.dumps(res, indent=2))
(out / "compare_wastenet.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
