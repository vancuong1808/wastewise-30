core_idx = [i for i in range(len(records)) if not train_only[i]]
extra_idx = [i for i in range(len(records)) if train_only[i]]
excluded = Counter()

# 1) Trùng hoàn toàn trong phần lõi: cùng nhãn giữ 1 ảnh, khác nhãn loại cả nhóm.
by_sha = defaultdict(list)
for i in core_idx:
    by_sha[records[i]["sha"]].append(i)
kept = []
for indices in by_sha.values():
    if len({labels[i] for i in indices}) > 1:
        excluded["exact_dup_conflicting_labels"] += len(indices)
    else:
        kept.append(min(indices))
        excluded["exact_dup_same_label"] += len(indices) - 1
core_sha = {records[i]["sha"] for i in core_idx}
extras, seen_sha = [], set()
for i in extra_idx:          # ảnh chỉ-train trùng ảnh lõi hoặc trùng nhau thì bỏ
    sha = records[i]["sha"]
    if sha in core_sha or sha in seen_sha:
        excluded["extra_exact_dup"] += 1
    else:
        seen_sha.add(sha)
        extras.append(i)
kept.sort()
everything = kept + extras
position_of = {index: p for p, index in enumerate(everything)}

# 2) Cạnh "cùng cụm": cùng group_id trong manifest, hoặc dHash Hamming ≤ NEAR_DUP_BITS.
edges = []
first_in_group = {}
for index in everything:
    g = records[index]["group"]
    if g in first_in_group:
        edges.append((first_in_group[g], index, -1))
    else:
        first_in_group[g] = index
bits = torch.from_numpy(np.unpackbits(np.stack([records[i]["dhash"] for i in everything]), axis=1)).float()
bits = bits.to(device)
ones = bits.sum(dim=1)
near_pairs = []
for start in range(0, len(everything), 2048):
    block = bits[start:start + 2048]
    distance = ones[start:start + 2048, None] + ones[None, :] - 2 * block @ bits.T
    rows_, cols = torch.nonzero(distance <= NEAR_DUP_BITS, as_tuple=True)
    for a, b, d in zip((rows_ + start).tolist(), cols.tolist(), distance[rows_, cols].tolist()):
        if a < b:
            near_pairs.append((everything[a], everything[b], int(d)))
del bits
edges += near_pairs

# 3) Cụm lõi chỉ dùng cạnh lõi–lõi, nên split lõi không phụ thuộc TRAIN_EXTRAS.
parent = {i: i for i in kept}


def find(x):
    while parent[x] != x:
        parent[x] = parent[parent[x]]
        x = parent[x]
    return x


for a, b, _ in edges:
    if not train_only[a] and not train_only[b]:
        parent[find(a)] = find(b)
clusters = defaultdict(list)
for index in kept:
    clusters[find(index)].append(index)
clusters = list(clusters.values())
sizes = Counter(len(c) for c in clusters)
cross_label = sum(labels[a] != labels[b] for a, b, _ in near_pairs)
cross_source = sum(train_only[a] != train_only[b] for a, b, _ in near_pairs)
largest = max(len(c) for c in clusters)
print(f"Cặp gần trùng: {len(near_pairs)} (khác nhãn: {cross_label}, lõi↔chỉ-train: {cross_source})")
print("Kích thước cụm lõi:", dict(sorted(sizes.items())), "| cụm lớn nhất:", largest)
if largest > 0.01 * len(kept):
    print("CẢNH BÁO: cụm quá lớn, có thể do ngưỡng dHash lỏng. Hãy giảm NEAR_DUP_BITS và xem near-duplicates.png.")
write_rows = [dict(a=records[a]["rel"], b=records[b]["rel"], hamming=d,
                   same_label=bool(labels[a] == labels[b]), same_domain=bool(domains[a] == domains[b]))
              for a, b, d in near_pairs]
if write_rows:
    with (out / "near-duplicates.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(write_rows[0]))
        writer.writeheader()
        writer.writerows(write_rows)

# 4) Chia lõi 70/15/15, phân tầng theo (label, domain) của ảnh đầu cụm.
splits = {"train": [], "val": [], "test": []}
strata = defaultdict(list)
for cluster in clusters:
    cluster = sorted(cluster)
    strata[labels[cluster[0]], domains[cluster[0]]].append(cluster)
rng = random.Random(SPLIT_SEED)
for key in sorted(strata):
    groups = sorted(strata[key])
    rng.shuffle(groups)
    total = sum(map(len, groups))
    targets = {"train": round(total * SPLIT_RATIOS[0]), "val": round(total * SPLIT_RATIOS[1])}
    filled = Counter()
    for group in groups:
        name = next((s for s in ("train", "val") if filled[s] < targets[s]), "test")
        splits[name].extend(group)
        filled[name] += len(group)

# 5) Ảnh chỉ-train vào train, trừ ảnh nối (trực tiếp hoặc qua ảnh chỉ-train khác) tới ảnh val/test.
held_out = set(splits["val"]) | set(splits["test"])
extra_parent = {i: i for i in extras}


def find_extra(x):
    while extra_parent[x] != x:
        extra_parent[x] = extra_parent[extra_parent[x]]
        x = extra_parent[x]
    return x


tainted = set()
for a, b, _ in edges:
    if train_only[a] and train_only[b]:
        extra_parent[find_extra(a)] = find_extra(b)
for a, b, _ in edges:
    for x, y in ((a, b), (b, a)):
        if train_only[x] and y in held_out:
            tainted.add(x)
tainted_roots = {find_extra(i) for i in tainted}
leak_dropped = Counter()
for i in extras:
    if find_extra(i) in tainted_roots:
        leak_dropped[domains[i]] += 1
    else:
        splits["train"].append(i)
for name in splits:
    splits[name].sort()
assert len(set().union(*splits.values())) == sum(map(len, splits.values()))
assert not train_only[splits["val"] + splits["test"]].any()

split_of = {i: name for name, indices in splits.items() for i in indices}
group_of = {i: g for g, cluster in enumerate(clusters) for i in cluster}
lines = []
with (out / "split.csv").open("w", newline="", encoding="utf-8") as stream:
    writer = csv.writer(stream)
    writer.writerow(["path", "class", "domain", "source", "split", "group"])
    for i in sorted(split_of, key=lambda i: records[i]["rel"]):
        writer.writerow([records[i]["rel"], classes[labels[i]], domains[i], records[i]["source"],
                         split_of[i], group_of.get(i, "")])
        if split_of[i] != "train":
            lines.append(f'{records[i]["rel"]},{split_of[i]}')
fingerprint = hashlib.sha256("\n".join(lines).encode()).hexdigest()[:12]

print(f"\n{'split':<6} {'tổng':>6}" + "".join(f"{d:>11}" for d in all_domains))
for name, indices in splits.items():
    d = Counter(domains[indices])
    print(f"{name:<6} {len(indices):>6}" + "".join(f"{d[x]:>11}" for x in all_domains))
print("Ảnh loại:", dict(excluded), "| ảnh chỉ-train bỏ vì nối tới val/test:", dict(leak_dropped))
print("Split fingerprint (val/test):", fingerprint)
assert sum(map(len, splits.values())) + sum(excluded.values()) + sum(leak_dropped.values()) == len(records)
