"""Rescreen the frozen candidate list without changing the four-season test gates."""
import collections
import concurrent.futures
import hashlib
import io
import json
import sys
from pathlib import Path

# Import the archived crop, metadata and S3 routines without starting their old queues.
exec(Path("eu_expand_pc.py").read_text().rsplit("progress=OUT/", 1)[0])
OUT = ROOT / "strict_main_rescreen"
OUT.mkdir(exist_ok=True)
cloud.prefix = cloud.prefix.replace("four_season_pc/", "strict_main_rescreen/")
labels = {r["id"]: r for r in rows("eu_run/labels.csv")}
assert len(legacy.lookup) == len(labels) == 7206
assert set(legacy.lookup) == set(labels) <= set(geo)
prior_paths = (
    ROOT / "zero_v1",
    ROOT / "four_season_expansion/held_out/zero_v1",
    ROOT / "four_season_pc/held_out/zero_v1",
)
prior = {}
for folder in prior_paths:
    for site, row in json.loads((folder / "plan.json").read_bytes()).items():
        assert site not in prior
        prior[site] = row

def gate(site):
    row = labels[site]
    if row["status"] != "ok":
        return "invalid_label"
    if not 20 <= float(row["forest_pct"]) <= 85:
        return "forest_fraction"
    if float(geo[site]["nearest_km_capped_10"]) < 4:
        return "near_training_or_validation"
    return "eligible"

def aws_paths(site, season):
    label = labels[site]
    tile = legacy.key(legacy.lookup[site], season)
    return sorted({path for tile_id in overlapping_tiles(tile, label)
                   for month in match.months[season] for path in month_paths(tile_id, month)})

def aws_crop(label, path):
    (x, y), _, _ = match.header(path)
    col = round((float(label["x"]) - x) / 10)
    row = round((y - float(label["y"])) / 10)
    if min(col, row) < 0 or max(col, row) + 264 > 10980:
        return None
    return match.window(label, path)

def add_aws(site, day, url, kind):
    receipt = cloud.obs(dict(id=site, date=day, kind=kind, scl=url))
    if receipt[0] == "error":
        raise ValueError(receipt[-1])
    return ["strict_main_rescreen/" + receipt[0], receipt[2], url]

def find_cloud_pair(site, label, season, clear_day, clear_ref, y):
    ref_day = date.fromisoformat(legacy.lookup[site][season].split("/")[2][:8])
    day = date.fromisoformat(clear_day)
    if abs((day-ref_day).days) > 30:
        return None
    failures = []
    for path in sorted(aws_paths(site, season), key=lambda p: (abs((match.date(p)-day).days), p)):
        gap = abs((match.date(path)-day).days)
        if not 0 < gap <= 30:
            continue
        try:
            mask = aws_crop(label, path)
            if mask is None or np.isin(mask, [0, 1, 11]).any():
                continue
            cloudy = np.isin(mask, [8, 9, 10])
            if not .10 <= cloudy.mean() <= .75:
                continue
            (x, yy), _, _ = match.header(path)
            i = round((yy - float(label["y"])) / 10) % 2
            j = round((float(label["x"]) - x) / 10) % 2
            def cells(a):
                return a[i:264-i, j:264-j].reshape(132-i, 2, 132-j, 2).sum(axis=(1, 3))
            land, covered = cells(y), cells(cloudy) == 4
            pos, neg = int((covered & (land == 4)).sum()), int((covered & (land == 0)).sum())
            if min(pos, neg) < 100:
                continue
            cloud_day, url = str(match.date(path)), scene_url(path)
            cloud_ref = add_aws(site, cloud_day, url, "cloud")
            return (dict(id=site, season=season, clear=clear_day, cloud=cloud_day, gap=gap,
                         forest_cells20=pos, nonforest_cells20=neg, cloud_pct=float(100*cloudy.mean()),
                         clear_scl=clear_ref[2], cloud_scl=url), cloud_ref)
        except Exception as err:
            if len(failures) < 3:
                failures.append(str(err)[:120])
    if failures:
        raise RuntimeError("cloud candidates unreadable: " + repr(failures))
    return None

def rescreen(site):
    try:
        label = labels[site]
        group = sorted(pairs.get(site, []), key=lambda q: (int(q["gap"]), q["cloud"], q["clear"]))
        anchors, inputs, offsets, diagnostics = {}, {}, {}, {}
        for row in group:
            anchors.setdefault(row["season"], row["clear"])
            for kind in ("clear", "cloud"):
                key = f"chips/{site}/{row[kind]}.npz"
                inputs[row[kind]] = [key, receipts[key], row[kind+"_scl"]]
        for season in SEASONS:
            if season in anchors:
                continue
            result, count, errors = available(site, season)
            diagnostics[season] = {"AWS_candidates": count, "AWS_errors": errors}
            if result:
                day, ref = result
            else:
                alternate, total, pc_errors = supplemental(site, season)
                diagnostics[season].update(PC_candidates=total, PC_errors=pc_errors)
                if not alternate:
                    return [site, "unresolved_"+season if errors or pc_errors else "no_"+season, diagnostics]
                day, ref, shift = alternate
                # supplemental uploads under the new prefix via cloud.put.
                ref[0] = ref[0].replace("four_season_pc/", "strict_main_rescreen/", 1)
                offsets[ref[2]] = shift
            # available uploads under the new prefix as well.
            ref[0] = ref[0].replace("four_season_expansion/", "strict_main_rescreen/", 1)
            anchors[season], inputs[day] = day, ref
        if not group:
            y = np.asarray(cloud.Image.open(cloud.mask(label))) > 0
            for season, day in anchors.items():
                result = find_cloud_pair(site, label, season, day, inputs[day], y)
                if result:
                    pair, ref = result
                    group.append(pair)
                    inputs[pair["cloud"]] = ref
        if not group:
            return [site, "no_pair_for_selected_clear_dates", diagnostics]
        return [site, "ok", dict(group=geo[site]["geo_group"],clear=anchors,inputs=inputs,
                                 rows=group,pc_offsets=offsets), diagnostics]
    except Exception as err:
        return [site, "error", type(err).__name__+":"+str(err).split("?")[0][:220]]

def save_snapshot(done, final=False):
    accepted = {**prior, **{site:r[2] for site,r in done.items() if r[1]=="ok"}}
    counts = dict(candidates=len(labels), dispositions=dict(collections.Counter(r[1] for r in done.values())),
                  sites=len(accepted), new_sites=len(accepted)-len(prior),
                  pairs=sum(len(r["rows"]) for r in accepted.values()),
                  unique_site_date_images=sum(len(r["inputs"]) for r in accepted.values()),
                  groups=len({r["group"] for r in accepted.values()}), scan_finished=final)
    for name,data in [("plan.json",accepted),("summary.json",counts),("audit.json",done)]:
        blob=json.dumps(data,sort_keys=True).encode()
        target=OUT/name
        temp=target.with_suffix(".tmp")
        temp.write_bytes(blob)
        temp.replace(target)
        cloud.put(name,blob,final)
    print("SCREEN",counts,flush=True)

def scan():
    progress=OUT/"progress.jsonl"
    progress.touch()
    done={}
    for line in progress.read_text().splitlines():
        if line.endswith("]"):
            record=json.loads(line)
            done[record[0]]=record
    for site in labels:
        if site in prior:
            assert gate(site) == "eligible"
            done[site]=[site,"previously_verified"]
        elif gate(site) != "eligible":
            done[site]=[site,gate(site)]
    todo=sorted(set(labels)-set(done),key=lambda x:(-len({r["season"] for r in pairs.get(x,[])}),x))
    print("START",len(todo),"eligible for rescreen", flush=True)
    save_snapshot(done)
    with progress.open("a") as fp, concurrent.futures.ThreadPoolExecutor(18) as pool:
        for start in range(0,len(todo),72):
            for future in concurrent.futures.as_completed([pool.submit(rescreen,x) for x in todo[start:start+72]]):
                result=future.result()
                done[result[0]]=result
                fp.write(json.dumps(result)+"\n")
                fp.flush()
            save_snapshot(done)
    save_snapshot(done,final=True)

def evaluate():
    import eu_eval as e
    import eu_summary
    root=e.root
    weights=(root/"zero_v1/weights.json").read_bytes()
    records=json.loads(weights)
    assert len(records)==9 and set(records)==set(e.names)
    for name,meta in records.items():
        assert e.sha(Path(meta[0]).read_bytes())==meta[1] and not e.E.M[name].training
    print("GPU",e.E.torch.cuda.get_device_name(),"9 original weights verified",flush=True)
    e.out=OUT
    all_offsets={}
    original_offset=e.offset
    e.offset=lambda url:all_offsets[url] if url in all_offsets else original_offset(url)
    (OUT/"weights.json").write_bytes(weights)
    for folder in prior_paths:
        for site in json.loads((folder/"plan.json").read_bytes()):
            (OUT/(site+".json")).write_bytes((folder/(site+".json")).read_bytes())
    while True:
        counts=json.loads((OUT/"summary.json").read_bytes())
        plans=json.loads((OUT/"plan.json").read_bytes())
        for site,row in plans.items():
            if (OUT/(site+".json")).exists():
                continue
            all_offsets.update(row.get("pc_offsets",{}))
            result=e.score(row,e.load(row))
            blob=json.dumps(result).encode()
            e.put("counts/"+site+".json",blob)
            (OUT/(site+".json")).write_bytes(blob)
            print("EVALUATED",site,flush=True)
        if counts["scan_finished"]:
            assert len(plans)==counts["sites"]
            break
        time.sleep(45)
    receipts=[]
    def put(name,blob):
        receipt=e.put(name,blob)
        receipts.append(receipt)
        return receipt
    eu_summary.finish(OUT,plans,e.names,put)
    print("FINAL_RECEIPT", e.put("final_receipt.json",json.dumps(receipts).encode()),flush=True)

if __name__ == "__main__":
    (scan if sys.argv[-1]=="scan" else evaluate)()
