"""Match PASTIS tile-days against the official CNES THEIA Sentinel-2 L2A catalog."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
from datetime import datetime
import json
from pathlib import Path
import re
import time
from urllib.error import URLError
from urllib.request import Request, urlopen


COLLECTION = "THEIA_REFLECTANCE_SENTINEL2_L2A"
SEARCH = "https://geodes-portal.cnes.fr/api/stac/search"
TILE = re.compile(r"_L2A_(T[0-9]{2}[A-Z]{3})_")


def search_date(day, tiles):
    date = datetime.strptime(day, "%Y%m%d").date().isoformat()
    candidates = defaultdict(dict)
    seen = set()
    for page in range(1, 12):
        params = dict(collections=[COLLECTION], page=page, limit=500,
                      query={"start_datetime": {"gte": date + "T00:00:00.000Z",
                                                "lte": date + "T23:59:59.999Z"}})
        request = Request(SEARCH, data=json.dumps(params).encode(),
                          headers={"Content-Type": "application/json"})
        for attempt in range(3):
            try:
                with urlopen(request, timeout=30) as response:
                    result = json.load(response)
                break
            except (URLError, OSError):
                if attempt == 2:
                    raise
                time.sleep(2**attempt)
        features = result["features"]
        ids = {feature["id"] for feature in features}
        if seen & ids:
            raise ValueError(f"API pagination repeated products: {day} page {page}")
        seen.update(ids)
        for feature in features:
            acquired = feature["properties"]["start_datetime"]
            if feature.get("collection") != COLLECTION or not acquired.startswith(date):
                raise ValueError(f"API filtering yielded wrong collection or date: {feature['id']}")
            for name, asset in feature.get("assets", {}).items():
                match = TILE.search(name)
                if not (name.lower().endswith(".zip") and match and match[1] in tiles):
                    continue
                candidates[match[1]][feature["id"], name] = dict(
                    product_id=feature["id"], product_name=name, acquisition_time=acquired,
                    download_url=asset["href"],
                )
        if len(seen) >= result["context"]["matched"]:
            return candidates
        if not features:
            raise ValueError(f"API pagination ended prematurely: {day}")
    raise ValueError(f"API pagination limit reached: {day}")


def match_date(item):
    day, tiles = item
    try:
        candidates = search_date(day, tiles)
    except (OSError, ValueError, KeyError) as error:
        return day, {}, str(error)
    return day, candidates, ""


def main(work):
    with (work / "maja_candidate_scenes.csv").open(encoding="utf8", newline="") as handle:
        source = list(csv.DictReader(handle))
    by_date = defaultdict(set)
    for row in source:
        by_date[row["acquisition_date"]].add(row["tile"])
    records = {}
    with ThreadPoolExecutor(max_workers=3) as pool:
        for day, result, error in pool.map(match_date, sorted(by_date.items())):
            records[day] = result, error
            print(f"{day}: {sum(map(len, result.values()))} catalog assets {error}", flush=True)
    counts = Counter()
    output = work / "maja_catalog_matches.csv"
    with output.open("w", encoding="utf8", newline="") as handle:
        fields = list(source[0]) + ["status", "product_count", "products_json", "query_error"]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in source:
            found, error = records[row["acquisition_date"]]
            candidates = list(found.get(row["tile"], {}).values())
            number = len(candidates)
            status = ("query_error" if error else "no_catalog_match" if number == 0 else
                      "single_catalog_match" if number == 1 else "multiple_catalog_matches")
            counts[status] += 1
            writer.writerow(dict(row, status=status, product_count=number,
                                 products_json=json.dumps(candidates), query_error=error))
    report = dict(status="catalog_only", tile_days=len(source), **counts)
    (work / "maja_catalog_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf8")
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    main(parser.parse_args().work)
