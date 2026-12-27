"""Prepare held-out geography early, using its official split without scoring it."""
import csv
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import sys
import flair_download
import flair_prepare_main as prep

def go(side):
    choices=(("D075-2021","D084-2021"),("D076-2019","D085-2019"))[side-1]
    with Path("official_inventory.csv").open(encoding="utf-8-sig",newline="") as f:
        all_files=list(csv.DictReader(f))
    meta=prep.get_metadata()
    for domain in choices:
        targets=[r for r in all_files if r["domain_year"]==domain]
        assert len(targets)==3
        with ThreadPoolExecutor(3) as pool:
            list(pool.map(flair_download.fetch,targets))
        prep.process(domain,meta,Path("prepared"))
    print("PRIORITY_TEST_DOMAINS_READY",choices,flush=True)

if __name__=="__main__":
    go(int(sys.argv[1]))
