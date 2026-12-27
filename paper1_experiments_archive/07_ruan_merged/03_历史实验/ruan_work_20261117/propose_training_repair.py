"""Review-only batch replacement proposal; never changes live manifests or data."""
from pathlib import Path
import sys,json,csv,hashlib,collections
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
from data_guard_review import read_rows,arrays,metrics,evaluate,save,sha
ROOT=Path(r'G:\第一篇论文\19_本地正式冻结_20261117\续接运行_v2\run_data')
OUT=Path(r'G:\第一篇论文\26_正式冻结续办核验_20261117_v1\training_repair_EXCEPTION_PROPOSAL_ONLY')
GUARDS=Path(r'G:\第一篇论文\25_训练池统计先行交付_20261117_v1\训练保护线建议_待共同确认\numeric_guards_PROPOSED.json')
PILOT=Path(r'G:\第一篇论文\24_同步补齐保护线清单与协议_20261117_v1\inputs\pilot500_train500_validation_manifest.csv')
def main():
    proof=json.loads((ROOT/'train_population_audit/completion.json').read_text())
    source=ROOT/'train_population_audit/official_train_metadata.csv'
    assert sha(source)==proof['outputs'][source.name]
    pool=read_rows(source);ids,counts,gridcodes=arrays(pool);lookup={int(v):i for i,v in enumerate(ids)}
    byid={int(r['sample_id']):r for r in pool}
    chosen=[int(r['sample_id']) for r in read_rows(ROOT/'candidate_reference/sample_statistics.csv') if r['split']=='train']
    chosen_set=set(chosen);protected={int(r['sample_id']) for r in read_rows(PILOT) if r['split']=='train'}
    assert len(chosen_set)==3000 and len(protected)==500 and protected<=chosen_set
    guards=json.loads(GUARDS.read_text())['numeric_guards']
    before=metrics(counts,gridcodes,np.array([lookup[v] for v in chosen]))
    needed=int(round(before['planted_sample_share']*3000))-int(np.floor(guards['planted_sample_share_max']*3000+1e-9))
    assert needed==10
    gridcounts=collections.Counter(byid[v]['grid_id'] for v in chosen)
    def stream(name):
        tag=int.from_bytes(hashlib.sha256(name.encode()).digest()[:4],'little')
        return np.random.Generator(np.random.PCG64(np.random.SeedSequence([20261116,tag])))
    def ordered(rows,add):
        groups=collections.defaultdict(list)
        for r in rows:groups[r['grid_id']].append(int(r['sample_id']))
        rng=stream('train_add_bidir_exception' if add else 'train_remove_bidir_exception')
        for grid in sorted(groups,key=lambda g:(gridcounts[g] if add else -gridcounts[g],g)):
            for sid in rng.permutation(sorted(groups[grid])):yield int(sid)
    removable=[byid[v] for v in chosen if v not in protected and int(byid[v]['px_c2'])>0
        and int(byid[v]['px_c1'])==0 and int(byid[v]['px_c7'])==0]
    additions=[r for r in pool if int(r['sample_id']) not in chosen_set and int(r['px_c2'])==0 and int(r['px_c1'])>=15000]
    removed=list(ordered(removable,False))[:needed];added=list(ordered(additions,True))[:needed]
    assert len(removed)==len(added)==needed
    after_ids=sorted((chosen_set-set(removed))|set(added));assert len(after_ids)==3000 and protected<=set(after_ids)
    after=metrics(counts,gridcodes,np.array([lookup[v] for v in after_ids]));checks=evaluate(after,guards)
    OUT.mkdir(exist_ok=False)
    save(OUT/'proposal.json',dict(status='HYPOTHETICAL_RULE_EXCEPTION_ONLY_NOT_APPLIED',
        original_manifest_unchanged=True,official_test_accessed=False,P2_allowed=False,frozen=False,
        minimum_replacements_for_planted_upper_bound=needed,pilot_train500_preserved=True,
        all_proposed_checks_pass=all(v['passed'] for v in checks),before=before,after=after,
        removed_ids=removed,added_ids=added,source_sha256=sha(source),guard_proposal_sha256=sha(GUARDS),
        hypothetical_train_ids_sha256=hashlib.sha256('\n'.join(map(str,after_ids)).encode()).hexdigest(),
        named_streams=['train_add_bidir_exception','train_remove_bidir_exception'],manifest_seed=20261116,
        numpy_version=np.__version__,candidate_rules=dict(remove='planted present,natural absent,ice absent,exclude pilot; populated grids first',
        add='planted absent,natural pixels>=15000; least populated grids first',within_grid='sorted sample IDs then one fixed PCG64 permutation'),
        requires='Written approval of bidirectional replacement exception and numeric guard protocol before applying any sample changes',
        missing_physical_images_for_additions=True))
    with (OUT/'guard_checks_after_HYPOTHETICAL.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(checks[0]));w.writeheader();w.writerows(checks)
    save(OUT/'proposed_additions_source_records.json',[byid[v] for v in added])
    print(json.dumps(dict(all_checks_pass=all(v['passed'] for v in checks),replacements=needed,
        natural_pixels_after=after['pixels'][0],planted_share_after=after['planted_sample_share'],applied=False)))
if __name__=='__main__':main()
