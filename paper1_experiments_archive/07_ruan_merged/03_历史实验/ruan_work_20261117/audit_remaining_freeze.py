"""Finish existing metadata audits without accessing official test or models."""
from pathlib import Path
import sys,json,time,shutil,hashlib,csv
ROOT=Path(r'G:\第一篇论文\19_本地正式冻结_20261117\续接运行_v2\run_data')
OUT=Path(r'G:\第一篇论文\26_正式冻结续办核验_20261117_v1')
sys.path.insert(0,str(ROOT.parent/'code'))
from population_aggregate import aggregate,write_json
sys.path.insert(0,str(Path(__file__).resolve().parent))
from data_guard_review import compute
def main():
    OUT.mkdir(exist_ok=False)
    results={}
    for split in ('train','validation'):
        marker=ROOT/(split+'_population_audit/completion.json')
        results[split]=json.loads(marker.read_text()) if marker.exists() else aggregate(ROOT,split_only=split)
        expected=160191 if split=='train' else 19661
        assert results[split]['samples']==expected and results[split]['shards']==1024
    marker=ROOT/'full_scan_complete.json'
    if marker.exists():shutil.copy2(marker,OUT/'previous_full_scan_complete.json')
    write_json(marker,dict(status='SELECTED_METADATA_SCAN_COMPLETE',samples=179852,shards=2048,
        scope='existing_train_validation_receipts_only',official_test_accessed=False,
        provenance='Both split audits passed independently; no new validation source download',updated_unix=time.time()))
    results['combined']=aggregate(ROOT)
    proposal=Path(r'G:\第一篇论文\24_同步补齐保护线清单与协议_20261117_v1\01_保护线规则草案\data_guard_policy_PROPOSED.json')
    results['validation_guards']=compute(ROOT,'validation',OUT/'validation_guard_proposal',json.loads(proposal.read_text()))
    train=Path(r'G:\第一篇论文\25_训练池统计先行交付_20261117_v1\训练保护线建议_待共同确认')
    shutil.copytree(train,OUT/'train_guard_proposal')
    results['train_guards']=json.loads((train/'completion.json').read_text())
    conflict=dict(status='REPLACEMENT_RULE_CONFLICT_REQUIRES_WRITTEN_DECISION',
        proposed_guard_policy_approved=False,natural_pixels=9184527,natural_pixels_min=9277968,
        natural_pixel_shortfall=93441,planted_containing_samples=1580,proposed_max=1570,
        required_net_reduction_at_least=10,approved_action_planted_count_delta=1,
        explanation='Plan2.2 step5 adds a planted-containing sample and removes a nonplanted sample; planted count increases by1. It cannot reduce1580 to1570.',
        minimum_add_remove_independent_of_feasibility=10,
        proposed_exception='Allow within-train equal replacements removing planted-containing and adding nonplanted samples, while increasing natural pixels and preserving all remaining guard constraints.',
        final_sample_replacements_performed=False,frozen=False,P2_allowed=False)
    write_json(OUT/'replacement_rule_conflict.json',conflict)
    write_json(OUT/'audit_results.json',results)
    write_json(OUT/'freeze_status.json',dict(status='SOURCE_AUDITS_COMPLETE_REPLACEMENT_RULE_DECISION_AND_JOINT_PROTOCOL_PENDING',
        full_pool_samples=179852,train=160191,validation=19661,candidate_provenance_rows_verified=3500,
        final_data_frozen=False,P2_allowed=False,official_test_accessed=False,
        guard_failures={s:results[s+'_guards']['failing_criteria'] for s in ('train','validation')},
        missing_confirmations=['replacement rule exception or leader threshold decision',
        'training batch verification and joint training fields','D standalone boundary scene set','zero-delta seed direction rule']))
    print(json.dumps(json.loads((OUT/'freeze_status.json').read_text()),ensure_ascii=False))
if __name__=='__main__':main()
