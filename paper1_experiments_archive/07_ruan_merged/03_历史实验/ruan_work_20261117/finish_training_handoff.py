"""Training-only handoff after the official population audit succeeds."""
from pathlib import Path
import sys, json, hashlib, shutil, zipfile
sys.path.insert(0,str(Path(__file__).resolve().parent))
from data_guard_review import compute
ROOT=Path(r'G:\第一篇论文\19_本地正式冻结_20261117\续接运行_v2\run_data')
DEST=Path(r'G:\第一篇论文\25_训练池统计先行交付_20261117_v1')
POLICY=Path(r'G:\第一篇论文\24_同步补齐保护线清单与协议_20261117_v1\01_保护线规则草案\data_guard_policy_PROPOSED.json')
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    receipt=json.loads((ROOT/'train_delivery_ready.json').read_text(encoding='utf-8'))
    assert receipt['samples']==160191 and receipt['candidate_rows_verified']==3000
    source=Path(receipt['archive']);assert sha(source)==receipt['sha256']
    DEST.mkdir(exist_ok=True)
    shutil.copy2(source,DEST/source.name)
    policy=json.loads(POLICY.read_text(encoding='utf-8'))
    guard_out=DEST/'训练保护线建议_待共同确认'
    if guard_out.exists():
        result=json.loads((guard_out/'completion.json').read_text(encoding='utf-8'))
    else:
        result=compute(ROOT,'train',guard_out,policy)
    shutil.copy2(Path(__file__).parent/'data_guard_review.py',DEST/'保护线计算代码.py')
    shutil.copy2(POLICY,DEST/POLICY.name)
    (DEST/'先看这里_交给高辉.md').write_text(
        '# 训练池统计先行交付\n\n'
        '本包完成官方训练池160191条、1024分片的选定元数据统计和核验，核对现有3000条训练候选来源。'
        '包含类别样本数、标签像素数、经纬度网格分布、来源分片、SHA256以及训练保护线数值建议。\n\n'
        '解压train_population_statistics_VERIFIED.zip即可获得训练统计表。原始训练影像沿用共享服务器已有数据，本包无需重复下载完整影像。\n\n'
        '保护线建议依据完整官方训练池生成2000次固定随机种子的等量抽样分布，属于待共同确认的方法和数值。'
        '候选是否通过这组建议见candidate_guard_checks.csv；这不代表已经正式冻结。\n\n'
        '当前3000条候选有两项未达到本次建议：自然林标签像素9184527，建议下限9277968；'
        '包含人工林的图块占比52.6667%，建议上限52.3333%。这些数值尚未共同批准；'
        '不能据此宣称候选清单已正式通过，也未执行替换样本。\n\n'
        '本次只处理训练池；验证池后续材料、最终3000+500清单、P2场景和共同冻结另行交付。'
        '官方test保持封存。完整载荷CRC仅历史试读抽验，全池核验范围为选定元数据和TFRecord记录头。\n',encoding='utf-8')
    (DEST/'接收清单.json').write_text(json.dumps(dict(
        official_train_samples=160191,shards=1024,candidate_train_rows_verified=3000,
        training_guard_proposal=result,official_test_accessed=False,
        frozen=False,P2_allowed=False),ensure_ascii=False,indent=2),encoding='utf-8')
    checks={p.relative_to(DEST).as_posix():sha(p) for p in DEST.rglob('*') if p.is_file() and p.name!='SHA256SUMS.json'}
    (DEST/'SHA256SUMS.json').write_text(json.dumps(checks,ensure_ascii=False,indent=2),encoding='utf-8')
    archive=DEST.with_suffix('.zip')
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
        for p in DEST.rglob('*'):
            if p.is_file():z.write(p,p.relative_to(DEST).as_posix())
    with zipfile.ZipFile(archive) as z:
        assert z.testzip() is None
        for name,digest in checks.items():assert hashlib.sha256(z.read(name)).hexdigest()==digest
    print(json.dumps(dict(archive=str(archive),sha256=sha(archive),bytes=archive.stat().st_size,
        candidate_guard_checks_passed=result['all_checks_passed'],failing_criteria=result['failing_criteria']),ensure_ascii=False))
if __name__=='__main__': main()
