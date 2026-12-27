from pathlib import Path
import sys, json, hashlib, zipfile, shutil, base64
from datetime import datetime
from zoneinfo import ZoneInfo

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'server_data_17128'))
import server_access as server

BASE = '/root/autodl-tmp/paper1_forty_unet'
ORIGIN = BASE + '/contracts/provisional_20261118'
DEST = BASE + '/contracts/ruan_countersigned_20261118_v1'
LOCAL = Path(__file__).parent / '33_两份协议确认冻结_20261118_v1'
EXPECTED = {
    'pre3000_protocol_PROVISIONAL_20261118.json': 'a3d5ce86ad82b22a5583867105c3093c76c16b2f9df54e7c01a883555099607a',
    'P2_eval_contract_PROVISIONAL_20261118.json': '1e48b94ab5ed486e12f411cefee1a784b396f1cbd6a4524ec07ef264217e6118',
}

def remote(code):
    r = server.run('/root/miniconda3/bin/python -', code.encode(), check=False)
    if r.returncode:
        raise RuntimeError(r.stderr.decode('utf-8', 'replace'))
    return json.loads(r.stdout)

def sha_bytes(data):
    return hashlib.sha256(data).hexdigest()

def inspect():
    code = '''from pathlib import Path
import json,hashlib
base=Path(BASE)
origin=Path(ORIGIN)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
docs={}
for name,expected in EXPECTED.items():
 p=origin/name;b=p.read_bytes();assert sha(p)==expected,(name,sha(p));docs[name]=json.loads(b)
t=docs['pre3000_protocol_PROVISIONAL_20261118.json'];e=docs['P2_eval_contract_PROVISIONAL_20261118.json']
checks=[]
def check(p,h):
 actual=sha(p);checks.append({'path':str(p),'expected':h,'actual':actual,'passed':h==actual});assert h==actual,str(p)
check(t['data']['manifest'],t['data']['manifest_sha256'])
check(Path(t['data']['root'])/'index.csv',t['data']['index_sha256'])
check(t['g']['fill_stats'],t['g']['fill_stats_sha256'])
for rel,h in t['training_source_hashes'].items():check(base/'ruan_delivery_20261117/training_494ebd3'/rel,h)
for rel,h in e['evaluator_sources'].items():check(Path(e['evaluator_source_root'])/rel,h)
check(e['eval_manifest']['path'],e['eval_manifest']['sha256'])
check(e['derived_manifest']['path'],e['derived_manifest']['sha256'])
scene_root=Path(e['eval_manifest']['path']).parent
for rel,item in e['scene_manifests'].items():check(scene_root/rel,item['sha256'])
check(scene_root/'independent_audit.json',e['independent_audit_sha256'])
check(scene_root/'region_derivation_manifest.csv',e['region_manifest_sha256'])
assert t['evaluation']['manifest_sha256']==e['eval_manifest']['sha256']
assert t['data']['manifest_sha256']==e['data']['manifest_sha256']
assert t['stage']==e['stage']
assert t['official_test_allowed'] is False and e['official_test_allowed'] is False
review=base/'review/gaohui_atomic10_independent_20261118_v1'
review_files=[{'path':str(p),'sha256':sha(p)} for p in sorted(review.rglob('*')) if p.is_file() and p.suffix in ('.md','.json')]
print(json.dumps({'documents':docs,'dependency_checks':checks,'review_files':review_files,'scene_stage_note':'Original protocol stage and asset stage are preserved, not renamed.','native_evaluator_wrapper_compatible':False},ensure_ascii=False))
'''
    preamble = f'BASE={BASE!r}\nORIGIN={ORIGIN!r}\nEXPECTED={EXPECTED!r}\n'
    result = remote(preamble + code)
    LOCAL.mkdir(parents=True, exist_ok=True)
    for name, expected in EXPECTED.items():
        server.download(ORIGIN + '/' + name, LOCAL / name)
        assert sha_bytes((LOCAL / name).read_bytes()) == expected
    (LOCAL / '01_依赖与原始哈希核对.json').write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps({'checks_passed':len(result['dependency_checks']),'review_files':result['review_files'],'local':str(LOCAL)},ensure_ascii=False))

if __name__ == '__main__':
    if '--finalize' not in sys.argv:
        inspect()
    else:
        evidence = json.loads((LOCAL / '01_依赖与原始哈希核对.json').read_text(encoding='utf-8'))
        for name, expected in EXPECTED.items():
            assert sha_bytes((LOCAL / name).read_bytes()) == expected
        report_root = BASE + '/review/gaohui_atomic10_independent_20261118_v1'
        reports = {}
        for rel in ['guard_replay/independent_guard_report.json', 'review_summary.json', 'p2_scene_acceptance/independent_p2_scene_report.json']:
            target = LOCAL / ('高辉_' + Path(rel).name)
            server.download(report_root + '/' + rel, target)
            reports[rel] = json.loads(target.read_text(encoding='utf-8'))
        now = datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(timespec='seconds')
        receipt = {
            'version': 'RUAN_TWO_PROTOCOL_CONTENT_FREEZE_20261118_V1',
            'status': 'EXACT_BYTES_CONFIRMED_BY_RUAN',
            'content_frozen': True,
            'confirmed_by': '阮业诚',
            'confirmation_basis': '本聊天用户指示：冻结一下这两个协议；请你以最快速度帮我完成冻结。绑定截图所示两个完整SHA256。',
            'recorded_at': now,
            'confirmation_type': 'user instruction recorded by assistant, not a cryptographic personal signature',
            'server_directory': DEST,
            'documents': [{'original_path': ORIGIN + '/' + name, 'snapshot_path': DEST + '/' + name, 'sha256': digest} for name,digest in EXPECTED.items()],
            'ruan_consent': 'CONFIRMED_FOR_THE_TWO_REFERENCED_DOCUMENT_BYTE_VERSIONS',
            'supersedes': '仅取代原文件中阮同意/签署待定的状态，不改写原文、高辉授权来源或历史运行时间。',
            'parameters_changed': False,
            'originals_overwritten': False,
            'dependency_hash_checks_passed': len(evidence['dependency_checks']),
            'official_test_allowed': False,
            'new_training_launched_by_this_action': False,
            'release_scope': '这两份现有协议的内容确认与版本锁定；不等同于正式评估入口已验收或补签之前运行已获提前批准。',
            'remaining_technical_issue': 'P2文件是临时哈希包装器，并非contracts_v2.read_contract接受的原生正式评价合同；原生版本、split、training_sources、scenes、runtime_configs等需另行接入并验收。不能仅把frozen改true声称正式评估可运行。',
            'review_reports': {k: {'local_file': '高辉_' + Path(k).name, 'sha256': sha_bytes((LOCAL / ('高辉_' + Path(k).name)).read_bytes())} for k in reports},
        }
        (LOCAL / '02_阮业诚协议冻结确认.json').write_text(json.dumps(receipt,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
        readme = f'''# 两份协议内容冻结回执

确认人：阮业诚；记录时间：{now}。

已按本聊天明确指示，确认截图对应的两份协议**当前字节版本**。36项数据、G、源码和场景依赖哈希核对通过。原文件不覆盖；本回执补充阮方确认，原始临时授权与历史运行记录保留。

| 文件 | 冻结SHA256 |
|---|---|
| 训练协议候选 | `{EXPECTED['pre3000_protocol_PROVISIONAL_20261118.json']}` |
| P2评估临时包装器 | `{EXPECTED['P2_eval_contract_PROVISIONAL_20261118.json']}` |

服务器归档：`{DEST}`。

## 交给高辉

两份协议的当前版本我已确认并归档，阮方待确认状态以《02_阮业诚协议冻结确认.json》为准。请保留训练和checkpoint中的原始协议哈希；后续修改另立版本。

**注意：这次完成的是两份文件的内容冻结。P2文件仍是临时哈希包装器，尚不是固定评估器可直接加载的正式合同，需补接正式评估入口并验收；不应仅改一个冻结标志宣称全流程放行。** 此次未启动或重启训练，官方test继续封存。

附：原协议两份、冻结确认、36项哈希核对、高辉现有独立复核报告及归档校验表。确认记录不是伪造个人数字签名，也不改写过去执行时的授权状态。
'''
        (LOCAL / '00_冻结回执与交接说明.md').write_text(readme,encoding='utf-8')
        files = {p.name:sha_bytes(p.read_bytes()) for p in LOCAL.iterdir() if p.is_file() and p.name != 'SHA256SUMS.json'}
        (LOCAL / 'SHA256SUMS.json').write_text(json.dumps(files,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
        archive = LOCAL.with_suffix('.zip')
        with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
            for p in sorted(LOCAL.iterdir()):
                if p.is_file():z.write(p,p.name)
        with zipfile.ZipFile(archive) as z: assert z.testzip() is None
        payload = {'files': {p.name:base64.b64encode(p.read_bytes()).decode('ascii') for p in LOCAL.iterdir() if p.is_file()}, 'sha256': {p.name:sha_bytes(p.read_bytes()) for p in LOCAL.iterdir() if p.is_file()}}
        remote_code = f'''from pathlib import Path
import json,hashlib,os,base64
origin=Path({ORIGIN!r});dest=Path({DEST!r});expected={EXPECTED!r};payload=json.loads({json.dumps(payload,ensure_ascii=False)!r})
for name,h in expected.items():assert hashlib.sha256((origin/name).read_bytes()).hexdigest()==h
assert not dest.exists(),'Destination already exists; never overwrite freeze'
dest.mkdir()
for name,text in payload['files'].items():
 p=dest/name;p.write_bytes(base64.b64decode(text));assert hashlib.sha256(p.read_bytes()).hexdigest()==payload['sha256'][name];p.chmod(0o444)
for name,h in expected.items():assert hashlib.sha256((dest/name).read_bytes()).hexdigest()==h
print(json.dumps({{'passed':True,'path':str(dest),'files_verified':len(payload['files']),'original_hashes_unchanged':True}}))
'''
        result = remote(remote_code)
        server.upload(archive, DEST + '/' + archive.name)
        h = sha_bytes(archive.read_bytes())
        verify = remote(f"from pathlib import Path\nimport hashlib,json,zipfile\np=Path({(DEST+'/'+archive.name)!r})\nassert hashlib.sha256(p.read_bytes()).hexdigest()=={h!r}\nwith zipfile.ZipFile(p) as z:assert z.testzip() is None\np.chmod(0o444)\nprint(json.dumps({{'archive_sha256':{h!r},'passed':True}}))")
        g_path = Path('G:/第一篇论文')
        if g_path.is_dir():
            shutil.copy2(archive,g_path/archive.name)
            assert sha_bytes((g_path/archive.name).read_bytes())==h
            result['G_archive']=str(g_path/archive.name)
        else: result['G_archive']=None
        result.update(verify);result['local_archive']=str(archive)
        (LOCAL.parent / '33_冻结上传回执.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
        print(json.dumps(result,ensure_ascii=False))
        print(json.dumps(reports,ensure_ascii=False))
