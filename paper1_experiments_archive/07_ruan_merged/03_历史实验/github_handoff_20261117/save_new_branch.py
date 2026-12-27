from pathlib import Path
import hashlib,json
r=Path(__file__).resolve().parent
b=json.loads((r/'G_Bmul新分支完整核对.json').read_text(encoding='utf-8'))
tree={x['path']:x for x in b['tree']['tree']};records=[]
for path,source in b['files'].items():
 raw=source.encode('utf-8');p=r/'G_Bmul_494ebd3'/path;p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(raw)
 blob=hashlib.sha1(('blob '+str(len(raw))+'\0').encode()+raw).hexdigest()
 records.append({'path':path,'sha256':hashlib.sha256(raw).hexdigest(),'git_blob_matches':blob==tree[path]['sha']})
report={'branch':b['branch'],'commit':b['commit'],'files':records,'all_git_blob_hashes_match':all(x['git_blob_matches'] for x in records),
        'G_B_mul_registered':True,'checkpoint_files_in_tree':[p for p in tree if p.lower().endswith(('.pt','.pth','.ckpt','.safetensors'))],
        'interface_config_is_example_not_frozen':True,'formal_evaluator_updated':False,'end_to_end_acceptance_completed':False}
(r/'GitHub新分支复核结果.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
note='''# 最新GitHub分支复核（2026-11-17）

新发现分支：s1-g-bmul-interface-20261117；commit：494ebd32aa07a2c527bfa1bb80ff0cb306b5c7f0。

G/B_mul已经在model.py注册，均无边缘支路；train.py记录native_group/training_variant，G另记录g_version和g_fill_stats_sha256；有G均值生成脚本、乘法适配器、单种子调度与handoff合并工具。代码现已可以直接读取，不再向高辉重复索要代码。

configs/protocol.s1_interface.example.json仍为未冻结示例，含真实路径/哈希占位，不能当作已训练的运行配置。树中没有实际权重文件。临时checkpoint及其真实运行配置若在仓库外，验收时只需接收可访问的服务器路径。

main仍为cde0183旧六组；早先main快照不代表该新分支。README仍描述六组，功能判断以该分支model.py和实际入口为依据。

本次完成新分支源码取回及Git blob字节核验；没有改动服务器训练，没有宣称正式评估器升级或G/B_mul端到端验收已完成。
'''
(r/'GitHub新分支复核说明.md').write_text(note,encoding='utf-8')
old=r/'GitHub交接核对说明.md'
if old.exists():
 txt=old.read_text(encoding='utf-8')
 warning='> 历史main快照，现已发现G/B_mul新分支；请以《GitHub新分支复核说明.md》为最新核对结论。\n\n'
 if not txt.startswith('> 历史main快照'):old.write_text(warning+txt,encoding='utf-8')
print(json.dumps({'branch':b['branch'],'commit':b['commit'],'downloaded_files':len(records),'all_git_blob_hashes_match':report['all_git_blob_hashes_match']},ensure_ascii=False))
