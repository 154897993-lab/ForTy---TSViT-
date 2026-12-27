from pathlib import Path
import hashlib,json
root=Path(__file__).resolve().parent
bundle=json.loads((root/'source_bundle_complete.json').read_text(encoding='utf-8'))
tree={x['path']:x for x in bundle['tree']['tree']}
files=[]
for rel,content in bundle['files'].items():
    data=content.encode('utf-8');p=root/'snapshot'/rel;p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(data)
    blob=hashlib.sha1(('blob '+str(len(data))+'\0').encode()+data).hexdigest()
    files.append({'path':rel,'bytes':len(data),'sha256':hashlib.sha256(data).hexdigest(),
                  'git_blob_sha1':blob,'expected_blob_sha1':tree[rel]['sha'],'github_blob_matches':blob==tree[rel]['sha']})
report={'repository':bundle['repository'],'commit':bundle['commit'],
        'branches':[x['name'] for x in bundle['branches']],
        'source_files_retrieved':len(files),'all_blob_hashes_match':all(x['github_blob_matches'] for x in files),
        'public_model_groups':['A','D','B_ind','B_ind+D','B_ovl','B_ovl+D'],
        'public_G_or_B_mul_training_registration':False,
        'checkpoint_files_in_repository':[x['path'] for x in bundle['tree']['tree'] if x['path'].lower().endswith(('.pt','.pth','.ckpt','.safetensors'))],
        'release_artifacts':[],'files':files}
(root/'GitHub交接核对.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
note='''# GitHub交接核对（2026-11-17）

本次直接读取公共仓库154897993-lab/ForTy---TSViT-。唯一公开分支main指向cde0183d745808085b0b395450409b21de770a01，提交时间为2026-11-16T10:20:42Z。

已取回已有训练入口、模型、云包装器、配置模板、使用说明、旧权重交接清单和固定评估器源码快照。字节与Git blob哈希核对结果见GitHub交接核对.json。

当前model.py仅注册六组；未见G/B_mul训练组注册。run_experiments.py按这些组调度。仓库树没有.pt/.pth/.ckpt/.safetensors权重文件，releases列表为空。README明确大权重和个人交接包保存在仓库外。因此不能把公共main视为高辉来件所述G/B_mul新版已推送。

已有旧代码、模板及pilot说明不需用户重传。仍需高辉提供：G/B_mul改动推送后的commit/分支，或已有新版在共享服务器上的绝对路径。临时checkpoint若在仓库外，提供服务器路径即可，不强求放进GitHub。

本次只读取和保存源码，没有向GitHub写入，没有改动服务器既有训练和评估版本，没有启动正式实验。正式评估器升级可复用本快照独立开展；G/B_mul实际训练产物联调尚未完成。
'''
(root/'GitHub交接核对说明.md').write_text(note,encoding='utf-8')
print(json.dumps({k:report[k] for k in ['commit','source_files_retrieved','all_blob_hashes_match','public_G_or_B_mul_training_registration']},ensure_ascii=False))
for f in files:
    if not f['github_blob_matches']:print(json.dumps(f,ensure_ascii=False))
