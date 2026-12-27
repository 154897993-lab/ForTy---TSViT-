from pathlib import Path
import json,hashlib,shutil,csv,zipfile
BASE=Path(r'G:\第一篇论文')
OUT=BASE/'28_高辉核对回复处理_20261117_v1'
SOURCE=Path(r'C:\Users\86187\xwechat_files\wxid_vnvk5uuagjwi22_644b\msg\file\2026-11\00_给阮的核对回复_待共同确认.md')
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
def save(name,obj):(OUT/name).write_text(json.dumps(obj,ensure_ascii=False,indent=2),encoding='utf-8')
def main():
 OUT.mkdir(exist_ok=False);shutil.copy2(SOURCE,OUT/SOURCE.name)
 source_proof=dict(path=str(SOURCE),sha256=sha(SOURCE),status='GAOHUI_TECHNICAL_REPLY_NOT_JOINT_SIGNATURE')
 draft=json.loads((BASE/'27_高辉共同冻结待确认_20261117_v1/pre3000_训练侧待确认表.json').read_text())
 draft['version']='pre3000-review-integrating-gaohui-reply-v2-20261117';draft['gaohui_reply']=source_proof
 draft['training'].update(workers=0,cpu_threads=4,eval_batch_size=32,
  cloud_cpu_workers=4,train_shuffle=True,validation_shuffle=False,drop_last=False,pin_memory=False,
  class_balanced_sampler=False,class_weights=None,
  loss_definition='masked cross entropy on valid semantic labels; all-ignore batches skip optimizer updates; no Focal/Dice/auxiliary boundary loss',
  checkpoint_tie_policy='strict score>best; exact ties retain earlier checkpoint',
  selection_NA_policy='stop; no alternate metric')
 draft['training_fields_code_behavior_acknowledged_by_gaohui']=True
 draft['training_fields_confirmed_by_gaohui']=False
 draft['training_fields_confirmation_status']='Code behavior acknowledged; final data/runtime/common protocol not signed'
 draft['training_commit_acknowledged_by_gaohui']='494ebd32aa07a2c527bfa1bb80ff0cb306b5c7f0'
 draft['D_standalone'].update(boundary_scene_set=['S0'],boundary_scene_set_status='PROPOSED_BY_GAOHUI_PENDING_JOINT_PREDECLARATION')
 draft['seed_stability'].update(zero_delta_direction_rule='raw unrounded difference: >0 positive,<0 negative,=0 neutral; NA remains missing; no tolerance',
  positive_gain_claim='all three differences strictly positive plus original mean and cost gates',
  zero_rule_jointly_confirmed=False,proposal_status='BOTH_SIDES_HAVE_PROPOSED_SAME_RULE_NOT_YET_JOINTLY_SIGNED')
 draft['G_fill_statistics_rule_proposal']=dict(scope='final train only, original valid optical pixels per band and season',
  validity='prepared valid_mask boolean true, checked against raw s2_mask in source acceptance; per-band valid counts required',
  semantic_unknown='retained',units='reflectance; raw divisor10000 once; prepared divisor1',
  default_compute_fill_stats_equivalent=False,default_method='all optical pixels/seasons without validity filtering',
  loader_schema_compatibility_does_not_prove_statistic_scope=True,requires_recompute_after_train_changes=True,
  requires_manifest_sha256=True,scope_jointly_confirmed=False)
 draft['training']['batch_size']=None
 draft['batch_candidate_after_D_control']=dict(batch_size=32,cpu_threads=4,status='RECOMMENDATION_PENDING_MATCHED_D_CONTROL_AND_RULE_CHECK')
 draft['frozen']=False;draft['execution_allowed']=False;draft['P2_allowed']=False
 save('pre3000_合并高辉回复_待共同确认_v2.json',draft)
 snapshot=json.loads((BASE/'27_高辉共同冻结待确认_20261117_v1/服务器batch证据快照.json').read_text())
 old=next(r for r in snapshot['records'] if r['path'].endswith('/D_b8_e100/run.json'))
 save('D_b8_t4_待高辉补跑规格.json',dict(status='SPEC_ONLY_NOT_LAUNCHED',group='D',batch_size=8,cpu_threads=4,
  seed=20261113,train_samples=500,validation_samples=500,epochs=100,counts_toward_P2=False,
  compare_to='D_b32_e100 using original pilot evaluation scope on S0/S2/S3',
  historical_required_source_hashes=old['provenance']['source_sha256'],
  historical_train_py_sha256='79e805498b36621114a41c13b6ce5b1cbf99b4d0285c7adaeb53b912339de599',
  historical_source_root=None,prelaunch_requirements=['all historical training dependencies match, not train.py alone',
   'same original500+500 data and fixed pilot evaluation assets','record machine/GPU/Torch/CUDA and environment differences',
   'new independent output directory; retain original D runs'],
  decision='recompute paired batch rule after control; if degraded follow original batch16 branch',
  official_test_accessed=False))
 actions=[['1','D@batch8/threads4/100epochs工程补对照','高辉','待补跑；与原D@batch32/threads4比较，不占P2次数'],
 ['2','训练字段并入共同协议','助手已合并，高辉/阮复核','代码行为已收到；最终配置/数据哈希和签署未完成'],
 ['3','D-A边界场景固定S0与零差中性','双方共同事前确认','建议一致；仍须写入最终协议，不根据结果改变'],
 ['4','G只用最终train的有效光学像素重算','阮/助手','替换规则待组长决定；完成数据实物后重算、提供逐波段有效计数和哈希'],
 ['5','保护线与反向替换例外','组长','待书面确认；现有清单未改'],
 ['6','最终数据/P2资产/签署','阮/助手与高辉','待上述依赖；P2未放行']]
 with (OUT/'责任与下一步.csv').open('w',encoding='utf-8-sig',newline='') as f:
  w=csv.writer(f);w.writerow(['序号','事项','负责','状态']);w.writerows(actions)
 (OUT/'先看这里.md').write_text('''# 高辉回复处理结果

这份是技术核对回复，不是共同签署的正式冻结协议。

1. 训练字段已并入v2草案；batch仍待D同线程补对照。新增只需高辉补D@batch8/threads4/seed20261113、原500+500×100轮，不重跑六组，不计入P2。
2. 补对照必须匹配历史整套依赖源码和原pilot评估口径，并记录环境差异；仅找到历史train.py不足以证明只改线程。
3. D−A边界建议固定S0；三种子原始配对差0记中性，正收益要求三个差均>0。这两项已以待共同确认的建议写入草案。
4. G默认all-pixels与此前valid-only不同。最终train变化后，阮侧按原始有效光学掩码重新统计10波段均值、有效计数并绑定最终清单哈希；unknown语义标签不排除。不把加载器可读等同统计生成口径相同。
5. 组长仍需决定保护线和10对反向替换规则。未批准前未改正式清单；未补新增影像或重算最终G均值。P2/test继续未放行。

可回复高辉：收到，我把训练字段以及S0/零差建议并入了待共同确认稿。D同线程工程对照请你按原500+500及历史整套源码补一组，保留独立目录和环境记录，完成后给我权重/配置/日志及评估入口，我统一复核batch规则。我这边等组长确认保护线和替换例外后处理真实数据、按有效光学像素重算G均值，并补最终数据和P2场景哈希。双方核对签署后再开P2。
''',encoding='utf-8')
 checks={p.relative_to(OUT).as_posix():sha(p) for p in OUT.rglob('*') if p.is_file()}
 save('SHA256SUMS.json',checks)
 with zipfile.ZipFile(OUT.with_suffix('.zip'),'w',zipfile.ZIP_DEFLATED) as z:
  for p in OUT.rglob('*'):
   if p.is_file():z.write(p,p.relative_to(OUT).as_posix())
 with zipfile.ZipFile(OUT.with_suffix('.zip')) as z:
  assert z.testzip() is None
  for rel,digest in checks.items():assert hashlib.sha256(z.read(rel)).hexdigest()==digest
 print(json.dumps(dict(directory=str(OUT),files=len(checks)+1,original_reply_sha256=sha(SOURCE),frozen=False),ensure_ascii=False))
if __name__=='__main__':main()
