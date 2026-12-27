import csv,json,hashlib,zipfile,pickle,subprocess,sys
from pathlib import Path
root=Path.cwd()
base=root/'cacstar_s1s3_blocks'
prev=root.parent/'EXTRA_20261219'
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def save(f,data):(root/f).write_text(json.dumps(data,indent=2))
states=[pickle.loads((base/'_worker_states'/f'worker_{i}.pkl').read_bytes()) for i in range(4)]
assert sum(s['samples'] for s in states)==19661
names=['CACstar13','CACstar14','CACstar15']
save('bin_confusions.json',{n:sum(s['bins'][n] for s in states).tolist() for n in names})
h={r.split()[1]:r.split()[0] for r in (prev/'SHA256SUMS_EXTRA20261219.txt').read_text().splitlines() if r.strip()}
with (prev/'extra_binned_by_seed.csv').open() as f:r=list(csv.DictReader(f))
with (root.parent/'Q01e/q01e_binned_by_seed.csv').open() as f:q=list(csv.DictReader(f))
pixels={x['bin']:int(x['n_pixels']) for x in q if x['method_id']=='E01_Cloud-DualBN_160k_s13' and x['metric']=='forest_macro_f1'}
assert len(pixels)==4
save('reference.json',dict(pixels=pixels,weights={n:sha(root.parent.parent/'ext_v31_ocm_r'/'weights'/n/'epoch_5.pt') for n in names},hashes={n:h[f'cacstar_s1s3_blocks/eval/{n}/block_confusions.csv'] for n in names},previous_pct={n:{x['bin']:float(x['value_pct']) for x in r if x['method_id']=='Legacy_'+n and x['metric']=='forest_macro_f1'} for n in names}))
subprocess.run([sys.executable,'verify.py'],check=True)
(root/'00_阅读说明.txt').write_text("""ForTy | CAC* 三种子验证集复评 | 2026-12-20
仅 val_19661，冻结 epoch_5.pt，未训练，未访问 test_20148。模型简称 13、14、15。
01 四分箱按 Q01e 定义，V=1，逐像素取四季 soft mask 最大值 M。每个模型先合并 S1–S3 各 3 个云种子的像素，再按各箱混淆矩阵计算天然林、人工林、树木作物三类 F1 的算术平均。M 为模拟云软掩膜值，不是全图云覆盖率。最低箱不是 S0 晴空。
02 每个场景取三个云种子森林宏 F1 均值，F_cloud 为九场景等权平均。两表最终按三个模型种子等权平均，标准差为样本标准差。
03 逐场景核验，三份原始 1° 分块矩阵在 cacstar_s1s3_blocks/eval/CACstar*/block_confusions.csv。每行对应场景、云种子和空间块。矩阵行是真值，列是预测，0 为未知类。分块矩阵按场景保存，四分箱汇总矩阵另见 bin_confusions.json。
解压后可用安装了 NumPy 的 Python 3 运行 verify.py 复算。reference.json 含 Q01e 各箱像素数、原权重校验值和前次记录。audit.json 记录核验结果。""",encoding='utf-8-sig')
files=[root/f for f in ['00_阅读说明.txt','01_四分箱森林宏F1.csv','02_场景森林宏F1.csv','03_逐场景分块核验.csv','verify.py','reference.json','bin_confusions.json','audit.json','run.log']]+[base/'summary.json']+list((base/'eval').glob('*/*'))+list((base/'worker_logs').glob('*.log'))
with zipfile.ZipFile('CACstar_Q01e_val19661_verified.zip','w',zipfile.ZIP_DEFLATED) as z:
 for f in files:z.write(f,f.relative_to(root))
 z.write(prev/'scripts/eval_cacstar_blocks.py','source/eval_cacstar_blocks.py')
 z.writestr('SHA256SUMS.txt',''.join(sha(f)+'  '+str(f.relative_to(root))+'\n' for f in files))
print(sha(root/'CACstar_Q01e_val19661_verified.zip'))
