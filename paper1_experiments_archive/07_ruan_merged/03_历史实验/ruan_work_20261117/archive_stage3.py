from pathlib import Path
import sys,tarfile,shutil,json,hashlib
ROOT=Path(__file__).resolve().parent;sys.path.insert(0,str(ROOT));from dispatch import REMOTE,G,py,download

if __name__=='__main__':
    remote_archive=REMOTE+'/task03_delivery.tar'
    code="""from pathlib import Path
import tarfile,json
p=Path(REMOTE);task=p/'task03_real_interface'
if not (task/'independent_verification.json').exists():raise RuntimeError('Task3 not independently verified')
with tarfile.open(ARCHIVE,'w') as t:
 def select(info):
  if info.name.endswith('/last.pt'):return None
  return info
 t.add(task,arcname='task03_real_interface',filter=select)
 t.add(p/'task01_evaluator_v2/eval_contract.json',arcname='eval_contract.json')
print(json.dumps({'bytes':Path(ARCHIVE).stat().st_size}))
""".replace('REMOTE',repr(REMOTE)).replace('ARCHIVE',repr(remote_archive))
    print(py(code));G.mkdir(parents=True,exist_ok=True)
    archive=G/'03_临时训练与接口验收.tar';download(remote_archive,archive)
    dest=G/'03_临时训练与接口验收';dest.mkdir(exist_ok=True)
    with tarfile.open(archive) as t:t.extractall(dest,filter='data')
    report=json.loads((dest/'task03_real_interface/completion.json').read_text())
    for row in report['training']:
        p=dest/'task03_real_interface/training_runs'/row['group']/'best.pt'
        if hashlib.sha256(p.read_bytes()).hexdigest()!=row['best_sha256']:raise ValueError('Local G weight hash mismatch')
    (dest/'README_只看这里.md').write_text('''# 第3项：G/B_mul临时权重及接口联调

已用真实500训练+500验证，按高辉494ebd3分别运行G/B_mul各1轮，保存权重/配置/日志。新版固定入口完成两组各500个S0预测，共1000份；独立逐份校验并重算全图/边界混淆矩阵与森林指标一致，空云区返回NA。

本包只证明接口与一轮训练/加载/评估可用。不是500+500×100轮工程验收，不是P2，更不是论文效果结论。S1/S2/S3完整四场景验收需要后续新paired协议，当前S0空云区的正确NA另有第2项非空区域软件测试支撑。

G与B_mul在500个样本上启用标记、受扰季节和目标覆盖率参数完全配对；260个样本启用增强。G实际覆盖率最大误差0.00375，无超过0.02；B_mul无超过0.02。G均值只取train原始有效光学像素，未排除unknown地物标签，未读取validation均值。

best.pt两份已复制本地并核对SHA256；last.pt留在服务器，路径与哈希见completion.json。原始光学数据不在本交付包。
''',encoding='utf-8')
    print(json.dumps({'task3':'COMPLETE_CLEAN_INTERFACE_ONLY','G_delivery':str(dest),'best_weights_verified':2},ensure_ascii=False))
