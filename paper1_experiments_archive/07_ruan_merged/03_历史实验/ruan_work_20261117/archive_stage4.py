from pathlib import Path
import sys,json,tarfile
ROOT=Path(__file__).resolve().parent;sys.path.insert(0,str(ROOT));from dispatch import REMOTE,G,py,download
if __name__=='__main__':
    remote_archive=REMOTE+'/task04_delivery.tar'
    print(py("""from pathlib import Path
import tarfile,json
p=Path(REMOTE)/'task04_paired'
if not (p/'independent_prediction_verification.json').exists():raise RuntimeError('Independent verification missing')
with tarfile.open(ARCHIVE,'w') as t:t.add(p,arcname='task04_paired')
print(json.dumps({'bytes':Path(ARCHIVE).stat().st_size}))
""".replace('REMOTE',repr(REMOTE)).replace('ARCHIVE',repr(remote_archive))))
    dest=G/'04_配对场景与审计';dest.mkdir(parents=True,exist_ok=True)
    archive=dest/'完整场景资产与结果.tar';download(remote_archive,archive)
    with tarfile.open(archive) as t:
        keep=[m for m in t.getmembers() if not any(x in Path(m.name).parts for x in ['masks','fields','predictions','__pycache__'])]
        t.extractall(dest,members=keep,filter='data')
    (dest/'README_使用说明.md').write_text('''# 第4项交付

完整场景资产与结果.tar包含全部基础随机场、压缩掩膜、场景清单、四场景预测及代码。为避免大量小文件重复占盘，当前目录只展开代码、清单、图表和验收报告；需要离线复现时将tar解压到独立目录即可。服务器对应目录已经展开，可直接运行。

核验重点：task04_paired/completion.json、independent_prediction_verification.json、candidate500_scenes/independent_audit.json、audit_summary.csv、iou_distributions.png。候选500验证样本主清单2000行、派生清单7000行，所有fallback保留。每组2000份真实临时权重预测已独立重算四区域混淆矩阵；与旧版S0共1000份预测逐像素一致。

此为当前500验证ID下的候选协议与接口结果；最终P2清单/门槛冻结后必须另生成P2命名空间。本包不代表已启动P2、100轮验收、全量或test。
''',encoding='utf-8')
    print(json.dumps({'task4':'COMPLETE_CANDIDATE_SCENES_AND_INTERFACE','delivery':str(dest)},ensure_ascii=False))
