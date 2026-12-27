from pathlib import Path
import json,sys
import numpy as np
ROOT=Path('/root/autodl-tmp/paper1_forty_unet/ruan_delivery_20261117/task04_paired')
sys.path.insert(0,str(ROOT/'code'))
from common import write_csv,save_json
p=ROOT/'candidate500_scenes';audit=json.loads((p/'audit.json').read_text())
rows=[]
for setting,v in audit['summary'].items():
    rows.append({'setting':setting,'pairs':v['pairs'],'S2_pass_rate':v['S2_pass_rate'],'S3_pass_rate':v['S3_pass_rate'],
        'S2_mean_iou':v['S2_iou_distribution']['mean'],'S3_mean_iou':v['S3_iou_distribution']['mean'],
        'S3_fallbacks':v['S3_fallbacks'],'maximum_coverage_error':v['max_coverage_error'],
        'maximum_paired_coverage_difference':v['max_paired_coverage_difference']})
write_csv(p/'audit_summary.csv',rows)
try:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(2,4,figsize=(16,7),layout='constrained')
    for ax,(name,v) in zip(axes.ravel(),audit['summary'].items()):
        edges=np.linspace(0,1,21)
        ax.stairs(np.array(v['S2_iou_distribution']['histogram'])/v['pairs'],edges,label='S2 independent placement',color='#0072B2')
        ax.stairs(np.array(v['S3_iou_distribution']['histogram'])/v['pairs'],edges,label='S3 overlap placement',color='#D55E00')
        ax.axvline(.6,color='gray',ls='--',lw=.8);ax.set(title=name,xlabel='Mask IoU',ylabel='Fraction of all pairs',xlim=(0,1))
        ax.spines[['top','right']].set_visible(False)
    axes[0,0].legend(fontsize=8);fig.suptitle('Paired synthetic cloud audit: 500 validation samples per setting')
    fig.savefig(p/'iou_distributions.png',dpi=180);plt.close(fig)
    plot_status='created'
except ImportError:plot_status='matplotlib not installed; full histogram counts retained in audit.json'
(ROOT/'README_范围与使用.md').write_text('''# 第4项：候选500验证样本的新配对清单与审计

主矩阵2000行：S0/S1各自单独清单，S2/S3各500行并按pair_id配对。另7000行派生场景：严格0.7重档、强度三档固定0.4、覆盖率0.2/0.4/0.7固定中档。各场景保留全部样本与fallback。

对每个S2/S3 pair：同sample_id、季节、目标面积、强度、基础随机场和物理雾种子；仅改变跨季空间放置。S2是同基础几何的独立均匀循环平移，S3是对齐后的有限平移。np.roll保留面积，环绕边界是本几何仿真的局限，不代表真实云。没有使用真实云区或标签挑样。

覆盖率容差0.02，S3 IoU≥0.60，S2不设IoU上限，最大50次尝试，fallback不删除。每setting分母都是500，独立审计逐份重构binary/soft并核对哈希，审计图和原始直方图已归档。

fields保存基础随机场，masks保存逐场景压缩二值掩膜与平移记录；code/scenes_v2.py可精确重构soft与binary。所有重构数组的字节SHA256均记录在清单。

v2.1评估入口显式记录旧训练合同SHA与新评估合同SHA，保留权重原始provenance；不会改写旧权重或旧pilot输出。两份1轮临时权重可用于新四场景接口回放，所得结果仅作接口验收。

重要范围：这里的stage是s1_paired_candidate500，不是已批准P2。最终3000+500清单及门槛/共同协议冻结后，必须按新的P2命名空间重新生成；full validation与test也不能复用本清单。本版本不访问官方test。
''',encoding='utf-8')
save_json(ROOT/'report_assets.json',{'audit_summary':str(p/'audit_summary.csv'),'plot':plot_status,'scope':'candidate500 only'})
print(json.dumps({'settings':len(rows),'S2_all_rates':[r['S2_pass_rate'] for r in rows],
                  'S3_all_rates':[r['S3_pass_rate'] for r in rows],'plot':plot_status}))
