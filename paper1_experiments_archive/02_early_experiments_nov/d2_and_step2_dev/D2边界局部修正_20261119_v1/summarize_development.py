"""Summarize the completed D2 factorial, four-scene replay and optional residual pilot."""
from pathlib import Path
from statistics import mean, stdev
import json
import sys

sys.stdout.reconfigure(encoding='utf-8')
OUT = Path(sys.argv[1])
OLD = Path(sys.argv[2])
SEEDS = (20261113, 20261114, 20261115)
SCENES = ('S0','S1','S2','S3')

def read(root, name):
    return json.loads((root/name).read_text(encoding='utf-8-sig'))

def diff(table, left, right, scene, region, metric):
    return [(table[left,s,scene,region][metric]-table[right,s,scene,region][metric])*100 for s in SEEDS]

def signed(x):
    return f'{x:+.2f}'

def deltas(values):
    return ' / '.join(map(signed,values))

def match(accessor, key, scene, region, metric):
    return accessor[key,scene,region][metric]

def make():
    factorial = read(OUT,'factorial_completion.json')
    current = read(OUT,'factorial_scene_diagnostic.json')
    previous = read(OLD,'frozen_s0_s3.json')
    assert current['contract_sha256'] == previous['contract_sha256']
    m={(r['case'],r['seed'],r['scene'],r['region']):r['metrics'] for r in previous['results']+current['results']}
    lines = [
        '# D2 三档权重复核与局部修正开发实验',
        '',
        '第二轮补齐了轻量 depthwise 支路在 λ=0 和 λ=1 各三颗种子的 100 轮训练。合并第一轮现有结果后，在每档都能与同损失的 A 配对。六项新增作业的 12 份 best/last 权重通过哈希、严格加载、100 轮记录和配对训练顺序核验。',
        '',
        '现有 depthwise 支路在三个权重下都没有稳定的独立边界收益。λ=3 相对原 A 的合并配方仍达到开发阶段 S0 数值门槛，但同损失结构对照和受扰人工林的结果限制了其用途。',
        '',
        '| 边界权重 λ | 结构增量的 S0 三种子差 | 结构增量均值 ± 样本 SD | 只改 A 损失 | 整体配方相对原 A |',
        '|---|---:|---:|---:|---:|',
    ]
    for w in (0,1,3):
        row=next(r for r in factorial['summary'] if r['weight']==w)
        seeds=[r['architecture_pp']['boundary_miou'] for r in factorial['paired'] if r['weight']==w]
        stat=row['architecture_pp']['boundary_miou']
        loss=row['loss_only_pp']['boundary_miou']['mean']
        combined=row['combined_pp']['boundary_miou']['mean']
        lines.append(f"| {w} | {deltas(seeds)} | {signed(stat['mean'])} ± {stat['sd']:.2f} | {signed(loss)} | {signed(combined)} |")
    lines += [
        '',
        '结构增量为 depthwise(λ)−A(λ)，损失增量为 A(λ)−A(0)。所有模型沿用八类 macro F1 选模；单位为百分点。三档都没有三颗种子同向提升。在 λ=3 下，加入支路后的 S0 全图 mIoU 三颗种子分别下降 0.48 / 0.08 / 0.13 点。',
        '',
        '## 云场景复测',
        '',
        '以下是相对同损失 A 的结果。各权重均对同一 500 个验证样本、S0–S3 冻结场景做推理。模型训练使用原始输入，因此这些差值反映受扰推理表现。',
        '',
        '| λ | S1 边界均值 | S2 边界三种子差 | S3 边界三种子差 | S2/S3 边界均值 | S2/S3 人工林 F1 均值 |',
        '|---|---:|---:|---:|---:|---:|',
    ]
    for w in (0,1,3):
        a,b=f'depthwise_zero_w{w}',f'A_w{w}'
        values=[diff(m,a,b,s,'boundary','miou') for s in ('S1','S2','S3')]
        planted=[mean(diff(m,a,b,s,'whole','planted_f1')) for s in ('S2','S3')]
        lines.append(f'| {w} | {signed(mean(values[0]))} | {deltas(values[1])} | {deltas(values[2])} | {deltas(map(mean,values[1:]))} | {deltas(planted)} |')
    lines += [
        '',
        'λ=0 在 S2、S3 的正均值主要来自 seed13。λ=1 的 S2/S3 全图 mIoU 平均下降 1.66/1.77 点。λ=3 的 S2/S3 人工林 F1 每颗种子都下降。当前结果支持停止围绕这三档权重继续扫参。',
        '',
        '## 局部修正的可及范围',
        '',
        '用 A 自身的类别预测找四邻接跳变，再向外扩 2 像素。每类 logit 的修正限制在 ±0.75。可修错误要求同时落在该区域内，且正确类别与最强类别的分差不超过 1.5。下表是事后用验证标签统计的理论上限，实际模型还要学会往正确方向修正。',
        '',
        '| 场景 | 开放修正的有效像素 | 被门控覆盖的真边界错误 | 幅度内理论可修的边界错误 | 幅度内理论可修的人工林边界错误 |',
        '|---|---:|---:|---:|---:|',
    ]
    for s in SCENES:
        rows=[r for r in current['reach'] if r['scene']==s]
        pairs=[('gate_valid','valid'),('gated_boundary_errors','boundary_errors'),('reachable_boundary_errors','boundary_errors'),('reachable_planted_errors','planted_boundary_errors')]
        values=[100*mean(r[n]/r[d] for r in rows) for n,d in pairs]
        lines.append(f"| {s} | "+' | '.join(f'{v:.1f}%' for v in values)+' |')
    lines += [
        '',
        '局部约束给主干留出完整的区域分类能力，只允许小支路改变预测过渡区。其代价是无法找回模型自己漏画的边界，人工林像素中尤为明显。要判断值不值得保留，需要同时看实际修对、改错的像素，以及逐种子类别代价。',
        '',
        '## 局部修正验证',
        '',
        '固定三个原 A 主干。两个新支路各 856 参数，使用相同初始化、边界权重 λ=1、训练集和 15 轮固定预算。两者均使用 ±0.75 修正上限，区别是只在预测边界带生效，还是对全图生效。冻结主干只提取特征。S0–S3 评估沿用原场景、样本和指标，保留逐种子的修正确误计数。官方 test 封存。',
    ]
    if (OUT/'pilot_completion.json').exists():
        pilot=read(OUT,'pilot_completion.json')
        assert pilot['contract_sha256']==current['contract_sha256']
        rows=pilot['results']
        t={(r['mode'],r['seed'],r['scene'],r['region']):r['metrics'] for r in rows}
        lines += [
            '',
            '| 支路 | S0 边界三种子差 | S0 边界均值 | S0 全图 mIoU | S0 森林 F1 | S2/S3 边界 | S2/S3 人工林 F1 |',
            '|---|---:|---:|---:|---:|---:|---:|',
        ]
        for name in ('global','local'):
            d=diff(t,name,'A_frozen','S0','boundary','miou')
            wm=mean(diff(t,name,'A_frozen','S0','whole','miou'))
            ff=mean(diff(t,name,'A_frozen','S0','whole','forest_macro_f1'))
            cloud=[mean(diff(t,name,'A_frozen',s,'boundary','miou')) for s in ('S2','S3')]
            planted=[mean(diff(t,name,'A_frozen',s,'whole','planted_f1')) for s in ('S2','S3')]
            lines.append(f'| {name} | {deltas(d)} | {signed(mean(d))} | {signed(wm)} | {signed(ff)} | {deltas(cloud)} | {deltas(planted)} |')
        lines += ['', '以下为预测相对原 A 变更后，边界各像素修对/改错总数（合并三颗种子的计数，仅供诊断）。','',
                  '| 支路 | S0 修对/改错 | S2 修对/改错 | S3 修对/改错 |','|---|---:|---:|---:|']
        for name in ('global','local'):
            counts=[]
            for scene in ('S0','S2','S3'):
                ts=[r['transitions'] for r in rows if r['mode']==name and r['scene']==scene and r['region']=='boundary']
                counts.append('/'.join(f'{sum(x[k] for x in ts):,}' for k in ('fixed','broken')))
            lines.append('| '+name+' | '+' | '.join(counts)+' |')
    else:
        lines.extend(['','服务器作业已启动。结果将写入同名远程目录中的 pilot_completion.json。'])
    balanced_root = OUT/'类别平衡复测'
    if (balanced_root/'pilot_completion.json').exists():
        unbalanced = read(OUT,'pilot_completion.json')
        balanced = read(balanced_root,'pilot_completion.json')
        assert balanced['contract_sha256']==unbalanced['contract_sha256']
        b = {(r['mode'],r['seed'],r['scene'],r['region']):r for r in balanced['results']}
        u = {(r['mode'],r['seed'],r['scene'],r['region']):r for r in unbalanced['results']}
        assert b.keys()==u.keys()
        for key in b:
            old,new=u[key],b[key]
            if key[0]=='A_frozen':
                assert old['confusion']==new['confusion']
            else:
                baseline=b[('A_frozen',*key[1:])]['confusion']
                cm=new['confusion']
                assert all(sum(x)==sum(y) for x,y in zip(cm,baseline))
                assert sum(cm[i][i]-baseline[i][i] for i in range(9))==new['transitions']['fixed']-new['transitions']['broken']
        bt={k:r['metrics'] for k,r in b.items()}
        ut={k:r['metrics'] for k,r in u.items()}
        lines.extend([
            '',
            '## 类别平衡损失复测',
            '',
            '前一轮局部支路在 S0 边界修对 175,980 像素、改错 128,968 像素，合计正确像素占比增加 1.27 点，边界 mIoU 却下降。逐类拆解显示其他植被 IoU +2.65 点，冰雪 −8.65 点，人工林 −1.16 点。验证边界带内其他植被占约 34.6%，冰雪占约 0.9%，像素占比与宏平均的类别权重不同。',
            '',
            '按训练集原损失的类别权重质量取平方根倒频权重，截断在 0.5–3 倍。其余沿用前一轮冻结主干、15 轮、修正幅度、训练顺序与两种作用范围。前后两批原 A 的 36 个验证混淆矩阵完全一致。下表仍相对原 A，单位百分点。',
            '',
            '| 支路 | S0 边界三种子差 | S0 边界均值 | S0 全图 mIoU | S0 森林 F1 | S2/S3 边界 | S2/S3 人工林 F1 |',
            '|---|---:|---:|---:|---:|---:|---:|',
        ])
        for name in ('global','local'):
            d=diff(bt,name,'A_frozen','S0','boundary','miou')
            wm=mean(diff(bt,name,'A_frozen','S0','whole','miou'))
            ff=mean(diff(bt,name,'A_frozen','S0','whole','forest_macro_f1'))
            cloud=[mean(diff(bt,name,'A_frozen',s,'boundary','miou')) for s in ('S2','S3')]
            planted=[mean(diff(bt,name,'A_frozen',s,'whole','planted_f1')) for s in ('S2','S3')]
            lines.append(f'| {name} | {deltas(d)} | {signed(mean(d))} | {signed(wm)} | {signed(ff)} | {deltas(cloud)} | {deltas(planted)} |')
        lines.extend(['','类别平衡相对未平衡支路的 S0 边界逐类 IoU 变化。'])
        labels=['天然林','人工林','经济林','其他植被','建筑','水','冰雪','裸地']
        for name in ('global','local'):
            vs=[100*mean(bt[name,s,'S0','boundary']['iou'][i]-ut[name,s,'S0','boundary']['iou'][i] for s in SEEDS) for i in range(8)]
            lines.append('- '+name+' '+ '、'.join(f'{n} {signed(x)}' for n,x in zip(labels,vs))+' 点。')
        lines.append('\n服务器目录 /root/autodl-tmp/paper1_forty_unet/development/D2_class_balanced_refine_20261119_v1。')
    lines.extend(['','服务器目录 /root/autodl-tmp/paper1_forty_unet/development/D2_local_refine_20261119_v1。完整差值、混淆矩阵、范围审计及预设验证方案保存在同一开发目录。',''])
    (OUT/'00_D2提升空间与局部修正验证.md').write_text('\n'.join(lines),encoding='utf-8')
    print('\n'.join(lines))

if __name__=='__main__':
    make()

