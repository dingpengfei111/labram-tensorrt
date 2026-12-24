import matplotlib as mpl
from matplotlib import pyplot as plt
from matplotlib.font_manager import FontProperties
import numpy as np

from paths import ROOT, read

mpl.rcParams['pdf.fonttype'] = 42
mpl.rcParams['axes.spines.top'] = False
mpl.rcParams['axes.spines.right'] = False
mpl.rcParams['axes.spines.left'] = False
mpl.rcParams['axes.edgecolor'] = '#cbd5e1'
mpl.rcParams['xtick.color'] = '#485f72'
mpl.rcParams['ytick.color'] = '#485f72'
ink, teal, gold, gray = '#152d43', '#017868', '#b14e23', '#51687b'
ablation = read(ROOT / 'ablation.json')
results = read(ROOT / 'results.json')
selected = results['candidate']
ranking = read(ROOT / 'ranking.json')
regular = FontProperties(fname='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')
bold = FontProperties(fname='/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc')
figure = plt.figure(figsize=(12.5, 8), facecolor='white')


def label(left, top, message, size, color=ink, heavy=False):
    figure.text(left, top, message, fontproperties=bold if heavy else regular, fontsize=size, color=color, va='top')


label(.055, .958, 'LABRAM  /  A100 PCIe 40 GB    ·    TensorRT 10.13    ·    B1 CUDA Graph    /    2026.12.23', 10, teal, True)
label(.055, .91, 'FC2 选择性平滑：减少了计算，但没能保住全平滑的精度', 21, ink, True)
label(.055, .833, '左图用独立 Nsight 跟踪定位开销；右图用训练日排序窗选层。开发日只验证一个冻结的新候选。', 11, gray)
label(.055, .76, '01   FC1 至 FC2 输入耗时  /  微秒', 13, ink, True)
label(.535, .76, '02   排序集：相同 16 层预算，选层依据很重要', 13, ink, True)
left = figure.add_axes([.163, .45, .306, .238])
right = figure.add_axes([.64, .45, .294, .238])
keys = ['input80', 'nofc2', selected, 'onlyfc2', 'smooth']
profiles = [results['trace'] if key == selected else ablation[key]['trace'] for key in keys]
positions = np.arange(len(keys))
core = np.array([item['fused_us'] + item['fc1_float_us'] for item in profiles])
epilogue = np.array([item['gelu_scale_q_us'] for item in profiles])
left.barh(positions, core, color=teal, height=.62)
left.barh(positions, epilogue, left=core, color='#e39a58', height=.62)
for index, total in enumerate(core + epilogue):
    left.text(total + 7, index, f'{total:.1f}', fontsize=9, va='center', color=ink)
left.set_yticks(positions, ['不平滑', '除 FC2 外平滑', '选择性 16 层', '仅平滑 FC2', '全平滑'], fontproperties=regular)
left.set_xlim(0, 580)
labels = ['全平滑（32 层）', '最终 logits', '块输出', '最后层特征', '随机']
values = [ranking[key]['mse'] for key in ['smooth', 'logit16', 'local16', 'global16', 'random16']]
right.barh(positions, values, color=[teal, gold, gray, gray, gray], height=.62)
right.set_yticks(positions, labels, fontproperties=regular)
for index, value in enumerate(values):
    right.text(value + .012, index, f'{value:.3f}', fontsize=9, va='center', color=ink)
right.set_xlim(0, .84)
for axis in [left, right]:
    axis.invert_yaxis()
    axis.tick_params(axis='both', length=0, pad=6, labelsize=9)
    axis.set_axisbelow(True)
    axis.grid(axis='x', color='#e5ebef')
label(.055, .393, '绿色：FC1 GEMM（可含融合尾处理）　橙色：额外 GELU、缩放和量化', 9, gray)
label(.535, .393, '去均值 logits MSE，越低越好。全平滑为参考，不参与 16 层选型。', 9, gray)
label(.055, .333, '03   同卡交替复测与开发日验收', 13, ink, True)
columns = [.055, .283, .425, .563, .711, .855]
for column, value in zip(columns, ['单引擎路径', 'Kernels / 窗', 'P50 / ms', 'P99 / ms', '分歧 / 11,641', '动作 BA'], strict=True):
    label(column, .276, value, 10, gray, True)
for index, (key, title) in enumerate([('input80', '原始 INT8'), ('smooth', '全平滑'), (selected, '选择性平滑')]):
    row = results['day'][key]
    times = results['timing'][key]
    profile = results['trace'] if key == selected else ablation[key]['trace']
    cells = [title, str(profile['kernels']), f"{times['p50']:.4f}", f"{times['p99']:.4f}", str(row['changes']), f"{row['ba']:.4f}%"]
    for column, value in zip(columns, cells, strict=True):
        label(column, .234-index*.043, value, 10.5, teal if key == 'smooth' else ink, key == 'smooth')
label(.055, .086, f"收回 P50 开销 {100*results['recovery']['p50']:.2f}%（要求 ≥50%），开发日 MSE 增加 {100*results['mse_increase']:.2f}%（要求 ≤5%）。不替换全平滑。", 11, gold, True)
label(.055, .041, '四轮各 240 窗，合并 P50、P99 取较差轮，不含 DSP。分歧比较 ORT CPU FP32；动作 BA 仅计动作窗。开发日不是独立测试。', 9, gray)
figure.savefig(ROOT / 'LaBraM_FC2.pdf')
figure.savefig(ROOT / 'LaBraM_FC2.png', dpi=114)
