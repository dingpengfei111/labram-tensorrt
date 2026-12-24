import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.patches import FancyBboxPatch
import numpy as np

from norm_env import ROOT, read

screen = read(ROOT / 'screen.json')
results = screen['results']
dev = read(ROOT / 'results.json')
layers = read(ROOT / 'reconstruction.json')['layers']
evidence = read(ROOT / 'evidence.json')
font = FontProperties(fname='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')
navy, muted, teal, rust = '#102C40', '#4A647A', '#007661', '#A24521'
figure = plt.figure(figsize=(14, 8.8), facecolor='#F0F5F6')


def label(left, top, message, size=12, color=navy, align='left'):
    figure.text(left, top, message, fontproperties=font, fontsize=size, color=color, ha=align, va='center')


def card(left, bottom, width, height):
    figure.add_artist(FancyBboxPatch((left, bottom), width, height, transform=figure.transFigure,
        boxstyle='round,pad=0.006,rounding_size=0.015', facecolor='white', edgecolor='none', zorder=-2))


label(.04, .948, 'LaBraM D32   /   消除 32 次格式转换，再验证量化误差校正', 23)
label(.04, .895, 'A100 PCIe 40 GB     ·     TensorRT 10.13     ·     B1 CUDA Graph     ·     4 组引擎交叉计时     ·     2026-12-23', 12, muted)
card(.04, .365, .435, .476)
card(.5, .365, .46, .476)
label(.058, .795, '01    融合 LayerNorm 与 INT8 量化', 15)
label(.058, .74, '完整模型', 11, muted)
for pos, text in [(.31, 'P50 / ms'), (.39, '核数'), (.455, '排序 MSE')]:
    label(pos, .74, text, 10, muted, 'right')
for index, (name, title) in enumerate([('smooth', '全平滑 TRT'), ('plugin', '上轮 FC1 插件'), ('norm', '本轮归一化融合'), ('corrected', '融合 + 偏置校正')]):
    row = results[name]
    color = teal if name == 'norm' else navy
    vertical = .678 - index * .06
    label(.058, vertical, title, 12, color)
    for pos, text in [(.31, f"{row['p50']:.4f}"), (.39, str(row['kernels'])), (.455, f"{row['rank']['mse']:.4f}")]:
        label(pos, vertical, text, 12, color, 'right')
label(.058, .432, f"相对上轮 P50 降低 {dev['p50_gain_pct']:.2f}%   /   相对全平滑降低 {evidence['gpu_gains']['smooth']['pct']:.2f}%", 12, teal)
label(.52, .795, '02    局部误差改善，未转化为更好的分类分数', 14)
label(.52, .747, '排序子集 10 窗  ·  残差流 NMSE（对数轴）', 11, muted)
axes = figure.add_axes([.564, .493, .365, .21])
for key, shade, style in [('isolated', '#A9B7C1', '--'), ('propagated', rust, '-'), ('corrected', teal, '-')]:
    axes.semilogy(np.arange(1, 33), [row[key] for row in layers], color=shade, linestyle=style, linewidth=1.8)
axes.set_xticks([1, 8, 16, 24, 32])
axes.tick_params(labelsize=9, colors=muted, which='both', length=0)
axes.grid(axis='y', color='#E3E9ED')
axes.spines[:].set_visible(False)
label(.54, .424, '虚线：单块误差', 10, muted)
label(.677, .424, '累计误差', 10, rust)
label(.785, .424, f"校正后末层 −{screen['final_nmse_reduction_pct']:.2f}%", 10, teal)
card(.04, .099, .92, .225)
label(.058, .28, '03    开发日仅验收未校正的融合版  /  性能达标，仍不替换部署', 15)
for index, (name, key, fmt) in enumerate([('分歧 / 11,641 窗', 'changes', 'd'), ('动作平衡准确率 / %', 'ba', '.4f'), ('去均值 MSE', 'mse', '.6f')]):
    left = .058 + index * .308
    label(left, .215, name, 11, muted)
    label(left, .157, '  →  '.join(format(dev['metrics'][arm][key], fmt) for arm in ['plugin', 'norm']), 17, rust if index == 0 else navy)
label(.04, .049, '上轮插件 → 本轮融合。分歧以 ORT FP32 为参照，严格上限 11 窗。排序窗来自训练日期；未读取正式测试集。', 10, muted)
figure.savefig(ROOT / 'norm.pdf')
figure.savefig(ROOT / 'norm.png', dpi=135)
