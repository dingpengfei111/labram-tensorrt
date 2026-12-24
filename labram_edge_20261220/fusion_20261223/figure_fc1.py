import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from matplotlib.font_manager import FontProperties

from setup_fusion import ROOT, EDGE, read

report = read(ROOT / 'audit.json')
accept = read(EDGE / 'fusion_accept_20261223/results.json')
full = report['full']
day = accept['metrics']
font = FontProperties(fname='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')
dark, gray, green, amber = '#142F40', '#486575', '#027865', '#9D4216'
figure = plt.figure(figsize=(13.5, 8.4), facecolor='#F2F6F7')


def text(left, top, label, size=12, color=dark, align='left'):
    figure.text(left, top, label, fontproperties=font, fontsize=size, color=color, ha=align, va='center')


def card(left, bottom, width, height):
    figure.add_artist(FancyBboxPatch((left, bottom), width, height, transform=figure.transFigure,
                      boxstyle='round,pad=0.007,rounding_size=0.012', facecolor='white', edgecolor='none', zorder=-1))


text(.045, .947, 'LaBraM D32   /   INT8 FC1 融合：从 Triton 到 TensorRT', 24)
text(.045, .892, 'A100 PCIe 40 GB     /     SM80     /     TensorRT 10.13     /     B1 CUDA Graph     /     32 层真实权重', 12, gray)
card(.045, .435, .434, .392)
card(.504, .435, .451, .392)
text(.062, .785, '01    独立 FC1 路径  ·  P50 / 32 层', 15)
text(.523, .785, '02    整模请求  ·  四轮 P50 / 最差 P99', 15)
micro = report['micro']
for index, (key, label) in enumerate([('smooth', 'TRT 全平滑'), ('native', 'TRT 无后缩放'), ('split', 'Triton 拆分'), ('fused', 'Triton 融合')]):
    vertical = .715 - index * .057
    value = micro['modes'][key]['p50_us']
    shade = green if key == 'fused' else gray
    text(.062, vertical, label, 11, shade)
    figure.add_artist(plt.Rectangle((.174, vertical - .011), .184 * value / 540, .022, color=shade, lw=0))
    text(.458, vertical, f'{value:.1f} μs', 12, shade, 'right')
text(.062, .478, f"同实现拆分 → 融合：延迟降低 {micro['vs_split_pct']:.2f}%", 12, green)
for index, (key, label) in enumerate([('fp32', 'TRT FP32'), ('input80', 'INT8 未平滑'), ('smooth', 'INT8 全平滑'), ('plugin', '全平滑 + 插件')]):
    vertical = .715 - index * .057
    row = full[key]
    shade = green if key == 'plugin' else gray
    text(.523, vertical, label, 12, shade)
    text(.789, vertical, f"{row['p50']:.4f} ms", 12, shade, 'right')
    text(.931, vertical, f"{row['worst_p99']:.4f} ms", 12, shade, 'right')
text(.523, .478, f"相对全平滑：整模 P50 降低 {report['vs_smooth_pct']['p50']:.2f}%", 12, green)
card(.045, .105, .91, .284)
text(.062, .345, '03    开发日验收  ·  性能达标，分类一致性未达标', 15)
for index, (name, key, pattern) in enumerate([('去均值 MSE', 'mse', '.6f'), ('动作平衡准确率 / %', 'ba', '.4f'), ('与 FP32 分歧 / 11,641 窗', 'changes', 'd')]):
    left = .062 + .304 * index
    text(left, .282, name, 11, gray)
    text(left, .224, '   →   '.join(format(day[mode][key], pattern) for mode in ('smooth', 'plugin')), 17, amber if index == 2 else dark)
text(.062, .147, '全平滑 → 全平滑 + 插件。分歧上限为 11 窗，不替换部署。局部少 32 个核，但整模新增 32 次格式转换，仍为 439 个核。', 11, amber)
text(.045, .05, '计时：每引擎 4 × 240 次，另复测 2,400 次。开发日只验收冻结候选，动作 BA 使用 8,262 窗。未读测试集。', 10, gray)
figure.savefig(ROOT / 'fusion.pdf')
figure.savefig(ROOT / 'fusion.png', dpi=120)
