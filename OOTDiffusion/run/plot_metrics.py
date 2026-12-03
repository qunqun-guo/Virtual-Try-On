"""
plot_metrics.py
读取 eval 目录下的逐样本指标，绘制可视化图表：
  1) metrics_line.png   —— 50 张样本的 SSIM / LPIPS / CLIP 折线走势
  2) metrics_scatter.png—— 指标间相关性散点图 (SSIM-LPIPS, SSIM-CLIP, LPIPS-CLIP)
  3) metrics_dist.png   —— 三个指标的分布直方图 + 箱线图
  4) metrics_overview.png —— 汇总图（上述三合一）
"""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager

# 路径定位（基于脚本位置，可移植）
PROJECT_ROOT = Path(__file__).resolve().parent.parent  # .../OOTDiffusion
DATA_ROOT = PROJECT_ROOT.parent / "data"               # .../毕业论文项目/data

# 中文字体（Windows）
for f in ['Microsoft YaHei', 'SimHei']:
    try:
        font_manager.findfont(f, fallback_to_default=False)
        plt.rcParams['font.sans-serif'] = [f]
        break
    except Exception:
        continue
plt.rcParams['axes.unicode_minus'] = False

EVAL = DATA_ROOT / "eval"
rows = json.load(open(EVAL / 'metrics_per_sample.json', encoding='utf-8'))
summary = json.load(open(EVAL / 'metrics_summary.json', encoding='utf-8'))

ssim = np.array([r['ssim'] for r in rows])
lpips = np.array([r['lpips'] for r in rows])
clip = np.array([r['clip'] for r in rows])
n = len(rows)
x = np.arange(1, n + 1)

# 配色
C_SSIM, C_LPIPS, C_CLIP = '#2c7fb8', '#d95f0e', '#2ca25f'


def annotate_corr(ax, a, b, xpos, ypos):
    r = np.corrcoef(a, b)[0, 1]
    ax.text(xpos, ypos, f'r = {r:.3f}', transform=ax.transAxes,
            fontsize=11, fontweight='bold',
            bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.85))


# ---------- 1. 折线图 ----------
fig, ax1 = plt.subplots(figsize=(13, 5.5))
ax1.plot(x, ssim, '-o', color=C_SSIM, ms=4, lw=1.5, label='SSIM (越高越好)')
ax1.plot(x, clip, '-s', color=C_CLIP, ms=4, lw=1.5, label='CLIP 相似度 (越高越好)')
ax1.axhline(ssim.mean(), color=C_SSIM, ls='--', lw=1, alpha=0.6)
ax1.axhline(clip.mean(), color=C_CLIP, ls='--', lw=1, alpha=0.6)
ax1.set_xlabel('样本序号', fontsize=12)
ax1.set_ylabel('SSIM / CLIP 相似度', fontsize=12, color='#333')
ax1.set_ylim(0.4, 1.0)
ax1.tick_params(axis='y', labelcolor='#333')
ax1.set_xticks(x[::2])

ax2 = ax1.twinx()
ax2.plot(x, lpips, '-^', color=C_LPIPS, ms=4, lw=1.5, label='LPIPS (越低越好)')
ax2.axhline(lpips.mean(), color=C_LPIPS, ls='--', lw=1, alpha=0.6)
ax2.set_ylabel('LPIPS', fontsize=12, color=C_LPIPS)
ax2.tick_params(axis='y', labelcolor=C_LPIPS)
ax2.set_ylim(0, 0.6)

# 合并图例
lines1, labels1 = ax1.get_legend_handles_labels()
lines2, labels2 = ax2.get_legend_handles_labels()
ax1.legend(lines1 + lines2, labels1 + labels2, loc='upper center',
           bbox_to_anchor=(0.5, 1.12), ncol=3, fontsize=10, frameon=False)
ax1.set_title(f'OOTDiffusion-HD 逐样本指标走势 (N={n})，虚线为均值', fontsize=13, pad=22)
ax1.grid(alpha=0.25)
fig.tight_layout()
fig.savefig(EVAL / 'metrics_line.png', dpi=150)
plt.close(fig)
print('saved metrics_line.png')


# ---------- 2. 散点相关性 ----------
fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
data = [('SSIM', ssim, 'LPIPS', lpips, C_SSIM, C_LPIPS),
        ('SSIM', ssim, 'CLIP', clip, C_SSIM, C_CLIP),
        ('LPIPS', lpips, 'CLIP', clip, C_LPIPS, C_CLIP)]
for ax, (xn, xv, yn, yv, cx, cy) in zip(axes, data):
    ax.scatter(xv, yv, c=cx, s=55, alpha=0.75, edgecolors='white', linewidths=0.6)
    # 拟合趋势线
    m, b = np.polyfit(xv, yv, 1)
    xs = np.linspace(xv.min(), xv.max(), 100)
    ax.plot(xs, m * xs + b, color='gray', ls='--', lw=1.2, alpha=0.7)
    ax.set_xlabel(xn, fontsize=12)
    ax.set_ylabel(yn, fontsize=12)
    annotate_corr(ax, xv, yv, 0.05, 0.92)
    ax.grid(alpha=0.25)
fig.suptitle(f'指标间相关性 (N={n})，虚线为线性拟合', fontsize=13, y=1.02)
fig.tight_layout()
fig.savefig(EVAL / 'metrics_scatter.png', dpi=150, bbox_inches='tight')
plt.close(fig)
print('saved metrics_scatter.png')


# ---------- 3. 分布（直方图 + 箱线图） ----------
fig, axes = plt.subplots(2, 3, figsize=(15, 7))
metrics = [('SSIM', ssim, C_SSIM), ('LPIPS', lpips, C_LPIPS), ('CLIP 相似度', clip, C_CLIP)]
for j, (name, arr, c) in enumerate(metrics):
    # 上排：直方图
    ax = axes[0, j]
    ax.hist(arr, bins=12, color=c, alpha=0.8, edgecolor='white')
    ax.axvline(arr.mean(), color='black', ls='--', lw=1.2, label=f'均值={arr.mean():.3f}')
    ax.axvline(np.median(arr), color='red', ls=':', lw=1.2, label=f'中位数={np.median(arr):.3f}')
    ax.set_title(f'{name} 分布', fontsize=12)
    ax.set_xlabel(name); ax.set_ylabel('频数')
    ax.legend(fontsize=9)
    ax.grid(alpha=0.2)
    # 下排：箱线图
    ax = axes[1, j]
    bp = ax.boxplot(arr, vert=True, patch_artist=True, widths=0.5,
                    showmeans=True, meanline=True,
                    meanprops=dict(color='black', ls='--'))
    bp['boxes'][0].set_facecolor(c); bp['boxes'][0].set_alpha(0.7)
    ax.set_title(f'{name} 箱线图', fontsize=12)
    ax.set_ylabel(name)
    ax.grid(alpha=0.2)
    stats = (f'均值 {arr.mean():.3f}\n标准差 {arr.std():.3f}\n'
             f'最小 {arr.min():.3f}\n最大 {arr.max():.3f}')
    ax.text(1.02, 0.5, stats, transform=ax.transAxes, fontsize=9,
            va='center', bbox=dict(boxstyle='round,pad=0.3', facecolor='#f5f5f5'))
fig.suptitle(f'OOTDiffusion-HD 指标分布统计 (N={n})，FID={summary["FID"]:.2f}', fontsize=14, y=1.01)
fig.tight_layout()
fig.savefig(EVAL / 'metrics_dist.png', dpi=150, bbox_inches='tight')
plt.close(fig)
print('saved metrics_dist.png')


# ---------- 4. 汇总图 ----------
fig = plt.figure(figsize=(16, 9))
gs = fig.add_gridspec(2, 3, height_ratios=[1, 1.2])

# 上排左：折线
ax = fig.add_subplot(gs[0, :2])
ax.plot(x, ssim, '-o', color=C_SSIM, ms=3.5, lw=1.3, label='SSIM')
ax.plot(x, clip, '-s', color=C_CLIP, ms=3.5, lw=1.3, label='CLIP')
ax.plot(x, lpips * 2, '-^', color=C_LPIPS, ms=3.5, lw=1.3, label='LPIPS×2')
ax.axhline(ssim.mean(), color=C_SSIM, ls='--', lw=1, alpha=0.5)
ax.set_ylim(0, 1.0); ax.set_xlabel('样本序号'); ax.set_ylabel('指标值')
ax.set_title('逐样本指标走势（LPIPS 放大2倍以同轴显示）', fontsize=11)
ax.legend(fontsize=9); ax.grid(alpha=0.25)

# 上排右：汇总表
ax = fig.add_subplot(gs[0, 2])
ax.axis('off')
tbl_data = [
    ['指标', '均值', '标准差'],
    ['FID', f'{summary["FID"]:.3f}', '—'],
    ['SSIM', f'{ssim.mean():.4f}', f'{ssim.std():.4f}'],
    ['LPIPS', f'{lpips.mean():.4f}', f'{lpips.std():.4f}'],
    ['CLIP', f'{clip.mean():.4f}', f'{clip.std():.4f}'],
    ['N', f'{n}', '—'],
]
table = ax.table(cellText=tbl_data, loc='center', cellLoc='center')
table.auto_set_font_size(False); table.set_fontsize(11); table.scale(1, 1.6)
for i in range(len(tbl_data[0])):
    table[0, i].set_facecolor('#4a90d9'); table[0, i].set_text_props(color='white', fontweight='bold')
ax.set_title('评测汇总', fontsize=12, pad=12)

# 下排：散点相关性
data = [('SSIM vs LPIPS', ssim, lpips, C_SSIM),
        ('SSIM vs CLIP', ssim, clip, C_SSIM),
        ('LPIPS vs CLIP', lpips, clip, C_LPIPS)]
for j, (title, a, b, c) in enumerate(data):
    ax = fig.add_subplot(gs[1, j])
    ax.scatter(a, b, c=c, s=50, alpha=0.75, edgecolors='white', linewidths=0.5)
    m, bb = np.polyfit(a, b, 1)
    xs = np.linspace(a.min(), a.max(), 100)
    ax.plot(xs, m * xs + bb, 'gray', ls='--', lw=1.1, alpha=0.7)
    ax.set_xlabel(title.split(' vs ')[0]); ax.set_ylabel(title.split(' vs ')[1])
    annotate_corr(ax, a, b, 0.05, 0.92)
    ax.grid(alpha=0.25)
fig.suptitle(f'OOTDiffusion-HD 在 VITON-HD test 子集 (N={n}) 上的评测可视化',
             fontsize=15, fontweight='bold', y=0.995)
fig.tight_layout(rect=[0, 0, 1, 0.97])
fig.savefig(EVAL / 'metrics_overview.png', dpi=150)
plt.close(fig)
print('saved metrics_overview.png')
print('ALL PLOTS DONE ->', EVAL)
