import matplotlib.pyplot as plt
import numpy as np

# =========================
# 数据
# =========================
methods = ['ViPC', 'CSDN', 'XMFNet', 'EGIINet', 'UPINet (Ours)']
cd_vals = [3.308, 2.570, 1.443, 1.211, 0.987]
fs_vals = [0.591, 0.695, 0.796, 0.836, 0.880]

ours_cd_color = '#ff7f0e'   # 橙色
ours_fs_color = '#1a9c2c'   # 绿色

colors_cd = ['#123b8a', '#1f77d0', '#0b9ea6', '#7b2cbf', ours_cd_color]
colors_fs = ['#123b8a', '#1f77d0', '#0b9ea6', '#7b2cbf', ours_fs_color]

plt.rcParams['font.family'] = 'DejaVu Sans'
plt.rcParams['axes.unicode_minus'] = False

# =========================
# 图：AB双子图
# =========================
fig, axes = plt.subplots(1, 2, figsize=(14, 7.2), dpi=300)

# ViPC 在上，UPINet 在下
y = np.arange(len(methods))[::-1]

# =========================
# (a) CD
# =========================
ax = axes[0]

# 半透明柱状条
ax.barh(
    y, cd_vals,
    color=colors_cd,
    alpha=0.18,
    edgecolor=colors_cd,
    linewidth=1.8,
    height=0.50,
    zorder=1
)

# 灰色折线
ax.plot(cd_vals, y, color='gray', linewidth=1.6, alpha=0.7, zorder=2)

# 空心圆点
for xi, yi, c in zip(cd_vals, y, colors_cd):
    ax.scatter(xi, yi, s=260, facecolors='white', edgecolors=c, linewidths=2.3, zorder=3)

# 数值标注
for xi, yi, c in zip(cd_vals, y, colors_cd):
    ax.text(xi + 0.10, yi, f'{xi:.3f}', va='center', ha='left',
            fontsize=15, color=c, fontweight='bold')

# y 轴方法名
ax.set_yticks(y)
ax.set_yticklabels(methods, fontsize=18, fontweight='bold')
for tick, c in zip(ax.get_yticklabels(), colors_cd):
    tick.set_color(c)

# x 轴
ax.set_xlim(0, 4.0)
ax.set_xticks(np.arange(0, 4.1, 1.0))
ax.tick_params(axis='x', labelsize=16, width=1.4, length=7)
ax.tick_params(axis='y', width=0)

# 网格
ax.grid(axis='x', linestyle='--', alpha=0.28, linewidth=1)
ax.grid(axis='y', linestyle=':', alpha=0.15)

# 只保留 (a)
ax.text(-0.10, 1.04, '(a)', transform=ax.transAxes,
        fontsize=22, fontweight='bold', color='black',
        ha='left', va='bottom')

# 副标题
ax.text(0.50, 1.005, 'Lower is better',
        transform=ax.transAxes,
        fontsize=16, color='dimgray',
        ha='center', va='bottom')

# 只保留下面的 xlabel，并加箭头
ax.set_xlabel(r'CD ($\times 10^3$) $\downarrow$',
              fontsize=22, color=ours_cd_color,
              fontweight='bold', labelpad=10)

for spine in ['top', 'right']:
    ax.spines[spine].set_visible(False)
ax.spines['left'].set_linewidth(1.6)
ax.spines['bottom'].set_linewidth(1.6)

# =========================
# (b) F-score
# =========================
ax = axes[1]

# 半透明柱状条
ax.barh(
    y, fs_vals,
    color=colors_fs,
    alpha=0.18,
    edgecolor=colors_fs,
    linewidth=1.8,
    height=0.50,
    zorder=1
)

# 灰色折线
ax.plot(fs_vals, y, color='gray', linewidth=1.6, alpha=0.7, zorder=2)

# 空心圆点
for xi, yi, c in zip(fs_vals, y, colors_fs):
    ax.scatter(xi, yi, s=260, facecolors='white', edgecolors=c, linewidths=2.3, zorder=3)

# 数值标注
for xi, yi, c in zip(fs_vals, y, colors_fs):
    ax.text(xi + 0.02, yi, f'{xi:.3f}', va='center', ha='left',
            fontsize=15, color=c, fontweight='bold')

# y 轴方法名
ax.set_yticks(y)
ax.set_yticklabels(methods, fontsize=18, fontweight='bold')
for tick, c in zip(ax.get_yticklabels(), colors_fs):
    tick.set_color(c)

# x 轴
ax.set_xlim(0.38, 1.02)
ax.set_xticks(np.arange(0.4, 1.01, 0.1))
ax.tick_params(axis='x', labelsize=16, width=1.4, length=7)
ax.tick_params(axis='y', width=0)

# 网格
ax.grid(axis='x', linestyle='--', alpha=0.28, linewidth=1)
ax.grid(axis='y', linestyle=':', alpha=0.15)

# 只保留 (b)
ax.text(-0.10, 1.04, '(b)', transform=ax.transAxes,
        fontsize=22, fontweight='bold', color='black',
        ha='left', va='bottom')

# 副标题
ax.text(0.50, 1.005, 'Higher is better',
        transform=ax.transAxes,
        fontsize=16, color='dimgray',
        ha='center', va='bottom')

# 只保留下面的 xlabel，并加箭头
ax.set_xlabel(r'F-score @ 0.001 $\uparrow$',
              fontsize=22, color=ours_fs_color,
              fontweight='bold', labelpad=10)

for spine in ['top', 'right']:
    ax.spines[spine].set_visible(False)
ax.spines['left'].set_linewidth(1.6)
ax.spines['bottom'].set_linewidth(1.6)

# =========================
# 布局
# =========================
plt.subplots_adjust(
    left=0.09,
    right=0.98,
    bottom=0.12,
    top=0.82,
    wspace=0.38
)

plt.savefig('fig1_ab_no_top_titles.pdf', dpi=600, bbox_inches='tight')
plt.savefig('fig1_ab_no_top_titles.png', dpi=600, bbox_inches='tight')
plt.show()


# =========================
# 3. 图2：联合散点图
# =========================
fig, ax = plt.subplots(figsize=(12, 8), dpi=300)

# 非 ours 方法
for m, cd, fs in zip(methods[:-1], cd_vals[:-1], fs_vals[:-1]):
    ax.scatter(cd, fs, s=250, color='#5a6f8f', edgecolor='white',
               linewidth=1.5, zorder=3)
    ax.text(cd + 0.08, fs + 0.007, m, fontsize=16, fontweight='bold', color='black')
    ax.text(cd + 0.08, fs - 0.004, f'({cd:.3f}, {fs:.3f})',
            fontsize=14, color='black')

# ours
ax.scatter(cd_vals[-1], fs_vals[-1], s=1100, marker='*',
           color='#ff7f0e', edgecolor='#ff7f0e', zorder=4)
ax.text(cd_vals[-1] + 0.10, fs_vals[-1] + 0.009, 'UPINet (Ours)',
        fontsize=18, fontweight='bold', color='#ff7f0e')
ax.text(cd_vals[-1] + 0.10, fs_vals[-1] - 0.006,
        f'({cd_vals[-1]:.3f}, {fs_vals[-1]:.3f})',
        fontsize=16, color='#ff7f0e')

# 参考虚线
ax.axvline(x=1.0, linestyle='--', color='gray', alpha=0.45)
ax.axhline(y=0.80, linestyle='--', color='gray', alpha=0.45)

# Better 方向箭头
ax.annotate(
    '',
    xy=(0.56, 0.938), xytext=(0.80, 0.90),
    arrowprops=dict(facecolor='gray', edgecolor='gray',
                    width=2.2, headwidth=18, headlength=18, alpha=0.9)
)
ax.text(0.72, 0.923, 'Better', fontsize=16, fontstyle='italic',
        color='dimgray', fontweight='bold')

ax.set_title('Joint Comparison of CD and F-score',
             fontsize=26, fontweight='bold', pad=18)

ax.set_xlabel(r'CD ($\times 10^3$) $\downarrow$', fontsize=22)
ax.set_ylabel(r'F-score @ 0.001 $\uparrow$', fontsize=22)

ax.set_xlim(0.5, 3.5)
ax.set_ylim(0.55, 0.95)

ax.set_xticks(np.arange(0.5, 3.6, 0.5))
ax.set_yticks(np.arange(0.55, 0.96, 0.05))
ax.tick_params(axis='both', labelsize=16, width=1.5, length=6)

for spine in ax.spines.values():
    spine.set_linewidth(1.6)

plt.tight_layout()
plt.savefig('fig2_joint_scatter.pdf', dpi=600, bbox_inches='tight')
plt.savefig('fig2_joint_scatter.png', dpi=600, bbox_inches='tight')
plt.show()