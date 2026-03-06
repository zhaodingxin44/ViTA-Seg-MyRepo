import matplotlib.pyplot as plt
import numpy as np
import matplotlib.patheffects as pe

# 启用顶级期刊的极简学术字体与线宽
# ================= 全局样式设置 =================
SF = 2.4  # 【核心】单栏图缩放补偿因子 (Scale Factor)
# 目标：正文 10pt，轴标签 10pt，刻度 9pt
plt.rcParams.update({
    'font.family': 'serif',
    'font.serif': ['Times New Roman', 'DejaVu Serif'],
    'axes.labelsize': 10 * SF,   # 相当于纸上的 10pt
    'axes.titlesize': 11 * SF,   # 相当于纸上的 11pt
    'xtick.labelsize': 9 * SF,   # 相当于纸上的 9pt
    'ytick.labelsize': 9 * SF,
    'legend.fontsize': 9 * SF,
    'axes.linewidth': 1.0 * (SF * 0.6), # 边框线也需要相应加粗，否则缩小后看不清
    'pdf.fonttype': 42
})

def main():
    # 数据提取
    methods = ['C2F-Seg', 'ViTA-Seg', 'Ours (ViT w/o CIM)', 'Ours (ViT+CIM)', 'Ours (ResNet50)']
    t_inf = [65.2, 22.8, 4.85, 5.16, 4.86]
    miou_o = [22.58, 75.71, 86.28, 86.89, 92.66]

    markers = ['^', 's', 'o', 'o', '*']
    # 柔和学术配色：参照参考图暖色系+冷色系搭配
    colors = ['#E8946A', '#7CB67A', '#9B8EC5', '#4A7EBB', '#C94444']
    edge_colors = ['#C06A3C', '#4E8A4C', '#6D5F9A', '#2C4A6E', '#8B1A1A']
    sizes = [180, 180, 180, 180, 400]

    fig, ax = plt.subplots(figsize=(8, 5.5))

    # 浅色背景填充
    ax.set_facecolor('#F7F9FB')
    fig.patch.set_facecolor('white')

    # 理想区域的柔和渐变阴影（左上角 = 快且准）
    x_fill = np.linspace(0, 75, 200)
    y_curve = 78 + 18 * np.exp(-0.06 * x_fill)
    ax.fill_between(x_fill, y_curve, 105, alpha=0.06, color='#4A7EBB', zorder=0)

    # 网格
    ax.grid(True, linestyle='--', linewidth=0.4, color='#D0D0D0', alpha=0.8, zorder=0)

    # 帕累托改进轨迹箭头
    ax.annotate('', xy=(t_inf[3], miou_o[3]), xytext=(t_inf[2], miou_o[2]),
                arrowprops=dict(arrowstyle='->', color='#2E5A88', lw=1.5,
                                linestyle='--', alpha=0.5),
                zorder=2)

    # 绘制散点
    for i in range(len(methods)):
        ax.scatter(t_inf[i], miou_o[i], marker=markers[i], s=sizes[i],
                   color=colors[i], edgecolors=edge_colors[i], linewidth=1.4,
                   zorder=4, label=methods[i], alpha=0.92)

    # 文字白色描边增强可读性（防止网格线穿透文字）
    stroke = [pe.withStroke(linewidth=3, foreground='white')]

    # ================= 🚀 核心修复：重新计算所有的文字偏移 =================
    # C2F-Seg (放在点正下方，防止左右出界)
    ax.text(t_inf[0], miou_o[0] - 3.0, methods[0],
            fontsize=11, ha='center', va='top', color=edge_colors[0], fontstyle='italic',
            path_effects=stroke, zorder=5)
            
    # ViTA-Seg (放在点正下方)
    ax.text(t_inf[1], miou_o[1] - 3.0, methods[1],
            fontsize=11, ha='center', va='top', color=edge_colors[1], fontstyle='italic',
            path_effects=stroke, zorder=5)
            
    # Ours (ViT w/o CIM) - 避开箭头，放置于右下方
    ax.text(t_inf[2] + 1.2, miou_o[2] - 1.5, methods[2],
            fontsize=11, ha='left', va='top', color=edge_colors[2],
            path_effects=stroke, zorder=5)
            
    # Ours (ViT+CIM) - 避开 ResNet 和箭头，放置于右上方
    ax.text(t_inf[3] + 1.2, miou_o[3] + 1.2, methods[3],
            fontsize=11, ha='left', va='bottom', color=edge_colors[3],
            path_effects=stroke, zorder=5)
            
    # Ours (ResNet50) - 终极 SOTA，放置于正右方
    ax.text(t_inf[4] + 2.0, miou_o[4], methods[4],
            fontsize=12, fontweight='bold', ha='left', va='center',
            color=edge_colors[4],
            path_effects=stroke, zorder=5)

    # ====================================================================

    # 轴线美化
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['left'].set_color('#555555')
    ax.spines['bottom'].set_color('#555555')
    ax.spines['left'].set_linewidth(1.2)
    ax.spines['bottom'].set_linewidth(1.2)

    # 刻度朝内
    ax.tick_params(axis='both', direction='in', length=4, width=1.0, colors='#555555')

    ax.set_xlabel('Inference Time (ms)', fontsize=13, fontweight='bold', color='#333333', labelpad=8)
    ax.set_ylabel(r'Occlusion Reasoning ($mIoU_O$ %)', fontsize=13, fontweight='bold', color='#333333', labelpad=8)
    ax.set_title('Accuracy-Efficiency Trade-off on OSD', fontsize=15, fontweight='bold', pad=15, color='#222222')

    ax.set_xlim(0, 75)
    ax.set_ylim(10, 105)

    # "Ideal Region" 标注向右移动至 X=20，为左侧模型名字留出空间
    ax.annotate(r'$\leftarrow$ Ideal Region',
                xy=(20, 100), fontsize=10.5, fontstyle='italic',
                color='#4A7EBB', alpha=0.55, ha='left', va='center')

    handles, labels_leg = ax.get_legend_handles_labels()

    # 图例
    legend = ax.legend(handles, labels_leg, loc='lower left',
                       frameon=True, fancybox=True, framealpha=0.92,
                       edgecolor='#CCCCCC', fontsize=10.5,
                       borderpad=0.8, handletextpad=0.6, labelspacing=0.7)
    legend.get_frame().set_linewidth(0.8)

    plt.tight_layout()
    save_path = 'Pareto_Scatter_Beautified_Fixed.pdf'
    plt.savefig(save_path, dpi=600, bbox_inches='tight', transparent=False)
    print(f"✅ 图例和文字遮挡问题已彻底修复，文件保存在: {save_path}")

if __name__ == "__main__":
    main()