import matplotlib.pyplot as plt
import numpy as np

# ================= 全局样式设置 =================
SF = 2.1  # 【核心】缩放补偿因子 (Scale Factor)，用于抵消15英寸画布缩小到7英寸双栏时的字体缩小

plt.rcParams.update({
    'font.family': 'sans-serif',
    'font.sans-serif': ['Arial', 'Helvetica', 'DejaVu Sans'],
    'axes.labelsize': 10 * SF,   # 基础轴标签对应纸上的 10pt
    'axes.titlesize': 11 * SF,   # 基础标题对应纸上的 11pt
    'xtick.labelsize': 9 * SF,   # 刻度标签对应纸上的 9pt
    'ytick.labelsize': 9 * SF,
    'legend.fontsize': 10 * SF,  # 图例对应纸上的 10pt
    'axes.linewidth': 1.0 * (SF * 0.6), # 稍微加粗边框，防止缩小后变细
    'pdf.fonttype': 42,
})

def main():
    labels = ['Low (<30%)', 'Mid (30-60%)', 'High (>60%)']
    x = np.arange(len(labels))
    
    width = 0.11 
    # 高度从 5.5 增加到 6.5，给变大的图例和标题留出充足的空间
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6.5))

    colors = ['#D98C8C', '#E8C885', '#A3C9A3', '#99C2E5', '#B0A5D1']
    edge_colors = ['none'] * 5 
    
    method_names = ['C2F-Seg', 'ViTA-Seg', 'Ours (ViT w/o CIM)', 'Ours (ViT + CIM)', 'Ours (ResNet50)']
    offsets = [-2*width, -width, 0, width, 2*width]

    data_kins =  [
        [13.98, 21.84, 27.32],
        [31.07, 47.67, 44.50],
        [75.01, 83.64, 85.19], 
        [74.81, 83.62, 85.11],
        [78.23, 85.20, 86.20]
    ]

    data_osd = [
        [ 13.01, 24.44, 31.66],
        [58.96, 77.66, 75.71],
        [86.29, 90.99, 86.28],
        [90.15, 90.71, 86.31],
        [92.27, 93.78, 91.36]
    ]

    # ==================== 绘制柱状图与标签 ====================
    for i in range(5):
        bars1 = ax1.bar(x + offsets[i], data_kins[i], width,
                        label=method_names[i], color=colors[i],
                        edgecolor=edge_colors[i], linewidth=0.5,
                        zorder=3, alpha=0.95)
        
        bars2 = ax2.bar(x + offsets[i], data_osd[i], width,
                        label=method_names[i], color=colors[i],
                        edgecolor=edge_colors[i], linewidth=0.5,
                        zorder=3, alpha=0.95)

        for bar, val in zip(bars1, data_kins[i]):
            h = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2, h + 2.0,
                     f'{val:.2f}', ha='center', va='bottom',
                     fontsize=8.5 * SF, color='black', rotation=90) # 【字号放大】

        for bar, val in zip(bars2, data_osd[i]):
            h = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width() / 2, h + 2.0,
                     f'{val:.2f}', ha='center', va='bottom',
                     fontsize=8.5 * SF, color='black', rotation=90) # 【字号放大】

    # ==================== 细节修饰 ====================
    for ax, title in zip([ax1, ax2], ['KINS Dataset', 'OSD Dataset']):
        ax.set_facecolor('white') 
        ax.set_title(title, fontweight='bold', pad=15 * SF, color='black', fontsize=11 * SF) # 【字号放大】
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontweight='normal', fontsize=9.5 * SF) # 【字号放大】
        
        # Y轴上限拔高至125，给放大的柱状图文字留出更多空间，防止顶破边框
        ax.set_ylim(0, 125) 
        
        ax.grid(False) 
        for spine in ['top', 'right', 'left', 'bottom']:
            ax.spines[spine].set_visible(True)
            ax.spines[spine].set_color('black')
            ax.spines[spine].set_linewidth(0.8 * SF)
        
        ax.tick_params(colors='black', direction='in', length=4 * SF, width=0.8 * SF, labelsize=9.5 * SF) # 【刻度文字放大】

    # 【Y轴标签放大】
    ax1.set_ylabel(r'$mIoU_O$ (%)', fontweight='bold', color='black', fontsize=10.5 * SF, labelpad=10) 
    ax2.set_ylabel(r'$mIoU_O$ (%)', fontweight='bold', color='black', fontsize=10.5 * SF, labelpad=10) 

    handles, labels_leg = ax1.get_legend_handles_labels()
    # 【图例字体放大】
    legend = fig.legend(handles, labels_leg, loc='upper center',
                        bbox_to_anchor=(0.5, 1.08), ncol=5,
                        frameon=False, fontsize=10 * SF, 
                        columnspacing=1.5, handletextpad=0.5)

    fig.patch.set_facecolor('white')
    plt.tight_layout()
    
    # 导出
    plt.savefig('Final_CVPR_Occlusion_Bar_Scaled.pdf', dpi=300, bbox_inches='tight', transparent=False)
    print("✅ 完美缩放补偿的图表已生成：Final_CVPR_Occlusion_Bar_Scaled.pdf")

if __name__ == "__main__":
    main()