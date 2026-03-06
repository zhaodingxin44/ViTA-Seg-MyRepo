import matplotlib.pyplot as plt
import numpy as np
import matplotlib.patheffects as pe

# ================= 学术顶级期刊排版规范 =================
plt.rcParams.update({
    'font.family': 'serif',
    'font.serif': ['Times New Roman', 'DejaVu Serif'],
    'axes.labelsize': 14,
    'axes.titlesize': 15,
    'xtick.labelsize': 12,
    'ytick.labelsize': 12,
    'legend.fontsize': 11,
    'axes.linewidth': 1.2,
    'pdf.fonttype': 42, # 保证矢量图文字可编辑
    'ps.fonttype': 42
})

def main():
    methods = ['ViTA-Seg', 'Ours (ViT w/o CIM)', 'Ours (ViT+CIM)', 'Ours (ResNet50 w/o CIM)', 'Ours (ResNet50+CIM)']
    
    # ======= 数据修正 =======
    # UOAIS-Sim (Simulated) - X轴
    sim_miou = [83.70, 90.75, 90.75, 92.78, 93.00]  # ResNet50+CIM 暂填 93.00
    
    # OSD (Real) - Y轴
    real_miou = [75.71, 86.28, 86.89, 92.66, 92.00] # ResNet50+CIM 暂填 92.00
    
    # ======= 高级消融实验配色方案 (冷暖对比演进) =======
    markers = ['s', 'o', 'o', '^', '*']
    
    # 颜色策略：基线(灰蓝) -> ViT无模块(暗金) -> ViT有模块(亮橙) -> ResNet无模块(暗红) -> ResNet+CIM(正红，最醒目)
    colors = ['#5A728C', '#C49A52', '#E27D60', '#A65A5A', '#C9302C'] 
    edge_colors = ['#3B4E63', '#8F6E32', '#B35032', '#733737', '#801512'] 
    
    # 突出 SOTA 模型的大小
    sizes = [150, 150, 150, 150, 350] 
    
    fig, ax = plt.subplots(figsize=(7, 6.5))
    ax.set_facecolor('white')
    fig.patch.set_facecolor('white')
    
    # 扩大坐标轴范围，给文字留出足够的呼吸空间
    lim_min, lim_max = 72, 98
    
    # ================= 极简背景与 Y=X 泛化基准线 =================
    ax.grid(True, linestyle='--', linewidth=0.6, color='#E0E0E0', zorder=0)
    ax.plot([lim_min, lim_max], [lim_min, lim_max], linestyle='--', color='#95A5A6', linewidth=1.5, zorder=1)
    
    # 巧妙地在基准线旁边加上倾斜标注，替代大面积色块
    ax.text(80, 81.5, 'Perfect Generalization (Sim = Real)', fontsize=11, color='#7F8C8D', fontstyle='italic', rotation=45, va='bottom', ha='center')
    
    # 文字防穿透白边
    stroke = [pe.withStroke(linewidth=3, foreground='white')]
    
    for i in range(len(methods)):
        # ================= 绘制从对角线垂下的“掉点”指示线 =================
        # 用轻微的灰色虚线，不喧宾夺主
        ax.plot([sim_miou[i], sim_miou[i]], [sim_miou[i], real_miou[i]], 
                linestyle=':', color='#999999', linewidth=1.2, alpha=0.8, zorder=2)
                
        # ================= 画散点 =================
        ax.scatter(sim_miou[i], real_miou[i], marker=markers[i], s=sizes[i], 
                   color=colors[i], edgecolors=edge_colors[i], linewidth=1.2, zorder=4, label=methods[i])

    # ================= 精细化坐标偏移 (彻底解决遮挡问题) =================
    # 1. ViTA-Seg (点在左下，文字放正下方)
    ax.text(sim_miou[0], real_miou[0] - 1.2, methods[0], 
            fontsize=11, ha='center', va='top', color=edge_colors[0], path_effects=stroke, zorder=5)
            
    # 2. ViT w/o CIM (X与ViT+CIM重合，Y较低，文字放向 右下方)
    ax.text(sim_miou[1] + 0.6, real_miou[1] - 0.4, methods[1], 
            fontsize=11, ha='left', va='top', color=edge_colors[1], path_effects=stroke, zorder=5)
            
    # 3. ViT+CIM (X与上一个重合，Y较高，文字放向 左上方)
    ax.text(sim_miou[2] - 0.6, real_miou[2] + 0.4, methods[2], 
            fontsize=11, ha='right', va='bottom', color=edge_colors[2], path_effects=stroke, zorder=5)
            
    # 4. ResNet w/o CIM (文字放向 左上方)
    ax.text(sim_miou[3] - 0.6, real_miou[3] + 0.4, methods[3], 
            fontsize=11, ha='right', va='bottom', color=edge_colors[3], path_effects=stroke, zorder=5)
            
    # 5. ResNet+CIM (SOTA模型，文字放向 右下方，加粗标红)
    ax.text(sim_miou[4] + 0.8, real_miou[4] - 0.4, methods[4], 
            fontsize=12, fontweight='bold', ha='left', va='top', color=edge_colors[4], path_effects=stroke, zorder=5)

    # ================= 边框与标签规范 =================
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['left'].set_linewidth(1.2)
    ax.spines['bottom'].set_linewidth(1.2)
    
    ax.set_xlabel('Simulated Dataset ($mIoU_O$ on UOAIS-Sim) $\\rightarrow$', fontsize=13, fontweight='bold', labelpad=10)
    ax.set_ylabel('Real Dataset ($mIoU_O$ on OSD) $\\rightarrow$', fontsize=13, fontweight='bold', labelpad=10)
    
    ax.set_xlim(lim_min, lim_max)
    ax.set_ylim(lim_min, lim_max)
    ax.tick_params(direction='out', length=5, width=1.2, colors='black')

    # 图例清理 (放回右下角，避免遮挡数据区域)
    handles, labels = ax.get_legend_handles_labels()
    ax.legend(handles, labels, loc='lower right', frameon=True, edgecolor='black', framealpha=0.9, fontsize=11, borderpad=0.8)

    plt.tight_layout()
    save_path = 'Sim2Real_Gap_CVPR_Final.pdf'
    plt.savefig(save_path, dpi=600, bbox_inches='tight')
    plt.savefig('Sim2Real_Gap_CVPR_Final.png', dpi=600, bbox_inches='tight')
    print(f"✅ 高级版域间泛化图生成完毕！")

if __name__ == "__main__":
    main()