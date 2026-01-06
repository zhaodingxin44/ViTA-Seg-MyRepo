import torch
import torch.nn as nn
import os
import numpy as np
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader
from model_dual_head_hybrid_fused import HybridFusedDualHeadAmodalViT as AmodalViT
from dataset import ViTASimDataset

def analyze_vitasim_weakness():
    # --- 1. 配置区域 ---
    # 路径已指向你确定的 epoch 68 模型
    CHECKPOINT_PATH = "/root/ViTA-Seg/best-models-dual-head-hybrid-fused/hybridfused_occ_0.25-lr_5e-06-bs_16-0103_0324/best_model_epoch_68.pth"
    OUTPUT_DIR = "./vitasim_weakness_analysis"
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # --- 2. 初始化模型 ---
    model = AmodalViT(
        img_size=224,
        patch_size=16,
        embed_dim=768,
        depth=12,
        num_heads=12
    ).to(device)
    
    print(f"📂 Loading weights from {CHECKPOINT_PATH}...")
    checkpoint = torch.load(CHECKPOINT_PATH, map_location=device)
    
    # --- 核心改进：前缀映射逻辑 (确保能正确读取权重) ---
    state_dict = checkpoint['model_state_dict']
    new_state_dict = {}
    for k, v in state_dict.items():
        # 如果权重中包含 base_model. 前缀，则将其移除
        name = k.replace('base_model.', '') 
        new_state_dict[name] = v
    
    # 使用 strict=False 加载，以防有微小层级差异
    model.load_state_dict(new_state_dict, strict=False)
    model.eval()

    # --- 3. 准备 ViTA-Sim 验证集 ---
    val_dataset = ViTASimDataset(
        root_dir="/root/ViTA-Seg/data/ViTA-SimData",
        annotation_file="/root/ViTA-Seg/data/ViTA-SimData/ViTASim_amodal_val2014_with_classes.json",
        split='val',
        target_size=(224, 224)
    )
    # 使用训练脚本建议的 collate_fn 更加稳妥，如果报错可改回默认
    val_loader = DataLoader(val_dataset, batch_size=1, shuffle=False)

    weak_cases = []
    print("🔍 Analyzing ViTA-Sim failure cases...")

    with torch.no_grad():
        for i, batch in enumerate(val_loader):
            images = batch['image'].to(device)
            visible_masks = batch['visible_mask'].to(device)
            gt_amodal = batch['amodal_mask'].to(device)
            
            # 模型预测
            outputs = model(images, visible_masks)
            pred_amodal = (outputs['amodal'] > 0.5).float()
            
            # 计算 IoU
            intersection = (pred_amodal * gt_amodal).sum()
            union = pred_amodal.sum() + gt_amodal.sum() - intersection
            iou = intersection / (union + 1e-6)

            # 计算遮挡率
            total_area = gt_amodal.sum()
            occ_area = total_area - visible_masks.sum()
            occ_rate = occ_area / (total_area + 1e-6)

            # 过滤逻辑：遮挡严重且效果差的
            if occ_rate > 0.5 and iou < 0.7 and total_area > 300:
                weak_cases.append({
                    'img': images[0].cpu(),
                    'visible': visible_masks[0].cpu(),
                    'gt': gt_amodal[0].cpu(),
                    'pred': pred_amodal[0].cpu(),
                    'iou': iou.item(),
                    'occ_rate': occ_rate.item(),
                    'idx': i
                })

    # --- 5. 可视化保存 ---
    weak_cases.sort(key=lambda x: x['iou'])
    
    print(f"💡 Found {len(weak_cases)} failure cases. Saving top 15...")
    for j, case in enumerate(weak_cases[:15]):
        fig, ax = plt.subplots(1, 4, figsize=(20, 5))
        
        # 反归一化
        img_np = case['img'].permute(1, 2, 0).numpy()
        img_np = img_np * np.array([0.229, 0.224, 0.225]) + np.array([0.485, 0.456, 0.406])
        img_np = np.clip(img_np, 0, 1)
        
        ax[0].imshow(img_np)
        ax[0].set_title(f"Orig (Occ: {case['occ_rate']:.2f})")
        
        ax[1].imshow(case['visible'][0], cmap='gray')
        ax[1].set_title("Visible Mask")
        
        ax[2].imshow(case['gt'][0], cmap='jet', alpha=0.5)
        ax[2].set_title("GT Amodal")
        
        ax[3].imshow(case['pred'][0], cmap='jet', alpha=0.5)
        ax[3].set_title(f"Pred IoU: {case['iou']:.3f}")
        
        plt.savefig(os.path.join(OUTPUT_DIR, f"vitasim_fail_{j:02d}_idx_{case['idx']}.png"))
        plt.close()

if __name__ == "__main__":
    analyze_vitasim_weakness()