import torch
import os
import numpy as np
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader
from model_dual_head_hybrid_fused import HybridFusedDualHeadAmodalViT as AmodalViT
from dataset import ViTASimDataset

def run_comparison():
    # --- 1. 配置：指向 KINS 的模型权重 ---
    KINS_CHECKPOINT = "/root/ViTA-Seg/best-models-dual-head-hybrid-fused/hybridfused_occ_0.25-lr_5e-06-bs_16-1231_1816/best_model_epoch_28.pth"
    OUTPUT_DIR = "./kins_model_on_vitasim_results"
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # --- 2. 初始化模型 ---
    model = AmodalViT(img_size=224, patch_size=16, embed_dim=768, depth=12, num_heads=12).to(device)
    
    print(f"📂 Loading KINS-only weights from {KINS_CHECKPOINT}...")
    checkpoint = torch.load(KINS_CHECKPOINT, map_location=device)
    state_dict = checkpoint['model_state_dict']
    
    # 移除前缀逻辑（与你之前的训练保持一致）
    new_state_dict = {k.replace('base_model.', ''): v for k, v in state_dict.items()}
    model.load_state_dict(new_state_dict, strict=False)
    model.eval()

    # --- 3. 加载 ViTA-Sim 验证集 ---
    # 我们要看它在 ViTA-Sim 上的泛化表现
    val_dataset = ViTASimDataset(
        root_dir="/root/ViTA-Seg/data/ViTA-SimData",
        annotation_file="/root/ViTA-Seg/data/ViTA-SimData/ViTASim_amodal_val2014_with_classes.json",
        split='val',
        target_size=(224, 224)
    )
    val_loader = DataLoader(val_dataset, batch_size=1, shuffle=False)

    print("🔍 Testing KINS model on ViTA-SimData...")
    results = []

    with torch.no_grad():
        for i, batch in enumerate(val_loader):
            images = batch['image'].to(device)
            visible_masks = batch['visible_mask'].to(device)
            gt_amodal = batch['amodal_mask'].to(device)
            
            outputs = model(images, visible_masks)
            pred_amodal = (outputs['amodal'] > 0.5).float()
            
            # 计算 IoU
            intersection = (pred_amodal * gt_amodal).sum()
            union = pred_amodal.sum() + gt_amodal.sum() - intersection
            iou = intersection / (union + 1e-6)
            
            # 记录结果
            results.append({
                'iou': iou.item(),
                'img': images[0].cpu(),
                'visible': visible_masks[0].cpu(),
                'gt': gt_amodal[0].cpu(),
                'pred': pred_amodal[0].cpu(),
                'idx': i
            })

    # --- 4. 可视化那 15 个特定的失败案例 ---
    # 我们可以根据 IoU 排序，看看 KINS 模型最不擅长哪些
    results.sort(key=lambda x: x['iou'])
    
    print(f"📊 KINS Model Mean IoU on ViTA-Sim: {np.mean([r['iou'] for r in results]):.4f}")
    
    for j, case in enumerate(results[:15]):
        fig, ax = plt.subplots(1, 4, figsize=(20, 5))
        img_np = case['img'].permute(1, 2, 0).numpy()
        img_np = img_np * np.array([0.229, 0.224, 0.225]) + np.array([0.485, 0.456, 0.406])
        img_np = np.clip(img_np, 0, 1)
        
        ax[0].imshow(img_np)
        ax[0].set_title("Original Image")
        ax[1].imshow(case['visible'][0], cmap='gray')
        ax[1].set_title("Visible Mask")
        ax[2].imshow(case['gt'][0], cmap='jet', alpha=0.5)
        ax[2].set_title("GT Amodal")
        ax[3].imshow(case['pred'][0], cmap='jet', alpha=0.5)
        ax[3].set_title(f"KINS Pred (IoU: {case['iou']:.3f})")
        
        plt.savefig(os.path.join(OUTPUT_DIR, f"kins_on_vitasim_{j:02d}.png"))
        plt.close()

if __name__ == "__main__":
    run_comparison()