"""
Challenge Script: Testing on ViTA-SimData (Zero-Shot)
"""
import os
import torch
import numpy as np
import argparse
from torch.utils.data import DataLoader
from tqdm import tqdm
from prettytable import PrettyTable

# Import Dataset and Model
from dataset import ViTASimDataset
from model_dual_head_hybrid_fused import HybridFusedDualHeadAmodalViT

# ================= CONFIGURATION =================
# ✅ 自动填入你刚刚找到的路径
DATA_ROOT = "/root/ViTA-Seg/data"
ANNOTATION_FILE = "/root/ViTA-Seg/data/ViTASimData/ViTASim_amodal_val2014_with_classes.json"
# =================================================

def compute_iou(pred, target):
    pred = (pred > 0.5).float()
    target = (target > 0.5).float()
    intersection = (pred * target).sum()
    union = pred.sum() + target.sum() - intersection
    if union == 0: return 1.0
    return (intersection / union).item()

def evaluate(model_path):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"🚀 Challenge Device: {device}")
    
    # 1. Load Model
    print(f"📦 Loading Your Champion Model: {model_path}")
    model = HybridFusedDualHeadAmodalViT(
        img_size=224, patch_size=16, in_channels=4, embed_dim=768,
        depth=12, num_heads=12, shared_channels=[512, 256],
        task_specific_channels=[128, 64]
    ).to(device)
    
    checkpoint = torch.load(model_path, map_location=device)
    state_dict = checkpoint['model_state_dict'] if 'model_state_dict' in checkpoint else checkpoint
    model.load_state_dict(state_dict, strict=False)
    model.eval()
    
    # 2. Load Dataset
    print("📂 Loading ViTA-SimData...")
    try:
        # split='val' or 'test' depending on your json naming
        dataset = ViTASimDataset(
            root_dir=DATA_ROOT, 
            annotation_file=ANNOTATION_FILE, 
            split='val' 
        )
        dataloader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=4)
    except Exception as e:
        print(f"❌ Dataset Init Error: {e}")
        print("💡 Hint: Check if ANNOTATION_FILE path is correct!")
        return

    amodal_ious = []
    
    print(f"⚔️  Starting Challenge on {len(dataset)} samples...")
    with torch.no_grad():
        for batch in tqdm(dataloader):
            img = batch['image'].to(device)
            vis_mask_input = batch['visible_mask'].to(device)
            amo_mask_gt = batch['amodal_mask'].to(device)
            
            # Forward Pass
            preds = model(img, vis_mask_input)
            
            pred_amodal = torch.sigmoid(preds['amodal'])
            
            # Calculate IoU
            iou = compute_iou(pred_amodal, amo_mask_gt)
            amodal_ious.append(iou)

    # 3. Report
    mean_iou = np.mean(amodal_ious)
    
    table = PrettyTable()
    table.field_names = ["Metric", "Your Score (Zero-Shot)", "Original Paper (In-Domain)"]
    table.add_row(["Amodal mIoU", f"{mean_iou:.4f}", "0.9109 (Ref)"])
    
    print("\n" + "="*50)
    print("🏆 ViTA-SimData Challenge Results 🏆")
    print("="*50)
    print(table)
    print("="*50)
    
    if mean_iou > 0.85:
        print("🌟 GODLIKE! You almost matched the supervised baseline!")
    elif mean_iou > 0.75:
        print("✅ Excellent! Very strong generalization capability.")
    elif mean_iou > 0.60:
        print("⚠️ Decent. The SGRF gate might be suppressing some valid synthetic textures.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    # 默认使用你目前最好的模型
    parser.add_argument('--model', type=str, 
                        default="/root/ViTA-Seg/best-models-dual-head-hybrid-fused/hybridfused_occ_0.25-lr_1e-05-bs_64-0112_1450/best_model_epoch_1.pth",
                        help='Path to your best model')
    args = parser.parse_args()
    
    if not os.path.exists(ANNOTATION_FILE):
        print(f"⚠️  WARNING: Annotation file not found at {ANNOTATION_FILE}")
    else:
        evaluate(args.model)