import torch
import numpy as np
import os
import glob
import cv2
import matplotlib.pyplot as plt
from segment_anything import sam_model_registry, SamPredictor
from model_dual_head_hybrid_fused import HybridFusedDualHeadAmodalViT

# ================= 配置 =================
IMG_ROOT = "/root/ViTA-Seg/data/OSD-0.2-depth/image_color"
AMODAL_ROOT = "/root/ViTA-Seg/data/OSD_Amodal/amodal_annotation"
VISIBLE_ROOT = "/root/ViTA-Seg/data/OSD_Amodal/occlusion_annotation"

PATH_OURS = "/root/ViTA-Seg/best-models-dual-head-hybrid-fused/hybridfused_occ_0.25-lr_1e-05-bs_64-0116_2045/best_model_epoch_9OSDCIMKINS.pth"
PATH_SAM = "/root/workspace/sam_vit_h_4b8939.pth"
DEVICE = "cuda"
# =======================================

def get_box(mask):
    if mask.sum() == 0: return None
    y, x = np.where(mask > 0)
    return np.array([x.min(), y.min(), x.max(), y.max()])

def run_debug_strict():
    print("🚀 Running Strict Comparison (Visible Box Prompt)...")
    
    # Load Models
    model = HybridFusedDualHeadAmodalViT(img_size=224, patch_size=16, in_channels=4, embed_dim=768, depth=12, num_heads=12, shared_channels=[512, 256], task_specific_channels=[128, 64]).to(DEVICE)
    model.load_state_dict(torch.load(PATH_OURS, map_location=DEVICE)['model_state_dict'], strict=False)
    model.eval()

    sam = sam_model_registry["vit_h"](checkpoint=PATH_SAM).to(DEVICE)
    sam_predictor = SamPredictor(sam)

    files = sorted(glob.glob(os.path.join(AMODAL_ROOT, "*.png")))
    # 还是看刚才那几张图
    indices = [0, 10, 50, 100, 200]
    
    plt.figure(figsize=(24, 15)) # 加宽一点
    
    for plot_idx, idx in enumerate(indices):
        if idx >= len(files): break
        f = files[idx]
        fname = os.path.basename(f)
        
        # Load Images
        img_name = fname.split("_")[0] + ".png" if "_" in fname else fname
        img = cv2.imread(os.path.join(IMG_ROOT, img_name))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        
        # Load Masks
        gt_amodal = (cv2.imread(f, 0) > 0)
        vis_path = os.path.join(VISIBLE_ROOT, fname)
        if os.path.exists(vis_path):
            gt_vis = (cv2.imread(vis_path, 0) > 0)
        else:
            gt_vis = gt_amodal.copy()
            
        gt_occ_calc = np.logical_and(gt_amodal, np.logical_not(gt_vis))

        # --- SAM Strategy Change ---
        # 关键修改：用 Visible Mask 算 Box，而不是 Amodal Mask
        box_vis = get_box(gt_vis)
        
        if box_vis is not None:
            sam_predictor.set_image(img)
            # 喂给 SAM 可见部分的框
            m, _, _ = sam_predictor.predict(box=box_vis[None, :], multimask_output=False)
            pred_sam = m[0]
        else:
            pred_sam = np.zeros_like(gt_amodal)

        # --- Ours Infer ---
        img_t = torch.from_numpy(img).permute(2, 0, 1).float()/255.0
        img_t = torch.nn.functional.interpolate(img_t.unsqueeze(0), size=(224, 224)).to(DEVICE)
        img_t = (img_t - torch.tensor([0.485, 0.456, 0.406]).view(1,3,1,1).to(DEVICE)) / torch.tensor([0.229, 0.224, 0.225]).view(1,3,1,1).to(DEVICE)
        
        mask_t = torch.from_numpy(gt_vis.astype('float32')).unsqueeze(0).unsqueeze(0)
        mask_t = torch.nn.functional.interpolate(mask_t, size=(224, 224)).to(DEVICE)
        
        with torch.no_grad():
            p = torch.sigmoid(model(img_t, mask_t)['amodal'])
            pred_ours = torch.nn.functional.interpolate(p, size=(img.shape[0], img.shape[1]), mode='nearest')[0,0].cpu().numpy() > 0.5

        # Plotting
        titles = ["GT Amodal", "SAM Input Box (Vis)", "SAM Pred", "Ours Pred"]
        
        # 画出 Box 来看清楚给了 SAM 什么
        img_with_box = img.copy()
        if box_vis is not None:
            cv2.rectangle(img_with_box, (box_vis[0], box_vis[1]), (box_vis[2], box_vis[3]), (0, 255, 0), 2)
            
        # 准备显示列表
        items = [gt_amodal, img_with_box, pred_sam, pred_ours]
        
        for i, item in enumerate(items):
            ax = plt.subplot(len(indices), 4, plot_idx * 4 + i + 1)
            
            if i == 1: # Box Image
                ax.imshow(item)
            else: # Masks
                ax.imshow(img)
                ax.imshow(item, alpha=0.6, cmap='jet' if i==0 else ('copper' if i==2 else 'winter'))
                
            if plot_idx == 0: ax.set_title(titles[i], fontsize=14)
            ax.axis('off')

    plt.tight_layout()
    plt.savefig("debug_masks_strict.png")
    print("✅ Strict comparison saved to debug_masks_strict.png.")

if __name__ == "__main__":
    run_debug_strict()