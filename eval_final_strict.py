import torch
import numpy as np
import os
import glob
import cv2
import pandas as pd
from tqdm import tqdm
from torchvision import transforms
from PIL import Image
from segment_anything import sam_model_registry, SamPredictor

# 引入你的模型
from model_dual_head_hybrid_fused import HybridFusedDualHeadAmodalViT

# ================= 配置 =================
IMG_ROOT = "/root/ViTA-Seg/data/OSD-0.2-depth/image_color"
AMODAL_ROOT = "/root/ViTA-Seg/data/OSD_Amodal/amodal_annotation"
VISIBLE_ROOT = "/root/ViTA-Seg/data/OSD_Amodal/occlusion_annotation"

PATH_BASELINE = "/root/ViTA-Seg/best-models-dual-head-hybrid-fused/hybridfused_occ_0.25-lr_5e-06-bs_16-1231_1816/best_model_epoch_28VITAKINS.pth"
PATH_OURS = "/root/ViTA-Seg/best-models-dual-head-hybrid-fused/hybridfused_occ_0.25-lr_1e-05-bs_64-0116_2045/best_model_epoch_9OSDCIMKINS.pth"
PATH_SAM = "/root/workspace/sam_vit_h_4b8939.pth"

DEVICE = "cuda"
EVAL_SIZE = (224, 224) # 统一评测分辨率
# =======================================

def load_model(path, is_baseline=False):
    model = HybridFusedDualHeadAmodalViT(img_size=224, patch_size=16, in_channels=4, embed_dim=768, depth=12, num_heads=12, shared_channels=[512, 256], task_specific_channels=[128, 64]).to(DEVICE)
    ckpt = torch.load(path, map_location=DEVICE)
    state_dict = ckpt['model_state_dict'] if 'model_state_dict' in ckpt else ckpt
    model.load_state_dict(state_dict, strict=False)
    
    if is_baseline:
        def forward_bypass(self, image, visible_mask):
            x = torch.cat([image, visible_mask], dim=1)
            return self.decoder(self.encoder(x)[0])
        model.forward = list(map(lambda f: f.__get__(model, model.__class__), [forward_bypass]))[0]
    model.eval()
    return model

def get_box(mask):
    if mask.sum() == 0: return None
    y, x = np.where(mask > 0)
    return np.array([x.min(), y.min(), x.max(), y.max()])

def compute_metrics(pred_mask_224, gt_amodal_224, gt_visible_224):
    """
    所有输入都已经是 224x224 的 bool numpy array
    """
    # 计算 GT 的遮挡部分
    gt_occluded = np.logical_and(gt_amodal_224, np.logical_not(gt_visible_224))
    
    # 预测的遮挡部分
    pred_occluded = np.logical_and(pred_mask_224, np.logical_not(gt_visible_224))

    def iou(p, g):
        i = np.logical_and(p, g).sum()
        u = np.logical_or(p, g).sum()
        return 0.0 if u == 0 else i / u

    # 1. mIoU_A (Amodal 全图)
    iou_a = iou(pred_mask_224, gt_amodal_224)
    
    # 2. mIoU_V (Visible 可见部分)
    iou_v = iou(np.logical_and(pred_mask_224, gt_visible_224), gt_visible_224)

    # 3. mIoU_O (Occluded 遮挡部分)
    # 只有当 GT 里确实有遮挡像素（大于阈值）时才计算，否则视为无遮挡样本跳过
    if gt_occluded.sum() > 5: 
        iou_o = iou(pred_occluded, gt_occluded)
    else:
        iou_o = None

    return iou_a, iou_v, iou_o

def run_final_optimized():
    print("🚀 Starting Optimized Evaluation (224x224 Grid)...")
    
    model_base = load_model(PATH_BASELINE, is_baseline=True)
    model_ours = load_model(PATH_OURS, is_baseline=False)
    sam = sam_model_registry["vit_h"](checkpoint=PATH_SAM).to(DEVICE)
    sam_predictor = SamPredictor(sam)
    
    files = sorted(glob.glob(os.path.join(AMODAL_ROOT, "*.png")))
    
    results = {
        'SAM': {'a': [], 'v': [], 'o': []},
        'Baseline': {'a': [], 'v': [], 'o': []},
        'Ours': {'a': [], 'v': [], 'o': []}
    }
    
    transform = transforms.Compose([
        transforms.Resize(EVAL_SIZE), transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    for f in tqdm(files):
        fname = os.path.basename(f)
        img_name = fname.split("_")[0] + ".png" if "_" in fname else fname
        img_cv2 = cv2.imread(os.path.join(IMG_ROOT, img_name))
        img_cv2 = cv2.cvtColor(img_cv2, cv2.COLOR_BGR2RGB)
        
        # Load GT (Original Size)
        gt_amodal_orig = (cv2.imread(f, 0) > 0)
        vis_path = os.path.join(VISIBLE_ROOT, fname)
        if os.path.exists(vis_path):
            gt_visible_orig = (cv2.imread(vis_path, 0) > 0)
        else:
            gt_visible_orig = gt_amodal_orig.copy()

        # 🔥 Prepare GT at 224x224 (The Fair Ground)
        gt_amodal_224 = cv2.resize(gt_amodal_orig.astype('uint8'), EVAL_SIZE, interpolation=cv2.INTER_NEAREST).astype(bool)
        gt_visible_224 = cv2.resize(gt_visible_orig.astype('uint8'), EVAL_SIZE, interpolation=cv2.INTER_NEAREST).astype(bool)

        # Prepare Input Tensor
        img_pil = Image.fromarray(img_cv2).resize(EVAL_SIZE)
        img_tensor = transform(img_pil).unsqueeze(0).to(DEVICE)
        mask_input = torch.from_numpy(gt_visible_224.astype('float32')).unsqueeze(0).unsqueeze(0).to(DEVICE)

        # --- 1. SAM (Inference on Original -> Resize to 224) ---
        box_vis = get_box(gt_visible_orig) # 使用原图尺寸的 Box 保证 SAM 性能最大化
        if box_vis is not None:
            sam_predictor.set_image(img_cv2)
            m, _, _ = sam_predictor.predict(box=box_vis[None, :], multimask_output=False)
            sam_mask_orig = m[0]
            # Resize result to 224
            sam_mask_224 = cv2.resize(sam_mask_orig.astype('uint8'), EVAL_SIZE, interpolation=cv2.INTER_NEAREST).astype(bool)
        else:
            sam_mask_224 = np.zeros(EVAL_SIZE, dtype=bool)
            
        # --- 2. Baseline ---
        with torch.no_grad():
            p = torch.sigmoid(model_base(img_tensor, mask_input)['amodal'])
            base_mask_224 = (p[0,0] > 0.5).cpu().numpy().astype(bool)

        # --- 3. Ours ---
        with torch.no_grad():
            p = torch.sigmoid(model_ours(img_tensor, mask_input)['amodal'])
            ours_mask_224 = (p[0,0] > 0.5).cpu().numpy().astype(bool)

        # Record Metrics
        for name, pred in [('SAM', sam_mask_224), ('Baseline', base_mask_224), ('Ours', ours_mask_224)]:
            ma, mv, mo = compute_metrics(pred, gt_amodal_224, gt_visible_224)
            results[name]['a'].append(ma)
            results[name]['v'].append(mv)
            if mo is not None: results[name]['o'].append(mo)

    print("\n" + "="*75)
    print(f"{'Method':<10} | {'mIoU_A (Total)':<15} | {'mIoU_V (Visible)':<15} | {'mIoU_O (Occluded)':<15}")
    print("-" * 75)
    for name in ['SAM', 'Baseline', 'Ours']:
        mia = np.mean(results[name]['a']) * 100
        miv = np.mean(results[name]['v']) * 100
        if len(results[name]['o']) > 0:
            mio = np.mean(results[name]['o']) * 100
        else:
            mio = 0.0
        print(f"{name:<10} | {mia:.2f}%          | {miv:.2f}%          | {mio:.2f}%")
    print("="*75)
    print("Evaluated on 224x224 Grid to match model resolution.")

if __name__ == "__main__":
    run_final_optimized()