import torch
import numpy as np
import os
import cv2
import sys
import glob
from torch.utils.data import DataLoader

# 引入必要的模型类 (请确保你的模型文件在 PYTHONPATH 下)
try:
    from dataset import OSDDataset
    from model_dual_head_hybrid_fused import HybridFusedDualHeadAmodalViT
    from model_cnn_baseline import CNNAmodalBaseline
except ImportError:
    print("❌ Error: Run inside /root/ViTA-Seg/ or check your PYTHONPATH")
    sys.exit(1)

# ================= 🔧 1. 核心配置 =================
VITA_SEG_ROOT = "/root/ViTA-Seg"
if VITA_SEG_ROOT not in sys.path:
    sys.path.append(VITA_SEG_ROOT)

# 权重路径配置 (直接沿用你之前的最佳模型路径)
PATH_BASELINE = "/root/ViTA-Seg/best-models-dual-head-hybrid-fused/hybridfused_occ_0.25-lr_2e-05-bs_64-0217_1858/best_model_epoch_43.pth"
PATH_VITA     = "/root/ViTA-Seg/best-models-dual-head-hybrid-fused/hybridfused_occ_0.25-lr_5e-06-bs_64-0109_1349/best_model_epoch_93VITAUOAIS.pth"
PATH_CIM      = "/root/ViTA-Seg/best-models-dual-head-hybrid-fused/hybridfused_occ_0.25-lr_2e-05-bs_64-0205_1706/checkpoint_epoch_58best.pth"

# 数据集路径
OSD_IMG = "/root/ViTA-Seg/data/OSD-0.2-depth/image_color"
OSD_ANN = "/root/ViTA-Seg/data/OSD_Amodal/amodal_annotation"

OUTPUT_DIR = "paper_vis_comparison_1x5"  # 专属输出文件夹
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
HQ_SIZE = (448, 448)  # 输出高分辨率图片，保证论文里的清晰度

# ================= 🎨 2. 绘图引擎 =================
C_BLUE_VIS   = (255, 0, 0)      # GT Visible (蓝色)
C_PINK_AMO   = (255, 0, 255)    # GT Amodal
C_GREEN_PRED = (0, 255, 0)      # Pred Amodal (绿色轮廓)
C_RED_OCC    = (0, 0, 255)      # Pred Occluded (红色填充)

def get_hq_canvas(img_small):
    return cv2.resize(img_small, HQ_SIZE, interpolation=cv2.INTER_LINEAR)

def draw_mask_on_canvas(canvas, mask_small, color, thickness=2, fill_alpha=0.0):
    if mask_small is None or mask_small.sum() == 0: 
        return canvas
    
    H, W = canvas.shape[:2]
    mask_hq = cv2.resize(mask_small.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST)
    contours, _ = cv2.findContours(mask_hq, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    if fill_alpha > 0:
        overlay = canvas.copy()
        cv2.drawContours(overlay, contours, -1, color, -1)
        cv2.addWeighted(overlay, fill_alpha, canvas, 1 - fill_alpha, 0, canvas)
        
    cv2.drawContours(canvas, contours, -1, color, thickness, lineType=cv2.LINE_AA)
    return canvas

def add_title(img, text):
    """为单张图片添加学术风格的顶部标题"""
    canvas = np.ones((50, img.shape[1], 3), dtype=np.uint8) * 255
    font = cv2.FONT_HERSHEY_SIMPLEX
    (tw, th), _ = cv2.getTextSize(text, font, 1.0, 2)
    cv2.putText(canvas, text, ((img.shape[1]-tw)//2, 35), font, 1.0, (0,0,0), 2, cv2.LINE_AA)
    return np.vstack([canvas, img])

# ================= 🧠 3. 模型加载器 =================
def load_cnn_model(ckpt_path, name):
    print(f"⏳ Loading {name}...")
    if not os.path.exists(ckpt_path):
        print(f"⚠️ Checkpoint not found: {ckpt_path}")
        return None
    # 初始化你的 Baseline
    model = CNNAmodalBaseline(backbone='resnet50', use_cim=False, img_size=224, num_classes=1, embed_dim=768).to(DEVICE)
    try:
        ckpt = torch.load(ckpt_path, map_location=DEVICE)
        state_dict = ckpt['model_state_dict'] if 'model_state_dict' in ckpt else ckpt
        model.load_state_dict(state_dict, strict=False)
        model.eval()
        return model
    except Exception as e:
        print(f"⚠️ Failed to load {name}: {e}")
        return None

def load_vita_model(ckpt_path, name):
    print(f"⏳ Loading {name}...")
    if not os.path.exists(ckpt_path):
        return None
    # 初始化你的 Dual Head 模型
    model = HybridFusedDualHeadAmodalViT(
        img_size=224, patch_size=16, in_channels=4, embed_dim=768, 
        depth=12, num_heads=12, shared_channels=[512, 256], 
        task_specific_channels=[128, 64]
    ).to(DEVICE)
    try:
        ckpt = torch.load(ckpt_path, map_location=DEVICE)
        state_dict = ckpt['model_state_dict'] if 'model_state_dict' in ckpt else ckpt
        model.load_state_dict(state_dict, strict=False)
        model.eval()
        return model
    except Exception as e:
        print(f"⚠️ Failed to load {name}: {e}")
        return None

# ================= 🚀 4. 主控程序 =================
def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    # 加载模型
    model_baseline = load_cnn_model(PATH_BASELINE, "ResNet50 Baseline")
    model_vita     = load_vita_model(PATH_VITA, "ViTA-Seg")
    model_cim      = load_vita_model(PATH_CIM, "Ours (ResAmodal)") # CIM 模型
    
    # 加载数据集
    ds = OSDDataset(OSD_IMG, OSD_ANN, split='test')
    loader = DataLoader(ds, batch_size=1, shuffle=True, num_workers=0)
    
    print("🎨 Generating 1x5 Visualizations for Paper Figure...")
    
    count = 0
    max_samples = 15 # 设置你想筛看的数量
    
    for i, batch in enumerate(loader):
        if count >= max_samples: break
        
        img_tensor = batch['image'].to(DEVICE)
        vis_mask   = batch['visible_mask'].to(DEVICE)
        
        gt_am_t = batch['amodal_mask'][0,0].cpu().numpy() > 0.5
        gt_vis_t = batch['visible_mask'][0,0].cpu().numpy() > 0.5
        
        # 筛选：寻找中/重度遮挡案例
        occ_area = (gt_am_t & (~gt_vis_t)).sum()
        occ_rate = occ_area / (gt_am_t.sum() + 1e-6)
        if occ_rate < 0.15: continue # 遮挡小于15%的直接跳过，不够震撼
        
        # 反归一化图片为 RGB (BGR for CV2)
        img_np = img_tensor[0].permute(1, 2, 0).cpu().numpy()
        img_np = (img_np * np.array([0.229, 0.224, 0.225]) + np.array([0.485, 0.456, 0.406])) * 255.0
        img_bgr = cv2.cvtColor(np.clip(img_np, 0, 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
        
        # ================= 推理引擎 =================
        def run_inference(model):
            mask = np.zeros_like(gt_am_t, dtype=float)
            if model is None: return mask
            with torch.no_grad():
                out = model(img_tensor, vis_mask)
                mask = torch.sigmoid(out['amodal'])[0,0].cpu().numpy() > 0.5
            return mask

        baseline_mask = run_inference(model_baseline)
        vita_mask     = run_inference(model_vita)
        resamodal_mask= run_inference(model_cim)
        
        # ================= 专供学弟的 1x5 绘图排版 =================
        def make_pred_view(pred_mask):
            v = get_hq_canvas(img_bgr)
            # 绿色线框勾画出预测的整体 Amodal 轮廓
            v = draw_mask_on_canvas(v, pred_mask, C_GREEN_PRED, 2, 0.0) 
            # 红色实心填充模型预测出的 [遮挡部分] (Pred - GT Visible)
            occ_part = pred_mask & (~gt_vis_t)
            v = draw_mask_on_canvas(v, occ_part, C_RED_OCC, -1, 0.55) 
            return v

        # 1. Input (画出可见部分的蓝色边框)
        view_input = get_hq_canvas(img_bgr)
        view_input = draw_mask_on_canvas(view_input, gt_vis_t, C_BLUE_VIS, 2)
        
        # 2. 模型预测列
        view_baseline  = make_pred_view(baseline_mask)
        view_vita      = make_pred_view(vita_mask)
        view_resamodal = make_pred_view(resamodal_mask)
        
        # 3. Ground Truth
        view_gt = get_hq_canvas(img_bgr)
        view_gt = draw_mask_on_canvas(view_gt, gt_am_t, C_GREEN_PRED, 2, 0.0)
        occ_part_gt = gt_am_t & (~gt_vis_t)
        view_gt = draw_mask_on_canvas(view_gt, occ_part_gt, C_RED_OCC, -1, 0.55)

        # 加标题
        view_input     = add_title(view_input, "Input (Visible)")
        view_baseline  = add_title(view_baseline, "Baseline (CNN)")
        view_vita      = add_title(view_vita, "ViTA-Seg")
        view_resamodal = add_title(view_resamodal, "ResAmodal (Ours)")
        view_gt        = add_title(view_gt, "Ground Truth")

        # 横向拼图 (中间加 5 像素的白边间距)
        pad = np.ones((view_input.shape[0], 5, 3), dtype=np.uint8) * 255
        row = np.hstack([
            view_input, pad, 
            view_baseline, pad,
            view_vita, pad,
            view_resamodal, pad, 
            view_gt
        ])
        
        save_path = os.path.join(OUTPUT_DIR, f"Figure_Comparison_1x5_{count}.png")
        cv2.imwrite(save_path, row)
        count += 1
        print(f"✅ 生成绝佳 1x5 对比图 {count} (Occ Rate: {occ_rate:.2f}) -> {save_path}")

if __name__ == "__main__":
    main()