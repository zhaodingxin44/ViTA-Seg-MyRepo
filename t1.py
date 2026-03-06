import torch
import numpy as np
import os
import cv2
import sys
import glob
from tqdm import tqdm
from torch.utils.data import DataLoader

# 引入必要的模型类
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

# 权重路径 (使用了你提供的最新路径)
PATH_BASELINE = "/root/ViTA-Seg/best-models-dual-head-hybrid-fused/hybridfused_occ_0.25-lr_2e-05-bs_64-0217_1858/best_model_epoch_43.pth"
PATH_VITA = "/root/ViTA-Seg/best-models-dual-head-hybrid-fused/hybridfused_occ_0.25-lr_5e-06-bs_64-0109_1349/best_model_epoch_93VITAUOAIS.pth"
PATH_CIM = "/root/ViTA-Seg/best-models-dual-head-hybrid-fused/hybridfused_occ_0.25-lr_2e-05-bs_64-0205_1706/checkpoint_epoch_58best.pth"

# 数据集
OSD_IMG = "/root/ViTA-Seg/data/OSD-0.2-depth/image_color"
OSD_ANN = "/root/ViTA-Seg/data/OSD_Amodal/amodal_annotation"

OUTPUT_DIR = "paper_vis_mining_v1" # 🔥 输出到新文件夹
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
HQ_SIZE = (448, 448) 

# ================= 🎨 2. 绘图引擎 =================
C_BLUE_VIS   = (255, 0, 0)      # GT Visible
C_PINK_AMO   = (255, 0, 255)    # GT Amodal
C_GREEN_PRED = (0, 255, 0)      # Pred Amodal
C_RED_OCC    = (0, 0, 255)      # Pred Occluded

def get_hq_canvas(img_small):
    return cv2.resize(img_small, HQ_SIZE, interpolation=cv2.INTER_LINEAR)

def draw_mask_on_canvas(canvas, mask_small, color, thickness=2, fill_alpha=0.0):
    if mask_small is None or mask_small.sum() == 0: return canvas
    
    H, W = canvas.shape[:2]
    mask_hq = cv2.resize(mask_small.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST)
    
    contours, _ = cv2.findContours(mask_hq, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    if fill_alpha > 0:
        overlay = canvas.copy()
        cv2.drawContours(overlay, contours, -1, color, -1)
        cv2.addWeighted(overlay, fill_alpha, canvas, 1 - fill_alpha, 0, canvas)
        
    cv2.drawContours(canvas, contours, -1, color, thickness, lineType=cv2.LINE_AA)
    return canvas

def draw_text(img, text, pos=(20, 40), color=(255, 255, 255), bg_color=(0, 0, 0)):
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.8
    thickness = 2
    (tw, th), _ = cv2.getTextSize(text, font, scale, thickness)
    cv2.rectangle(img, (pos[0]-5, pos[1]-th-5), (pos[0]+tw+5, pos[1]+5), bg_color, -1)
    cv2.putText(img, text, pos, font, scale, color, thickness, cv2.LINE_AA)
    return img

# ================= 🧠 3. 模型加载器 =================

def load_vita_model(ckpt_path, name):
    print(f"⏳ Loading {name}...")
    if not os.path.exists(ckpt_path):
        print(f"⚠️ Checkpoint not found: {ckpt_path}")
        return None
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

def load_cnn_model(ckpt_path, name):
    print(f"⏳ Loading {name}...")
    if not os.path.exists(ckpt_path):
        print(f"⚠️ Checkpoint not found: {ckpt_path}")
        return None
    try:
        model = CNNAmodalBaseline(
            img_size=224, embed_dim=768, shared_channels=[512, 256],
            task_specific_channels=[128, 64], pretrained=False
        ).to(DEVICE)
        ckpt = torch.load(ckpt_path, map_location=DEVICE)
        state_dict = ckpt['model_state_dict'] if 'model_state_dict' in ckpt else ckpt
        model.load_state_dict(state_dict, strict=False)
        model.eval()
        return model
    except Exception as e:
        print(f"⚠️ Failed to load {name}: {e}")
        return None

# ================= 🚀 4. 差异搜索引擎 =================
def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    # 1. 加载模型
    model_baseline = load_cnn_model(PATH_BASELINE, "ResNet50 Baseline")
    model_cim      = load_vita_model(PATH_CIM, "Ours (CIM)")
    
    if model_baseline is None or model_cim is None:
        print("❌ Models not loaded correctly. Exiting.")
        return

    # 2. 加载数据集
    ds = OSDDataset(OSD_IMG, OSD_ANN, split='test')
    # batch_size=1 方便逐个分析
    loader = DataLoader(ds, batch_size=1, shuffle=True, num_workers=0)
    
    print("\n🔍 Mining Hard Examples (Finding where CIM > ResNet)...")
    print("   We will scan 200 samples and pick the top 10 with largest improvement.")
    
    candidates = [] # 存储 (diff, sample_data)
    scan_limit = 200
    
    for i, batch in enumerate(tqdm(loader, total=scan_limit)):
        if i >= scan_limit: break
        
        # 数据准备
        img_tensor = batch['image'].to(DEVICE)
        vis_mask   = batch['visible_mask'].to(DEVICE)
        
        # 转 Numpy
        gt_am_t = batch['amodal_mask'][0,0].cpu().numpy() > 0.5
        gt_vis_t = batch['visible_mask'][0,0].cpu().numpy() > 0.5
        gt_occ_t = gt_am_t & (~gt_vis_t)
        
        # 忽略遮挡太小的样本 (噪声太大，可视化看不清)
        if gt_occ_t.sum() < 50: continue 

        # 反归一化图片 (用于后续绘图)
        img_np = img_tensor[0].permute(1, 2, 0).cpu().numpy()
        img_np = (img_np * np.array([0.229, 0.224, 0.225]) + np.array([0.485, 0.456, 0.406])) * 255.0
        img_bgr = cv2.cvtColor(np.clip(img_np, 0, 255).astype(np.uint8), cv2.COLOR_RGB2BGR)

        # === 推理 ===
        def infer_mask(model):
            with torch.no_grad():
                out = model(img_tensor, vis_mask)
                return torch.sigmoid(out['amodal'])[0,0].cpu().numpy() > 0.5

        mask_res = infer_mask(model_baseline)
        mask_cim = infer_mask(model_cim)
        
        # === 计算 遮挡区域 IoU (这是关键!) ===
        def calc_occ_iou(pred_mask, gt_occ_mask):
            # 预测的遮挡部分 = 预测全貌 & (非可见区域)
            pred_occ = pred_mask & (~gt_vis_t)
            intersection = (pred_occ & gt_occ_mask).sum()
            union = (pred_occ | gt_occ_mask).sum()
            return intersection / union if union > 0 else 0.0

        iou_res = calc_occ_iou(mask_res, gt_occ_t)
        iou_cim = calc_occ_iou(mask_cim, gt_occ_t)
        
        # 差异值：越大说明 CIM 比 ResNet 强越多
        diff = iou_cim - iou_res
        
        # 只保留 CIM 更好的情况，且差异要有意义 (>5%)
        if diff > 0.05:
            candidates.append({
                'diff': diff,
                'iou_res': iou_res,
                'iou_cim': iou_cim,
                'img_bgr': img_bgr,
                'gt_vis': gt_vis_t,
                'gt_am': gt_am_t,
                'mask_res': mask_res,
                'mask_cim': mask_cim
            })

    print(f"\n✨ Found {len(candidates)} candidates where CIM outperforms ResNet.")
    if len(candidates) == 0:
        print("⚠️ No significant improvements found in random scan. Try increasing scan_limit.")
        return

    # === 排序并绘图 ===
    # 按提升幅度降序排列
    candidates.sort(key=lambda x: x['diff'], reverse=True)
    
    top_k = min(10, len(candidates))
    print(f"🎨 Generating visualizations for Top {top_k} samples...")
    
    final_imgs = []
    
    for idx in range(top_k):
        item = candidates[idx]
        img_bgr = item['img_bgr']
        
        # 1. Input + GT Vis
        view_in = get_hq_canvas(img_bgr)
        view_in = draw_mask_on_canvas(view_in, item['gt_vis'], C_BLUE_VIS, 2)
        view_in = draw_text(view_in, "Input (Vis)")
        
        # 2. GT Amodal (Pink) + Occ (Red)
        view_gt = get_hq_canvas(img_bgr)
        view_gt = draw_mask_on_canvas(view_gt, item['gt_am'], C_PINK_AMO, 2, 0.1)
        gt_occ = item['gt_am'] & (~item['gt_vis'])
        view_gt = draw_mask_on_canvas(view_gt, gt_occ, C_RED_OCC, -1, 0.5) # 实心填充
        view_gt = draw_text(view_gt, "GT Amodal")

        # 3. ResNet Prediction
        view_res = get_hq_canvas(img_bgr)
        view_res = draw_mask_on_canvas(view_res, item['mask_res'], C_GREEN_PRED, 2, 0.0)
        res_occ = item['mask_res'] & (~item['gt_vis'])
        view_res = draw_mask_on_canvas(view_res, res_occ, C_RED_OCC, 1, 0.5) # 红色高亮遮挡
        # 标注分数
        label = f"ResNet Occ: {item['iou_res']:.2f}"
        view_res = draw_text(view_res, label, color=(0,0,255) if item['iou_res']<item['iou_cim'] else (0,255,0))

        # 4. CIM Prediction
        view_cim = get_hq_canvas(img_bgr)
        view_cim = draw_mask_on_canvas(view_cim, item['mask_cim'], C_GREEN_PRED, 2, 0.0)
        cim_occ = item['mask_cim'] & (~item['gt_vis'])
        view_cim = draw_mask_on_canvas(view_cim, cim_occ, C_RED_OCC, 1, 0.5) # 红色高亮遮挡
        # 标注分数
        label = f"CIM Occ: {item['iou_cim']:.2f} (+{item['diff']:.2f})"
        view_cim = draw_text(view_cim, label, color=(0,255,0))

        # 拼接
        pad = np.ones((HQ_SIZE[0], 5, 3), dtype=np.uint8) * 255
        row = np.hstack([view_in, pad, view_gt, pad, view_res, pad, view_cim])
        
        cv2.imwrite(os.path.join(OUTPUT_DIR, f"top_{idx+1}_diff_{item['diff']:.3f}.png"), row)
        final_imgs.append(row)
        
    # 堆叠大图
    if final_imgs:
        total_h = sum(img.shape[0] for img in final_imgs) + (len(final_imgs)-1)*10
        total_w = final_imgs[0].shape[1]
        summary = np.ones((total_h, total_w, 3), dtype=np.uint8) * 255
        
        y_off = 0
        for img in final_imgs:
            h, w = img.shape[:2]
            summary[y_off:y_off+h, :w] = img
            y_off += h + 10
            
        cv2.imwrite(os.path.join(OUTPUT_DIR, "Summary_Hard_Examples.jpg"), summary)
        print(f"🎉 Done! Check {OUTPUT_DIR}/Summary_Hard_Examples.jpg")

if __name__ == "__main__":
    main()