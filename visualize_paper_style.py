import torch
import numpy as np
import os
import cv2
import sys
import glob
from torch.utils.data import DataLoader

# 引入必要的模型类
try:
    from dataset import OSDDataset
    from model_dual_head_hybrid_fused import HybridFusedDualHeadAmodalViT
    # 🔥 [关键] 引入 ResNet Baseline
    from model_cnn_baseline import CNNAmodalBaseline
except ImportError:
    print("❌ Error: Run inside /root/ViTA-Seg/ or check your PYTHONPATH")
    sys.exit(1)

# ================= 🔧 1. 核心配置 =================

VITA_SEG_ROOT = "/root/ViTA-Seg"
if VITA_SEG_ROOT not in sys.path:
    sys.path.append(VITA_SEG_ROOT)

# 权重路径 (请确认文件名是否完全一致)
PATH_C2F = "/root/ViTA-Seg/logs/uoais_0209_2159/model_final.pth"

# 🔥 [新增] ResNet Baseline 路径 (你的 98% 模型)
PATH_BASELINE = "/root/ViTA-Seg/best-models-dual-head-hybrid-fused/hybridfused_occ_0.25-lr_2e-05-bs_64-0217_1858/best_model_epoch_43.pth"

# 你的 ViT 和 CIM 模型路径
PATH_VITA = "/root/ViTA-Seg/best-models-dual-head-hybrid-fused/hybridfused_occ_0.25-lr_5e-06-bs_64-0109_1349/best_model_epoch_93VITAUOAIS.pth"
PATH_ABLATION = "/root/ViTA-Seg/best-models-dual-head-hybrid-fused/hybridfused_occ_0.25-lr_2e-05-bs_64-0127_2014/best_model_epoch_28.pth"
PATH_CIM = "/root/ViTA-Seg/best-models-dual-head-hybrid-fused/hybridfused_occ_0.25-lr_2e-05-bs_64-0205_1706/checkpoint_epoch_58best.pth"

# 数据集
OSD_IMG = "/root/ViTA-Seg/data/OSD-0.2-depth/image_color"
OSD_ANN = "/root/ViTA-Seg/data/OSD_Amodal/amodal_annotation"

OUTPUT_DIR = "paper_vis_sanity_check" # 改个名，避免覆盖之前的
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
HQ_SIZE = (448, 448) 

# ================= 🎨 2. 绘图引擎 =================
C_BLUE_VIS   = (255, 0, 0)      # GT Visible
C_PINK_AMO   = (255, 0, 255)    # GT Amodal
C_GREEN_PRED = (0, 255, 0)      # Pred Amodal (绿色轮廓)
C_RED_OCC    = (0, 0, 255)      # Pred Occluded (红色填充)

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

# ================= 🧠 3. 模型加载器 =================

def load_c2f_model():
    try:
        from detectron2.engine import DefaultPredictor
        from detectron2.config import get_cfg
        from detectron2 import model_zoo
        cfg = get_cfg()
        cfg.merge_from_file(model_zoo.get_config_file("COCO-InstanceSegmentation/mask_rcnn_R_50_FPN_3x.yaml"))
        cfg.INPUT.MASK_FORMAT = "bitmask"
        cfg.MODEL.ROI_HEADS.SCORE_THRESH_TEST = 0.5
        cfg.MODEL.WEIGHTS = PATH_C2F
        cfg.MODEL.DEVICE = DEVICE
        return DefaultPredictor(cfg)
    except: 
        print("⚠️ Detectron2 not found or failed to load. Skipping C2F.")
        return None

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

# 🔥 [新增] 专门加载 ResNet Baseline
def load_cnn_model(ckpt_path, name):
    print(f"⏳ Loading {name}...")
    if not os.path.exists(ckpt_path):
        print(f"⚠️ Checkpoint not found: {ckpt_path}")
        return None

    try:
        # 初始化 ResNet50 Baseline (参数必须与训练时一致)
        model = CNNAmodalBaseline(
            img_size=224,
            embed_dim=768,            
            shared_channels=[512, 256],
            task_specific_channels=[128, 64],
            pretrained=False          # 推理时不需要下载权重
        ).to(DEVICE)
        
        # 加载权重
        ckpt = torch.load(ckpt_path, map_location=DEVICE)
        state_dict = ckpt['model_state_dict'] if 'model_state_dict' in ckpt else ckpt
        
        # strict=False 兼容可能的 key 不匹配
        model.load_state_dict(state_dict, strict=False)
        model.eval()
        return model
    except Exception as e:
        print(f"⚠️ Failed to load {name}: {e}")
        return None

# ================= 🚀 4. 主流程 =================
def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    # 1. 加载所有模型
    model_c2f      = load_c2f_model()
    model_baseline = load_cnn_model(PATH_BASELINE, "ResNet50 Baseline") # 🔥
    model_vita     = load_vita_model(PATH_VITA, "ViTA-Seg")
    model_abl      = load_vita_model(PATH_ABLATION, "Ablation")
    model_cim      = load_vita_model(PATH_CIM, "Ours (CIM)")
    
    # 2. 加载数据集
    ds = OSDDataset(OSD_IMG, OSD_ANN, split='test')
    loader = DataLoader(ds, batch_size=1, shuffle=True, num_workers=0)
    
    print("🎨 Generating Visualizations for Sanity Check...")
    
    count = 0
    max_samples = 15 # 多跑几张看看
    
    for i, batch in enumerate(loader):
        if count >= max_samples: break
        
        # 数据准备
        img_tensor = batch['image'].to(DEVICE)
        vis_mask   = batch['visible_mask'].to(DEVICE)
        
        gt_am_t = batch['amodal_mask'][0,0].cpu().numpy() > 0.5
        gt_vis_t = batch['visible_mask'][0,0].cpu().numpy() > 0.5
        
        # 筛选：只看遮挡率适中的，太简单或太难的都没代表性
        occ_area = (gt_am_t & (~gt_vis_t)).sum()
        occ_rate = occ_area / (gt_am_t.sum() + 1e-6)
        if occ_rate < 0.10: continue # 遮挡太少没意思
        
        # 反归一化图片
        img_np = img_tensor[0].permute(1, 2, 0).cpu().numpy()
        img_np = (img_np * np.array([0.229, 0.224, 0.225]) + np.array([0.485, 0.456, 0.406])) * 255.0
        img_bgr = cv2.cvtColor(np.clip(img_np, 0, 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
        
        # ================= 推理引擎 =================
        def run_inference(model, name):
            mask = np.zeros_like(gt_am_t, dtype=float)
            if model is None: return mask
            
            if name == "C2F":
                try:
                    outs = model(img_bgr)
                    pred_masks = outs["instances"].pred_masks.cpu().numpy()
                    best_iou = 0
                    for m in pred_masks:
                        if m.shape != gt_am_t.shape:
                            m = cv2.resize(m.astype(np.uint8), (224, 224), interpolation=cv2.INTER_NEAREST)
                        iou = (m & gt_am_t).sum() / ((m | gt_am_t).sum() + 1e-6)
                        if iou > best_iou:
                            best_iou = iou
                            mask = m
                except: pass
            else:
                with torch.no_grad():
                    # ⚠️ ResNet 和 ViT 的输入接口一致，都是 (img, vis_mask)
                    out = model(img_tensor, vis_mask)
                    mask = torch.sigmoid(out['amodal'])[0,0].cpu().numpy() > 0.5
            return mask

        baseline_mask = run_inference(model_baseline, "Baseline") # 🔥
        vita_mask     = run_inference(model_vita, "ViTA")
        cim_mask      = run_inference(model_cim, "CIM")
        
        # 暂时跳过 Ablation 和 C2F 以节省版面，重点看 Baseline 对比
        # c2f_mask      = run_inference(model_c2f, "C2F") 

        # ================= 绘图 =================
        
        # 1. Input + Visible Mask
        view_input = get_hq_canvas(img_bgr)
        view_input = draw_mask_on_canvas(view_input, gt_vis_t, C_BLUE_VIS, 2)

        # 2. GT Amodal
        view_gt = get_hq_canvas(img_bgr)
        view_gt = draw_mask_on_canvas(view_gt, gt_am_t, C_PINK_AMO, 2, 0.2)
        view_gt = draw_mask_on_canvas(view_gt, gt_vis_t, C_BLUE_VIS, 2) # 叠加Visible方便对比

        def make_pred_view(pred_mask):
            v = get_hq_canvas(img_bgr)
            v = draw_mask_on_canvas(v, pred_mask, C_GREEN_PRED, 2, 0.1) # 绿色全貌
            
            # 高亮遮挡部分 (Pred - Visible)
            occ_part = pred_mask & (~gt_vis_t)
            # 红色实心填充遮挡部分，方便一眼看出补全了什么
            v = draw_mask_on_canvas(v, occ_part, C_RED_OCC, 1, 0.6) 
            return v

        view_baseline = make_pred_view(baseline_mask) # 🔥
        view_vita     = make_pred_view(vita_mask)
        view_cim      = make_pred_view(cim_mask)

        # 拼接：Input | GT | ResNet50 | ViTA | Ours
        pad = np.ones((HQ_SIZE[0], 5, 3), dtype=np.uint8) * 255
        row = np.hstack([
            view_input, pad, 
            view_gt, pad, 
            view_baseline, pad,  # 🔥 重点关注这一列
            view_vita, pad, 
            view_cim
        ])
        
        cv2.imwrite(os.path.join(OUTPUT_DIR, f"check_{count}.png"), row)
        count += 1
        print(f"✅ Generated Check {count} (Occ Rate: {occ_rate:.2f})")

    # ================= 堆叠大图 =================
    if count > 0:
        print("🧩 Stacking Summary Figure...")
        rows = sorted(glob.glob(os.path.join(OUTPUT_DIR, "check_*.png")))
        imgs = [cv2.imread(f) for f in rows]
        
        if not imgs: return

        total_w = imgs[0].shape[1]
        header = np.ones((60, total_w, 3), dtype=np.uint8) * 255
        
        # 🔥 修改标题
        titles = ["Input(Vis)", "GT Amodal", "ResNet50(98%?)", "ViTA-Seg", "Ours(CIM)"]
        col_w = HQ_SIZE[1] + 5
        
        for idx, t in enumerate(titles):
            font = cv2.FONT_HERSHEY_SIMPLEX
            (tw, th), _ = cv2.getTextSize(t, font, 1.2, 2)
            center_x = idx * col_w + (HQ_SIZE[1] // 2)
            cv2.putText(header, t, (center_x - tw//2, 45), font, 1.2, (0,0,0), 2, cv2.LINE_AA)
            
        final = header
        sep_h = np.ones((10, total_w, 3), dtype=np.uint8) * 255
        for img in imgs:
            final = np.vstack([final, sep_h, img])
            
        cv2.imwrite(os.path.join(OUTPUT_DIR, "Sanity_Check_Summary.jpg"), final)
        print(f"🎉 Done! Check {OUTPUT_DIR}/Sanity_Check_Summary.jpg")

if __name__ == "__main__":
    main()