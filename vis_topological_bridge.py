import torch
import numpy as np
import os
import cv2
import sys
from tqdm import tqdm
from torch.utils.data import DataLoader

# 引入你的数据集和模型
try:
    from dataset import OSDDataset
    from model_cnn_baseline import CNNAmodalBaseline
except ImportError:
    print("❌ Error: Run inside /root/ViTA-Seg/ or check your PYTHONPATH")
    sys.exit(1)

# ================= 🔧 1. 核心配置 =================

VITA_SEG_ROOT = "/root/ViTA-Seg"
if VITA_SEG_ROOT not in sys.path:
    sys.path.append(VITA_SEG_ROOT)

# 🔥 填入你之前的纯 CNN (无 CIM) 权重路径
PATH_PURE_CNN = "/root/ViTA-Seg/best-models-dual-head-hybrid-fused/hybridfused_occ_0.25-lr_2e-05-bs_64-0217_1858/best_model_epoch_43.pth" # 例如 epoch 43 的那个

# 🔥 填入你刚刚跑完的满级 SOTA (CNN + CIM) 权重路径
PATH_CNN_CIM  = "/root/ViTA-Seg/best-models-dual-head-hybrid-fused/hybridfused_occ_0.25-lr_2e-05-bs_64-0219_2202/best_model_epoch_38.pth"    # 例如 epoch 38 的那个

# 数据集 (默认在 OSD 上找，因为真实杂物最多)
OSD_IMG = "/root/ViTA-Seg/data/OSD-0.2-depth/image_color"
OSD_ANN = "/root/ViTA-Seg/data/OSD_Amodal/amodal_annotation"

OUTPUT_DIR = "paper_vis_topology_bridge" 
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
HQ_SIZE = (448, 448) 

# ================= 🎨 2. 绘图引擎 =================
C_BLUE_VIS   = (255, 144, 30)   # 亮蓝色 (Visible)
C_PINK_AMO   = (255, 0, 255)    # 粉色 (GT)
C_GREEN_PRED = (0, 255, 0)      # 绿色 (预测全貌)
C_RED_OCC    = (0, 0, 255)      # 红色 (预测遮挡)

def get_hq_canvas(img_small):
    return cv2.resize(img_small, HQ_SIZE, interpolation=cv2.INTER_LINEAR)

def draw_mask_on_canvas(canvas, mask_small, color, thickness=3, fill_alpha=0.0):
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
    scale = 0.9
    thickness = 2
    (tw, th), _ = cv2.getTextSize(text, font, scale, thickness)
    cv2.rectangle(img, (pos[0]-5, pos[1]-th-5), (pos[0]+tw+5, pos[1]+5), bg_color, -1)
    cv2.putText(img, text, pos, font, scale, color, thickness, cv2.LINE_AA)
    return img

# ================= 🧠 3. 模型加载器 =================
def load_model(ckpt_path, use_cim, name):
    print(f"⏳ Loading {name}...")
    if not os.path.exists(ckpt_path):
        print(f"⚠️ Not found: {ckpt_path}")
        return None
    model = CNNAmodalBaseline(
        backbone='resnet50', use_cim=use_cim, img_size=224, embed_dim=768, pretrained=False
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

# ================= 🚀 4. 拓扑断连搜索引擎 =================
def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    # 加载模型
    model_cnn = load_model(PATH_PURE_CNN, use_cim=False, name="Pure CNN (w/o CIM)")
    model_cim = load_model(PATH_CNN_CIM, use_cim=True, name="CNN + CIM (Ours)")
    if model_cnn is None or model_cim is None: return

    ds = OSDDataset(OSD_IMG, OSD_ANN, split='test')
    loader = DataLoader(ds, batch_size=1, shuffle=False)
    
    print("\n🔍 Scanning for 'Disconnected/Fragmented' Hard Cases...")
    
    saved_count = 0
    max_save = 15 # 挑15张让你慢慢选
    
    for i, batch in enumerate(tqdm(loader)):
        if saved_count >= max_save: break
        
        img_tensor = batch['image'].to(DEVICE)
        vis_mask   = batch['visible_mask'].to(DEVICE)
        
        gt_am_t = batch['amodal_mask'][0,0].cpu().numpy() > 0.5
        gt_vis_t = batch['visible_mask'][0,0].cpu().numpy() > 0.5
        gt_occ_t = gt_am_t & (~gt_vis_t)
        
        # 🛡️ 核心逻辑：连通域分析寻找“碎片化物体”
        vis_uint8 = (gt_vis_t * 255).astype(np.uint8)
        num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(vis_uint8, connectivity=8)
        
        # num_labels 包含背景(0)，所以如果前景色碎片 >= 2，说明物体被切断了
        valid_fragments = 0
        for label_idx in range(1, num_labels):
            if stats[label_idx, cv2.CC_STAT_AREA] > 30: # 过滤掉只有几个像素的噪点
                valid_fragments += 1
                
        # 必须是断成两截以上的物体才值得看！
        if valid_fragments < 2: 
            continue 

        # 推理
        with torch.no_grad():
            out_cnn = model_cnn(img_tensor, vis_mask)
            out_cim = model_cim(img_tensor, vis_mask)
            mask_cnn = torch.sigmoid(out_cnn['amodal'])[0,0].cpu().numpy() > 0.5
            mask_cim = torch.sigmoid(out_cim['amodal'])[0,0].cpu().numpy() > 0.5

        # 计算遮挡区域的 IoU
        def calc_occ_iou(pred, gt_occ):
            pred_occ = pred & (~gt_vis_t)
            inter = (pred_occ & gt_occ).sum()
            uni = (pred_occ | gt_occ).sum()
            return inter / uni if uni > 0 else 0.0

        iou_cnn = calc_occ_iou(mask_cnn, gt_occ_t)
        iou_cim = calc_occ_iou(mask_cim, gt_occ_t)
        
        # 只保留 CIM 确实发挥了修桥作用（表现更好）的 Case
        if iou_cim < iou_cnn + 0.05:
            continue

        # === 绘图 ===
        img_np = img_tensor[0].permute(1, 2, 0).cpu().numpy()
        img_np = (img_np * np.array([0.229, 0.224, 0.225]) + np.array([0.485, 0.456, 0.406])) * 255.0
        img_bgr = cv2.cvtColor(np.clip(img_np, 0, 255).astype(np.uint8), cv2.COLOR_RGB2BGR)

        # 1. Input (只画 Visible，展示断开的样子)
        v_in = get_hq_canvas(img_bgr)
        v_in = draw_mask_on_canvas(v_in, gt_vis_t, C_BLUE_VIS, 3, 0.3)
        v_in = draw_text(v_in, f"Input (Fragments: {valid_fragments})")

        # 2. GT Amodal
        v_gt = get_hq_canvas(img_bgr)
        v_gt = draw_mask_on_canvas(v_gt, gt_am_t, C_PINK_AMO, 3, 0.1)
        v_gt = draw_mask_on_canvas(v_gt, gt_occ_t, C_RED_OCC, -1, 0.6) # 实心红色遮挡
        v_gt = draw_text(v_gt, "GT Amodal")

        # 3. Pure CNN
        v_cnn = get_hq_canvas(img_bgr)
        v_cnn = draw_mask_on_canvas(v_cnn, mask_cnn, C_GREEN_PRED, 3, 0.0)
        v_cnn = draw_mask_on_canvas(v_cnn, mask_cnn & (~gt_vis_t), C_RED_OCC, 2, 0.5)
        v_cnn = draw_text(v_cnn, f"Pure CNN (IoU: {iou_cnn:.2f})", color=(0,0,255))

        # 4. CNN + CIM
        v_cim = get_hq_canvas(img_bgr)
        v_cim = draw_mask_on_canvas(v_cim, mask_cim, C_GREEN_PRED, 3, 0.0)
        v_cim = draw_mask_on_canvas(v_cim, mask_cim & (~gt_vis_t), C_RED_OCC, 2, 0.5)
        v_cim = draw_text(v_cim, f"Ours + CIM (IoU: {iou_cim:.2f})", color=(0,255,0))

        # 拼接
        pad = np.ones((HQ_SIZE[0], 5, 3), dtype=np.uint8) * 255
        row = np.hstack([v_in, pad, v_gt, pad, v_cnn, pad, v_cim])
        
        cv2.imwrite(os.path.join(OUTPUT_DIR, f"topology_bridge_{i}.png"), row)
        saved_count += 1

    print(f"\n🎉 Done! Found {saved_count} topological hard cases. Check '{OUTPUT_DIR}' folder.")

if __name__ == "__main__":
    main()