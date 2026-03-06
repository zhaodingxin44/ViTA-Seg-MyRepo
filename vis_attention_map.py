import torch
import numpy as np
import os
import cv2
import sys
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

# 🔥 填入你满级 SOTA 的权重路径 (必须开启 CIM)
PATH_CNN_CIM = "/root/ViTA-Seg/best-models-dual-head-hybrid-fused/hybridfused_occ_0.25-lr_2e-05-bs_64-0219_2202/best_model_epoch_38.pth"  

OSD_IMG = "/root/ViTA-Seg/data/OSD-0.2-depth/image_color"
OSD_ANN = "/root/ViTA-Seg/data/OSD_Amodal/amodal_annotation"

OUTPUT_DIR = "paper_vis_attention_maps"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# 🔥 目标图片序号 (409 或 443)
TARGET_INDEX = 409 

global_attn_weights = None

# ================= 🧠 2. 注入 Hook =================
def hook_fn(module, input, output):
    global global_attn_weights
    global_attn_weights = output[1][0].detach().cpu().numpy()
    print("✅ Successfully intercepted Attention Weights! Shape:", global_attn_weights.shape)

def load_model():
    print("⏳ Loading CNN+CIM Model...")
    model = CNNAmodalBaseline(backbone='resnet50', use_cim=True, img_size=224, embed_dim=768, pretrained=False).to(DEVICE)
    ckpt = torch.load(PATH_CNN_CIM, map_location=DEVICE)
    model.load_state_dict(ckpt['model_state_dict'] if 'model_state_dict' in ckpt else ckpt, strict=False)
    model.eval()
    model.cim.attention.register_forward_hook(hook_fn)
    return model

# ================= 🎨 3. 自动渲染引擎 =================
def render_and_save(img_bgr, x, y, save_name):
    global global_attn_weights
    
    # 映射坐标到 14x14
    grid_x = min(max(int(x) // 32, 0), 13)
    grid_y = min(max(int(y) // 32, 0), 13)
    token_idx = grid_y * 14 + grid_x
    
    # 提取 Attention 分布
    attn_row = global_attn_weights[token_idx, :]
    attn_grid = attn_row.reshape(14, 14)
    
    # 归一化与色彩映射
    attn_grid = (attn_grid - attn_grid.min()) / (attn_grid.max() - attn_grid.min() + 1e-8)
    attn_grid = np.power(attn_grid, 0.6) # Gamma 提亮红区
    attn_grid_uint8 = np.uint8(255 * attn_grid)
    attn_resized = cv2.resize(attn_grid_uint8, (448, 448), interpolation=cv2.INTER_CUBIC)
    heatmap = cv2.applyColorMap(attn_resized, cv2.COLORMAP_JET)
    
    # 融合原图
    overlay = cv2.addWeighted(img_bgr, 0.5, heatmap, 0.5, 0)
    
    # 画准星
    cv2.drawMarker(overlay, (int(x), int(y)), (255, 255, 255), markerType=cv2.MARKER_CROSS, markerSize=25, thickness=3)
    cv2.circle(overlay, (int(x), int(y)), 5, (0, 0, 0), -1)
    
    # 加标签
    cv2.putText(overlay, f"Query at ({grid_x},{grid_y})", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
    
    cv2.imwrite(save_name, overlay)
    print(f"💾 Saved: {save_name}")

# ================= 🚀 4. 主干流程 =================
def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    model = load_model()
    if model is None: return

    ds = OSDDataset(OSD_IMG, OSD_ANN, split='test')
    batch = ds[TARGET_INDEX]
    
    img_tensor = batch['image'].unsqueeze(0).to(DEVICE)
    vis_mask   = batch['visible_mask'].unsqueeze(0).to(DEVICE)
    
    with torch.no_grad():
        model(img_tensor, vis_mask)
        
    if global_attn_weights is None:
        return

    # 画布准备
    img_np = img_tensor[0].permute(1, 2, 0).cpu().numpy()
    img_np = (img_np * np.array([0.229, 0.224, 0.225]) + np.array([0.485, 0.456, 0.406])) * 255.0
    img_bgr = cv2.resize(cv2.cvtColor(np.clip(img_np, 0, 255).astype(np.uint8), cv2.COLOR_RGB2BGR), (448, 448))

    # 🔥 自动寻找物体的碎片中心点
    vis_np = (batch['visible_mask'][0].cpu().numpy() * 255).astype(np.uint8)
    vis_hq = cv2.resize(vis_np, (448, 448), interpolation=cv2.INTER_NEAREST)
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(vis_hq, connectivity=8)
    
    valid_fragments = 0
    for i in range(1, num_labels):
        if stats[i, cv2.CC_STAT_AREA] > 100:  # 过滤小噪点
            valid_fragments += 1
            cx, cy = centroids[i]
            save_path = os.path.join(OUTPUT_DIR, f"attn_map_idx{TARGET_INDEX}_frag{valid_fragments}.jpg")
            print(f"🎯 Found fragment {valid_fragments} at ({cx:.1f}, {cy:.1f}), generating map...")
            render_and_save(img_bgr, cx, cy, save_path)

    print(f"\n🎉 All Done! Please check the '{OUTPUT_DIR}' folder.")

if __name__ == "__main__":
    main()