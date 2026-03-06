import torch
import numpy as np
import os
import cv2
import sys

sys.path.append(os.getcwd())
try:
    from dataset import UOAISSimDataset
except ImportError:
    print("❌ 错误：找不到 dataset.py")
    exit()

# ================= 🔧 强制指定某张图！ =================
# 建议尝试：12, 23, 45, 67, 89 (通常中间的图比较乱)
FIXED_IDX = 54   # <--- 在这里改数字！改成你想看的任何一张！

# ================= 🔧 路径配置 =================
BIG_DISK_ROOT = "/root/siton-data-848d3dd7b4fb4dd0a2b10bfcdc507667"
ANNO_PATH = os.path.join(BIG_DISK_ROOT, "UOAIS_data/UOAIS-Sim/annotations/coco_anns_uoais_sim_val.json")
IMG_ROOT = os.path.join(BIG_DISK_ROOT, "UOAIS_data/UOAIS-Sim/val")

OUTPUT_DIR = "diagram_assets"
os.makedirs(OUTPUT_DIR, exist_ok=True)

def export_assets():
    print(f"📂 图片根目录: {IMG_ROOT}")
    
    try:
        ds = UOAISSimDataset(root_dir=IMG_ROOT, annotation_file=ANNO_PATH, split='val')
    except Exception as e:
        print(f"❌ 加载失败: {e}")
        return

    print(f"✅ 数据集加载完毕。")
    print(f"🔒 正在强制提取 Index: {FIXED_IDX} ...")

    # ============ 🚫 搜索逻辑已禁用 🚫 ============
    # target_idx = -1
    # for i in range(200): ...
    # ============================================

    try:
        sample = ds[FIXED_IDX] # 直接拿这一张
    except IndexError:
        print(f"❌ Index {FIXED_IDX} 超出范围，最大只有 {len(ds)-1}")
        return

    # === 保存流程 ===
    # 1. RGB
    img = sample['image'].permute(1, 2, 0).numpy()
    img = (img * np.array([0.229, 0.224, 0.225]) + np.array([0.485, 0.456, 0.406]))
    img = np.clip(img * 255, 0, 255).astype(np.uint8)
    img_bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    
    # 2. Masks
    gt_am = (sample['amodal_mask'][0].numpy() * 255).astype(np.uint8)
    gt_vis = (sample['visible_mask'][0].numpy() * 255).astype(np.uint8)
    
    # 计算遮挡部分
    gt_occ = gt_am.copy()
    gt_occ[gt_vis > 128] = 0 
    
    # 保存所有文件
    cv2.imwrite(f"{OUTPUT_DIR}/1_Input_RGB.png", img_bgr)
    cv2.imwrite(f"{OUTPUT_DIR}/2_GT_Visible.png", gt_vis)
    cv2.imwrite(f"{OUTPUT_DIR}/3_GT_Amodal.png", gt_am)
    cv2.imwrite(f"{OUTPUT_DIR}/4_GT_Occluded.png", gt_occ)
    
    # 3. 参考叠加图
    ref = img_bgr.copy()
    c_a, _ = cv2.findContours(gt_am, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    c_v, _ = cv2.findContours(gt_vis, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    c_o, _ = cv2.findContours(gt_occ, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    cv2.drawContours(ref, c_a, -1, (0, 255, 0), 2)     # 绿框 Amodal
    cv2.drawContours(ref, c_v, -1, (255, 0, 0), 2)     # 蓝框 Visible
    if len(c_o) > 0:
        overlay = ref.copy()
        cv2.drawContours(overlay, c_o, -1, (0, 0, 255), -1)
        cv2.addWeighted(overlay, 0.5, ref, 0.5, 0, ref)

    cv2.imwrite(f"{OUTPUT_DIR}/0_Reference_Overlay.png", ref)
    print(f"✅ 成功！Index {FIXED_IDX} 的素材已生成在: {OUTPUT_DIR}")
    print("如果不满意，修改脚本里的 FIXED_IDX 数字再跑一次即可！")

if __name__ == "__main__":
    export_assets()