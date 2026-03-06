import torch
import numpy as np
import os
import cv2
from tqdm import tqdm
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
from pycocotools.coco import COCO

# ================= 配置区域 =================
DATA_CONFIG = {
    'KINS': {
        'root': '/root/ViTA-Seg/data/KINS', 
        'ann_file': '/root/ViTA-Seg/data/KINS/update_test_2020.json',
        'img_dir': '/root/ViTA-Seg/data/KINS/testing/image_2'
    },
    'COCOA': {
        'root': '/root/ViTA-Seg/data/COCOA',
        'ann_file': '/root/ViTA-Seg/data/COCOA/COCO_amodal_val2014.json',
        'img_dir': '/root/ViTA-Seg/data/COCOA/val2014'
    },
    'UOAIS': {
        'root': '/root/ViTA-Seg/data/UOAIS-Sim', 
        'ann_file': '/root/ViTA-Seg/data/UOAIS-Sim/annotations/coco_anns_uoais_sim_val.json',
        'img_dir': '/root/ViTA-Seg/data/UOAIS-Sim/val'
    }
}
# ===========================================

class StandaloneDataset(Dataset):
    def __init__(self, img_dir, ann_file, name='dataset'):
        self.img_dir = img_dir
        self.coco = COCO(ann_file)
        self.ids = list(self.coco.imgs.keys())
        self.name = name
        self.valid_anns = []
        
        # 快速扫描前 500 个样本用于诊断
        print(f"🔍 Scanning {os.path.basename(ann_file)}...")
        count = 0
        for img_id in self.ids:
            ann_ids = self.coco.getAnnIds(imgIds=img_id)
            anns = self.coco.loadAnns(ann_ids)
            for ann in anns:
                if 'segmentation' in ann or 'regions' in ann or 'visible_mask' in ann:
                    self.valid_anns.append(ann)
                    count += 1
            if count >= 500: break # 只取前500个做快速诊断
        print(f"✅ Loaded {len(self.valid_anns)} instances for diagnosis.")

    def __len__(self): return len(self.valid_anns)

    def _decode(self, data, h, w, img_id):
        # 1. 暴力解码 Polygon List (COCOA 专用)
        if isinstance(data, list) and len(data) > 0 and isinstance(data[0], list):
            mask = np.zeros((h, w), dtype=np.uint8)
            for poly in data:
                try:
                    poly_np = np.array(poly).reshape(-1, 2).astype(np.int32)
                    cv2.fillPoly(mask, [poly_np], 1)
                except: pass
            return mask
        
        # 2. 常规 RLE 解码
        fake_ann = {'segmentation': data, 'height': h, 'width': w, 'iscrowd': 0, 'image_id': img_id}
        try: return self.coco.annToMask(fake_ann)
        except: return np.zeros((h, w), dtype=np.uint8)

    def __getitem__(self, index):
        ann = self.valid_anns[index]
        img_id = ann['image_id']
        img_info = self.coco.loadImgs(img_id)[0]
        h, w = img_info['height'], img_info['width']
        
        # === 核心解析逻辑 ===
        mask_amodal = np.zeros((h, w), dtype=np.uint8)
        mask_visible = np.zeros((h, w), dtype=np.uint8)
        
        # COCOA logic
        if 'regions' in ann:
            for region in ann['regions']:
                if isinstance(region, dict):
                    if 'segmentation' in region:
                        m = self._decode(region['segmentation'], h, w, img_id)
                        mask_amodal = np.maximum(mask_amodal, m)
                    if 'visible_mask' in region:
                        m = self._decode(region['visible_mask'], h, w, img_id)
                        mask_visible = np.maximum(mask_visible, m)
                elif isinstance(region, list): # List of coords
                    m = self._decode(region, h, w, img_id)
                    mask_amodal = np.maximum(mask_amodal, m)
                    mask_visible = np.maximum(mask_visible, m) # Fallback
        else:
            # Standard logic
            if 'segmentation' in ann:
                mask_amodal = self._decode(ann['segmentation'], h, w, img_id)
            
            for key in ['inmodal_seg', 'visible_mask', 'inmodal_segmentation']:
                if key in ann:
                    mask_visible = self._decode(ann[key], h, w, img_id)
                    break
            if mask_visible.sum() == 0: mask_visible = mask_amodal.copy()

        # Final Logic Fallback
        if mask_amodal.sum() == 0 and mask_visible.sum() > 0: mask_amodal = mask_visible.copy()
        if mask_visible.sum() == 0 and mask_amodal.sum() > 0: mask_visible = mask_amodal.copy()

        return mask_amodal, mask_visible

def compute_iou(pred, gt):
    i = (pred & gt).sum()
    u = (pred | gt).sum()
    return i / u if u > 0 else 0

def run_diagnosis():
    print("\n🩺 STARTING DIAGNOSIS: Is the dataset trivial or model lazy?")
    print("=" * 80)
    print(f"{'Dataset':<10} | {'Metric':<15} | {'Lazy Score (Input=Output)':<25} | {'Real Difficulty (Occ %)'}")
    print("=" * 80)
    print("说明: ")
    print("1. 'Real Difficulty' = GT Amodal 和 GT Visible 差异的像素比例。")
    print("   -> 如果接近 0%，说明数据集几乎没有遮挡，全是可见物体。")
    print("2. 'Lazy Score' = 假设模型只输出 Input Visible，能得多少 mIoU_A。")
    print("   -> 如果这个分很高(>90%)，说明模型只需要'复制粘贴'就能拿高分，根本不需要学遮挡。")
    print("-" * 80)

    for name, conf in DATA_CONFIG.items():
        if not os.path.exists(conf['ann_file']): 
            print(f"⚠️ Skipping {name}, file not found.")
            continue
            
        ds = StandaloneDataset(conf['img_dir'], conf['ann_file'], name=name)
        
        lazy_ious = []
        occ_ratios = []
        
        for i in tqdm(range(len(ds)), desc=f"Analyzing {name}", leave=False):
            m_am, m_vis = ds[i]
            
            # Binary
            m_am = (m_am > 0)
            m_vis = (m_vis > 0)
            
            # 1. 计算遮挡比例 (Difficulty)
            # Occ Area / Amodal Area
            total_area = m_am.sum()
            if total_area > 0:
                occ_area = (m_am ^ m_vis).sum() # XOR: 只有一边为1的区域(即遮挡)
                ratio = occ_area / total_area
                occ_ratios.append(ratio)
            
            # 2. 计算 Lazy Score (假设 Pred = Visible)
            lazy_iou = compute_iou(m_vis, m_am)
            lazy_ious.append(lazy_iou)
            
        avg_occ = np.mean(occ_ratios) * 100
        avg_lazy = np.mean(lazy_ious) * 100
        
        print(f"{name:<10} | {'Analysis':<15} | {avg_lazy:.2f}%{' (Extremely High!)' if avg_lazy > 90 else ''}   | {avg_occ:.2f}%")
        print("-" * 80)

if __name__ == "__main__":
    run_diagnosis()