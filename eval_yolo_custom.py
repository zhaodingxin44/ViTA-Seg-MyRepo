import torch
import numpy as np
import os
import cv2
import sys
import time
from tqdm import tqdm
from torch.utils.data import DataLoader
from ultralytics import YOLO

# ================= 🔧 1. 核心配置 =================

# ViTA-Seg 代码根目录 (用于引用 dataset.py)
VITA_SEG_ROOT = "/root/ViTA-Seg"
sys.path.append(VITA_SEG_ROOT)

# 权重路径 (你刚刚训练好的 YOLO26 权重)
YOLO_WEIGHTS = '/root/siton-data-848d3dd7b4fb4dd0a2b10bfcdc507667/yolo_projects/runs/UOAIS_YOLO26_AMODAL_FUSION/weights/best.pt'

# 数据集配置 (完全参考你的 eval_all_datasets.py)
EVAL_CONFIG = {
    'UOAIS': {
        'root': '/root/ViTA-Seg/data/UOAIS-Sim', 
        'ann_file': '/root/ViTA-Seg/data/UOAIS-Sim/annotations/coco_anns_uoais_sim_val.json',
        'dataset_class': 'UOAISSimDataset' # 使用字符串标记，后面动态加载
    },
    'OSD': {
        'root': '/root/ViTA-Seg/data/OSD-0.2-depth/image_color',
        'ann_file': '/root/ViTA-Seg/data/OSD_Amodal/amodal_annotation',
        'dataset_class': 'OSDDataset'
    }
}

# ===================================================

# 引入 Dataset 类
try:
    from dataset import UOAISSimDataset, OSDDataset
    print("✅ Successfully imported Datasets from ViTA-Seg!")
except ImportError as e:
    print(f"❌ Error importing dataset: {e}")
    sys.exit(1)

def run_evaluation():
    print(f"🚀 Loading YOLO weights: {YOLO_WEIGHTS}")
    if not os.path.exists(YOLO_WEIGHTS):
        print(f"❌ Error: Weights not found at {YOLO_WEIGHTS}")
        return

    # 加载模型
    model = YOLO(YOLO_WEIGHTS) 

    print("=" * 110)
    print(f"{'Dataset':<10} | {'mIoU_A':<8} | {'mIoU_V':<8} | {'mIoU_O':<8} | {'t_inf (ms)':<10}")
    print("-" * 110)

    for name, conf in EVAL_CONFIG.items():
        # 1. 准备 Dataset
        if not os.path.exists(conf['root']):
            print(f"❌ Error: Root not found for {name}: {conf['root']}")
            continue

        try:
            # 根据配置动态选择类
            DatasetClass = UOAISSimDataset if conf['dataset_class'] == 'UOAISSimDataset' else OSDDataset
            ds = DatasetClass(conf['root'], conf['ann_file'], split='val')
            # 必须 shuffle=False 以保证顺序
            loader = DataLoader(ds, batch_size=1, shuffle=False, num_workers=4)
        except Exception as e:
            print(f"❌ Error loading dataset {name}: {e}")
            continue

        stats = {'ai':0, 'au':0, 'vi':0, 'vu':0, 'oi':0, 'ou':0}
        total_infer_time = 0.0
        total_samples = 0

        # 2. 评测循环
        for batch in tqdm(loader, desc=f"Eval {name}", leave=False):
            # A. 准备图像 (Tensor -> Numpy -> 反归一化 -> BGR)
            # 你的 Dataset 输出通常是 Normalized Tensor [C, H, W]
            img_tensor = batch['image'][0] 
            img_np = img_tensor.permute(1, 2, 0).cpu().numpy()
            
            # 🔥 核心修正：使用 ImageNet Mean/Std 进行反归一化 🔥
            # 这样无论图片在哪，我们都能还原出 YOLO 需要的原始像素
            mean = np.array([0.485, 0.456, 0.406])
            std = np.array([0.229, 0.224, 0.225])
            img_np = (img_np * std + mean) * 255.0
            img_np = np.clip(img_np, 0, 255).astype(np.uint8)
            img_bgr = cv2.cvtColor(img_np, cv2.COLOR_RGB2BGR)

            # GT Masks
            gt_am = batch['amodal_mask'][0,0].cpu().numpy() > 0.5
            gt_vis = batch['visible_mask'][0,0].cpu().numpy() > 0.5

            # B. 推理 & 计时
            # YOLO 需要 BGR numpy 数组作为输入
            start_time = time.time()
            # retina_masks=True 保证 mask 是高分辨率的
            results = model.predict(img_bgr, verbose=False, retina_masks=True, imgsz=640, conf=0.1)
            # 同步 GPU 时间 (对于 YOLO E2E 影响不大，但更严谨)
            if torch.cuda.is_available(): torch.cuda.synchronize()
            end_time = time.time()
            
            total_infer_time += (end_time - start_time)
            total_samples += 1

            # C. 匹配最佳 Mask
            # YOLO 可能预测出多个物体，我们需要找到和 GT Amodal 重叠最大的那个
            best_iou = 0.0
            pred_amodal = np.zeros_like(gt_am)

            if results[0].masks is not None:
                masks = results[0].masks.data.cpu().numpy() # [N, H, W]
                for mask in masks:
                    # Resize 回 224x224 (YOLO 输出可能跟输入 imgsz 有关)
                    if mask.shape != gt_am.shape:
                        mask = cv2.resize(mask, (gt_am.shape[1], gt_am.shape[0]), interpolation=cv2.INTER_NEAREST)
                    
                    mask = mask > 0.5
                    
                    intersection = (mask & gt_am).sum()
                    union = (mask | gt_am).sum()
                    iou = intersection / (union + 1e-6)
                    
                    if iou > best_iou:
                        best_iou = iou
                        pred_amodal = mask

            # D. 计算指标 (复刻你的 eval_all_datasets.py)
            # Baseline 假设：YOLO 只预测一个 Mask，我们视为 Amodal
            # 同时也作为 Visible 的预测 (Baseline 没有专门的 Visible 头)
            pred_vis = pred_amodal

            # 1. Amodal
            i_a = (pred_amodal & gt_am).sum()
            u_a = (pred_amodal | gt_am).sum()
            if u_a > 0: stats['ai'] += i_a; stats['au'] += u_a
            
            # 2. Visible
            pred_vis_final = pred_vis & gt_vis
            i_v = (pred_vis_final & gt_vis).sum()
            u_v = (pred_vis_final | gt_vis).sum()
            if u_v > 0: stats['vi'] += i_v; stats['vu'] += u_v
            
            # 3. Occluded
            gt_occ = gt_am & (~gt_vis)
            if gt_occ.sum() > 20:
                # 预测的遮挡 = 预测全貌 - GT可见
                pred_occ = pred_amodal & (~gt_vis)
                i_o = (pred_occ & gt_occ).sum()
                u_o = (pred_occ | gt_occ).sum()
                stats['oi'] += i_o
                stats['ou'] += u_o

        # 计算平均值
        mA = stats['ai'] / stats['au'] * 100 if stats['au'] > 0 else 0
        mV = stats['vi'] / stats['vu'] * 100 if stats['vu'] > 0 else 0
        mO = stats['oi'] / stats['ou'] * 100 if stats['ou'] > 0 else 0
        
        avg_time_ms = (total_infer_time / total_samples) * 1000 if total_samples > 0 else 0
        
        print(f"{name:<10} | {mA:.2f}     | {mV:.2f}     | {mO:.2f}     | {avg_time_ms:.2f}")

if __name__ == "__main__":
    run_evaluation()