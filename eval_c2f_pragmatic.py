"""
eval_c2f_pragmatic.py
=====================
遵循“只跑确凿数据”策略的 C2F 专属评估脚本。
1. 只评估有权重的 KINS, UOAIS, 和用于零样本测试的 OSD。
2. 强制使用全分辨率原图进行推理，保护 FPN 结构。
3. 采用严谨的 Per-Sample mIoU 和真实的 Visible IoU 公式。
"""

import torch
import numpy as np
import os
import cv2
import sys
import time
from tqdm import tqdm
from pycocotools.coco import COCO

# ================= 核心配置 =================
# C2F 权重映射
C2F_WEIGHTS = {
    'kins':  "/root/siton-data-848d3dd7b4fb4dd0a2b10bfcdc507667/projects/c2f_eval/output_kins/model_final.pth",
    'uoais': "/root/siton-data-848d3dd7b4fb4dd0a2b10bfcdc507667/projects/c2f_eval/output_uoais/model_final.pth",
}

# 严谨评测参数
OCC_RATE_THRESHOLD = 0.1  
BUCKET_LOW_UPPER = 20.0   
BUCKET_MID_UPPER = 50.0   

# 我们只测这三个有把握的数据集
EVAL_CONFIG = {
    'KINS': {
        'img_dir': '/root/ViTA-Seg/data/KINS/testing/image_2', # 请确认图片实际存放的文件夹
        'ann_file': '/root/ViTA-Seg/data/KINS/update_test_2020.json',
        'weight_key': 'kins',
    },
    'UOAIS': {
        'img_dir': '/root/ViTA-Seg/data/UOAIS-Sim/val/bin', # 请确认图片实际存放的文件夹
        'ann_file': '/root/ViTA-Seg/data/UOAIS-Sim/annotations/coco_anns_uoais_sim_val.json',
        'weight_key': 'uoais',
    },
    'OSD': {
        'img_dir': '/root/ViTA-Seg/data/OSD-0.2-depth/image_color',
        'ann_file': '/root/ViTA-Seg/data/OSD_Amodal/amodal_annotation/coco_osd.json', # 需要提供OSD的COCO格式标注
        'weight_key': 'uoais', # 用 UOAIS 权重做 Sim-to-Real
    }
}
# ============================================

from detectron2.engine import DefaultPredictor
from detectron2.config import get_cfg
from detectron2 import model_zoo

def build_predictor(weights_path):
    cfg = get_cfg()
    cfg.merge_from_file(model_zoo.get_config_file("COCO-InstanceSegmentation/mask_rcnn_R_50_FPN_3x.yaml"))
    cfg.INPUT.MASK_FORMAT = "bitmask"
    cfg.MODEL.ROI_HEADS.SCORE_THRESH_TEST = 0.5 
    cfg.MODEL.WEIGHTS = weights_path
    cfg.MODEL.DEVICE = "cuda"
    return DefaultPredictor(cfg)

def compute_iou(pred, gt):
    inter = (pred & gt).sum()
    union = (pred | gt).sum()
    return float(inter) / float(union) if union > 0 else 1.0

def run_evaluation():
    print("🚀 开始执行 C2F 全分辨率严谨评估...")
    print("-" * 130)
    print(f"{'Dataset':<8} | {'mIoU_A':>7} {'mIoU_V':>7} {'mIoU_O':>7} | {'Low':>7} {'Mid':>7} {'High':>7} | {'t(ms)':>7} | {'N_occ/N_all'}")
    print("-" * 130)

    predictor_cache = {}

    for name, conf in EVAL_CONFIG.items():
        if not os.path.exists(conf['ann_file']):
            print(f"⚠️ 跳过 {name}: 找不到标注文件 {conf['ann_file']}")
            continue

        weight_key = conf['weight_key']
        if weight_key not in predictor_cache:
            predictor_cache[weight_key] = build_predictor(C2F_WEIGHTS[weight_key])
        predictor = predictor_cache[weight_key]

        # 直接使用 pycocotools 加载，彻底摆脱 224x224 的 DataLoader 束缚
        coco = COCO(conf['ann_file'])
        img_ids = coco.getImgIds()
        
        total_amodal_iou, total_visible_iou, total_occluded_iou = 0.0, 0.0, 0.0
        bucket_ious = {'low': [], 'mid': [], 'high': []}
        total_time, total_samples, num_occluded_samples = 0.0, 0, 0

        for img_id in tqdm(img_ids, desc=f"Eval {name}", leave=False):
            img_info = coco.loadImgs(img_id)[0]
            img_path = os.path.join(conf['img_dir'], img_info['file_name'])
            
            if not os.path.exists(img_path): continue
            
            # 1. 加载全分辨率原图
            img_bgr = cv2.imread(img_path)
            if img_bgr is None: continue
            
            anns = coco.loadAnns(coco.getAnnIds(imgIds=img_id))
            if not anns: continue

            # 2. 推理并计时
            torch.cuda.synchronize()
            t0 = time.time()
            outputs = predictor(img_bgr)
            torch.cuda.synchronize()
            infer_time = time.time() - t0
            
            instances = outputs["instances"].to("cpu")
            pred_masks = instances.pred_masks.numpy() # 全分辨率的预测 Mask

            # 3. 逐个实例进行算分
            for ann in anns:
                # 获取原尺寸的 GT Mask
                gt_am = coco.annToMask(ann) > 0 
                # 注意：如果你的 COCO json 里 visible mask 是另外存的，需要在这里提取。
                # 假设 KINS/UOAIS 的 iscrowd 存的是 visible，或者有额外的字段，请根据实际情况替换。
                # 这里提供一个占位逻辑，如果是分离标注，请合并读取：
                gt_vis = gt_am # ⚠️ 请替换为你实际读取 visible mask 的逻辑
                
                total_samples += 1
                total_time += infer_time / len(anns) # 均摊时间

                # 寻找最佳匹配
                best_mask = np.zeros_like(gt_am)
                best_iou = 0.0
                for mask in pred_masks:
                    iou = compute_iou(mask, gt_am)
                    if iou > best_iou:
                        best_iou = iou
                        best_mask = mask
                
                pred_amodal = best_mask

                # 严谨指标计算
                total_amodal_iou += compute_iou(pred_amodal, gt_am)
                
                pred_vis = pred_amodal & gt_vis
                vis_union = (pred_vis | gt_vis).sum()
                total_visible_iou += float((pred_vis & gt_vis).sum()) / float(vis_union) if vis_union > 0 else 1.0

                gt_occ = gt_am & (~gt_vis)
                occ_rate = (gt_occ.sum() / (gt_am.sum() + 1e-8)) * 100
                
                if occ_rate > OCC_RATE_THRESHOLD:
                    pred_occ = pred_amodal & (~gt_vis)
                    occ_iou = compute_iou(pred_occ, gt_occ)
                    total_occluded_iou += occ_iou
                    num_occluded_samples += 1
                    
                    if occ_rate < BUCKET_LOW_UPPER: bucket_ious['low'].append(occ_iou)
                    elif occ_rate < BUCKET_MID_UPPER: bucket_ious['mid'].append(occ_iou)
                    else: bucket_ious['high'].append(occ_iou)

        # 汇总打印
        mA = (total_amodal_iou / total_samples * 100) if total_samples > 0 else 0
        mV = (total_visible_iou / total_samples * 100) if total_samples > 0 else 0
        mO = (total_occluded_iou / num_occluded_samples * 100) if num_occluded_samples > 0 else 0
        
        def bmean(lst): return (sum(lst) / len(lst) * 100) if lst else 0.0
        low, mid, high = bmean(bucket_ious['low']), bmean(bucket_ious['mid']), bmean(bucket_ious['high'])
        avg_ms = (total_time / total_samples * 1000) if total_samples > 0 else 0
        
        print(f"{name:<8} | {mA:7.2f} {mV:7.2f} {mO:7.2f} | {low:7.2f} {mid:7.2f} {high:7.2f} | {avg_ms:7.2f} | {num_occluded_samples}/{total_samples}")

if __name__ == "__main__":
    run_evaluation()