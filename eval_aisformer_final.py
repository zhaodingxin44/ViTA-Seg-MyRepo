import sys
import os
import torch
import numpy as np
import cv2
import json
import yaml
import glob
from tqdm import tqdm
import pycocotools.mask as mask_util

# ================= 🔧 1. 绝对路径配置 =================
PROJECT_ROOT = "/root/siton-data-848d3dd7b4fb4dd0a2b10bfcdc507667"

# 模型路径
LOG_DIR = os.path.join(PROJECT_ROOT, "system_offload/ViTA-Seg/logs/uoais_0209_2159")
WEIGHTS_FILE = os.path.join(LOG_DIR, "model_final.pth")

# 数据集
JSON_FILE = os.path.join(PROJECT_ROOT, "UOAIS_data/UOAIS-Sim/annotations/coco_anns_uoais_sim_val.json")
# 默认图片路径 (会被自动修正)
DEFAULT_IMAGE_ROOT = os.path.join(PROJECT_ROOT, "UOAIS_data/UOAIS-Sim/val")

# 库路径
AISFORMER_PATH = os.path.join(PROJECT_ROOT, "AIS_Competition/AISFormer")

# ================= 🔧 2. 环境注入 =================
print(f"📚 Adding AISFormer to path: {AISFORMER_PATH}")
if AISFORMER_PATH not in sys.path:
    sys.path.insert(0, AISFORMER_PATH)

try:
    from detectron2.engine import DefaultPredictor
    from detectron2.config import get_cfg
    from detectron2.config import CfgNode as CN 
except ImportError as e:
    print(f"\n❌ Critical Error: Could not import detectron2. Run in 'aisformer' env.")
    raise e

# ================= 🛡️ 3. 配置加载器 (修复 MASK_ON) =================
def setup_config():
    cfg = get_cfg()
    
    # 注入 AISFormer 参数
    cfg.MODEL.AISFormer = CN()
    cfg.MODEL.AISFormer.USE = True
    cfg.MODEL.AISFormer.ENABLE = True
    cfg.MODEL.AISFormer.JUSTIFY_LOSS = True
    cfg.MODEL.AISFormer.MASK_LOSS_ONLY = False
    cfg.MODEL.AISFormer.N_LAYERS = 1
    cfg.MODEL.AISFormer.N_HEADS = 2
    cfg.MODEL.AISFormer.BO_LOSS = False
    cfg.MODEL.AISFormer.AMODAL_EVAL = True
    
    cfg.DICE_LOSS = False
    cfg.SOLVER.OPTIMIZER = "AdamW"
    cfg.MODEL.ROI_MASK_HEAD.CUSTOM_NAME = 'AISFormer'
    cfg.MODEL.ROI_MASK_HEAD.VERSION = 0
    cfg.MODEL.ALL_LAYERS_ROI_POOLING = False
    
    # 🔥🔥🔥 关键修复：强制开启 Mask 分支 🔥🔥🔥
    cfg.MODEL.MASK_ON = True  
    
    base_yaml = os.path.join(AISFORMER_PATH, "configs/Base-RCNN-FPN-KINS.yaml")
    if os.path.exists(base_yaml):
        try:
            cfg.merge_from_file(base_yaml)
        except ValueError:
            with open(base_yaml, 'r') as f:
                raw_yaml = yaml.safe_load(f)
            if 'MODEL' in raw_yaml:
                m = raw_yaml['MODEL']
                if 'META_ARCHITECTURE' in m: cfg.MODEL.META_ARCHITECTURE = m['META_ARCHITECTURE']
                if 'BACKBONE' in m: cfg.MODEL.BACKBONE.NAME = m['BACKBONE'].get('NAME', cfg.MODEL.BACKBONE.NAME)
                if 'ROI_HEADS' in m: cfg.MODEL.ROI_HEADS.NAME = m['ROI_HEADS'].get('NAME', cfg.MODEL.ROI_HEADS.NAME)
                if 'RESNETS' in m: cfg.MODEL.RESNETS.DEPTH = m['RESNETS'].get('DEPTH', 50)

    cfg.MODEL.WEIGHTS = WEIGHTS_FILE
    cfg.MODEL.ROI_HEADS.NUM_CLASSES = 1
    cfg.INPUT.MASK_FORMAT = "bitmask"
    cfg.MODEL.ROI_HEADS.SCORE_THRESH_TEST = 0.5 
    cfg.MODEL.DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    return cfg

# ================= 🧠 4. 核心计算逻辑 =================
def decode_mask(seg_data, h, w):
    if isinstance(seg_data, list): 
        rles = mask_util.frPyObjects(seg_data, h, w)
        rle = mask_util.merge(rles)
    elif isinstance(seg_data, dict): 
        rle = seg_data
    else:
        return np.zeros((h, w), dtype=np.uint8)
    return mask_util.decode(rle).astype(np.uint8)

def calculate_metrics_aligned(pred_mask, gt_amodal, gt_visible):
    stats = {'ai': 0, 'au': 0, 'vi': 0, 'vu': 0, 'oi': 0, 'ou': 0}
    i_a = (pred_mask & gt_amodal).sum()
    u_a = (pred_mask | gt_amodal).sum()
    stats['ai'] = i_a
    stats['au'] = u_a

    pred_vis = pred_mask & gt_visible
    i_v = (pred_vis & gt_visible).sum()
    u_v = (pred_vis | gt_visible).sum()
    stats['vi'] = i_v
    stats['vu'] = u_v

    gt_occ = gt_amodal & (1 - gt_visible)
    if gt_occ.sum() > 20:
        pred_occ = pred_mask & (1 - gt_visible)
        i_o = (pred_occ & gt_occ).sum()
        u_o = (pred_occ | gt_occ).sum()
        stats['oi'] = i_o
        stats['ou'] = u_o
    return stats, gt_occ.sum(), gt_amodal.sum()

# ================= 🕵️ 5. 智能路径修复 =================
def locate_real_image_root(json_file, default_root):
    print("🕵️  Diagnosing image paths...")
    if not os.path.exists(json_file): return default_root
    with open(json_file, 'r') as f: data = json.load(f)
    if not data['images']: return default_root
    
    sample_rel_path = data['images'][0]['file_name']
    sample_basename = os.path.basename(sample_rel_path)
    
    # 1. Check Default
    check_path = os.path.join(default_root, sample_rel_path) # Try full rel path
    if os.path.exists(check_path): return default_root
    
    # 2. Search
    print(f"⚠️  Image not found at default. Searching for '{sample_basename}'...")
    search_pattern = os.path.join(PROJECT_ROOT, "**", sample_basename)
    found_files = glob.glob(search_pattern, recursive=True)
    
    if found_files:
        real_file_path = found_files[0]
        real_root = os.path.dirname(real_file_path)
        # Correct if json has subdirs
        if "/" in sample_rel_path and sample_rel_path != sample_basename:
            subdir = os.path.dirname(sample_rel_path)
            if real_root.endswith(subdir):
                real_root = real_root[:-len(subdir)].rstrip("/")
        print(f"✅ Found real image root: {real_root}")
        return real_root
    
    return default_root

# ================= 🚀 6. 主程序 =================
def main():
    print(f"🔍 Checking weights: {WEIGHTS_FILE}")
    if not os.path.exists(WEIGHTS_FILE):
        print(f"❌ Error: Model weights NOT found.")
        return

    # 1. 修正路径
    IMAGE_ROOT = locate_real_image_root(JSON_FILE, DEFAULT_IMAGE_ROOT)
    
    # 2. 加载模型
    cfg = setup_config()
    print("🚀 Initializing Predictor...")
    predictor = DefaultPredictor(cfg)
    
    # 3. 加载数据
    print(f"📂 Loading Annotations...")
    with open(JSON_FILE, 'r') as f:
        coco_data = json.load(f)
    
    imgs_info = {img['id']: img for img in coco_data['images']}
    img_to_anns = {}
    for ann in coco_data['annotations']:
        img_id = ann['image_id']
        if img_id not in img_to_anns: img_to_anns[img_id] = []
        img_to_anns[img_id].append(ann)

    print(f"🖼️  Evaluating on {len(imgs_info)} images using root: {IMAGE_ROOT}")

    total_stats = {'ai': 0, 'au': 0, 'vi': 0, 'vu': 0, 'oi': 0, 'ou': 0}
    buckets = {'low': {'i':0,'u':0}, 'mid': {'i':0,'u':0}, 'high': {'i':0,'u':0}}

    for img_id, img_info in tqdm(imgs_info.items()):
        file_name = img_info['file_name']
        
        # 路径拼接
        if "/" in file_name:
            full_path_a = os.path.join(IMAGE_ROOT, file_name)
            full_path_b = os.path.join(IMAGE_ROOT, os.path.basename(file_name))
            img_path = full_path_a if os.path.exists(full_path_a) else full_path_b
        else:
            img_path = os.path.join(IMAGE_ROOT, file_name)
            
        im = cv2.imread(img_path)
        if im is None: continue
        h, w = im.shape[:2]
        
        # 推理
        outputs = predictor(im)
        pred_instances = outputs["instances"].to("cpu")
        
        # 🔥 兼容性修复：尝试获取 amodal mask 或者普通 mask
        if hasattr(pred_instances, 'pred_amodal_masks'):
            pred_masks = pred_instances.pred_amodal_masks.numpy()
        elif hasattr(pred_instances, 'pred_masks'):
            pred_masks = pred_instances.pred_masks.numpy()
        else:
            # 这种情况通常说明 MASK_ON 还是没生效，或者没检测到物体
            if len(pred_instances) > 0:
                print(f"⚠️ Found instances but NO MASKS. Available fields: {pred_instances.get_fields().keys()}")
                break # Stop to debug
            continue # 检测为空，跳过

        pred_masks = pred_masks.astype(np.uint8)
        
        anns = img_to_anns.get(img_id, [])
        if not anns: continue

        for ann in anns:
            gt_amodal = decode_mask(ann['segmentation'], h, w)
            if 'visible_mask' in ann:
                gt_visible = decode_mask(ann['visible_mask'], h, w)
            else:
                gt_visible = gt_amodal.copy()

            if gt_amodal.sum() == 0: continue

            best_iou = 0
            best_pred_mask = np.zeros((h, w), dtype=np.uint8)
            
            if len(pred_masks) > 0:
                for p_mask in pred_masks:
                    # 确保维度匹配
                    if p_mask.ndim == 3: p_mask = p_mask[0] 
                    
                    intersection = (p_mask & gt_amodal).sum()
                    union = (p_mask | gt_amodal).sum()
                    iou = intersection / union if union > 0 else 0
                    if iou > best_iou:
                        best_iou = iou
                        best_pred_mask = p_mask

            s, occ_area, amodal_area = calculate_metrics_aligned(best_pred_mask, gt_amodal, gt_visible)
            
            for k in total_stats: total_stats[k] += s[k]
            
            if amodal_area > 0 and s['ou'] > 0:
                occ_rate = occ_area / amodal_area
                if occ_rate < 0.30:   buckets['low']['i'] += s['oi']; buckets['low']['u'] += s['ou']
                elif occ_rate < 0.60: buckets['mid']['i'] += s['oi']; buckets['mid']['u'] += s['ou']
                else:                 buckets['high']['i'] += s['oi']; buckets['high']['u'] += s['ou']

    def calc_iou(i, u): return (i / u * 100) if u > 0 else 0.0
    
    print("\n" + "="*60)
    print(f"🏆 AISFormer (V36) Evaluation Result")
    print("="*60)
    
    m_a = calc_iou(total_stats['ai'], total_stats['au'])
    m_v = calc_iou(total_stats['vi'], total_stats['vu'])
    m_o = calc_iou(total_stats['oi'], total_stats['ou'])
    
    print(f"🔵 mIoU (Amodal)   : {m_a:.2f}%")
    print(f"🟢 mIoU (Visible)  : {m_v:.2f}%")
    print(f"🔴 mIoU (Occluded) : {m_o:.2f}%")
    
    print("-" * 60)
    print("🧩 Occlusion Severity Analysis (For rr(3) Table 1)")
    print(f"   Low (<30%)      : {calc_iou(buckets['low']['i'], buckets['low']['u']):.2f}%")
    print(f"   Mid (30-60%)    : {calc_iou(buckets['mid']['i'], buckets['mid']['u']):.2f}%")
    print(f"   High (>60%)     : {calc_iou(buckets['high']['i'], buckets['high']['u']):.2f}%")
    print("="*60)

if __name__ == "__main__":
    main()