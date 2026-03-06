import os
import shutil
import yaml
import numpy as np
import cv2
import json
from tqdm import tqdm
from pycocotools.coco import COCO
from pycocotools import mask as maskUtils
from ultralytics import YOLO

# ================= 配置区域 =================
UOAIS_JSON = '/root/siton-data-848d3dd7b4fb4dd0a2b10bfcdc507667/UOAIS_data/UOAIS-Sim/annotations/coco_anns_uoais_sim_train.json'
UOAIS_IMG_ROOT = '/root/siton-data-848d3dd7b4fb4dd0a2b10bfcdc507667/UOAIS_data/UOAIS-Sim/train'

OUTPUT_ROOT = "/root/siton-data-848d3dd7b4fb4dd0a2b10bfcdc507667/yolo_projects"
DATASET_DIR = os.path.join(OUTPUT_ROOT, "uoais_yolo_amodal_fusion") # 新目录

def get_binary_mask(ann, key, height, width):
    """辅助函数：从 RLE 或 Polygon 获取二进制掩码"""
    if key not in ann:
        return np.zeros((height, width), dtype=np.uint8)
    
    seg = ann[key]
    if isinstance(seg, list): # Polygon
        # cocotools 需要 RLE 才能转 mask，或者用 cv2 draw
        rles = maskUtils.frPyObjects(seg, height, width)
        rle = maskUtils.merge(rles)
        return maskUtils.decode(rle)
    elif isinstance(seg, dict): # RLE
        return maskUtils.decode(seg)
    return np.zeros((height, width), dtype=np.uint8)

def regenerate_labels_fusion():
    print(f"🚀 Regenerating YOLO labels by FUSING (Visible + Occluded)...")
    
    img_dir = os.path.join(DATASET_DIR, "images/train")
    lbl_dir = os.path.join(DATASET_DIR, "labels/train")
    
    if os.path.exists(DATASET_DIR): shutil.rmtree(DATASET_DIR)
    os.makedirs(img_dir, exist_ok=True)
    os.makedirs(lbl_dir, exist_ok=True)
    
    coco = COCO(UOAIS_JSON)
    img_ids = coco.getImgIds()
    
    print("🔄 Processing masks...")
    for img_id in tqdm(img_ids):
        img_info = coco.loadImgs(img_id)[0]
        h, w = img_info['height'], img_info['width']
        rel_path = img_info['file_name']
        
        # 1. 链接图片
        src_img = os.path.join(UOAIS_IMG_ROOT, rel_path)
        dst_img = os.path.join(img_dir, rel_path)
        os.makedirs(os.path.dirname(dst_img), exist_ok=True)
        if not os.path.exists(dst_img):
            os.symlink(src_img, dst_img)
            
        # 2. 生成融合标签
        txt_rel_path = os.path.splitext(rel_path)[0] + ".txt"
        dst_lbl = os.path.join(lbl_dir, txt_rel_path)
        os.makedirs(os.path.dirname(dst_lbl), exist_ok=True)
        
        ann_ids = coco.getAnnIds(imgIds=img_id)
        anns = coco.loadAnns(ann_ids)
        
        with open(dst_lbl, 'w') as f:
            for ann in anns:
                try:
                    # 🔥 核心逻辑：Amodal = Visible U Occluded 🔥
                    # 1. 获取 Visible Mask
                    # 尝试用 visible_mask，如果没有就用 segmentation
                    vis_key = 'visible_mask' if 'visible_mask' in ann else 'segmentation'
                    m_vis = get_binary_mask(ann, vis_key, h, w)
                    
                    # 2. 获取 Occluded Mask
                    m_occ = get_binary_mask(ann, 'occluded_mask', h, w)
                    
                    # 3. 合并 (Logical OR)
                    m_amodal = np.logical_or(m_vis, m_occ).astype(np.uint8)
                    
                    # 4. 提取轮廓转 YOLO
                    contours, _ = cv2.findContours(m_amodal, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                    
                    for cnt in contours:
                        if cv2.contourArea(cnt) < 20: continue
                        cnt = cv2.approxPolyDP(cnt, 1.0, True)
                        if len(cnt) < 3: continue
                        
                        coords = cnt.flatten().astype(float)
                        coords[0::2] /= w
                        coords[1::2] /= h
                        coords = np.clip(coords, 0, 1)
                        
                        f.write(f"0 {' '.join(f'{x:.6f}' for x in coords)}\n")
                except Exception as e:
                    # print(f"Error: {e}") 
                    continue

    # 3. 生成 YAML
    yaml_data = {
        'path': DATASET_DIR,
        'train': "images/train", 
        'val': "images/train", 
        'names': {0: 'object'}
    }
    yaml_path = os.path.join(DATASET_DIR, "uoais_amodal_fusion.yaml")
    with open(yaml_path, 'w') as f:
        yaml.dump(yaml_data, f)
        
    return yaml_path

def train_new(yaml_path):
    print("🔥 Starting Retraining on FUSED AMODAL Masks...")
    # 记得改回 Medium !
    model = YOLO('yolo26m-seg.pt') 
    
    model.train(
        data=yaml_path,
        epochs=30,
        imgsz=640,
        batch=32, 
        project=os.path.join(OUTPUT_ROOT, "runs"),
        name="UOAIS_YOLO26_AMODAL_FUSION", # 最终版名字
        exist_ok=True
    )

if __name__ == "__main__":
    yaml_path = regenerate_labels_fusion()
    train_new(yaml_path)