import os
import shutil
import yaml
import numpy as np
import cv2
import json
import sys
from tqdm import tqdm
from pycocotools.coco import COCO
from pycocotools import mask as maskUtils
from ultralytics import YOLO

# ================= 配置区域 =================
UOAIS_JSON = '/root/siton-data-848d3dd7b4fb4dd0a2b10bfcdc507667/UOAIS_data/UOAIS-Sim/annotations/coco_anns_uoais_sim_train.json'
UOAIS_IMG_ROOT = '/root/siton-data-848d3dd7b4fb4dd0a2b10bfcdc507667/UOAIS_data/UOAIS-Sim/train'

OUTPUT_ROOT = "/root/siton-data-848d3dd7b4fb4dd0a2b10bfcdc507667/yolo_projects"
DATASET_DIR = os.path.join(OUTPUT_ROOT, "uoais_yolo_robust_fusion") # 换个新名字，防止缓存干扰

def robust_get_mask(ann, key, h, w):
    """强力解码函数，专治各种不服的 RLE 格式"""
    if key not in ann:
        return np.zeros((h, w), dtype=np.uint8)
    
    seg = ann[key]
    
    try:
        # 1. 如果是 Polygon (List)
        if isinstance(seg, list):
            rles = maskUtils.frPyObjects(seg, h, w)
            rle = maskUtils.merge(rles)
            return maskUtils.decode(rle)
        
        # 2. 如果是 RLE (Dict)
        elif isinstance(seg, dict):
            # 关键修正：如果是 list 类型的 counts (Uncompressed RLE)，必须先 frPyObjects
            if isinstance(seg.get('counts'), list):
                rle = maskUtils.frPyObjects([seg], h, w)[0]
            else:
                rle = seg
            return maskUtils.decode(rle)
            
    except Exception as e:
        # print(f"Decode error: {e}")
        pass
        
    return np.zeros((h, w), dtype=np.uint8)

def regenerate_labels_robust():
    print(f"🚀 Regenerating YOLO labels with ROBUST FUSION...")
    
    # 清理旧数据
    if os.path.exists(DATASET_DIR): shutil.rmtree(DATASET_DIR)
    
    img_dest = os.path.join(DATASET_DIR, "images/train")
    lbl_dest = os.path.join(DATASET_DIR, "labels/train")
    os.makedirs(img_dest, exist_ok=True)
    os.makedirs(lbl_dest, exist_ok=True)
    
    coco = COCO(UOAIS_JSON)
    img_ids = coco.getImgIds()
    
    total_occ_pixels = 0
    debug_saved = False
    
    print("🔄 Processing masks...")
    for img_id in tqdm(img_ids):
        img_info = coco.loadImgs(img_id)[0]
        h, w = img_info['height'], img_info['width']
        rel_path = img_info['file_name']
        
        # 1. 链接图片
        src_path = os.path.join(UOAIS_IMG_ROOT, rel_path)
        dst_path = os.path.join(img_dest, rel_path)
        os.makedirs(os.path.dirname(dst_path), exist_ok=True)
        if not os.path.exists(dst_path):
            os.symlink(src_path, dst_path)
            
        # 2. 处理标注
        txt_path = os.path.join(lbl_dest, os.path.splitext(rel_path)[0] + ".txt")
        os.makedirs(os.path.dirname(txt_path), exist_ok=True)
        
        ann_ids = coco.getAnnIds(imgIds=img_id)
        anns = coco.loadAnns(ann_ids)
        
        lines = []
        img_has_occlusion = False
        
        # 为了 Debug，我们需要把 mask 画出来
        debug_vis_mask = np.zeros((h, w), dtype=np.uint8) if not debug_saved else None
        
        for ann in anns:
            # 获取可见 (尝试多种 key)
            vis_key = 'visible_mask' if 'visible_mask' in ann else 'segmentation'
            m_vis = robust_get_mask(ann, vis_key, h, w)
            
            # 获取遮挡
            m_occ = robust_get_mask(ann, 'occluded_mask', h, w)
            
            # 统计遮挡像素 (确保我们真的读到了！)
            occ_area = m_occ.sum()
            total_occ_pixels += occ_area
            if occ_area > 0: img_has_occlusion = True
            
            # 合并
            m_amodal = np.logical_or(m_vis, m_occ).astype(np.uint8)
            
            # Debug 可视化
            if not debug_saved and occ_area > 100:
                # 灰色: Visible, 红色: Occluded
                debug_vis_mask[m_vis > 0] = 128
                debug_vis_mask[m_occ > 0] = 255
            
            # 转 YOLO
            contours, _ = cv2.findContours(m_amodal, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            for cnt in contours:
                if cv2.contourArea(cnt) < 20: continue
                cnt = cv2.approxPolyDP(cnt, 1.0, True)
                if len(cnt) < 3: continue
                
                coords = cnt.flatten().astype(float)
                coords[0::2] /= w
                coords[1::2] /= h
                coords = np.clip(coords, 0, 1)
                lines.append(f"0 {' '.join(f'{x:.6f}' for x in coords)}\n")
        
        if lines:
            with open(txt_path, 'w') as f:
                f.writelines(lines)
                
        # 保存一张 Debug 图看看
        if not debug_saved and img_has_occlusion:
            print(f"📸 Saving debug visualization to 'debug_fusion_check.jpg'...")
            # 读原图
            img_bgr = cv2.imread(src_path)
            if img_bgr is not None and debug_vis_mask is not None:
                # 叠加 Mask
                overlay = img_bgr.copy()
                overlay[debug_vis_mask == 128] = [0, 255, 0] # 绿: Visible
                overlay[debug_vis_mask == 255] = [0, 0, 255] # 红: Occluded
                cv2.addWeighted(overlay, 0.6, img_bgr, 0.4, 0, img_bgr)
                cv2.imwrite("debug_fusion_check.jpg", img_bgr)
                debug_saved = True

    print(f"\n📊 Total Occluded Pixels Detected: {total_occ_pixels}")
    if total_occ_pixels == 0:
        print("❌ CRITICAL ERROR: Still no occlusion detected! Check dataset keys or format.")
        sys.exit(1)
    else:
        print("✅ Success! Occlusion data extracted correctly.")

    # 生成 YAML
    yaml_data = {
        'path': DATASET_DIR,
        'train': "images/train", 
        'val': "images/train", 
        'names': {0: 'object'}
    }
    yaml_path = os.path.join(DATASET_DIR, "uoais_robust.yaml")
    with open(yaml_path, 'w') as f:
        yaml.dump(yaml_data, f)
        
    return yaml_path

def train_final(yaml_path):
    print("🔥 Starting Final Training (Robust Fusion)...")
    model = YOLO('yolo26m-seg.pt') 
    
    model.train(
        data=yaml_path,
        epochs=30,
        imgsz=640,
        batch=32, 
        project=os.path.join(OUTPUT_ROOT, "runs"),
        name="UOAIS_YOLO26_ROBUST", # 名字一定要换
        exist_ok=True
    )

if __name__ == "__main__":
    yaml_path = regenerate_labels_robust()
    train_final(yaml_path)