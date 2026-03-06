import torch
import cv2
from torch.utils.data import Dataset
from torchvision import transforms
from PIL import Image
import os
import json
import numpy as np
import pickle
from typing import Dict, List
import glob # 记得在文件头部导入这个

try:
    from pycocotools import mask as coco_mask
    PYCOCOTOOLS_AVAILABLE = True
except ImportError:
    PYCOCOTOOLS_AVAILABLE = False
    print("Warning: pycocotools not available.")

class BaseDataset(Dataset):
    """Base class for all amodal datasets to handle common logic"""
    def decode_any_mask(self, seg_data, h, w):
        """Robust decoding for RLE, Polygon, or mixed formats"""
        mask = np.zeros((h, w), dtype=np.uint8)
        if not seg_data: return mask
        
        try:
            # 1. RLE Format (dict)
            if isinstance(seg_data, dict) and 'counts' in seg_data:
                if PYCOCOTOOLS_AVAILABLE:
                    m = coco_mask.decode(seg_data)
                    if m.shape != (h, w): m = cv2.resize(m, (w, h), interpolation=cv2.INTER_NEAREST)
                    return m
            
            # 2. Polygon Format (list)
            elif isinstance(seg_data, list):
                # 扁平列表 [x1, y1, ...] 转为 [[x1, y1, ...]]
                if len(seg_data) > 0 and isinstance(seg_data[0], (int, float)):
                    seg_data = [seg_data]
                
                if PYCOCOTOOLS_AVAILABLE:
                    rles = coco_mask.frPyObjects(seg_data, h, w)
                    rle = coco_mask.merge(rles)
                    return coco_mask.decode(rle)
                else:
                    # Fallback cv2
                    for poly in seg_data:
                        pts = np.array(poly).reshape((-1, 2)).astype(np.int32)
                        cv2.fillPoly(mask, [pts], 1)
                    return mask
        except Exception as e:
            # print(f"Warning: Mask decode failed: {e}")
            pass
        return mask

    def process_data(self, image, amodal, visible, bbox, target_size=(224, 224)):
        # BBox format fix: [x,y,w,h] -> [x1,y1,x2,y2]
        x, y, w, h = bbox
        
        # Padding
        pad = max(w, h) * 0.2
        img_w, img_h = image.size
        x1 = max(0, int(x - pad))
        y1 = max(0, int(y - pad))
        x2 = min(img_w, int(x + w + pad))
        y2 = min(img_h, int(y + h + pad))
        
        # Crop
        img_crop = image.crop((x1, y1, x2, y2)).resize(target_size, Image.BILINEAR)
        
        # Mask Crop & Resize
        vis_crop = visible[y1:y2, x1:x2]
        amo_crop = amodal[y1:y2, x1:x2]
        
        vis_res = cv2.resize(vis_crop, target_size, interpolation=cv2.INTER_NEAREST)
        amo_res = cv2.resize(amo_crop, target_size, interpolation=cv2.INTER_NEAREST)
        
        # To Tensor
        img_tensor = transforms.ToTensor()(img_crop)
        norm = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        img_tensor = norm(img_tensor)
        
        return (
            img_tensor,
            torch.from_numpy(vis_res).float().unsqueeze(0),
            torch.from_numpy(amo_res).float().unsqueeze(0)
        )

# =========================================================================
# ✅ 修复版 KINS Dataset (支持 inmodal_seg)
# =========================================================================
class KINSDataset(BaseDataset):
    def __init__(self, root_dir, annotation_file, split='train', fusion_file=None, target_size=(224, 224), enlarge_coef=None):
        self.root_dir = root_dir
        self.img_dir = os.path.join(root_dir, "testing/image_2" if split != 'train' else "training/image_2")
        self.split = split
        with open(annotation_file, 'r') as f: self.coco = json.load(f)
        self.images = {i['id']: i for i in self.coco['images']}
        self.anns = [a for a in self.coco['annotations'] if not a.get('iscrowd', 0)]
        print(f"✅ KINS ({split}): Loaded {len(self.anns)} anns. (Fixed Key Logic)")

    def __len__(self): return len(self.anns)
    
    def __getitem__(self, idx):
        ann = self.anns[idx]
        img_info = self.images[ann['image_id']]
        h, w = img_info['height'], img_info['width']
        
        # 1. Amodal Mask
        amodal = self.decode_any_mask(ann.get('segmentation'), h, w)
        
        # 2. Visible Mask (关键修复点)
        # 优先找 'inmodal_seg' (这是 check_keys.py 确认的 KINS 真实 key)
        # 其次找 'i_segm', 最后找 'visible_mask'
        vis_data = ann.get('inmodal_seg', ann.get('i_segm', ann.get('visible_mask')))
        
        if vis_data:
            visible = self.decode_any_mask(vis_data, h, w)
        else:
            # 只有在真找不到时才 Fallback，并尽量不要这么做
            visible = amodal.copy() 

        # 3. Load Image
        path = os.path.join(self.img_dir, img_info['file_name'])
        image = Image.open(path).convert('RGB')
        
        # 4. Process
        bbox = ann.get('i_bbox', ann.get('bbox', [0,0,100,100]))
        img_t, vis_t, amo_t = self.process_data(image, amodal, visible, bbox)
        
        return {
            'image': img_t, 'visible_mask': vis_t, 'amodal_mask': amo_t,
            'dataset': 'kins', 'occlude_rate': ann.get('occlude_rate', 0.0)
        }

# =========================================================================
# ✅ 修复版 COCOA Dataset (支持 Regions)
# =========================================================================
# =========================================================================
# ✅ 终极修复版 COCOA Dataset (Instance Split + Painter's Algo)
# =========================================================================
class COCOADataset(BaseDataset):
    def __init__(self, root_dir, annotation_file, split='train', target_size=(224, 224)):
        self.root_dir = root_dir
        self.split = split
        self.target_size = target_size
        
        with open(annotation_file, 'r') as f: 
            raw_data = json.load(f)
            
        self.images = {i['id']: i for i in raw_data['images']}
        self.raw_anns = raw_data['annotations']
        
        # 🔥 核心改变 1: Flatten 操作
        # 将 "每张图的标注" 拆解为 "每个物体的标注"
        self.instance_list = []
        
        print(f"🔄 Flattening COCOA {split} dataset...")
        for img_ann in self.raw_anns:
            image_id = img_ann['image_id']
            if 'regions' not in img_ann: continue
            
            # 获取该图所有 regions 的 mask (为了计算遮挡)
            # 假设 regions 列表顺序就是深度顺序 (index大 = 在前面/Foregound)
            # 或者我们需要读取 'depth_constraint'，这里简化使用 list order
            regions_data = []
            img_h, img_w = self.images[image_id]['height'], self.images[image_id]['width']
            
            for idx, r in enumerate(img_ann['regions']):
                if 'segmentation' not in r: continue
                # 预先解码 mask，为了后续计算 IOA
                # 注意：这会消耗内存，如果内存不够，可以在 getitem 里动态算
                # 这里为了简单，存 meta 信息，getitem 里算
                regions_data.append({
                    'region_idx': idx,
                    'meta': r,
                    'image_id': image_id
                })
            
            # 将每个 region 作为一个独立的训练样本
            for r_item in regions_data:
                # 只有当前 region 是由 valid polygon/rle 组成时才加入
                self.instance_list.append({
                    'target_region': r_item,
                    'all_regions': regions_data # 存引用，用于动态计算遮挡
                })
                
        print(f"✅ COCOA ({split}): Flattened {len(self.raw_anns)} images -> {len(self.instance_list)} instances.")

    def __len__(self): return len(self.instance_list)
    
    def __getitem__(self, idx):
        item = self.instance_list[idx]
        target = item['target_region']
        all_regions_in_image = item['all_regions']
        
        img_info = self.images[target['image_id']]
        h, w = img_info['height'], img_info['width']
        
        # 1. Decode Target Amodal Mask
        amodal = self.decode_any_mask(target['meta']['segmentation'], h, w)
        
        # 2. Compute Visible Mask (Painter's Algorithm)
        # 逻辑：Visible = Amodal - Union(All Occluders)
        # 假设：List 中 index 更大的 region 遮挡 index 更小的 region (Back-to-Front)
        # 这在 COCOA 中通常成立 (layers)
        
        target_idx = target['region_idx']
        occluder_mask = np.zeros((h, w), dtype=np.uint8)
        
        has_occluder = False
        for other in all_regions_in_image:
            # 只考虑 list 顺序在它后面的 (前景)
            if other['region_idx'] > target_idx:
                m = self.decode_any_mask(other['meta']['segmentation'], h, w)
                occluder_mask = np.maximum(occluder_mask, m)
                has_occluder = True
        
        if has_occluder:
            # Visible = Amodal AND (NOT Occluder)
            visible = cv2.bitwise_and(amodal, cv2.bitwise_not(occluder_mask))
        else:
            visible = amodal.copy()

        # 兜底：如果算出来 visible 没了 (完全遮挡)，或者太小
        if visible.sum() < 10: 
            # 这种样本可能是异常的或者完全被挡住的，
            # 训练时可以选择保留（作为负样本）或者强制 visible=amodal (如果数据只有单层)
            # COCOA 通常不会完全遮挡，这里为了稳健：
            if visible.sum() == 0: visible = amodal.copy() # Fallback

        # 3. Load Image (Retry logic)
        fname = img_info['file_name']
        path = os.path.join(self.root_dir, f"{self.split}2014", fname)
        if not os.path.exists(path): path = os.path.join(self.root_dir, "val2014", fname)
        if not os.path.exists(path): path = os.path.join(self.root_dir, "train2014", fname)
        
        try:
            image = Image.open(path).convert('RGB')
        except:
            # 创建黑图防止崩溃
            image = Image.new('RGB', (w, h))

        # 4. BBox
        pos = np.where(amodal > 0)
        if len(pos[0]) == 0: 
            bbox = [0,0,10,10]
        else:
            y1, x1, y2, x2 = pos[0].min(), pos[1].min(), pos[0].max(), pos[1].max()
            bbox = [x1, y1, x2-x1, y2-y1]
        
        img_t, vis_t, amo_t = self.process_data(image, amodal, visible, bbox)
        
        return {
            'image': img_t, 
            'visible_mask': vis_t, 
            'amodal_mask': amo_t, 
            'dataset': 'cocoa',
            # 计算一下遮挡率用于 debug
            'occlude_rate': 1.0 - (visible.sum() / (amodal.sum() + 1e-6))
        }

# =========================================================================
# ✅ 修复版 UOAIS Dataset (支持 occluded_mask)
# =========================================================================
# 将这个类复制并替换 dataset.py 里原有的 UOAISSimDataset 类

class UOAISSimDataset(BaseDataset):
    def __init__(self, root_dir, annotation_file, split='train', target_size=(224, 224)):
        self.root_dir = root_dir
        self.split = split
        with open(annotation_file, 'r') as f: self.coco = json.load(f)
        self.images = {i['id']: i for i in self.coco['images']}
        # Filter valid
        self.anns = [a for a in self.coco['annotations'] if a.get('area', 0) > 0]
        print(f"✅ UOAIS ({split}): Loaded {len(self.anns)} anns. (Robust Path)")

    def __len__(self): return len(self.anns)
    
    def __getitem__(self, idx):
        ann = self.anns[idx]
        img_info = self.images[ann['image_id']]
        h, w = img_info['height'], img_info['width']
        
        # 1. Amodal
        amodal = self.decode_any_mask(ann.get('segmentation'), h, w)
        
        # 2. Visible
        if 'visible_mask' in ann:
            visible = self.decode_any_mask(ann['visible_mask'], h, w)
        elif 'occluded_mask' in ann:
            occluded = self.decode_any_mask(ann['occluded_mask'], h, w)
            visible = cv2.bitwise_and(amodal, cv2.bitwise_not(occluded))
        else:
            visible = amodal.copy()

        # 3. Robust Image Loading (🔥 修复核心)
        fname = img_info['file_name']
        
        # 定义所有可能的路径组合
        possible_paths = [
            os.path.join(self.root_dir, "images", fname),
            os.path.join(self.root_dir, fname),
            os.path.join(self.root_dir, self.split, fname), # 例如 root/train/fname
            os.path.join(self.root_dir, "bin", "color", os.path.basename(fname)), # 针对 bin/color 结构
        ]
        
        image_path = None
        for p in possible_paths:
            if os.path.exists(p):
                image_path = p
                break
        
        # 如果还是找不到，打印错误并跳过（防止训练中断）
        if image_path is None:
            # print(f"⚠️ Image not found: {fname} (Tried: {possible_paths[0]}...)")
            # 返回全黑图防止崩溃，或者你可以选择 raise Error
            image = Image.new('RGB', (w, h))
        else:
            image = Image.open(image_path).convert('RGB')
        
        img_t, vis_t, amo_t = self.process_data(image, amodal, visible, ann.get('bbox', [0,0,10,10]))
        return {'image': img_t, 'visible_mask': vis_t, 'amodal_mask': amo_t, 'dataset': 'uoais'}

# Backward compatibility
class CombinedDataset(Dataset):
    def __init__(self, datasets):
        self.datasets = datasets
        self.lengths = [len(d) for d in datasets]
        self.offsets = np.cumsum([0] + self.lengths)
    def __len__(self): return sum(self.lengths)
    def __getitem__(self, idx):
        ds_idx = np.searchsorted(self.offsets[1:], idx, side='right')
        return self.datasets[ds_idx][idx - self.offsets[ds_idx]]
# =========================================================================
# ✅ 新增 OSD Dataset (Sim2Real 测试专用)
# =========================================================================



# =========================================================================
# ✅ 最终版 OSD Dataset (支持 PNG 掩码格式)
# =========================================================================
class OSDDataset(BaseDataset):
    def __init__(self, image_root, amodal_root, split='test', target_size=(224, 224)):
        self.image_root = image_root
        self.amodal_root = amodal_root
        self.split = split
        self.target_size = target_size
        
        # 1. 扫描所有的 Amodal PNG 掩码
        # 假设 amodal_root 指向 .../amodal_annotation
        if os.path.isdir(amodal_root):
            self.mask_files = sorted(glob.glob(os.path.join(amodal_root, "*.png")))
        else:
            self.mask_files = []
            print(f"❌ Error: Amodal root is not a directory: {amodal_root}")

        # 2. 自动探测 Visible 或 Occlusion 文件夹 (假设它们是 amodal_annotation 的兄弟目录)
        # OSD 数据集通常结构:
        #   /OSD_Amodal/amodal_annotation/
        #   /OSD_Amodal/visible_annotation/  <-- 我们找这个
        #   /OSD_Amodal/occlusion_annotation/ <-- 或者这个
        parent_dir = os.path.dirname(amodal_root.rstrip('/'))
        
        self.vis_root = os.path.join(parent_dir, "visible_annotation")
        self.occ_root = os.path.join(parent_dir, "occlusion_annotation")
        
        self.has_vis = os.path.exists(self.vis_root)
        self.has_occ = os.path.exists(self.occ_root)
        
        print(f"✅ OSD ({split}): Found {len(self.mask_files)} instances (PNG format).")
        print(f"   📂 Visible Dir Found: {self.has_vis}")
        print(f"   📂 Occlusion Dir Found: {self.has_occ}")
        
        if not self.has_vis and not self.has_occ:
            print("⚠️ Warning: No visible/occlusion masks found! mIoU_O will be 0.0.")

    def __len__(self): return len(self.mask_files)
    
    def __getitem__(self, idx):
        # 1. 获取 Amodal Mask 路径
        mask_path = self.mask_files[idx]
        filename = os.path.basename(mask_path) # e.g., "test27_1.png"
        
        # 2. 解析 Scene ID 以找到原图
        # 文件名格式通常是: {scene_name}_{instance_id}.png
        # 例如: test27_1.png -> scene: test27
        scene_id = filename.rsplit('_', 1)[0]
        
        # 3. 读取 Image
        # 尝试 .png 和 .jpg
        img_path = os.path.join(self.image_root, scene_id + ".png")
        if not os.path.exists(img_path):
            img_path = os.path.join(self.image_root, scene_id + ".jpg")
            
        if os.path.exists(img_path):
            image = Image.open(img_path).convert('RGB')
            w, h = image.size
        else:
            # 找不到图就创个黑图 (防止崩溃)
            h, w = 480, 640 # OSD 标准尺寸
            image = Image.new('RGB', (w, h))

        # 4. 读取 Amodal Mask (PNG -> 0/1)
        # 打开 -> 转灰度 -> 转 numpy -> 二值化
        amodal_mask = np.array(Image.open(mask_path).convert('L'))
        amodal_mask = (amodal_mask > 0).astype(np.uint8)

        # 5. 读取 Visible Mask
        visible_mask = None
        
        if self.has_vis:
            # 尝试找对应的 visible mask
            vis_path = os.path.join(self.vis_root, filename)
            if os.path.exists(vis_path):
                vis_m = np.array(Image.open(vis_path).convert('L'))
                visible_mask = (vis_m > 0).astype(np.uint8)
        
        elif self.has_occ:
            # 如果只有 occlusion mask，则 Vis = Amodal - Occ
            occ_path = os.path.join(self.occ_root, filename)
            if os.path.exists(occ_path):
                occ_m = np.array(Image.open(occ_path).convert('L'))
                occ_m = (occ_m > 0).astype(np.uint8)
                visible_mask = cv2.bitwise_and(amodal_mask, cv2.bitwise_not(occ_m))

        # 如果都没找到，就只能退化为 Amodal (无法计算遮挡)
        if visible_mask is None:
            visible_mask = amodal_mask.copy()

        # 6. 生成 BBox (从 Amodal Mask 提取)
        pos = np.where(amodal_mask > 0)
        if len(pos[0]) > 0:
            y1, x1, y2, x2 = pos[0].min(), pos[1].min(), pos[0].max(), pos[1].max()
            bbox = [x1, y1, x2-x1, y2-y1]
        else:
            bbox = [0, 0, 10, 10]
        
        # 7. 数据增强处理 (Resize, Normalize等)
        img_t, vis_t, amo_t = self.process_data(image, amodal_mask, visible_mask, bbox)
        
        return {
            'image': img_t, 
            'visible_mask': vis_t, 
            'amodal_mask': amo_t, 
            'dataset': 'osd'
        }
class ViTASimDataset(COCOADataset): pass # Placeholder if needed