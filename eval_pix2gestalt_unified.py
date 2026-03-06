"""
eval_pix2gestalt_unified.py
===========================
Pix2Gestalt 严苛定量评估脚本
- 采用 20/50 遮挡分层标准
- 集成了纯 GPU Tensor 级别的扩散模型前向推理
- 严格卡点计时
"""

import os
import sys
import time
import torch
import numpy as np
import cv2
from tqdm import tqdm

# ================= 1. 跨目录路径劫持 =================
import os
import sys

# 1. Pix2Gestalt 的大本营
PIX2GESTALT_ROOT = "/root/siton-data-848d3dd7b4fb4dd0a2b10bfcdc507667/experiments/pix2gestalt_workspace/pix2gestalt"
if PIX2GESTALT_ROOT not in sys.path:
    sys.path.insert(0, PIX2GESTALT_ROOT)

LDM_PATH = os.path.join(PIX2GESTALT_ROOT, "latent-diffusion")
if LDM_PATH not in sys.path:
    sys.path.insert(0, LDM_PATH)

TAMING_PATH = os.path.join(PIX2GESTALT_ROOT, "taming-transformers")
if TAMING_PATH not in sys.path:
    sys.path.insert(0, TAMING_PATH)

# ================= 🚨 新增：强行将 ViTA-Seg 绝对路径加入环境变量 =================
# 这是从你刚才第二个报错里提取出来的真实路径，这样无论你在哪里运行脚本，Python 都能找到 dataset.py！
VITA_SEG_ROOT = "/root/siton-data-848d3dd7b4fb4dd0a2b10bfcdc507667/system_offload/ViTA-Seg"
if VITA_SEG_ROOT not in sys.path:
    sys.path.insert(0, VITA_SEG_ROOT)
# ========================================================================

os.chdir(PIX2GESTALT_ROOT)

# 导入 Latent Diffusion 的核心依赖
from omegaconf import OmegaConf
from ldm.util import instantiate_from_config
from ldm.models.diffusion.ddim import DDIMSampler

# 切回原目录导入你的数据集
os.chdir(VITA_SEG_ROOT) # 明确切到 ViTA-Seg 目录下导入
from dataset import OSDDataset
from torch.utils.data import DataLoader
os.chdir(PIX2GESTALT_ROOT) # 再次切回保证权重等相对路径正确加载

# ================= 后面的代码保持不变 =================

# 导入 Latent Diffusion 的核心依赖
from omegaconf import OmegaConf
from ldm.util import instantiate_from_config
from ldm.models.diffusion.ddim import DDIMSampler

# 切回原目录导入你的数据集
os.chdir(ORIGINAL_DIR)
from dataset import OSDDataset
from torch.utils.data import DataLoader
os.chdir(PIX2GESTALT_ROOT)

# ================= 配置区域 =================
DEVICE = "cuda"

OCC_RATE_THRESHOLD = 0.1  
BUCKET_LOW_UPPER = 20.0   
BUCKET_MID_UPPER = 50.0   

# 从你的原代码中提取的精准路径
CONFIG_PATH = "pix2gestalt/configs/sd-finetune-pix2gestalt-c_concat-256.yaml"
CKPT_PATH = "ckpt/epoch=000005.ckpt"

EVAL_CONFIG = {
    'OSD': {
        'root': '/root/ViTA-Seg/data/OSD-0.2-depth/image_color',
        'ann_file': '/root/ViTA-Seg/data/OSD_Amodal/amodal_annotation',
        'dataset_class': OSDDataset,
    }
}

# ================= 工具函数 =================
def load_pix2gestalt_model():
    print(f"Loading Pix2Gestalt from {CKPT_PATH}...")
    config = OmegaConf.load(CONFIG_PATH)
    model = instantiate_from_config(config.model)
    pl_sd = torch.load(CKPT_PATH, map_location="cpu")
    sd = pl_sd["state_dict"] if "state_dict" in pl_sd else pl_sd
    model.load_state_dict(sd, strict=False)
    model.to(DEVICE)
    model.eval()
    print("✅ Pix2Gestalt Weights loaded successfully.")
    return model, DDIMSampler(model)

def compute_iou(pred, gt):
    pred = pred.astype(bool)
    gt = gt.astype(bool)
    intersection = np.logical_and(pred, gt).sum()
    union = np.logical_or(pred, gt).sum()
    if union == 0: return 1.0
    return float(intersection) / float(union)

def extract_amodal_mask_from_rgb(rgb_img, bg_thresh=240):
    """从 Pix2Gestalt 的 RGB 输出中提取二值 Mask"""
    if isinstance(rgb_img, torch.Tensor):
        rgb_img = rgb_img.cpu().numpy()
    if rgb_img.dtype != np.uint8:
        rgb_img = (rgb_img * 255).astype(np.uint8) if rgb_img.max() <= 1.0 else rgb_img.astype(np.uint8)
        
    gray = cv2.cvtColor(rgb_img, cv2.COLOR_RGB2GRAY)
    _, mask_a = cv2.threshold(gray, bg_thresh, 255, cv2.THRESH_BINARY_INV)
    kernel = np.ones((5,5), np.uint8)
    mask_a = cv2.morphologyEx(mask_a, cv2.MORPH_CLOSE, kernel)
    return mask_a > 0

# ================= 主评估逻辑 =================
def run_pix2gestalt_evaluation():
    print("🚀 Starting Rigorous Pix2Gestalt Evaluation")
    
    model, sampler = load_pix2gestalt_model()
    
    print("=" * 135)
    print(f"{'Dataset':<10} | {'mIoU_A':<8} | {'mIoU_V':<8} | {'mIoU_O':<8} | {'t_inf(ms)':<10} | "
          f"{'Low(<20)':<9} | {'Mid(20-50)':<10} | {'High(>50)':<9} | {'Occ_N(L/M/H)':<15}")
    print("-" * 135)

    for name, conf in EVAL_CONFIG.items():
        try:
            DatasetClass = conf['dataset_class']
            ds = DatasetClass(conf['root'], conf['ann_file'], split='val')
            loader = DataLoader(ds, batch_size=1, shuffle=False, num_workers=4)
        except Exception as e:
            print(f"❌ Error loading dataset {name}: {e}")
            continue

        total_amodal_iou, total_visible_iou, total_occluded_iou = 0.0, 0.0, 0.0
        total_infer_time = 0.0
        total_samples, num_occluded_samples = 0, 0
        bucket_ious = {'low': [], 'mid': [], 'high': []}

        with torch.no_grad():
            for batch in tqdm(loader, desc=f"Eval {name}", leave=False):
                # 你的 DataLoader 返回的通常是 [0, 1] 的 float tensor
                img = batch['image'].to(DEVICE)            
                m_in = batch['visible_mask'].to(DEVICE)   
                
                gt_am = batch['amodal_mask'][0, 0].cpu().numpy() > 0.5
                gt_vis = batch['visible_mask'][0, 0].cpu().numpy() > 0.5
                
                total_samples += 1
                
                # --- 纯 GPU Tensor 级别的输入装配 (替换掉原来的 numpy/PIL) ---
                H_orig, W_orig = img.shape[2], img.shape[3]
                
                # 1. Resize 到 256x256
                img_256 = torch.nn.functional.interpolate(img, size=(256, 256), mode='bilinear', align_corners=False)
                mask_256 = torch.nn.functional.interpolate(m_in.float(), size=(256, 256), mode='nearest')
                
                # 2. 图像归一化至 [-1, 1] (Pix2Gestalt 必需)
                img_norm = img_256 * 2.0 - 1.0 
                
                # 3. 提取 CLIP 特征
                c_clip = model.cond_stage_model(img_norm).float()
                if len(c_clip.shape) == 2:
                    c_clip = c_clip.unsqueeze(1)
                
                # 4. 提取 Image Latent
                encoder_posterior = model.encode_first_stage(img_norm)
                z_img = model.get_first_stage_encoding(encoder_posterior).detach().float()
                
                # 5. 提取 Mask Latent (缩放到 32x32 并复制 4 通道)
                m_small = torch.nn.functional.interpolate(mask_256, size=(32, 32), mode='nearest')
                m_4ch = m_small.repeat(1, 4, 1, 1).float()
                
                # 6. 拼接与组装 cond
                c_spatial = torch.cat([z_img, m_4ch], dim=1)
                cond = {"c_concat": [c_spatial], "c_crossattn": [c_clip]}
                
                # 🔴 严格卡点计时开始
                if DEVICE == "cuda": torch.cuda.synchronize()
                start_time = time.time()
                
                # 7. 核心扩散采样
                shape = (4, 32, 32)
                samples, _ = sampler.sample(S=50, conditioning=cond, batch_size=1, shape=shape, verbose=False, eta=0.0)
                
                x_samples = model.decode_first_stage(samples)
                x_samples = torch.clamp((x_samples + 1.0) / 2.0, min=0.0, max=1.0)
                
                # 🔴 严格卡点计时结束
                if DEVICE == "cuda": torch.cuda.synchronize()
                t_inf = (time.time() - start_time) * 1000 
                total_infer_time += t_inf
                
                # 取出生成的 RGB 图像
                rgb_output = x_samples[0].permute(1, 2, 0).cpu().numpy()

                # 提取 Amodal Mask
                pred_mask_a_256 = extract_amodal_mask_from_rgb(rgb_output)
                
                # Resize 回原始尺寸以便与 GT 计算 IoU
                pred_mask_a = cv2.resize(pred_mask_a_256.astype(np.uint8), (W_orig, H_orig), interpolation=cv2.INTER_NEAREST) > 0

                # ================= 计算所有指标 =================
                amodal_iou = compute_iou(pred_mask_a, gt_am)
                total_amodal_iou += amodal_iou
                
                vis_inter = (pred_mask_a & gt_vis & gt_am).sum()
                vis_union = ((pred_mask_a & gt_vis) | gt_vis).sum()
                visible_iou = float(vis_inter) / float(vis_union) if vis_union > 0 else 1.0
                total_visible_iou += visible_iou
                
                gt_occ = gt_am & (~gt_vis)
                gt_amodal_area = gt_am.sum()
                gt_occ_area = gt_occ.sum()
                occlusion_rate = (gt_occ_area / (gt_amodal_area + 1e-8)) * 100
                
                if occlusion_rate > OCC_RATE_THRESHOLD:
                    pred_occ = pred_mask_a & (~gt_vis)
                    occluded_iou = compute_iou(pred_occ, gt_occ)
                    total_occluded_iou += occluded_iou
                    num_occluded_samples += 1
                    
                    if occlusion_rate < BUCKET_LOW_UPPER:
                        bucket_ious['low'].append(occluded_iou)
                    elif occlusion_rate < BUCKET_MID_UPPER:
                        bucket_ious['mid'].append(occluded_iou)
                    else:
                        bucket_ious['high'].append(occluded_iou)

        # 汇总计算
        mA = (total_amodal_iou / total_samples * 100) if total_samples > 0 else 0
        mV = (total_visible_iou / total_samples * 100) if total_samples > 0 else 0
        mO = (total_occluded_iou / num_occluded_samples * 100) if num_occluded_samples > 0 else 0
        avg_time_ms = (total_infer_time / total_samples) if total_samples > 0 else 0
        
        def bucket_mean(lst): return (sum(lst) / len(lst) * 100) if lst else 0.0
        low_iou = bucket_mean(bucket_ious['low'])
        mid_iou = bucket_mean(bucket_ious['mid'])
        high_iou = bucket_mean(bucket_ious['high'])
        
        occ_info = f"{len(bucket_ious['low'])}/{len(bucket_ious['mid'])}/{len(bucket_ious['high'])}"
        
        print(f"{name:<10} | {mA:.2f}     | {mV:.2f}     | {mO:.2f}     | {avg_time_ms:.2f}       | "
              f"{low_iou:.2f}       | {mid_iou:.2f}       | {high_iou:.2f}       | {occ_info:<15}")

    print("-" * 135)
    print("✅ Pix2Gestalt Rigorous Evaluation Completed.")

if __name__ == "__main__":
    run_pix2gestalt_evaluation()