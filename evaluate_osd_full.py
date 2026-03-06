"""
SCI Tier 1 Evaluation Script for OSD Amodal Dataset
Target: Zero-shot Sim2Real Evaluation with Robustness Test
"""

import os
import glob
import torch
import numpy as np
import argparse
import cv2  # ✅ 新增：用于图像处理
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
from tqdm import tqdm
from prettytable import PrettyTable

# Import your model
from model_dual_head_hybrid_fused import HybridFusedDualHeadAmodalViT

# ================= CONFIGURATION =================
# 1. Mask 路径 (你的标注在这里)
MASK_ROOT = "/root/ViTA-Seg/data/OSD_Amodal"
AMODAL_FOLDER = "amodal_annotation"
VISIBLE_FOLDER = "occlusion_annotation"

# 2. Image 路径 (你的图片在这里)
IMAGE_ROOT = "/root/ViTA-Seg/data/OSD-0.2-depth"
IMAGE_FOLDER = "image_color"
# =================================================

# ✅ [新增] Mask 破坏函数：用于消融实验证明因果推断有效性
def degrade_mask(mask_tensor, severity=0):
    """
    人为破坏 Mask 质量，模拟上游检测器失误
    mask_tensor: [B, 1, H, W]
    severity: 破坏等级 (0-10)，0为不破坏
    """
    if severity <= 0:
        return mask_tensor
    
    # 转为 numpy 处理 (假设 batch size=1)
    mask_np = mask_tensor.squeeze().cpu().numpy().astype(np.uint8)
    
    # 1. 腐蚀 (Erosion) - 模拟边缘分割不准
    # severity 越大，腐蚀核越大
    kernel_size = max(1, severity)
    kernel = np.ones((kernel_size, kernel_size), np.uint8)
    mask_eroded = cv2.erode(mask_np, kernel, iterations=1)
    
    # 2. 随机丢弃像素 (Random Drop) - 模拟内部孔洞/漏检
    # 丢弃概率：severity * 5% (例如 severity=5 -> 丢弃 25% 的像素)
    drop_prob = min(0.05 * severity, 0.5) 
    
    # 生成噪声掩码 (0为丢弃，1为保留)
    # 注意 p=[prob, 1-prob] 对应 [0, 1]
    noise_mask = np.random.choice([0, 1], size=mask_np.shape, p=[drop_prob, 1-drop_prob]).astype(np.uint8)
    
    # 应用破坏
    final_mask_np = mask_eroded * noise_mask
    
    # 转回 Tensor
    return torch.from_numpy(final_mask_np).float().unsqueeze(0).unsqueeze(0).to(mask_tensor.device)


class OSDDataset(Dataset):
    def __init__(self, target_size=(224, 224)):
        self.target_size = target_size
        
        self.amodal_dir = os.path.join(MASK_ROOT, AMODAL_FOLDER)
        self.visible_dir = os.path.join(MASK_ROOT, VISIBLE_FOLDER)
        self.image_dir = os.path.join(IMAGE_ROOT, IMAGE_FOLDER)
        
        # 核心逻辑：以 Amodal Mask 为基准进行遍历
        self.mask_files = sorted(glob.glob(os.path.join(self.amodal_dir, "*.png")))
        
        if len(self.mask_files) == 0:
            raise FileNotFoundError(f"No masks found in {self.amodal_dir}")
            
        print(f"📂 Found {len(self.mask_files)} annotation instances.")
        print(f"🖼️  Linking to images in: {self.image_dir}")

    def __len__(self):
        return len(self.mask_files)

    def load_image(self, scene_name):
        """
        尝试加载场景图片，自动匹配 png 或 jpg
        """
        for ext in ['.png', '.jpg', '.jpeg', '.bmp']:
            img_path = os.path.join(self.image_dir, scene_name + ext)
            if os.path.exists(img_path):
                return Image.open(img_path).convert('RGB')
        
        raise FileNotFoundError(f"Image for scene '{scene_name}' not found in {self.image_dir}")

    def __getitem__(self, idx):
        mask_path = self.mask_files[idx]
        basename = os.path.basename(mask_path)
        filename_no_ext = os.path.splitext(basename)[0]
        
        if "_" in filename_no_ext:
            scene_name = filename_no_ext.rsplit("_", 1)[0]
        else:
            scene_name = filename_no_ext

        visible_path = os.path.join(self.visible_dir, basename)
        
        image = self.load_image(scene_name)
        image = image.resize(self.target_size, Image.BILINEAR)
        
        amodal_mask = Image.open(mask_path).convert('L')
        amodal_mask = amodal_mask.resize(self.target_size, Image.NEAREST)
        amodal_mask = (np.array(amodal_mask) > 0).astype(np.float32)
        
        if os.path.exists(visible_path):
            visible_mask = Image.open(visible_path).convert('L')
            visible_mask = visible_mask.resize(self.target_size, Image.NEAREST)
            visible_mask = (np.array(visible_mask) > 0).astype(np.float32)
        else:
            visible_mask = amodal_mask.copy() 

        img_tensor = transforms.ToTensor()(image)
        img_tensor = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])(img_tensor)
        
        amodal_tensor = torch.from_numpy(amodal_mask).float().unsqueeze(0)
        visible_tensor = torch.from_numpy(visible_mask).float().unsqueeze(0)
        
        return {
            'image': img_tensor,
            'visible_mask': visible_tensor,
            'amodal_mask': amodal_tensor,
            'filename': basename
        }

def compute_iou(pred, target):
    pred = (pred > 0.5).float()
    target = (target > 0.5).float()
    intersection = (pred * target).sum()
    union = pred.sum() + target.sum() - intersection
    if union == 0: return 1.0
    return (intersection / union).item()

def evaluate(model_path, noise_severity=0):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"🚀 Evaluation Device: {device}")
    
    # Load Model
    print(f"📦 Loading Model from: {model_path}")
    if noise_severity > 0:
        print(f"⚠️  [ROBUSTNESS TEST] Applying Mask Degradation Severity: {noise_severity}")

    model = HybridFusedDualHeadAmodalViT(
        img_size=224, patch_size=16, in_channels=4, embed_dim=768,
        depth=12, num_heads=12, shared_channels=[512, 256],
        task_specific_channels=[128, 64]
    ).to(device)
    
    checkpoint = torch.load(model_path, map_location=device)
    state_dict = checkpoint['model_state_dict'] if 'model_state_dict' in checkpoint else checkpoint
    model.load_state_dict(state_dict, strict=False)
    model.eval()
    
    # Load Data
    try:
        dataset = OSDDataset()
        dataloader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=4)
    except Exception as e:
        print(f"❌ Dataset Init Error: {e}")
        return

    amodal_ious = []
    
    print("running evaluation...")
    with torch.no_grad():
        for batch in tqdm(dataloader):
            img = batch['image'].to(device)
            vis_mask = batch['visible_mask'].to(device)
            amo_mask_gt = batch['amodal_mask'].to(device)
            
            # ✅ [关键步骤] 如果开启了抗噪测试，破坏 Mask
            if noise_severity > 0:
                vis_mask = degrade_mask(vis_mask, severity=noise_severity)
            
            # Forward Pass
            preds = model(img, vis_mask)
            
            pred_amodal_logits = preds['amodal']
            pred_amodal_prob = torch.sigmoid(pred_amodal_logits)
            
            iou = compute_iou(pred_amodal_prob, amo_mask_gt)
            amodal_ious.append(iou)
            
    mean_iou = np.mean(amodal_ious)
    
    table = PrettyTable()
    table.field_names = ["Metric", "Score (OSD Zero-Shot)"]
    table.add_row(["Amodal mIoU", f"{mean_iou:.4f}"])
    table.add_row(["Samples", len(dataset)])
    if noise_severity > 0:
        table.add_row(["Noise Level", f"{noise_severity}"])
    
    print("\n" + "="*40)
    print("🏆 SCI Paper Results 🏆")
    print("="*40)
    print(table)
    print("="*40)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', type=str, required=True, help='Path to model checkpoint')
    # ✅ [新增] 噪声控制参数
    parser.add_argument('--noise_severity', type=int, default=0, 
                        help='Severity of mask degradation (0=Clean, 1-10=Noisy)')
    
    args = parser.parse_args()
    evaluate(args.model, args.noise_severity)