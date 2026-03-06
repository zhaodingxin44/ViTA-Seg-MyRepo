import torch
import numpy as np
import os
import glob
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
from tqdm import tqdm

# 引入你的模型
from model_dual_head_hybrid_fused import HybridFusedDualHeadAmodalViT

# ================= 配置区域 =================
# 1. 模型路径
MODEL_PATH = "/root/ViTA-Seg/best-models-dual-head-hybrid-fused/hybridfused_occ_0.25-lr_1e-05-bs_64-0116_2045/best_model_epoch_9OSDCIMKINS.pth"

# 2. 数据路径
IMG_ROOT = "/root/ViTA-Seg/data/OSD-0.2-depth/image_color"
AMODAL_ROOT = "/root/ViTA-Seg/data/OSD_Amodal/amodal_annotation"
VISIBLE_ROOT = "/root/ViTA-Seg/data/OSD_Amodal/occlusion_annotation"

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
# ===========================================

# 🔥 内置简易 Dataset
class SimpleOSDDataset(Dataset):
    def __init__(self, img_root, amodal_root, visible_root, img_size=224):
        self.img_root = img_root
        self.amodal_root = amodal_root
        self.visible_root = visible_root
        self.img_size = img_size
        
        self.mask_files = sorted(glob.glob(os.path.join(amodal_root, "*.png")))
        print(f"🔍 Found {len(self.mask_files)} annotation files.")

        self.transform = transforms.Compose([
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        
        self.mask_transform = transforms.Compose([
            transforms.Resize((img_size, img_size), interpolation=transforms.InterpolationMode.NEAREST),
            transforms.ToTensor()
        ])

    def __len__(self):
        return len(self.mask_files)

    def __getitem__(self, idx):
        amodal_path = self.mask_files[idx]
        filename = os.path.basename(amodal_path) 
        
        if "_" in filename:
            img_filename = filename.split("_")[0] + ".png"
        else:
            img_filename = filename 
            
        img_path = os.path.join(self.img_root, img_filename)
        visible_path = os.path.join(self.visible_root, filename)
        
        image = Image.open(img_path).convert('RGB')
        
        if os.path.exists(visible_path):
            mask_vis = Image.open(visible_path).convert('L')
        else:
            mask_vis = Image.open(amodal_path).convert('L')
            
        mask_amodal = Image.open(amodal_path).convert('L')
        
        image = self.transform(image)
        mask_vis = self.mask_transform(mask_vis)
        mask_amodal = self.mask_transform(mask_amodal)
        
        mask_vis = (mask_vis > 0).float()
        mask_amodal = (mask_amodal > 0).float()
        
        return image, mask_vis, mask_amodal

def compute_iou(pred, target):
    """计算 Batch mIoU"""
    pred = (torch.sigmoid(pred) > 0.5).float()
    target = (target > 0.5).float()
    intersection = (pred * target).sum(dim=(1, 2, 3))
    union = (pred + target).sum(dim=(1, 2, 3)) - intersection
    iou = (intersection + 1e-6) / (union + 1e-6)
    return iou.mean().item()

def run_ablation():
    print(f"🚀 Starting Self-Contained Ablation Study on {DEVICE}...")

    # 1. Init Model
    model = HybridFusedDualHeadAmodalViT(
        img_size=224, patch_size=16, in_channels=4, embed_dim=768,
        depth=12, num_heads=12, shared_channels=[512, 256],
        task_specific_channels=[128, 64]
    ).to(DEVICE)

    if os.path.exists(MODEL_PATH):
        print(f"📦 Loading weights: {MODEL_PATH}")
        checkpoint = torch.load(MODEL_PATH, map_location=DEVICE)
        state_dict = checkpoint['model_state_dict'] if 'model_state_dict' in checkpoint else checkpoint
        model.load_state_dict(state_dict, strict=False)
    else:
        print(f"❌ Error: Model not found at {MODEL_PATH}")
        return
    model.eval()

    # 2. Setup Dataset
    test_dataset = SimpleOSDDataset(IMG_ROOT, AMODAL_ROOT, VISIBLE_ROOT)
    test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False, num_workers=4)

    # 3. Experiment 1: Normal
    total_iou_normal = 0
    count = 0
    print("\n🧪 Exp 1: Normal Inference...")
    with torch.no_grad():
        for img, mask_vis, mask_amodal in tqdm(test_loader):
            img = img.to(DEVICE)
            mask_vis = mask_vis.to(DEVICE)
            mask_amodal = mask_amodal.to(DEVICE)
            
            output = model(img, mask_vis)
            total_iou_normal += compute_iou(output['amodal'], mask_amodal)
            count += 1
    
    normal_score = total_iou_normal / count
    print(f"✅ Normal Score: {normal_score:.4f}")

    # 4. Experiment 2: Zero-Mask (Blind)
    total_iou_blind = 0
    count = 0
    print("\n🧪 Exp 2: Zero-Mask Ablation (Blind)...")
    with torch.no_grad():
        for img, mask_vis, mask_amodal in tqdm(test_loader):
            img = img.to(DEVICE)
            # 🛑 修复点：一定要把真值也搬到 GPU 上
            mask_amodal = mask_amodal.to(DEVICE) 
            
            # 🔥 干预: Mask 全 0
            zeros_mask = torch.zeros_like(mask_vis).to(DEVICE)
            
            output = model(img, zeros_mask)
            total_iou_blind += compute_iou(output['amodal'], mask_amodal)
            count += 1

    blind_score = total_iou_blind / count
    
    # 5. Conclusion
    drop = (normal_score - blind_score) / normal_score * 100
    print("\n" + "="*40)
    print(f"Normal mIoU   : {normal_score:.4f}")
    print(f"Zero-Mask mIoU: {blind_score:.4f}")
    print(f"Drop          : {drop:.2f}%")
    print("="*40)
    
    if drop > 30:
        print("🎉 Conclusion: CIM is HIGHLY dependent on the causal mask.")
    else:
        print("⚠️ Conclusion: Dependency is low.")

if __name__ == "__main__":
    run_ablation()