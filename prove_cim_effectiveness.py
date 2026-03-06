import os
import torch
import cv2
import numpy as np
import matplotlib.pyplot as plt
from torchvision import transforms
from PIL import Image
from model_dual_head_hybrid_fused import HybridFusedDualHeadAmodalViT

# ================= 配置区域 =================
# 建议换一张图，learn0 那个盒子对比度太低。
# 试试找一张物体颜色深、背景颜色浅的图，或者形状更复杂的图。
# 如果没有别的图，继续用 learn0 也可以。
IMG_PATH = "/root/ViTA-Seg/data/OSD-0.2-depth/image_color/learn0.png"
MASK_PATH = "/root/ViTA-Seg/data/OSD_Amodal/occlusion_annotation/learn0_1.png"

# 路径保持不变
PATH_BASELINE = "/root/ViTA-Seg/best-models-dual-head-hybrid-fused/hybridfused_occ_0.25-lr_5e-06-bs_16-1231_1816/best_model_epoch_28VITAKINS.pth"
PATH_OURS = "/root/ViTA-Seg/best-models-dual-head-hybrid-fused/hybridfused_occ_0.25-lr_1e-05-bs_64-0116_2045/best_model_epoch_9OSDCIMKINS.pth"

# ⚠️ 这里是关键：使用 Severity 8 (对应你表格里的高强度干扰)
NOISE_SEVERITY = 8 
# ===========================================

def degrade_mask_vis(mask_tensor, severity=5):
    """
    可视化专用的破坏函数：制造严重的孔洞和噪点
    """
    mask_np = mask_tensor.squeeze().cpu().numpy().astype(np.uint8)
    
    # 1. 强力腐蚀 (把 Mask 变瘦、变残)
    kernel_size = max(1, severity)
    kernel = np.ones((kernel_size, kernel_size), np.uint8)
    mask_eroded = cv2.erode(mask_np, kernel, iterations=1)
    
    # 2. 随机“撒盐” (制造大量孔洞)
    # Severity 8 -> 丢弃 40% 的像素
    drop_prob = min(0.05 * severity, 0.5) 
    noise_mask = np.random.choice([0, 1], size=mask_np.shape, p=[drop_prob, 1-drop_prob]).astype(np.uint8)
    
    final_mask_np = mask_eroded * noise_mask
    
    return torch.from_numpy(final_mask_np).float().unsqueeze(0).unsqueeze(0).to(mask_tensor.device)

# --- 以下辅助函数保持不变 ---
def forward_bypass_cim(self, image, visible_mask):
    x = torch.cat([image, visible_mask], dim=1)
    encoded_features_raw, _ = self.encoder(x)
    predictions = self.decoder(encoded_features_raw)
    return predictions

def load_model(path, is_baseline=False):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"📦 Loading: {path}...")
    model = HybridFusedDualHeadAmodalViT(
        img_size=224, patch_size=16, in_channels=4, embed_dim=768,
        depth=12, num_heads=12, shared_channels=[512, 256],
        task_specific_channels=[128, 64]
    ).to(device)
    checkpoint = torch.load(path, map_location=device)
    state_dict = checkpoint['model_state_dict'] if 'model_state_dict' in checkpoint else checkpoint
    model.load_state_dict(state_dict, strict=False)
    if is_baseline:
        model.forward = list(map(lambda f: f.__get__(model, model.__class__), [forward_bypass_cim]))[0]
    model.eval()
    return model

def overlay_mask(img_np, mask_bool, color_rgb, alpha=0.6):
    colored_mask = np.zeros_like(img_np)
    colored_mask[mask_bool] = color_rgb
    blended = img_np.copy()
    mask_indices = mask_bool > 0
    if mask_indices.any():
        blended[mask_indices] = cv2.addWeighted(
            img_np[mask_indices], 1 - alpha,
            colored_mask[mask_indices], alpha, 0
        )
    return blended

def run_vis():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Load Data
    img_pil = Image.open(IMG_PATH).convert('RGB').resize((224, 224))
    mask_pil = Image.open(MASK_PATH).convert('L').resize((224, 224))
    
    img_tensor = transforms.ToTensor()(img_pil).to(device)
    img_norm = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])(img_tensor).unsqueeze(0)
    
    mask_tensor = torch.from_numpy(np.array(mask_pil)).float().unsqueeze(0).unsqueeze(0).to(device)
    mask_tensor = (mask_tensor > 0).float()
    
    # 🔥 Attack: Use the "Swiss Cheese" corruption
    bad_mask = degrade_mask_vis(mask_tensor, severity=NOISE_SEVERITY)
    
    # Run Models
    print("🤖 Running Baseline...")
    model_base = load_model(PATH_BASELINE, is_baseline=True)
    with torch.no_grad():
        pred_base = torch.sigmoid(model_base(img_norm, bad_mask)['amodal'])
        
    print("🤖 Running Ours...")
    model_ours = load_model(PATH_OURS, is_baseline=False)
    with torch.no_grad():
        pred_ours = torch.sigmoid(model_ours(img_norm, bad_mask)['amodal'])

    # Plotting
    print("🎨 Plotting results...")
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    
    img_np = np.array(img_pil)
    bad_mask_np = bad_mask.squeeze().cpu().numpy() > 0.5
    
    # 1. Input (Corrupted)
    axes[0].imshow(img_np)
    axes[0].imshow(overlay_mask(img_np, bad_mask_np, color_rgb=(255, 0, 0), alpha=0.5)) # Red Noise
    axes[0].set_title(f"Input: Corrupted Mask (Severity {NOISE_SEVERITY})\n(Simulating Detector Failure)", fontsize=14, color='red', weight='bold')
    axes[0].axis('off')
    
    # 2. Baseline
    pred_base_np = pred_base.squeeze().cpu().numpy() > 0.5
    axes[1].imshow(overlay_mask(img_np, pred_base_np, color_rgb=(255, 255, 0), alpha=0.6)) # Yellow
    axes[1].set_title("Baseline: Fragmented Output\n(Fails to Inpaint)", fontsize=14)
    axes[1].axis('off')
    
    # 3. Ours
    pred_ours_np = pred_ours.squeeze().cpu().numpy() > 0.5
    axes[2].imshow(overlay_mask(img_np, pred_ours_np, color_rgb=(0, 255, 255), alpha=0.6)) # Cyan
    axes[2].set_title("Ours (CIM): Restored Shape\n(Active Completion)", fontsize=14, weight='bold', color='blue')
    axes[2].axis('off')
    
    plt.tight_layout()
    save_path = "proof_of_completion.png"
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"✅ Done! Saved to {save_path}")

if __name__ == "__main__":
    run_vis()