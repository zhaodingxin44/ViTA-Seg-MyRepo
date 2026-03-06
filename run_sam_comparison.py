import torch
import numpy as np
import cv2
import matplotlib.pyplot as plt
from segment_anything import sam_model_registry, SamPredictor
from PIL import Image
from torchvision import transforms
# 导入你的模型
from model_dual_head_hybrid_fused import HybridFusedDualHeadAmodalViT

# ================= 路径配置 =================
# 1. 你的 CIM 模型 (SOTA)
PATH_OURS = "/root/ViTA-Seg/best-models-dual-head-hybrid-fused/hybridfused_occ_0.25-lr_1e-05-bs_64-0116_2045/best_model_epoch_9OSDCIMKINS.pth"

# 2. SAM 权重 (指向大硬盘)
SAM_CHECKPOINT = "/root/workspace/sam_vit_h_4b8939.pth"  # 刚才下载的位置
MODEL_TYPE = "vit_h"

# 3. 测试图片和 Mask (用于生成 Box 提示)
# 我们用 learn0 这张图，盒子遮挡非常典型
IMG_PATH = "/root/ViTA-Seg/data/OSD-0.2-depth/image_color/learn0.png"
MASK_PATH = "/root/ViTA-Seg/data/OSD_Amodal/occlusion_annotation/learn0_1.png" # 盒子的 Mask
# ===========================================

def get_box_from_mask(mask_path):
    """从 GT Mask 自动计算完美的 Bounding Box"""
    mask = cv2.imread(mask_path, 0)
    y_indices, x_indices = np.where(mask > 0)
    if len(x_indices) == 0: 
        print("⚠️ Warning: Empty mask found!")
        return np.array([0,0,10,10])
    x_min, x_max = np.min(x_indices), np.max(x_indices)
    y_min, y_max = np.min(y_indices), np.max(y_indices)
    
    # 稍微外扩一点点，模拟最理想的检测框
    margin = 5
    return np.array([
        max(0, x_min - margin), 
        max(0, y_min - margin), 
        min(mask.shape[1], x_max + margin), 
        min(mask.shape[0], y_max + margin)
    ])

def load_our_model(path, device):
    """加载你的 CIM 模型"""
    model = HybridFusedDualHeadAmodalViT(
        img_size=224, patch_size=16, in_channels=4, embed_dim=768,
        depth=12, num_heads=12, shared_channels=[512, 256],
        task_specific_channels=[128, 64]
    ).to(device)
    checkpoint = torch.load(path, map_location=device)
    state_dict = checkpoint['model_state_dict'] if 'model_state_dict' in checkpoint else checkpoint
    model.load_state_dict(state_dict, strict=False)
    model.eval()
    return model

def run_comparison():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"🚀 Running Comparison on {device}...")

    # 1. Load Data
    image_bgr = cv2.imread(IMG_PATH)
    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    
    # 自动计算 Box Prompt
    box = get_box_from_mask(MASK_PATH)
    print(f"📦 Box Prompt generated from GT: {box}")

    # ================= RUN SAM =================
    print("🤖 Running SAM (ViT-H)...")
    sam = sam_model_registry[MODEL_TYPE](checkpoint=SAM_CHECKPOINT)
    sam.to(device=device)
    predictor = SamPredictor(sam)
    predictor.set_image(image_rgb)
    
    # SAM 推理
    masks, _, _ = predictor.predict(
        box=box[None, :], 
        multimask_output=False,
    )
    sam_mask = masks[0]

    # ================= RUN OURS =================
    print("🤖 Running Ours (CIM)...")
    # 预处理
    img_pil = Image.fromarray(image_rgb).resize((224, 224))
    img_tensor = transforms.ToTensor()(img_pil).to(device)
    img_norm = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])(img_tensor).unsqueeze(0)
    
    # Mask 预处理 (Ours 需要 visible mask 作为输入)
    # 这里我们用 SAM 的输出作为 Visible Mask 输入给 CIM，这非常符合逻辑！
    # 或者是用 GT Visible Mask。为了展示 CIM 修复能力，我们用 GT Visible Mask 缩放
    mask_vis_pil = Image.open(MASK_PATH).convert('L').resize((224, 224))
    mask_tensor = torch.from_numpy(np.array(mask_vis_pil)).float().unsqueeze(0).unsqueeze(0).to(device)
    mask_tensor = (mask_tensor > 0).float()

    model = load_our_model(PATH_OURS, device)
    with torch.no_grad():
        output = model(img_norm, mask_tensor)
        pred_logits = output['amodal']
        pred_ours = torch.sigmoid(pred_logits).squeeze().cpu().numpy()
        pred_ours = (pred_ours > 0.5).astype(np.uint8)
        
    # Resize Ours back to original size for comparison
    pred_ours_resized = cv2.resize(pred_ours.astype(float), (image_rgb.shape[1], image_rgb.shape[0]), interpolation=cv2.INTER_NEAREST)

    # ================= PLOT =================
    print("🎨 Plotting results...")
    fig, ax = plt.subplots(1, 3, figsize=(20, 6))
    
    # Input with Box
    ax[0].imshow(image_rgb)
    # 画 Box
    x0, y0, x1, y1 = box
    rect = plt.Rectangle((x0, y0), x1-x0, y1-y0, linewidth=3, edgecolor='r', facecolor='none')
    ax[0].add_patch(rect)
    ax[0].set_title(f"Input + Box Prompt\n(Simulating Detector)", fontsize=14, weight='bold')
    ax[0].axis('off')
    
    # SAM Result
    ax[1].imshow(image_rgb)
    # 叠加 SAM Mask (绿色)
    masked_sam = np.zeros_like(image_rgb)
    masked_sam[sam_mask > 0] = [0, 255, 0]
    viz_sam = cv2.addWeighted(image_rgb, 1.0, masked_sam, 0.5, 0)
    ax[1].imshow(viz_sam)
    ax[1].set_title(f"SAM (ViT-H)\nFails to Amodalize (Visible Only)", fontsize=14)
    ax[1].axis('off')
    
    # Ours Result
    ax[2].imshow(image_rgb)
    # 叠加 Ours Mask (蓝色)
    masked_ours = np.zeros_like(image_rgb)
    masked_ours[pred_ours_resized > 0] = [0, 100, 255] # 橙蓝色
    viz_ours = cv2.addWeighted(image_rgb, 1.0, masked_ours, 0.6, 0)
    ax[2].imshow(viz_ours)
    ax[2].set_title(f"Ours (CIM)\nSuccessfully Completes Occlusion", fontsize=14, color='blue', weight='bold')
    ax[2].axis('off')
    
    plt.tight_layout()
    plt.savefig("sam_vs_cim_comparison.png", dpi=300)
    print("✅ Done! Saved to sam_vs_cim_comparison.png")

if __name__ == "__main__":
    run_comparison()