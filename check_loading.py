import torch
import numpy as np
import cv2
import os
from dataset import OSDDataset
from model_dual_head_hybrid_fused import HybridFusedDualHeadAmodalViT

# 配置
ROOT = '/root/ViTA-Seg/data/OSD-0.2-depth/image_color'
ANN = '/root/ViTA-Seg/data/OSD_Amodal/amodal_annotation'
CKPT = "/root/ViTA-Seg/best-models-dual-head-hybrid-fused/hybridfused_occ_0.25-lr_2e-05-bs_64-0126_2149/best_model_epoch_46UOAISREALBEST.pth"

def denormalize(tensor):
    # 反归一化：(x * 0.5) + 0.5 -> [0, 1]
    # 假设它是 standard normalization
    tensor = tensor * 0.5 + 0.5
    return tensor.clamp(0, 1)

def run_debug():
    print("📸 Running Visual Debug...")
    
    # 1. 加载数据集
    ds = OSDDataset(ROOT, ANN, split='val')
    item = ds[0]
    
    img_tensor = item['image'] # [3, H, W]
    mask_tensor = item['visible_mask'] # [1, H, W]
    
    print(f"📊 Tensor Stats: Mean={img_tensor.mean():.4f}, Min={img_tensor.min():.4f}, Max={img_tensor.max():.4f}")
    
    # 2. 还原图片以便肉眼观察
    img_vis = denormalize(img_tensor).permute(1, 2, 0).numpy() # [H, W, 3]
    img_vis = (img_vis * 255).astype(np.uint8)
    # 转 BGR 以便 cv2 保存
    img_vis = cv2.cvtColor(img_vis, cv2.COLOR_RGB2BGR)
    
    # 3. 保存 Mask
    mask_vis = mask_tensor.squeeze().numpy()
    mask_vis = (mask_vis * 255).astype(np.uint8)
    
    # 4. 尝试推理一次看看输出
    print("🤖 Running Inference...")
    device = "cuda"
    model = HybridFusedDualHeadAmodalViT(
        img_size=224, patch_size=16, in_channels=4, embed_dim=768, 
        depth=12, num_heads=12, shared_channels=[512, 256], 
        task_specific_channels=[128, 64]
    ).to(device)
    
    ckpt = torch.load(CKPT, map_location=device)
    state_dict = ckpt['model_state_dict'] if 'model_state_dict' in ckpt else ckpt
    model.load_state_dict(state_dict, strict=False)
    model.eval()
    
    with torch.no_grad():
        inp_img = img_tensor.unsqueeze(0).to(device)
        inp_mask = mask_tensor.unsqueeze(0).to(device)
        
        output = model(inp_img, inp_mask)
        pred = torch.sigmoid(output['amodal'])[0,0].cpu().numpy()
        pred_vis = (pred * 255).astype(np.uint8)

    # 5. 保存所有结果
    cv2.imwrite("debug_input.jpg", img_vis)
    cv2.imwrite("debug_mask_in.jpg", mask_vis)
    cv2.imwrite("debug_pred.jpg", pred_vis)
    
    print("\n✅ Visualization Saved!")
    print("👉 请立刻打开 'debug_input.jpg' 查看。")
    print("   如果这张图是全白/全黑/全是噪点，说明 OSDDataset 代码里读图逻辑错了！")

if __name__ == "__main__":
    run_debug()