import torch
import cv2
import numpy as np
import matplotlib.pyplot as plt
import os
import yaml
from torchvision import transforms
from PIL import Image
import sys

# 引入你的模型定义
# 确保 model_dual_head_hybrid_fused.py 在同级目录
from model_dual_head_hybrid_fused import HybridFusedDualHeadAmodalViT

# ================= 配置区域 =================
# 1. 模型权重路径 (使用你刚训练完的 Best Model)
CHECKPOINT_PATH = "/root/ViTA-Seg/best-models-dual-head-hybrid-fused/hybridfused_occ_0.25-lr_5e-06-bs_64-0109_1349/best_model_epoch_93.pth"
CONFIG_PATH = "config_uoais.yaml"

# 2. 测试图片路径 (这是 OSD 数据集里的第一张图)
# 如果上面的解压步骤正确，这个路径应该是存在的
TEST_IMAGE_PATH = "data/OSD-0.2-depth/image_color/learn0.png"

# ===========================================

def load_model(config_path, checkpoint_path):
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = HybridFusedDualHeadAmodalViT(**config['model']).to(device)
    
    print(f"Loading checkpoint: {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    return model, device

def preprocess_image(image_path):
    if not os.path.exists(image_path):
        raise FileNotFoundError(f"❌ 图片未找到: {image_path}\n请检查解压路径是否正确！")
        
    img_pil = Image.open(image_path).convert('RGB')
    
    # 简单的预处理：Resize 到 224x224 (ViT 的输入要求)
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    input_tensor = transform(img_pil).unsqueeze(0) 
    return input_tensor, np.array(img_pil)

def visualize_result(img_np, pred_amodal, pred_occluded):
    plt.figure(figsize=(15, 5))
    
    # 1. 原图
    plt.subplot(1, 3, 1)
    plt.imshow(img_np)
    plt.title("Real World Input (OSD)")
    plt.axis('off')

    # 2. Amodal Mask (全貌)
    plt.subplot(1, 3, 2)
    plt.imshow(img_np)
    # 叠加红色 Mask
    plt.imshow(pred_amodal, cmap='Reds', alpha=0.5, interpolation='none') 
    plt.title("Pred Amodal (Sim2Real)")
    plt.axis('off')
    
    # 3. Occluded Mask (被遮挡部分)
    plt.subplot(1, 3, 3)
    plt.imshow(pred_occluded, cmap='cool', alpha=0.9)
    plt.title("Pred Occluded Region")
    plt.axis('off')
    
    save_path = "sim2real_result.png"
    plt.savefig(save_path, bbox_inches='tight')
    print(f"\n✅ 结果已保存至: {save_path}")
    print("请下载该图片查看模型在真实世界的表现！")

def main():
    # 1. 加载模型
    if not os.path.exists(CHECKPOINT_PATH):
        print(f"❌ 找不到权重文件: {CHECKPOINT_PATH}")
        return
        
    model, device = load_model(CONFIG_PATH, CHECKPOINT_PATH)
    
    # 2. 读取图片
    print(f"Reading image: {TEST_IMAGE_PATH}")
    img_tensor, img_np = preprocess_image(TEST_IMAGE_PATH)
    img_tensor = img_tensor.to(device)
    
    # 3. 构造一个假的 Visible Mask
    # 因为 Sim2Real 此时没有标注，我们给一个全黑的 Mask，挑战模型的极限
    # 或者给一个全白的 Mask 试试
    dummy_visible_mask = torch.zeros((1, 1, 224, 224)).to(device)
    
    print("Running inference...")
    with torch.no_grad():
        outputs = model(img_tensor, dummy_visible_mask)
        
        # 处理输出
        amodal_prob = torch.sigmoid(outputs['amodal'])
        occluded_prob = torch.sigmoid(outputs['occluded'])
        
        # 还原回原图尺寸以便可视化 (这里简单起见先 resize 图片)
        amodal_mask = (amodal_prob[0, 0] > 0.5).cpu().numpy()
        occluded_mask = (occluded_prob[0, 0] > 0.5).cpu().numpy()
        
        # 将 Mask Resize 到原图大小进行显示会更漂亮，但这里为了快速验证先 Resize 原图
        vis_img = cv2.resize(img_np, (224, 224))
        
    # 4. 可视化
    visualize_result(vis_img, amodal_mask, occluded_mask)

if __name__ == "__main__":
    main()