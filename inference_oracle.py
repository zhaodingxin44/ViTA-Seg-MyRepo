import torch
import cv2
import numpy as np
import matplotlib.pyplot as plt
import os
import yaml
import glob
import random
from torchvision import transforms
from PIL import Image
from model_dual_head_hybrid_fused import HybridFusedDualHeadAmodalViT

# ================= 配置区域 =================
# 模型权重
CHECKPOINT_PATH = "/root/ViTA-Seg/best-models-dual-head-hybrid-fused/hybridfused_occ_0.25-lr_1e-05-bs_64-0112_1450/best_model_epoch_1.pth"
CONFIG_PATH = "config_uoais.yaml"

# 数据路径
DATA_ROOT = "data"
OSD_IMG_DIR = os.path.join(DATA_ROOT, "OSD-0.2-depth", "image_color")
OSD_AMODAL_DIR = os.path.join(DATA_ROOT, "OSD_Amodal", "amodal_annotation")
OSD_OCCLUSION_DIR = os.path.join(DATA_ROOT, "OSD_Amodal", "occlusion_annotation")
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

def get_random_test_sample():
    """自动寻找一对匹配的图片和标注"""
    # 获取所有标注文件
    ann_files = glob.glob(os.path.join(OSD_AMODAL_DIR, "*.png"))
    if not ann_files:
        raise FileNotFoundError("❌ 未找到标注文件，请检查解压路径！")
    
    # 随机选一个，直到找到对应的原图
    random.shuffle(ann_files)
    
    for ann_path in ann_files:
        filename = os.path.basename(ann_path) # e.g., test24_1.png
        
        # 解析文件名：test24_1.png -> image_name="test24", obj_id="1"
        if "_" in filename:
            image_name = filename.rsplit("_", 1)[0] # test24
        else:
            continue
            
        img_path = os.path.join(OSD_IMG_DIR, image_name + ".png")
        occ_path = os.path.join(OSD_OCCLUSION_DIR, filename)
        
        if os.path.exists(img_path) and os.path.exists(occ_path):
            print(f"✅ Found sample: {image_name} (Object ID from {filename})")
            return img_path, ann_path, occ_path
            
    raise FileNotFoundError("❌ 未找到匹配的图片和标注对！请检查文件名格式。")

def preprocess(img_path, amodal_path, occlusion_path):
    # 1. Read RGB
    img_pil = Image.open(img_path).convert('RGB')
    W, H = img_pil.size
    
    # 2. Read Masks (Grayscale)
    amodal_mask = np.array(Image.open(amodal_path).convert('L'))
    occlusion_mask = np.array(Image.open(occlusion_path).convert('L'))
    
    # 3. Compute Visible Mask (The Oracle Input!)
    # Visible = Amodal - Occlusion
    # 注意：像素值可能不完全是0/1，要做二值化处理
    amodal_bin = (amodal_mask > 0).astype(np.uint8)
    occlusion_bin = (occlusion_mask > 0).astype(np.uint8)
    
    # visible = amodal AND (NOT occlusion)
    visible_bin = cv2.bitwise_and(amodal_bin, cv2.bitwise_not(occlusion_bin))
    
    # 4. Transform for Model
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    # Resize masks for model input
    visible_tensor = torch.from_numpy(cv2.resize(visible_bin, (224, 224))).float().unsqueeze(0).unsqueeze(0)
    
    input_tensor = transform(img_pil).unsqueeze(0)
    
    return input_tensor, visible_tensor, np.array(img_pil), visible_bin, amodal_bin

def visualize(img_np, visible_gt, amodal_gt, pred_amodal):
    plt.figure(figsize=(20, 5))
    
    # 1. RGB + Visible GT (Input)
    plt.subplot(1, 4, 1)
    plt.imshow(img_np)
    plt.imshow(cv2.resize(visible_gt, (img_np.shape[1], img_np.shape[0])), cmap='Greens', alpha=0.5, interpolation='none')
    plt.title("Input: Visible Mask (Oracle)")
    plt.axis('off')
    
    # 2. Ground Truth Amodal
    plt.subplot(1, 4, 2)
    plt.imshow(img_np)
    plt.imshow(cv2.resize(amodal_gt, (img_np.shape[1], img_np.shape[0])), cmap='Blues', alpha=0.5, interpolation='none')
    plt.title("Ground Truth Amodal")
    plt.axis('off')

    # 3. Prediction Amodal
    plt.subplot(1, 4, 3)
    plt.imshow(img_np)
    plt.imshow(cv2.resize(pred_amodal, (img_np.shape[1], img_np.shape[0])), cmap='Reds', alpha=0.5, interpolation='none') 
    plt.title("Prediction (With Oracle Input)")
    plt.axis('off')
    
    # 4. Overlay Comparison
    plt.subplot(1, 4, 4)
    plt.title("GT (Blue) vs Pred (Red)")
    canvas = np.zeros_like(img_np)
    # Resize masks to match image
    h, w = img_np.shape[:2]
    gt_resized = cv2.resize(amodal_gt, (w, h))
    pred_resized = cv2.resize(pred_amodal, (w, h))
    
    canvas[gt_resized > 0] = [0, 0, 255] # Blue
    canvas[pred_resized > 0] = [255, 0, 0] # Red (Mixed will show overlap)
    plt.imshow(canvas)
    plt.axis('off')
    
    save_path = "oracle_test_result.png"
    plt.savefig(save_path, bbox_inches='tight')
    print(f"\n✅ Oracle Test 结果已保存至: {save_path}")

def main():
    # 1. Find Data
    try:
        img_path, amodal_path, occ_path = get_random_test_sample()
    except Exception as e:
        print(e)
        return

    # 2. Load Model
    model, device = load_model(CONFIG_PATH, CHECKPOINT_PATH)
    
    # 3. Preprocess
    img_tensor, visible_tensor, img_np, visible_bin, amodal_bin = preprocess(img_path, amodal_path, occ_path)
    img_tensor = img_tensor.to(device)
    visible_tensor = visible_tensor.to(device)
    
    print("Running inference with Oracle Visible Mask...")
    with torch.no_grad():
        outputs = model(img_tensor, visible_tensor)
        amodal_prob = torch.sigmoid(outputs['amodal'])
        pred_mask = (amodal_prob[0, 0] > 0.5).cpu().numpy().astype(np.uint8)
        
    # 4. Visualize
    visualize(img_np, visible_bin, amodal_bin, pred_mask)

if __name__ == "__main__":
    main()