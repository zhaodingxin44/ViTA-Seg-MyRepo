import torch
import numpy as np
import os
import cv2
import sys
import json
from PIL import Image

# 引入你的 Dataset
sys.path.append(os.getcwd())
try:
    from dataset import UOAISSimDataset
except ImportError:
    print("❌ 找不到 dataset.py")
    exit()

# ================= 🔧 你的路径配置 =================
BIG_DISK_ROOT = "/root/siton-data-848d3dd7b4fb4dd0a2b10bfcdc507667"
ANNO_PATH = os.path.join(BIG_DISK_ROOT, "UOAIS_data/UOAIS-Sim/annotations/coco_anns_uoais_sim_val.json")
# ⚠️ 怀疑这里有问题，我们一会看打印结果
IMG_ROOT = os.path.join(BIG_DISK_ROOT, "UOAIS_data/UOAIS-Sim/val/bin") 

def diagnose():
    print("🔍 开始诊断...")
    
    # 1. 检查 JSON 里的文件名到底长啥样
    if not os.path.exists(ANNO_PATH):
        print("❌ JSON文件不存在！")
        return
    
    with open(ANNO_PATH, 'r') as f:
        data = json.load(f)
        first_img_info = data['images'][0]
        print(f"\n📄 JSON 里第一张图片的信息:")
        print(f"   file_name: {first_img_info['file_name']}")
        print(f"   id: {first_img_info['id']}")
    
    # 2. 检查 Dataset 拼接出来的路径
    print(f"\n📂 Dataset 设置的 root_dir: {IMG_ROOT}")
    full_path = os.path.join(IMG_ROOT, first_img_info['file_name'])
    print(f"🔗 代码尝试读取的完整路径: {full_path}")
    
    if os.path.exists(full_path):
        print("✅ 文件存在！路径是正确的。")
    else:
        print("❌ 文件不存在！路径拼接错了！")
        print("💡 建议：")
        print("   如果 file_name 包含 'bin/'，你的 IMG_ROOT 应该退一层。")
        print("   如果 file_name 是 'color/xxx'，请检查 IMG_ROOT 是否要在 'val/bin' 下。")

    # 3. 尝试用 Dataset 读取数据，看像素值
    try:
        ds = UOAISSimDataset(root_dir=IMG_ROOT, annotation_file=ANNO_PATH, split='val')
        sample = ds[0]
        img_tensor = sample['image'] # Tensor [C, H, W]
        
        print(f"\n📊 Tensor 统计:")
        print(f"   Shape: {img_tensor.shape}")
        print(f"   Max value: {img_tensor.max()}")
        print(f"   Min value: {img_tensor.min()}")
        print(f"   Mean value: {img_tensor.mean()}")
        
        if img_tensor.max() == 0:
            print("🔴 结论：Tensor 全是 0，说明根本没读到图，或者读到的是空图。")
        else:
            print("🟢 结论：Tensor 有数据，可能是反归一化代码写错了。")
            
            # 尝试直接保存一张原始图看看
            img_np = img_tensor.permute(1,2,0).numpy()
            # 简单的 min-max 归一化以便可视化
            img_vis = (img_np - img_np.min()) / (img_np.max() - img_np.min() + 1e-6)
            img_vis = (img_vis * 255).astype(np.uint8)
            img_vis = cv2.cvtColor(img_vis, cv2.COLOR_RGB2BGR)
            cv2.imwrite("debug_raw_output.png", img_vis)
            print("   已保存 debug_raw_output.png，请查看。")

    except Exception as e:
        print(f"❌ Dataset 读取报错: {e}")

if __name__ == "__main__":
    diagnose()