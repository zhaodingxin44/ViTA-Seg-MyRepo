import torch
import numpy as np
import os
import cv2
import matplotlib.pyplot as plt
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
from pycocotools.coco import COCO

from model_dual_head_hybrid_fused import HybridFusedDualHeadAmodalViT

# ================= 配置 =================
DEVICE = "cuda"
PATH_OURS = "/root/ViTA-Seg/best-models-dual-head-hybrid-fused/hybridfused_occ_0.25-lr_1e-05-bs_64-0116_2045/best_model_epoch_9OSDCIMKINS.pth"

DATA_CONFIG = {
    'KINS': {
        'root': '/root/ViTA-Seg/data/KINS', 'img_dir': '/root/ViTA-Seg/data/KINS/testing/image_2',
        'ann_file': '/root/ViTA-Seg/data/KINS/update_test_2020.json'
    },
    'COCOA': {
        'root': '/root/ViTA-Seg/data/COCOA', 'img_dir': '/root/ViTA-Seg/data/COCOA/val2014',
        'ann_file': '/root/ViTA-Seg/data/COCOA/COCO_amodal_val2014.json'
    },
    'UOAIS': {
        'root': '/root/ViTA-Seg/data/UOAIS-Sim', 'img_dir': '/root/ViTA-Seg/data/UOAIS-Sim/val',
        'ann_file': '/root/ViTA-Seg/data/UOAIS-Sim/annotations/coco_anns_uoais_sim_val.json'
    }
}
# =======================================

class UniversalAmodalDataset(Dataset):
    def __init__(self, img_dir, ann_file, transform=None):
        self.img_dir = img_dir
        self.coco = COCO(ann_file)
        self.ids = list(self.coco.imgs.keys())
        self.transform = transform
        self.valid_anns = []
        # 只加载前 500 个用于快速调试
        count = 0
        for img_id in self.ids:
            ann_ids = self.coco.getAnnIds(imgIds=img_id)
            anns = self.coco.loadAnns(ann_ids)
            for ann in anns:
                if 'segmentation' in ann or 'regions' in ann or 'visible_mask' in ann:
                    self.valid_anns.append(ann)
                    count += 1
            if count > 500: break 

    def __len__(self): return len(self.valid_anns)

    def _decode_mask(self, data, h, w, img_id):
        # 调试核心：确保 float 坐标能被转为 int
        fake_ann = {'segmentation': data, 'height': h, 'width': w, 'iscrowd': 0, 'image_id': img_id}
        try:
            return self.coco.annToMask(fake_ann)
        except:
            return np.zeros((h, w), dtype=np.uint8)

    def _get_mask_from_regions(self, ann, h, w):
        img_id = ann['image_id']
        amodal = np.zeros((h, w), dtype=np.uint8)
        visible = np.zeros((h, w), dtype=np.uint8)
        
        # COCOA 特殊处理
        if 'regions' in ann:
            for region in ann['regions']:
                if 'segmentation' in region:
                    m = self._decode_mask(region['segmentation'], h, w, img_id)
                    amodal = np.maximum(amodal, m)
                if 'visible_mask' in region:
                    m = self._decode_mask(region['visible_mask'], h, w, img_id)
                    visible = np.maximum(visible, m)
                # COCOA 兜底：如果没有 visible_mask，尝试用 amodal 代替 (临时)
                elif 'segmentation' in region: 
                     visible = np.maximum(visible, m)
        return amodal, visible

    def __getitem__(self, index):
        ann = self.valid_anns[index]
        img_id = ann['image_id']
        path = os.path.join(self.img_dir, self.coco.loadImgs(img_id)[0]['file_name'])
        try: image = Image.open(path).convert('RGB')
        except: image = Image.new('RGB', (224, 224))
        w, h = image.size
        
        # Mask Loading Logic
        if 'regions' in ann:
            mask_amodal, mask_visible = self._get_mask_from_regions(ann, h, w)
        else:
            if 'segmentation' in ann: mask_amodal = self._decode_mask(ann['segmentation'], h, w, img_id)
            else: mask_amodal = np.zeros((h, w), dtype=np.uint8)
            
            mask_visible = np.zeros((h, w), dtype=np.uint8)
            for key in ['inmodal_seg', 'visible_mask', 'inmodal_segmentation']:
                if key in ann:
                    mask_visible = self._decode_mask(ann[key], h, w, img_id)
                    break
            if mask_visible.sum() == 0: mask_visible = mask_amodal.copy()

        # Transform (RESIZE TO 224)
        if self.transform:
            image = self.transform(image)
            # Use NEAREST to preserve mask edges
            m_a = Image.fromarray(mask_amodal)
            m_v = Image.fromarray(mask_visible)
            resize = transforms.Resize((224, 224), interpolation=transforms.InterpolationMode.NEAREST)
            # 转换为 Tensor，不除以 255，保持 0/1 (Bool 行为)
            mask_amodal = torch.from_numpy(np.array(resize(m_a))).float().unsqueeze(0)
            mask_visible = torch.from_numpy(np.array(resize(m_v))).float().unsqueeze(0)

        return image, mask_visible, mask_amodal, ann['id'] # Return ID for debug

def visualize():
    print("🚀 Generating Debug Grid...")
    model = HybridFusedDualHeadAmodalViT(img_size=224, patch_size=16, in_channels=4, embed_dim=768, depth=12, num_heads=12, shared_channels=[512, 256], task_specific_channels=[128, 64]).to(DEVICE)
    model.load_state_dict(torch.load(PATH_OURS, map_location=DEVICE)['model_state_dict'], strict=False)
    model.eval()

    transform = transforms.Compose([
        transforms.Resize((224, 224)), transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    rows = 3
    cols = 5 # Img, GT_Vis, GT_Amodal, Pred_Amodal, Occlusion_Diff
    fig, axes = plt.subplots(rows, cols, figsize=(20, 12))
    
    datasets = ['KINS', 'COCOA', 'UOAIS']
    
    for r, name in enumerate(datasets):
        if not os.path.exists(DATA_CONFIG[name]['ann_file']): continue
        
        ds = UniversalAmodalDataset(DATA_CONFIG[name]['img_dir'], DATA_CONFIG[name]['ann_file'], transform=transform)
        # 找一个有遮挡的样本 (GT Amodal != GT Visible)
        found = False
        for i in range(min(len(ds), 100)):
            img, m_vis, m_am, _ = ds[i]
            # Check occlusion at 224
            if (m_am - m_vis).sum() > 10: # At least 10 pixels difference
                found = True
                break
        if not found: i = 0 # Fallback
        
        img, m_vis, m_am, _ = ds[i]
        
        # Inference
        img_gpu = img.unsqueeze(0).to(DEVICE)
        m_vis_gpu = m_vis.unsqueeze(0).to(DEVICE)
        with torch.no_grad():
            out = torch.sigmoid(model(img_gpu, m_vis_gpu)['amodal'])
            pred = (out > 0.5).float().cpu()[0]
            
        # Denormalize Image for display
        inv_img = img.permute(1, 2, 0).numpy() * np.array([0.229, 0.224, 0.225]) + np.array([0.485, 0.456, 0.406])
        inv_img = np.clip(inv_img, 0, 1)

        # Plot
        axes[r, 0].imshow(inv_img)
        axes[r, 0].set_title(f"{name} Input")
        
        axes[r, 1].imshow(m_vis[0], cmap='gray')
        axes[r, 1].set_title("GT Visible (Input)")
        
        axes[r, 2].imshow(m_am[0], cmap='gray')
        axes[r, 2].set_title("GT Amodal (Target)")
        
        axes[r, 3].imshow(pred[0], cmap='jet', alpha=0.8)
        axes[r, 3].set_title("Ours Prediction")
        
        # Debug Occlusion: Green=GT Occ, Red=Pred Occ
        gt_occ = (m_am[0] - m_vis[0]).clamp(0, 1).numpy()
        pred_occ = (pred[0] - m_vis[0]).clamp(0, 1).numpy()
        vis_occ = np.zeros((224, 224, 3))
        vis_occ[..., 1] = gt_occ # Green
        vis_occ[..., 0] = pred_occ # Red
        axes[r, 4].imshow(vis_occ)
        axes[r, 4].set_title("GT(Green) vs Pred(Red) Occ")

    plt.tight_layout()
    plt.savefig("debug_vis_grid.png")
    print("✅ Saved visualization to debug_vis_grid.png")

if __name__ == "__main__":
    visualize()