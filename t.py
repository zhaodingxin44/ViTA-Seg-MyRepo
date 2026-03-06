import torch
import numpy as np
import os
from tqdm import tqdm
from torch.utils.data import DataLoader
from dataset import KINSDataset, COCOADataset, UOAISSimDataset, OSDDataset
# 🔥 引入 ResNet Baseline
from model_cnn_baseline import CNNAmodalBaseline
from model_dual_head_hybrid_fused import HybridFusedDualHeadAmodalViT # 需要测 ViT 时解开

DEVICE = "cuda"

# 🔥 确保这里指向你的 ResNet 权重
EVAL_CONFIG = {
    'KINS': {
        'root': '/root/ViTA-Seg/data/KINS', 
        'ann_file': '/root/ViTA-Seg/data/KINS/update_test_2020.json',
        'dataset_class': KINSDataset,
        'checkpoint': "/root/ViTA-Seg/best-models-dual-head-hybrid-fused/hybridfused_occ_0.25-lr_5e-05-bs_64-0204_1959/best_model_epoch_47.pt" 
    },
    'COCOA': {
        'root': '/root/ViTA-Seg/data/COCOA',
        'ann_file': '/root/ViTA-Seg/data/COCOA/COCO_amodal_val2014.json',
        'dataset_class': COCOADataset,
        'checkpoint': "/root/ViTA-Seg/best-models-dual-head-hybrid-fused/hybridfused_occ_0.50-lr_2e-05-bs_32-0205_1137/best_model_epoch_46.pt"
    },
    'UOAIS': {
        'root': '/root/ViTA-Seg/data/UOAIS-Sim', 
        'ann_file': '/root/ViTA-Seg/data/UOAIS-Sim/annotations/coco_anns_uoais_sim_val.json',
        'dataset_class': UOAISSimDataset,
        'checkpoint': "/root/ViTA-Seg/best-models-dual-head-hybrid-fused/hybridfused_occ_0.25-lr_2e-05-bs_64-0219_2202/best_model_epoch_18.pth"
    },
    'OSD': {
        'root': '/root/ViTA-Seg/data/OSD-0.2-depth/image_color',
        'ann_file': '/root/ViTA-Seg/data/OSD_Amodal/amodal_annotation',
        'dataset_class': OSDDataset,
        'checkpoint': "/root/ViTA-Seg/best-models-dual-head-hybrid-fused/hybridfused_occ_0.25-lr_2e-05-bs_64-0219_2202/best_model_epoch_18.pth"
    }
}

def run_layer_eval():
    print("🚀 Starting Final Evaluation (Mean IoU Mode + Breakdown)...")
    print("="*120)
    print(f"{'Dataset':<10} | {'mIoU_A':<8} | {'mIoU_V':<8} | {'mIoU_O (Mean)':<12} | {'Low (<30)':<10} | {'Mid (30-60)':<10} | {'High (>60)':<10}")
    print("-" * 120)

    # 🔥 加载 ResNet Baseline
    print("🔥 Loading ResNet50 Baseline...")
    model = CNNAmodalBaseline(
        img_size=224, embed_dim=768, shared_channels=[512, 256], 
        task_specific_channels=[128, 64], pretrained=False
    ).to(DEVICE)
    # model = HybridFusedDualHeadAmodalViT(
    #     img_size=224, patch_size=16, in_channels=4, embed_dim=768, 
    #     depth=12, num_heads=12, shared_channels=[512, 256], 
    #     task_specific_channels=[128, 64]
    # ).to(DEVICE)

    for name, conf in EVAL_CONFIG.items():
        ckpt_path = conf.get('checkpoint')
        if not ckpt_path or not os.path.exists(ckpt_path):
            continue

        try:
            ckpt = torch.load(ckpt_path, map_location=DEVICE)
            state_dict = ckpt['model_state_dict'] if 'model_state_dict' in ckpt else ckpt
            model.load_state_dict(state_dict, strict=False)
            model.eval()
        except: continue

        if not os.path.exists(conf['ann_file']): continue
        
        try:
            ds = conf['dataset_class'](conf['root'], conf['ann_file'], split='val')
            loader = DataLoader(ds, batch_size=1, shuffle=False, num_workers=4)
        except: continue

        # 🔥 核心修改：使用列表存储 IoU，而不是累加 Intersection
        ious_a = []
        ious_v = []
        ious_o_total = []
        
        # 分桶存储 IoU 值
        buckets = {
            'low': [],  # < 30%
            'mid': [],  # 30% - 60%
            'high': []  # > 60%
        }

        with torch.no_grad():
            for batch in tqdm(loader, desc=f"Eval {name}", leave=False):
                img = batch['image'].to(DEVICE)
                m_in = batch['visible_mask'].to(DEVICE)
                
                gt_am = batch['amodal_mask'][0,0].cpu().numpy() > 0.5
                gt_vis = batch['visible_mask'][0,0].cpu().numpy() > 0.5
                
                output = model(img, m_in)
                pred = torch.sigmoid(output['amodal'])[0,0].cpu().numpy() > 0.5

                # 辅助函数：算单张图 IoU
                def calc_iou(p, g):
                    i = (p & g).sum()
                    u = (p | g).sum()
                    return i / u if u > 0 else 1.0

                # 1. 常规指标
                ious_a.append(calc_iou(pred, gt_am))
                ious_v.append(calc_iou(pred & gt_vis, gt_vis))

                # 2. 遮挡指标 & 分桶
                gt_occ = gt_am & (~gt_vis)
                amodal_area = gt_am.sum()
                
                # 只有当存在遮挡区域时，才计入统计
                if gt_occ.sum() > 0 and amodal_area > 0:
                    pred_occ = pred & (~gt_vis)
                    iou_o = calc_iou(pred_occ, gt_occ)
                    
                    ious_o_total.append(iou_o)
                    
                    # 计算遮挡率
                    occ_rate = gt_occ.sum() / amodal_area
                    
                    if occ_rate < 0.30:
                        buckets['low'].append(iou_o)
                    elif occ_rate < 0.60:
                        buckets['mid'].append(iou_o)
                    else:
                        buckets['high'].append(iou_o)

        # 3. 汇总计算 Mean IoU
        mA = np.mean(ious_a) * 100
        mV = np.mean(ious_v) * 100
        mO = np.mean(ious_o_total) * 100 if ious_o_total else 0
        
        low = np.mean(buckets['low']) * 100 if buckets['low'] else 0
        mid = np.mean(buckets['mid']) * 100 if buckets['mid'] else 0
        high = np.mean(buckets['high']) * 100 if buckets['high'] else 0

        print(f"{name:<10} | {mA:.2f}     | {mV:.2f}     | {mO:.2f}         | {low:.2f}       | {mid:.2f}        | {high:.2f}")

if __name__ == "__main__":
    run_layer_eval()