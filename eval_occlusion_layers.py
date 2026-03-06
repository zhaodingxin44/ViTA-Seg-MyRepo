"""
eval_occlusion_layers.py — C2F-Seg Protocol + Occlusion Breakdown
==================================================================
Base metrics strictly follow C2F-Seg (ICCV 2023):
  https://github.com/amazon-science/c2f-seg/blob/main/utils/evaluation.py

Same 7 fixes as eval_all_datasets.py, plus occlusion-rate bucket analysis.

Bucket definitions (occlusion rate = occ_area / amodal_area * 100):
  Low:  0 < rate < 20%
  Mid:  20% <= rate < 50%
  High: rate >= 50%

Note: bucket breakdown uses the SAME iou() function as C2F mIoU_occ.
      Samples with zero occlusion are excluded from ALL bucket stats
      (consistent with C2F's counts -= 1 policy).
"""

import torch
import numpy as np
import os
import time
from tqdm import tqdm
from torch.utils.data import DataLoader
from dataset import KINSDataset, COCOADataset, UOAISSimDataset, OSDDataset
from model_dual_head_hybrid_fused import HybridFusedDualHeadAmodalViT
from model_cnn_baseline import CNNAmodalBaseline

# ================= Configuration =================
DEVICE = "cuda"
WARMUP_ITERS = 10

BUCKET_LOW_UPPER = 20.0    # Low:  (0, 20%)
BUCKET_MID_UPPER = 50.0    # Mid:  [20%, 50%)
                            # High: [50%, 100%]

# ---- Model type: "resnet50" or "vit" ----
MODEL_TYPE = "vit"

EVAL_CONFIG = {
    'KINS': {
        'root': '/root/ViTA-Seg/data/KINS',
        'ann_file': '/root/ViTA-Seg/data/KINS/update_test_2020.json',
        'dataset_class': KINSDataset,
        'checkpoint': "/root/ViTA-Seg/best-models-dual-head-hybrid-fused/hybridfused_occ_0.25-lr_5e-05-bs_64-0221_0005/best_model_epoch_48.pth"
    },
    'OSD': {
        'root': '/root/ViTA-Seg/data/OSD-0.2-depth/image_color',
        'ann_file': '/root/ViTA-Seg/data/OSD_Amodal/amodal_annotation',
        'dataset_class': OSDDataset,
        'checkpoint': "/root/ViTA-Seg/best-models-dual-head-hybrid-fused/hybridfused_occ_0.25-lr_2e-05-bs_64-0127_2014/best_model_epoch_28.pt"
    }
}
# ==================================================


def create_model():
    """Create a fresh model instance per dataset."""
    if MODEL_TYPE == "resnet50":
        return CNNAmodalBaseline(
            img_size=224, embed_dim=768, shared_channels=[512, 256],
            task_specific_channels=[128, 64], pretrained=False
        ).to(DEVICE)
    elif MODEL_TYPE == "vit":
        return HybridFusedDualHeadAmodalViT(
            img_size=224, patch_size=16, in_channels=4, embed_dim=768,
            depth=12, num_heads=12, shared_channels=[512, 256],
            task_specific_channels=[128, 64]
        ).to(DEVICE)
    else:
        raise ValueError(f"Unknown MODEL_TYPE: {MODEL_TYPE}")


# ============================================================
# IoU functions — exact replica of C2F-Seg utils/evaluation.py
# ============================================================

def get_IoU(pt_mask, gt_mask):
    """
    C2F-Seg get_IoU — for mIoU_full.
    Bitwise &|, SMOOTH = 1e-10, torch.int64.
    """
    SMOOTH = 1e-10
    intersection = (pt_mask & gt_mask).sum((-1, -2)).to(torch.float32)
    union = (pt_mask | gt_mask).sum((-1, -2)).to(torch.float32)
    iou = (intersection + SMOOTH) / (union + SMOOTH)
    return iou


def iou(pred, labels):
    """
    C2F-Seg iou() — for mIoU_occ.
    Arithmetic subtraction → (>0.5).float(), SMOOTH = 1e-6.
    """
    e = 1e-6
    pred = (pred > 0.5).float()
    labels = (labels > 0.5).float()
    intersection = pred * labels
    union = (pred + labels) - intersection
    iou_val = intersection.sum(-1).sum(-1).sum(-1) / (union.sum(-1).sum(-1).sum(-1) + e)
    return iou_val.mean()


def evaluation_image(frame_pred, frame_label, vm_no_crop_gt):
    """
    C2F-Seg evaluation_image — single-sample evaluation.
    Returns iou_full, invisible_iou, has_occlusion.
    """
    iou_full = get_IoU(frame_pred, frame_label)
    invisible_iou = iou(frame_pred - vm_no_crop_gt, frame_label - vm_no_crop_gt)
    has_occlusion = (frame_label - vm_no_crop_gt).sum() != 0
    return iou_full.sum().item(), invisible_iou.item(), has_occlusion


# ============================================================
# Occlusion rate computation (for bucket assignment only)
# ============================================================

def compute_occlusion_rate(frame_label, vm_no_crop_gt):
    """
    Compute occlusion rate = occ_area / amodal_area * 100.
    Used only for bucket assignment, NOT for filtering
    (filtering uses C2F's exact zero check in evaluation_image).

    Args:
        frame_label:   torch.int64 [1, H, W] — GT amodal mask
        vm_no_crop_gt: torch.int64 [1, H, W] — GT visible mask
    Returns:
        float — occlusion rate in percent
    """
    amodal_area = frame_label.sum().float()
    if amodal_area == 0:
        return 0.0
    occ_area = (frame_label - vm_no_crop_gt).clamp(min=0).sum().float()
    return (occ_area / amodal_area * 100).item()


# ============================================================
# Main evaluation
# ============================================================

def run_evaluation():
    print("=" * 130)
    print("Evaluation Protocol: C2F-Seg (ICCV 2023) + Occlusion-Rate Bucket Breakdown")
    print("  mIoU_full = get_IoU(pred, gt)            [bitwise &|, SMOOTH=1e-10]")
    print("  mIoU_occ  = iou(pred - vis, gt - vis)    [arith sub -> >0.5, SMOOTH=1e-6]")
    print("  Exclusion: samples with (gt - vis).sum()==0 excluded from mIoU_occ and all buckets")
    print(f"  Buckets:   Low (0,{BUCKET_LOW_UPPER}%) | Mid [{BUCKET_LOW_UPPER},{BUCKET_MID_UPPER}%) | High [{BUCKET_MID_UPPER},100%]")
    print("=" * 130)
    print(f"{'Dataset':<10} | {'mIoU_full':>10} | {'mIoU_occ':>10} | "
          f"{'Low(<{:.0f}%)'.format(BUCKET_LOW_UPPER):>10} | "
          f"{'Mid({:.0f}-{:.0f}%)'.format(BUCKET_LOW_UPPER, BUCKET_MID_UPPER):>12} | "
          f"{'High(>={:.0f}%)'.format(BUCKET_MID_UPPER):>12} | "
          f"{'N_occ/N_all':>12} | {'N per bucket':>20}")
    print("-" * 130)

    for name, conf in EVAL_CONFIG.items():
        ckpt_path = conf.get('checkpoint')
        if not ckpt_path or not os.path.exists(ckpt_path):
            print(f"  Skipping {name}: Checkpoint not found.")
            continue

        model = create_model()
        try:
            ckpt = torch.load(ckpt_path, map_location=DEVICE)
            state_dict = ckpt['model_state_dict'] if 'model_state_dict' in ckpt else ckpt
            model.load_state_dict(state_dict, strict=True)
            model.eval()
        except Exception as e:
            print(f"  Error loading weights for {name}: {e}")
            continue

        if not os.path.exists(conf['ann_file']):
            print(f"  Skipping {name}: Annotation file/dir not found.")
            continue

        try:
            DatasetClass = conf['dataset_class']
            ds = DatasetClass(conf['root'], conf['ann_file'], split='val')
            loader = DataLoader(ds, batch_size=1, shuffle=False, num_workers=4)
        except Exception as e:
            print(f"  Error loading dataset {name}: {e}")
            continue

        # --- Accumulators ---
        sum_iou = 0.0
        sum_invisible_iou = 0.0
        iou_count = 0
        occ_count = 0
        bucket_ious = {'low': [], 'mid': [], 'high': []}

        # --- GPU warmup ---
        if len(ds) > 0:
            with torch.no_grad():
                for wi in range(min(WARMUP_ITERS, len(ds))):
                    dummy = ds[wi]
                    model(dummy['image'].unsqueeze(0).to(DEVICE),
                          dummy['visible_mask'].unsqueeze(0).to(DEVICE))
            if DEVICE == "cuda":
                torch.cuda.synchronize()

        # --- Evaluation loop ---
        with torch.no_grad():
            for batch in tqdm(loader, desc=f"Eval {name}", leave=False):
                img = batch['image'].to(DEVICE)
                m_in = batch['visible_mask'].to(DEVICE)

                # GT masks → torch.int64 [1, H, W]
                frame_label = batch['amodal_mask'][0, 0].to(torch.int64).unsqueeze(0)
                vm_no_crop_gt = batch['visible_mask'][0, 0].to(torch.int64).unsqueeze(0)

                # Inference
                output = model(img, m_in)

                # Binarize prediction → int64 [1, H, W]
                frame_pred = (torch.sigmoid(output['amodal'])[0, 0].cpu() > 0.5).to(torch.int64).unsqueeze(0)

                # C2F evaluation
                sample_iou_full, sample_invisible_iou, has_occ = evaluation_image(
                    frame_pred, frame_label, vm_no_crop_gt
                )

                sum_iou += sample_iou_full
                iou_count += 1

                if has_occ:
                    sum_invisible_iou += sample_invisible_iou
                    occ_count += 1

                    # Bucket assignment by occlusion rate
                    occ_rate = compute_occlusion_rate(frame_label, vm_no_crop_gt)
                    if occ_rate < BUCKET_LOW_UPPER:
                        bucket_ious['low'].append(sample_invisible_iou)
                    elif occ_rate < BUCKET_MID_UPPER:
                        bucket_ious['mid'].append(sample_invisible_iou)
                    else:
                        bucket_ious['high'].append(sample_invisible_iou)

        # --- Aggregate ---
        mIoU_full = (sum_iou / iou_count * 100) if iou_count > 0 else 0.0
        mIoU_occ = (sum_invisible_iou / occ_count * 100) if occ_count > 0 else 0.0

        def bucket_mean(lst):
            return (sum(lst) / len(lst) * 100) if lst else 0.0

        low_iou = bucket_mean(bucket_ious['low'])
        mid_iou = bucket_mean(bucket_ious['mid'])
        high_iou = bucket_mean(bucket_ious['high'])

        occ_info = f"{occ_count}/{iou_count}"
        n_info = f"L={len(bucket_ious['low'])}/M={len(bucket_ious['mid'])}/H={len(bucket_ious['high'])}"

        print(f"{name:<10} | {mIoU_full:>10.2f} | {mIoU_occ:>10.2f} | "
              f"{low_iou:>10.2f} | {mid_iou:>12.2f} | {high_iou:>12.2f} | "
              f"{occ_info:>12} | {n_info:>20}")

    print("-" * 130)
    print("Protocol: C2F-Seg (ICCV 2023) | Threshold=0.5 | Warmup={} iters".format(WARMUP_ITERS))
    print("  Bucket IoU uses the same iou(pred-vis, gt-vis) as mIoU_occ (C2F convention)")


if __name__ == "__main__":
    run_evaluation()
