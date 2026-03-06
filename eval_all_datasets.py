"""
eval_all_datasets.py — C2F-Seg Protocol Aligned
=================================================
Evaluation strictly follows C2F-Seg (ICCV 2023):
  https://github.com/amazon-science/c2f-seg/blob/main/utils/evaluation.py

7 fixes vs previous version:
  [Fix #1] Naming: mIoU_A/V/O → mIoU_full / mIoU_occ (C2F standard)
  [Fix #2] Visible IoU removed (C2F does NOT report it)
  [Fix #3] Occlusion filter: OCC_RATE_THRESHOLD → exact zero check
           C2F: if (frame_label - vm_no_crop_gt).sum() == 0: counts -= 1
  [Fix #4] mIoU_full: replicate C2F get_IoU() exactly
           bitwise & |, SMOOTH = 1e-10, torch.int64
  [Fix #5] mIoU_occ: replicate C2F iou() exactly
           arithmetic subtraction → (>0.5).float() → multiply, SMOOTH = 1e-6
  [Fix #6] Data types: numpy → torch tensors throughout evaluation
  [Fix #7] Smoothing constants: 1e-10 (full) / 1e-6 (occ) matching C2F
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

# ---- Model type: "resnet50" or "vit" ----
MODEL_TYPE = "resnet50"

EVAL_CONFIG = {
    'KINS': {
        'root': '/root/ViTA-Seg/data/KINS',
        'ann_file': '/root/ViTA-Seg/data/KINS/update_test_2020.json',
        'dataset_class': KINSDataset,
        'checkpoint': "/root/ViTA-Seg/best-models-dual-head-hybrid-fused/hybridfused_occ_0.25-lr_5e-05-bs_64-0221_0005/best_model_epoch_48.pth"
    },
    'COCOA': {
        'root': '/root/ViTA-Seg/data/COCOA',
        'ann_file': '/root/ViTA-Seg/data/COCOA/COCO_amodal_val2014.json',
        'dataset_class': COCOADataset,
        'checkpoint': "/root/ViTA-Seg/best-models-dual-head-hybrid-fused/hybridfused_occ_0.50-lr_2e-05-bs_32-0221_0912/best_model_epoch_48.pth"
    },
    'UOAIS': {
        'root': '/root/ViTA-Seg/data/UOAIS-Sim',
        'ann_file': '/root/ViTA-Seg/data/UOAIS-Sim/annotations/coco_anns_uoais_sim_val.json',
        'dataset_class': UOAISSimDataset,
        'checkpoint': "/root/ViTA-Seg/best-models-dual-head-hybrid-fused/hybridfused_occ_0.25-lr_2e-05-bs_64-0219_2202/best_model_epoch_38.pth"
    },
    'OSD': {
        'root': '/root/ViTA-Seg/data/OSD-0.2-depth/image_color',
        'ann_file': '/root/ViTA-Seg/data/OSD_Amodal/amodal_annotation',
        'dataset_class': OSDDataset,
        'checkpoint': "/root/ViTA-Seg/best-models-dual-head-hybrid-fused/hybridfused_occ_0.25-lr_2e-05-bs_64-0219_2202/best_model_epoch_38.pth"
    }
}
# ==================================================


def create_model():
    """Create a fresh model instance per dataset (prevent weight leakage)."""
    if MODEL_TYPE == "resnet50":
        return CNNAmodalBaseline(
            img_size=224, embed_dim=768, shared_channels=[512, 256],
            task_specific_channels=[128, 64], pretrained=False
        ).to(DEVICE)
    elif MODEL_TYPE == "vit":
        return HybridFusedDualHeadAmodalViT(
            img_size=224, patch_size=16, in_channels=4, embed_dim=768,
            depth=12, num_heads=12, shared_channels=[512, 256],
            task_specific_channels=[128, 64],
        ).to(DEVICE)
    else:
        raise ValueError(f"Unknown MODEL_TYPE: {MODEL_TYPE}")


# ============================================================
# IoU functions — exact replica of C2F-Seg utils/evaluation.py
# https://github.com/amazon-science/c2f-seg/blob/main/utils/evaluation.py
# ============================================================

def get_IoU(pt_mask, gt_mask):
    """
    C2F-Seg get_IoU — for mIoU_full (lines 4-13).

        SMOOTH = 1e-10
        intersection = (pt_mask & gt_mask).sum((-1, -2)).to(torch.float32)
        union = (pt_mask | gt_mask).sum((-1, -2)).to(torch.float32)
        iou = (intersection + SMOOTH) / (union + SMOOTH)

    Args:
        pt_mask: torch.int64 [N, H, W] (binary 0/1)
        gt_mask: torch.int64 [N, H, W] (binary 0/1)
    Returns:
        iou: torch.float32 [N]
    """
    SMOOTH = 1e-10
    intersection = (pt_mask & gt_mask).sum((-1, -2)).to(torch.float32)
    union = (pt_mask | gt_mask).sum((-1, -2)).to(torch.float32)
    iou = (intersection + SMOOTH) / (union + SMOOTH)
    return iou


def iou(pred, labels):
    """
    C2F-Seg iou() — for mIoU_occ / invisible region (lines 30-44).

        e = 1e-6
        pred = (pred > 0.5).float()
        labels = (labels > 0.5).float()
        intersection = pred * labels
        union = (pred + labels) - intersection
        iou = intersection.sum() / (union.sum() + e)

    Key design: inputs come from arithmetic subtraction (pred - vis),
    so they may contain negative values. The (> 0.5) threshold clamps
    negatives to 0 — this is intentional in C2F.

    Args:
        pred:   torch tensor [N, H, W] (may have negatives)
        labels: torch tensor [N, H, W] (may have negatives)
    Returns:
        scalar IoU (mean over batch)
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
    C2F-Seg evaluation_image — single-sample evaluation (lines 15-27).

        iou_ = get_IoU(frame_pred, frame_label)
        invisible_iou_ = iou(frame_pred - vm_no_crop_gt, frame_label - vm_no_crop_gt)
        if (frame_label - vm_no_crop_gt).sum() == 0:
            counts -= 1

    Args:
        frame_pred:    torch.int64 [1, H, W] — binarized predicted amodal mask
        frame_label:   torch.int64 [1, H, W] — GT amodal mask
        vm_no_crop_gt: torch.int64 [1, H, W] — GT visible mask
    Returns:
        iou_full:      float — mIoU_full contribution for this sample
        invisible_iou: float — mIoU_occ contribution for this sample
        has_occlusion: bool  — whether to count this sample for mIoU_occ
    """
    # mIoU_full: bitwise IoU on full amodal masks
    iou_full = get_IoU(frame_pred, frame_label)

    # mIoU_occ: arithmetic subtraction then threshold > 0.5
    invisible_iou = iou(frame_pred - vm_no_crop_gt, frame_label - vm_no_crop_gt)

    # C2F occlusion check: exact zero, NOT percentage threshold
    has_occlusion = (frame_label - vm_no_crop_gt).sum() != 0

    return iou_full.sum().item(), invisible_iou.item(), has_occlusion


# ============================================================
# Main evaluation
# ============================================================

def run_evaluation():
    print("=" * 100)
    print("Evaluation Protocol: C2F-Seg (ICCV 2023)")
    print("  Ref: https://github.com/amazon-science/c2f-seg/blob/main/utils/evaluation.py")
    print("  mIoU_full = get_IoU(pred, gt)            [bitwise &|, SMOOTH=1e-10]")
    print("  mIoU_occ  = iou(pred - vis, gt - vis)    [arith sub -> >0.5, SMOOTH=1e-6]")
    print("  Exclusion: samples with (gt - vis).sum()==0 excluded from mIoU_occ")
    print("=" * 100)
    print(f"{'Dataset':<10} | {'Model':<12} | {'mIoU_full':>10} | {'mIoU_occ':>10} | "
          f"{'t_inf(ms)':>10} | {'N_occ/N_all':>12}")
    print("-" * 100)

    for name, conf in EVAL_CONFIG.items():
        ckpt_path = conf.get('checkpoint')
        if not ckpt_path or not os.path.exists(ckpt_path):
            print(f"{name:<10} | {'No Ckpt':<12} | {'N/A':>10} | {'N/A':>10} | "
                  f"{'N/A':>10} | {'N/A':>12}")
            continue

        # --- Fresh model per dataset ---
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

        # --- Accumulators (C2F naming convention) ---
        sum_iou = 0.0              # sum of per-sample IoU_full
        sum_invisible_iou = 0.0    # sum of per-sample IoU_occ
        iou_count = 0              # total samples (denominator for mIoU_full)
        occ_count = 0              # occluded samples (denominator for mIoU_occ)
        total_infer_time = 0.0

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

                # GT masks → torch.int64 [1, H, W] (C2F convention)
                frame_label = batch['amodal_mask'][0, 0].to(torch.int64).unsqueeze(0)
                vm_no_crop_gt = batch['visible_mask'][0, 0].to(torch.int64).unsqueeze(0)

                # --- Inference ---
                if DEVICE == "cuda":
                    torch.cuda.synchronize()
                t0 = time.time()
                output = model(img, m_in)
                if DEVICE == "cuda":
                    torch.cuda.synchronize()
                total_infer_time += (time.time() - t0)

                # --- Binarize prediction → int64 [1, H, W] (C2F threshold = 0.5) ---
                frame_pred = (torch.sigmoid(output['amodal'])[0, 0].cpu() > 0.5).to(torch.int64).unsqueeze(0)

                # --- C2F evaluation_image ---
                sample_iou_full, sample_invisible_iou, has_occ = evaluation_image(
                    frame_pred, frame_label, vm_no_crop_gt
                )

                sum_iou += sample_iou_full
                iou_count += 1

                if has_occ:
                    sum_invisible_iou += sample_invisible_iou
                    occ_count += 1

        # --- Aggregate: C2F style mean ---
        mIoU_full = (sum_iou / iou_count * 100) if iou_count > 0 else 0.0
        mIoU_occ = (sum_invisible_iou / occ_count * 100) if occ_count > 0 else 0.0
        avg_ms = (total_infer_time / iou_count * 1000) if iou_count > 0 else 0.0
        occ_info = f"{occ_count}/{iou_count}"

        print(f"{name:<10} | {MODEL_TYPE:<12} | {mIoU_full:>10.2f} | {mIoU_occ:>10.2f} | "
              f"{avg_ms:>10.2f} | {occ_info:>12}")

    print("-" * 100)
    print("Protocol: C2F-Seg (ICCV 2023) | Threshold=0.5 | Warmup={} iters".format(WARMUP_ITERS))


if __name__ == "__main__":
    run_evaluation()
