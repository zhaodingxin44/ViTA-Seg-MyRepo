"""
Training script for Hybrid+Fused Dual-Head ViTA-Seg model.
Optimized Version: Full Support for UOAIS + AMP + cudnn.benchmark + Scheduler Fix
"""

import torch
import torch.nn as nn
# 🔥 核心优化引用
from torch.cuda.amp import autocast, GradScaler
import torch.backends.cudnn as cudnn

from torch.utils.data import DataLoader
from torch.optim import AdamW, Adam
from torch.optim.lr_scheduler import CosineAnnealingLR, LambdaLR
import wandb
from tqdm import tqdm
from pathlib import Path
import yaml
import os
import sys
import time
import argparse
from datetime import datetime
import numpy as np
from typing import Dict, Optional
import random

# 请确保 model_dual_head_hybrid_fused.py 在同级目录
from model_dual_head_hybrid_fused import HybridFusedDualHeadAmodalViT, HybridFusedDualHeadLoss
# 确保 dataset.py 里已经有了 UOAISSimDataset
from dataset import ViTASimDataset, COCOADataset, KINSDataset, CombinedDataset, UOAISSimDataset

# Try to import evaluation metrics
try:
    from evaluation_metrics import compute_c2f_compatible_metrics
    EVAL_METRICS_AVAILABLE = True
except ImportError as e:
    print(f"Warning: Could not import evaluation metrics: {e}")
    EVAL_METRICS_AVAILABLE = False

from model_cnn_baseline import CNNAmodalBaseline  # <--- 新增这行

class Logger(object):
    def __init__(self, filename='default.log', stream=sys.stdout):
        self.terminal = stream
        self.log = open(filename, 'a', encoding='utf-8')

    def write(self, message):
        # 同时打印到屏幕和文件
        self.terminal.write(message)
        self.log.write(message)
        # 关键：每次写入后立即刷新缓冲区，防止程序崩溃时最后几行没保存
        self.log.flush()

    def flush(self):
        # 需要定义 flush 方法，否则某些库调用 sys.stdout.flush() 时会报错
        self.terminal.flush()
        self.log.flush()

def safe_collate_fn(batch):
    """Custom collate function that handles missing fields gracefully"""
    all_keys = set()
    for sample in batch:
        all_keys.update(sample.keys())
    
    result = {}
    
    for key in all_keys:
        values = []
        for sample in batch:
            if key in sample:
                values.append(sample[key])
            else:
                # Provide default values for missing keys
                if key == 'occlude_rate':
                    values.append(0.0)
                elif key == 'iscrowd':
                    values.append(0)
                elif key == 'area':
                    values.append(0.0)
                elif key == 'dataset':
                    values.append('unknown')
                else:
                    values.append(None)
        
        # Filter out None values and collate
        valid_values = [v for v in values if v is not None]
        if valid_values:
            try:
                if isinstance(valid_values[0], torch.Tensor):
                    result[key] = torch.stack(valid_values)
                elif isinstance(valid_values[0], (int, float)):
                    result[key] = torch.tensor(valid_values)
                elif isinstance(valid_values[0], str):
                    result[key] = valid_values
                else:
                    result[key] = valid_values
            except Exception as e:
                print(f"Warning: Could not collate field '{key}': {e}")
                result[key] = valid_values
    
    return result


def set_seed(seed: int = 42):
    """Set random seeds for reproducibility"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    # 🔥 优化：开启 cudnn.benchmark 以获得最大速度
    torch.backends.cudnn.deterministic = False 
    torch.backends.cudnn.benchmark = True


def create_dataset(dataset_name: str, root_dir: str, split: str, enlarge_coef: float = 1.0):
    """Create dataset based on name."""
    dataset_name_lower = dataset_name.lower()
    
    if dataset_name_lower == 'vitasim':
        if split == 'train':
            annotation_file = os.path.join(root_dir, 'ViTASim_amodal_train2014_with_classes.json')
            fusion_file = os.path.join(root_dir, 'fusion_train.pkl')
        else:
            annotation_file = os.path.join(root_dir, 'ViTASim_amodal_val2014_with_classes.json')
            fusion_file = os.path.join(root_dir, 'fusion_test.pkl')
        
        return ViTASimDataset(
            root_dir=root_dir,
            annotation_file=annotation_file,
            split=split,
            fusion_file=fusion_file if os.path.exists(fusion_file) else None,
            target_size=(224, 224)
        )
    
    elif dataset_name_lower == 'cocoa':
        if split == 'train':
            annotation_file = os.path.join(root_dir, 'COCOA_train_with_classes.json')
        else:
            annotation_file = os.path.join(root_dir, 'COCOA_val_with_classes.json')
        
        return COCOADataset(
            root_dir=root_dir,
            annotation_file=annotation_file,
            split=split,
            target_size=(224, 224)
        )
    
    elif dataset_name_lower == 'kins':
        if split == 'train':
            annotation_file = os.path.join(root_dir, 'update_train_2020.json')
            fusion_file = os.path.join(root_dir, 'fusion_train.pkl')
        else:
            annotation_file = os.path.join(root_dir, 'update_test_2020.json')
            fusion_file = os.path.join(root_dir, 'fusion_test.pkl')
        
        return KINSDataset(
            root_dir=root_dir,
            annotation_file=annotation_file,
            split=split,
            fusion_file=fusion_file if os.path.exists(fusion_file) else None,
            target_size=(224, 224),
            enlarge_coef=enlarge_coef
        )
        
    elif dataset_name_lower == 'uoais':
        # 🔥 新增：UOAIS-Sim 数据集支持
        if split == 'train':
            annotation_file = os.path.join(root_dir, 'annotations', 'coco_anns_uoais_sim_train.json')
        else:
            annotation_file = os.path.join(root_dir, 'annotations', 'coco_anns_uoais_sim_val.json')
            
        # 兼容性检查：如果上面的路径不存在，尝试备用路径
        if not os.path.exists(annotation_file):
             # 假设用户可能把标注文件直接放在根目录
             alt_path = os.path.join(root_dir, f"UOAIS_Sim_{split}.json")
             if os.path.exists(alt_path):
                 annotation_file = alt_path
        
        return UOAISSimDataset(
            root_dir=root_dir,
            annotation_file=annotation_file,
            split=split,
            target_size=(224, 224)
        )
    
    else:
        raise ValueError(f"Unknown dataset: {dataset_name}. Must be 'ViTASim', 'COCOA', 'KINS' or 'UOAIS'")


def create_datasets(config: dict):
    """Create train and validation datasets from config"""
    target_size = tuple(config['data']['target_size'])
    datasets_to_use = config['data']['datasets']
    
    train_datasets = []
    val_datasets = []
    
    # 🔥 UOAIS Support
    if datasets_to_use in ['uoais', 'all']:
        print("Loading UOAIS-Sim dataset...")
        uoais_config = config['data']['uoais']
        
        # Train
        try:
            uoais_train = create_dataset('uoais', uoais_config['root_dir'], 'train')
            if uoais_train: train_datasets.append(uoais_train)
        except Exception as e:
            print(f"Warning: Failed to load UOAIS train: {e}")

        # Val
        try:
            uoais_val = create_dataset('uoais', uoais_config['root_dir'], 'val')
            if uoais_val: val_datasets.append(uoais_val)
        except Exception as e:
            print(f"Warning: Failed to load UOAIS val: {e}")

    # ViTASim
    if datasets_to_use in ['vitasim', 'both', 'all']:
        print("Loading ViTASim dataset...")
        vitasim_config = config['data']['vitasim']
        train_datasets.append(create_dataset('vitasim', vitasim_config['root_dir'], 'train'))
        val_datasets.append(create_dataset('vitasim', vitasim_config['root_dir'], 'val'))
    
    # COCOA
    if datasets_to_use in ['cocoa', 'both', 'all']:
        print("Loading COCOA dataset...")
        cocoa_config = config['data']['cocoa']
        if os.path.exists(cocoa_config['train_annotations']):
            train_datasets.append(create_dataset('cocoa', cocoa_config['root_dir'], 'train'))
        if os.path.exists(cocoa_config['val_annotations']):
            val_datasets.append(create_dataset('cocoa', cocoa_config['root_dir'], 'val'))
    
    # KINS
    if datasets_to_use in ['kins', 'all']:
        print("Loading KINS dataset...")
        kins_config = config['data']['kins']
        enlarge_coef = kins_config.get('enlarge_coef', 2.0)
        train_ann_path = os.path.join(kins_config['root_dir'], kins_config['train_annotations'])
        val_ann_path = os.path.join(kins_config['root_dir'], kins_config['val_annotations'])
        
        if os.path.exists(train_ann_path):
            train_datasets.append(create_dataset('kins', kins_config['root_dir'], 'train', enlarge_coef))
        if os.path.exists(val_ann_path):
            val_datasets.append(create_dataset('kins', kins_config['root_dir'], 'val', enlarge_coef))
    
    # Combine
    if len(train_datasets) > 1:
        train_dataset = CombinedDataset(train_datasets)
    elif len(train_datasets) == 1:
        train_dataset = train_datasets[0]
    else:
        # 如果前面都失败了，抛出详细错误
        print(f"Available datasets in config: {datasets_to_use}")
        raise ValueError(f"No valid datasets found! Please check config paths and 'datasets' field.")
    
    if len(val_datasets) > 1:
        val_dataset = CombinedDataset(val_datasets)
    elif len(val_datasets) == 1:
        val_dataset = val_datasets[0]
    else:
        raise ValueError("No valid validation datasets found!")
    
    return train_dataset, val_dataset


def compute_iou(pred: torch.Tensor, target: torch.Tensor, threshold: float = 0.5) -> float:
    """Compute IoU metric (expects Probabilities or Binary, NOT Logits)"""
    # Safety check: if inputs are logits (have negative values), sigmoid them first
    # 这对验证过程至关重要，因为我们移除了模型里的 Sigmoid
    if pred.min() < 0 or pred.max() > 1.0:
        pred = torch.sigmoid(pred)
        
    pred = (pred > threshold).float()
    target = (target > threshold).float()
    
    intersection = (pred * target).sum()
    union = pred.sum() + target.sum() - intersection
    
    if union == 0:
        return 1.0 if pred.sum() == 0 and target.sum() == 0 else 0.0
    
    return (intersection / union).item()


def evaluate_model(
    model: nn.Module,
    dataloader: DataLoader,
    criterion: nn.Module,
    device: torch.device
) -> Dict[str, float]:
    """Evaluate model on validation set."""
    model.eval()
    
    total_loss = 0.0
    total_amodal_loss = 0.0
    total_occluded_loss = 0.0
    
    amodal_ious = []
    occluded_ious = []
    visible_ious = []
    
    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Evaluating", leave=False):
            images = batch['image'].to(device)
            visible_masks = batch['visible_mask'].to(device)
            amodal_masks = batch['amodal_mask'].to(device)
            
            # Forward pass
            predictions = model(images, visible_masks)
            
            # Compute loss
            losses = criterion(predictions, amodal_masks, visible_masks)
            
            total_loss += losses['total'].item()
            total_amodal_loss += losses['amodal'].item()
            total_occluded_loss += losses['occluded'].item()
            
            # Compute IoU metrics
            batch_size = images.size(0)
            
            # 🔥 Logits -> Probs for IoU calculation
            # 在这里必须转回概率，否则 IoU 计算会错乱
            amodal_probs = torch.sigmoid(predictions['amodal'])
            occluded_probs = torch.sigmoid(predictions['occluded'])
            
            for i in range(batch_size):
                amodal_iou = compute_iou(amodal_probs[i], amodal_masks[i])
                amodal_ious.append(amodal_iou)
                
                visible_iou = compute_iou(visible_masks[i], visible_masks[i])
                visible_ious.append(visible_iou)
                
                amodal_bool = amodal_masks[i] > 0.5
                visible_bool = visible_masks[i] < 0.5
                occluded_target = (amodal_bool & visible_bool).float()
                
                occluded_iou = compute_iou(occluded_probs[i], occluded_target)
                occluded_ious.append(occluded_iou)
    
    num_batches = len(dataloader)
    
    metrics = {
        'val_loss': total_loss / num_batches,
        'val_amodal_loss': total_amodal_loss / num_batches,
        'val_occluded_loss': total_occluded_loss / num_batches,
        'val_amodal_iou': np.mean(amodal_ious),
        'val_occluded_iou': np.mean(occluded_ious),
        'val_visible_iou': np.mean(visible_ious)
    }
    return metrics


def get_custom_run_name(config: dict, occluded_weight_override: Optional[float] = None) -> str:
    """Generate a custom run name for WandB."""
    occluded_weight = occluded_weight_override if occluded_weight_override is not None else config['training']['loss_weights']['occluded']
    lr = config['training']['learning_rate']
    batch_size = config['training']['batch_size']
    timestamp = datetime.now().strftime("%m%d_%H%M")
    run_name = f"hybridfused_occ_{occluded_weight:.2f}-lr_{lr}-bs_{batch_size}-{timestamp}"
    return run_name


def train_hybrid_fused_model(
    config_path: str,
    resume_from: Optional[str] = None,
    occluded_weight_override: Optional[float] = None,
    reset_epoch: bool = False
):
    """
    Train the hybrid+fused dual-head model.
    (Optimized with AMP, cudnn.benchmark, and correct Scheduler order)
    """
    os.environ['CUDA_LAUNCH_BLOCKING'] = '1'
    
    # 🔥 Enable cudnn benchmark for speed
    cudnn.benchmark = True
    
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    
    set_seed(config['training']['seed'])
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    if occluded_weight_override is not None:
        config['training']['loss_weights']['occluded'] = occluded_weight_override
        print(f"✅ Overriding occluded weight: {occluded_weight_override}")
    
    custom_run_name = get_custom_run_name(config, occluded_weight_override)
    wandb.init(
        project=config['wandb']['project'],
        entity=config['wandb'].get('entity'),
        config=config,
        name=custom_run_name
    )
    print(f"WandB run name: {custom_run_name}")
    
    print("\nLoading datasets...")
    train_dataset, val_dataset = create_datasets(config)
    
    # 🔥 优化 DataLoader：pin_memory=True, persistent_workers=True
    train_loader = DataLoader(
        train_dataset,
        batch_size=config['training']['batch_size'],
        shuffle=True,
        num_workers=config['training']['num_workers'],
        pin_memory=True,
        drop_last=True,
        collate_fn=safe_collate_fn,
        persistent_workers=True
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=config['training']['batch_size'],
        shuffle=False,
        num_workers=config['training']['num_workers'],
        pin_memory=True,
        collate_fn=safe_collate_fn,
        persistent_workers=True
    )
    
    print(f"Train dataset: {len(train_dataset)} samples, {len(train_loader)} batches")
    print(f"Val dataset: {len(val_dataset)} samples, {len(val_loader)} batches")
    
    print("\nCreating hybrid+fused dual-head model...")
################################################################################################################################
####################################消融########################################################################################
    # model = HybridFusedDualHeadAmodalViT(**config['model']).to(device)
    # 2. 启用 ResNet50 Baseline
    print("🔥 Using ResNet50 Baseline Model (Sanity Check)")
    model = CNNAmodalBaseline(
        backbone='resnet50',
        use_cim=True,
        img_size=224,             # 对应你的 config['model']['img_size']
        embed_dim=768,            # 必须固定为 768 以对齐 Decoder
        shared_channels=[512, 256],      # 保持不变
        task_specific_channels=[128, 64], # 保持不变
        pretrained=True           # 使用 ImageNet 预训练权重
    ).to(device)
    
    # Print parameter counts
    trainable_params = model.get_trainable_params()
    print(f"\nTrainable parameters:")
    for name, count in trainable_params.items():
        print(f"  {name}: {count:,}")

    criterion = HybridFusedDualHeadLoss(weights=config['training']['loss_weights'])
    
    optimizer_config = config['training'].get('optimizer', {})
    optimizer_type = optimizer_config.get('type', 'adamw')
    lr_value = float(config['training']['learning_rate'])
    wd_value = float(config['training']['weight_decay'])
    
    if optimizer_type.lower() == 'adam':
        optimizer = Adam(model.parameters(), lr=lr_value, weight_decay=wd_value)
    else:
        optimizer = AdamW(model.parameters(), lr=lr_value, weight_decay=wd_value)
    
    # 🔥 Initialize AMP Scaler
    use_amp = config['training'].get('mixed_precision', False)
    scaler = GradScaler(enabled=use_amp)
    if use_amp:
        print("🚀 Mixed Precision Training (AMP) Enabled!")
    
    scheduler_config = config['training'].get('scheduler', {})
    if scheduler_config.get('type') == 'warmup_linear':
        warmup_iters = scheduler_config.get('warmup_iters', 1000)
        total_iters = config['training']['epochs'] * len(train_loader)
        
        def lr_lambda(current_step):
            if current_step < warmup_iters:
                return float(current_step) / float(max(1, warmup_iters))
            progress = float(current_step - warmup_iters) / float(max(1, total_iters - warmup_iters))
            return max(0.0, 1.0 - progress)
        
        scheduler = LambdaLR(optimizer, lr_lambda)
    else:
        scheduler = CosineAnnealingLR(
            optimizer,
            T_max=config['training']['epochs'],
            eta_min=float(config['training']['min_lr'])
        )
    
    start_epoch = 0
    best_val_iou = 0.0
    best_val_loss = float('inf')
    
    if resume_from and os.path.exists(resume_from):
        print(f"\nResuming from checkpoint: {resume_from}")
        checkpoint = torch.load(resume_from)
        
        # =========== 🔥 核心修改开始 🔥 ===========
        # 原代码: model.load_state_dict(checkpoint['model_state_dict'])
        # 新代码: 加 strict=False 以允许 SRG 模块参数缺失
        missing, unexpected = model.load_state_dict(checkpoint['model_state_dict'], strict=False)
        
        print(f"✅ 热启动成功！")
        print(f"   已加载旧权重 (Encoder/Decoder)")
        print(f"   新初始化的参数 (SRG等): {len(missing)} 个 (这是正常的)")
        # ==========================================
        
        if reset_epoch:
            print(f"✅ Loaded model weights only (epoch counter reset)")
            print(f"   Starting fresh training from epoch 0 on new dataset")
        else:
            optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
            scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
            start_epoch = checkpoint['epoch'] + 1
            best_val_iou = checkpoint.get('best_val_iou', 0.0)
            best_val_loss = checkpoint.get('best_val_loss', float('inf'))
            print(f"✅ Resumed from epoch {start_epoch}, best IoU: {best_val_iou:.4f}")
    
    run_name = wandb.run.name if wandb.run else "unknown_run"
    best_model_dir = Path(f"best-models-dual-head-hybrid-fused/{run_name}")
    best_model_dir.mkdir(parents=True, exist_ok=True)
    print(f"✅ Best model will be saved to: {best_model_dir}")
    
    print("\n" + "="*70)
    print("Starting training...")
    print("="*70)
    
    global_step = 0
    accumulation_steps = config['training'].get('gradient_accumulation_steps', 1)
    
    for epoch in range(start_epoch, config['training']['epochs']):
        model.train()
        
        epoch_loss = 0.0
        epoch_amodal_loss = 0.0
        epoch_occluded_loss = 0.0
        
        progress_bar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{config['training']['epochs']}")
        
        for batch_idx, batch in enumerate(progress_bar):
            images = batch['image'].to(device, non_blocking=True)
            visible_masks = batch['visible_mask'].to(device, non_blocking=True)
            amodal_masks = batch['amodal_mask'].to(device, non_blocking=True)
            
            # 🔥 AMP Forward
            with autocast(enabled=use_amp):
                predictions = model(images, visible_masks)
                losses = criterion(predictions, amodal_masks, visible_masks)
                loss = losses['total']
                if accumulation_steps > 1:
                    loss = loss / accumulation_steps
            
            # 🔥 AMP Backward
            scaler.scale(loss).backward()
            
            if (batch_idx + 1) % accumulation_steps == 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), 
                    max_norm=config['training']['gradient_clip_norm']
                )
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad()
                
                # 🔥 Scheduler fix: step() after optimizer.step()
                if scheduler_config.get('type') == 'warmup_linear':
                    scheduler.step()
            
            epoch_loss += loss.item() * (accumulation_steps if accumulation_steps > 1 else 1)
            epoch_amodal_loss += losses['amodal'].item()
            epoch_occluded_loss += losses['occluded'].item()
            
            progress_bar.set_postfix({
                'loss': f"{loss.item():.4f}",
                'amodal': f"{losses['amodal'].item():.4f}",
                'occluded': f"{losses['occluded'].item():.4f}",
                'lr': f"{optimizer.param_groups[0]['lr']:.6f}"
            })
            
            if global_step % 10 == 0:
                wandb.log({
                    'train/step_loss': loss.item(),
                    'train/step_amodal_loss': losses['amodal'].item(),
                    'train/learning_rate': optimizer.param_groups[0]['lr'],
                    'global_step': global_step
                }, step=global_step)
            
            global_step += 1
        
        num_batches = len(train_loader)
        epoch_loss /= num_batches
        
        val_metrics = evaluate_model(model, val_loader, criterion, device)
        
        wandb.log({
            'epoch': epoch + 1,
            'train/epoch_loss': epoch_loss,
            'val/loss': val_metrics['val_loss'],
            'val/amodal_iou': val_metrics['val_amodal_iou'],
            'val/occluded_iou': val_metrics['val_occluded_iou'],
        }, step=global_step)
        
        print(f"\nEpoch {epoch+1} Summary: Train Loss: {epoch_loss:.4f} | Val IoU: {val_metrics['val_amodal_iou']:.4f}")
        # ==================== 💾 修改后的保存逻辑 (Start) ====================
        
        # 1. 保存 Best Model (修改点：不再删除旧的 Best！)
        # 这样你可以保留 Epoch 61, Epoch 84 等所有打破过记录的节点
        if val_metrics['val_amodal_iou'] > best_val_iou:
            best_val_iou = val_metrics['val_amodal_iou']
            
            # 🛑 核心修改：注释掉下面这两行删除代码！
            # for old_file in best_model_dir.glob("best_model_epoch_*.pth"):
            #    old_file.unlink()
            
            checkpoint_path = best_model_dir / f"best_model_epoch_{epoch+1}.pth"
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict(),
                'best_val_iou': best_val_iou,
                'config': config
            }, checkpoint_path)
            print(f"  ✅ New best model saved! IoU: {best_val_iou:.4f}")

        # 2. 🔥 新增：定期强制保存 (Interval Saving)
        # 即使验证集分数没有创新高，也要每隔 2 个 Epoch 存一份
        # 作用：捕捉那些“验证集分数持平，但泛化能力变强”的中间态模型
        save_interval = 2  
        if (epoch + 1) % save_interval == 0:
            # 注意文件名区别：这里叫 checkpoint_epoch_XX
            interval_path = best_model_dir / f"checkpoint_epoch_{epoch+1}.pth"
            
            # 只有当这个文件不存在时才保存（避免和上面的 best 重复保存浪费时间）
            if not interval_path.exists():
                torch.save({
                    'epoch': epoch,
                    'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'scheduler_state_dict': scheduler.state_dict(),
                    'best_val_iou': best_val_iou,
                    'config': config
                }, interval_path)
                print(f"  💾 Regular checkpoint saved: {interval_path.name}")
        
        # ==================== 💾 修改后的保存逻辑 (End) ====================

        if scheduler_config.get('type', 'cosine') != 'warmup_linear':
            scheduler.step()
        
        print("-" * 70)
        
    #     if val_metrics['val_amodal_iou'] > best_val_iou:
    #         best_val_iou = val_metrics['val_amodal_iou']
    #         for old_file in best_model_dir.glob("best_model_epoch_*.pth"):
    #             old_file.unlink()
    #         checkpoint_path = best_model_dir / f"best_model_epoch_{epoch+1}.pth"
    #         torch.save({
    #             'epoch': epoch,
    #             'model_state_dict': model.state_dict(),
    #             'optimizer_state_dict': optimizer.state_dict(),
    #             'scheduler_state_dict': scheduler.state_dict(),
    #             'best_val_iou': best_val_iou,
    #             'config': config
    #         }, checkpoint_path)
    #         print(f"  ✅ New best model saved! IoU: {best_val_iou:.4f}")
            
    #     if scheduler_config.get('type', 'cosine') != 'warmup_linear':
    #         scheduler.step()
        
    #     print("-" * 70)

    # wandb.finish()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train Hybrid+Fused Dual-Head ViTA-Seg")
    parser.add_argument('--config', type=str, default='config_dual_head_hybrid_fused.yaml', help='Path to configuration file')
    parser.add_argument('--resume', type=str, default=None, help='Path to checkpoint to resume from')
    parser.add_argument('--occluded-weight', type=float, default=None, help='Override occluded loss weight')
    parser.add_argument('--reset-epoch', action='store_true', help='Reset epoch counter to 0')
    
    args = parser.parse_args()
    # ================= 📝 新增：自动日志保存模块 =================
    # 1. 创建 logs 文件夹
    log_dir = "logs"
    os.makedirs(log_dir, exist_ok=True)
    
    # 2. 根据时间和数据集生成日志文件名
    # 例如: logs/train_kins_20260121_2230.txt
    dataset_name = "unknown"
    # 尝试从 yaml 配置里猜一下数据集名字，或者简单点直接用 args.config 的名字
    if "kins" in args.config.lower(): dataset_name = "kins"
    elif "cocoa" in args.config.lower(): dataset_name = "cocoa"
    elif "uoais" in args.config.lower(): dataset_name = "uoais"
    
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    log_filename = os.path.join(log_dir, f"train_{dataset_name}_{timestamp}.txt")
    
    # 3. 劫持 stdout 和 stderr
    # 这样无论是 print() 还是 报错的 Traceback 都会被记下来
    sys.stdout = Logger(log_filename, sys.stdout)

    
    print(f"✅ 日志模块已启动！所有输出将同步保存到: {log_filename}")
    print("="*60)
    # ===========================================================

 
    
    train_hybrid_fused_model(
        args.config,
        resume_from=args.resume,
        occluded_weight_override=args.occluded_weight,
        reset_epoch=args.reset_epoch
    )