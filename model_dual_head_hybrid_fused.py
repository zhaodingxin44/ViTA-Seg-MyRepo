"""
Dual-Head HYBRID+FUSED ViTA-Seg Model

This model combines the best of both approaches:
1. Shared early decoder layers (common low-level features)
2. Task-specific late decoder layers (specialized high-level features)
3. Fusion of occluded penultimate features into amodal prediction

Architecture Innovation:
- Hybrid: Task-specific branches learn specialized features
- Fusion: Occluded specialized features help refine amodal prediction
- Result: Best of both worlds - specialization + collaboration

The hypothesis: Task-specific learning paths + cross-task fusion should
yield the best performance by combining specialized expertise with collaboration.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from typing import Dict, Optional
import warnings
import torch.fft

try:
    from model import AmodalViT as BaseAmodalViT
    BASE_MODEL_AVAILABLE = True
except ImportError:
    BASE_MODEL_AVAILABLE = False
    warnings.warn("Base model not available. Make sure model.py is in the same directory.")


class CausalInterventionModule(nn.Module):
    def __init__(self, dim, num_heads=4):
        super().__init__()
        self.norm_geo = nn.LayerNorm(dim)
        self.norm_rgb = nn.LayerNorm(dim)
        
        # 保持你的 Attention 结构不变
        self.attention = nn.MultiheadAttention(embed_dim=dim, num_heads=num_heads, batch_first=True)
        
        # ❌ 删除原来的 Gate
        # self.gate = ... 
        
        # ✅ 新增：可学习的缩放因子 gamma，初始化为 0
        self.gamma = nn.Parameter(torch.zeros(1)) 

    def forward(self, rgb_tokens, geo_tokens):
        # rgb_tokens: [B, N, C]
        # geo_tokens: [B, N, C]
        
        # 1. 归一化 (保持不变)
        query = self.norm_geo(geo_tokens)
        key = value = self.norm_rgb(rgb_tokens)
        
        # 2. Cross Attention (保持不变)
        # 用 Geometry 去筛选/重组 RGB 特征
        refined_features, _ = self.attention(query, key, value)
        
        # 3. ✅ 关键修改：残差连接 + 零初始化
        # 训练开始时 gamma=0，所以 out = rgb_tokens (完全等同于 Baseline)
        # 随着训练进行，模型会慢慢增加 gamma 的值，只在有益的时候引入 refined_features
        out = rgb_tokens + self.gamma * refined_features
        
        return out



class SpectralGeometricReliabilityGate(nn.Module):
    """
    [SCI Innovation Module] Spectral-Geometric Reliability Gate (SGRF)
    
    Purpose:
    1. Detects domain gap (Sim2Real uncertainty).
    2. Filters out unreliable high-frequency RGB textures (Spectral Gating).
    3. Re-injects geometric priors (Visible Mask) when RGB is unreliable.
    """
    def __init__(self, dim, img_size, reduction=16):
        super().__init__()
        self.dim = dim
        self.img_size = img_size
        
        # 1. Uncertainty Estimator (判断 RGB 是否可靠)
        # Global Avg Pool -> MLP -> Sigmoid -> Alpha (0~1)
        # Alpha near 1: RGB is reliable (Simulation)
        # Alpha near 0: RGB is unreliable (Real World / Texture Noise)
        self.uncertainty_estimator = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(dim, dim // reduction),
            nn.ReLU(inplace=True),
            nn.Linear(dim // reduction, dim),
            nn.Sigmoid()
        )
        
        # 2. Geometric Encoder (专门处理 Visible Mask 的小分支)
        # 把原始的 visible mask 编码成和 feature map 一样的维度
        self.geo_encoder = nn.Sequential(
            nn.Conv2d(1, dim // 4, kernel_size=3, padding=1, stride=2), # 224->112
            nn.BatchNorm2d(dim // 4),
            nn.ReLU(),
            nn.Conv2d(dim // 4, dim, kernel_size=3, padding=1, stride=2), # 112->56 (matches ViT output)
            nn.BatchNorm2d(dim),
            nn.ReLU()
        )
        
        # 3. Geometric Fusion Gate
        self.geo_gate = nn.Sequential(
            nn.Conv2d(dim * 2, dim, 1),
            nn.BatchNorm2d(dim),
            nn.ReLU()
        )

    def forward(self, x, visible_mask_raw):
        """
        x: Encoder features [B, C, H, W] (e.g., [B, 768, 14, 14] or reshaped tokens)
        visible_mask_raw: Raw input mask [B, 1, 224, 224]
        """
        B, C, H, W = x.shape
        
        # === Step 1: Estimate Reliability (Alpha) ===
        # alpha shape: [B, C] - channel-wise reliability
        alpha = self.uncertainty_estimator(x).view(B, C, 1, 1)

        
        # === Step 2: Spectral Filtering (Frequency Domain) ===
        # FFT transform
        # x_freq: [B, C, H, W/2+1] (Complex numbers)
        x_freq = torch.fft.rfft2(x, norm='backward')
        
        # Design a learnable Low-Pass Filter mechanism via Alpha
        # High alpha (reliable) -> Keep all frequencies
        # Low alpha (unreliable) -> Suppress High frequencies
        
        # Create a frequency grid mask (High freq = 1, Low freq = 0)
        h_idx = torch.arange(H, device=x.device).view(1, 1, H, 1)
        w_idx = torch.arange(W // 2 + 1, device=x.device).view(1, 1, 1, W // 2 + 1)
        # Simple distance from DC component (0,0)
        freq_dist = torch.sqrt(h_idx**2 + w_idx**2)
        freq_dist = freq_dist / freq_dist.max() # Normalize to 0~1
        
        # Suppression Mask:
        # If alpha is 1 (reliable), mask is 1 everywhere (keep all).
        # If alpha is 0 (unreliable), mask drops to 0 at high frequencies.
        # Formula: 1 - (1 - alpha) * freq_dist
        # High freq (dist=1) & Low alpha (0) -> Mask = 0 (Filtered!)
        spectral_mask = 1.0 - (1.0 - alpha) * freq_dist
        
        # Apply filter
        x_freq_filtered = x_freq * spectral_mask
        
        # Inverse FFT
        x_filtered = torch.fft.irfft2(x_freq_filtered, s=(H, W), norm='backward')
        
        # === Step 3: Geometric Re-injection ===
        # Re-encode the raw visible mask to match feature dimensions
        # visible_mask_raw: [B, 1, 224, 224] -> [B, 768, 14, 14]
        # Note: You might need to adjust stride in __init__ if encoder output size differs
        # Assuming encoder output is 1/16 of input (14x14 for 224img)
        # If your encoder features are 56x56, adjust geo_encoder strides in __init__
        
        # Resize visible mask to match encoder output spatial dim if conv strides don't match perfectly
        if visible_mask_raw.shape[-1] != H * 16: # Simple check
             visible_mask_raw = F.interpolate(visible_mask_raw, size=(H*4, W*4)) # Adjust roughly

        geo_feat = self.geo_encoder(visible_mask_raw)
        
        # Ensure spatial dims match
        if geo_feat.shape[-2:] != x.shape[-2:]:
             geo_feat = F.interpolate(geo_feat, size=(H, W), mode='bilinear')

        # Gated Fusion: 
        # Weighted by (1 - alpha). Less reliable RGB = More geometric weight.
        geo_weight = 1.0 - alpha.mean(dim=1, keepdim=True) # [B, 1, 1, 1]
        
        # Final Feature = Filtered_RGB + Weight * Visible_Geo
        out = x_filtered + geo_weight * geo_feat
        
        return out, alpha.mean() # Return alpha for logging/loss if needed


class HybridFusedDualHeadDecoder(nn.Module):
    """
    Hybrid+Fused dual-head decoder.
    
    Architecture:
        Shared early decoder (768→512→256) - Common low-level features
        ↓
        Split into task-specific branches
        ↓
        Occluded late decoder (256→128→64) - Occluded-specific features
        Amodal late decoder (256→128→64) - Amodal-specific features
        ↓
        Fusion: Occluded penultimate + Amodal penultimate → Final amodal mask
    """
    
    def __init__(
        self,
        encoder_dim: int = 768,
        shared_channels: list = [512, 256],  # Early shared layers
        task_specific_channels: list = [128, 64],  # Late task-specific layers
        num_patches: int = 196,
        img_size: int = 224,
        patch_size: int = 16
    ):
        super().__init__()
        
        self.num_patches = num_patches
        self.img_size = img_size
        self.patch_size = patch_size
        self.grid_size = img_size // patch_size
        
        # === SHARED EARLY DECODER LAYERS ===
        # Learn common low-level features (edges, textures, basic shapes)
        self.shared_early_layers = nn.ModuleList()
        
        in_channels = encoder_dim
        for out_channels in shared_channels:
            self.shared_early_layers.append(
                nn.Sequential(
                    nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
                    nn.BatchNorm2d(out_channels),
                    nn.ReLU(inplace=True),
                    nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
                    nn.BatchNorm2d(out_channels),
                    nn.ReLU(inplace=True),
                    nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False)
                )
            )
            in_channels = out_channels
        
        # === TASK-SPECIFIC LATE DECODER LAYERS ===
        # Occluded branch - learns to detect hidden regions through specialized path
        self.occluded_late_layers = nn.ModuleList()
        in_channels = shared_channels[-1]
        for out_channels in task_specific_channels:
            self.occluded_late_layers.append(
                nn.Sequential(
                    nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
                    nn.BatchNorm2d(out_channels),
                    nn.ReLU(inplace=True),
                    nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
                    nn.BatchNorm2d(out_channels),
                    nn.ReLU(inplace=True),
                    nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False)
                )
            )
            in_channels = out_channels
        
        # Amodal branch - learns complete object shape through specialized path
        self.amodal_late_layers = nn.ModuleList()
        in_channels = shared_channels[-1]
        for out_channels in task_specific_channels:
            self.amodal_late_layers.append(
                nn.Sequential(
                    nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
                    nn.BatchNorm2d(out_channels),
                    nn.ReLU(inplace=True),
                    nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
                    nn.BatchNorm2d(out_channels),
                    nn.ReLU(inplace=True),
                    nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False)
                )
            )
            in_channels = out_channels
        
        # === PENULTIMATE LAYERS (before fusion) ===
        final_channels = task_specific_channels[-1]
        
        # Occluded penultimate (produces features for fusion)
        self.occluded_penultimate = nn.Sequential(
            nn.Conv2d(final_channels, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True)
        )
        
        # Amodal penultimate (produces features for fusion)
        self.amodal_penultimate = nn.Sequential(
            nn.Conv2d(final_channels, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True)
        )
        
        # === FUSION LAYER ===
        # Combines specialized occluded and amodal features
        # Input: 32 (amodal) + 32 (occluded) = 64 channels
        self.fusion = nn.Sequential(
            nn.Conv2d(64, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True)
        )
        
        # === FINAL PREDICTION HEADS ===
        # Occluded final (independent)
        self.occluded_final = nn.Sequential(
            nn.Conv2d(32, 1, kernel_size=1),
            
        )
        
        # Amodal final (from fused features)
        self.amodal_final = nn.Sequential(
            nn.Conv2d(32, 1, kernel_size=1),
            
        )
        
    def forward(self, features: Tensor) -> Dict[str, Tensor]:
        """
        Args:
            features: Encoder output [B, num_patches+1, embed_dim] (with CLS token)
            
        Returns:
            dict with keys:
                - 'amodal': Fused amodal mask [B, 1, H, W]
                - 'occluded': Occluded mask [B, 1, H, W]
                - 'amodal_penultimate': Amodal penultimate features [B, 32, H, W]
                - 'occluded_penultimate': Occluded penultimate features [B, 32, H, W]
        """
        B = features.size(0)
        
        # Remove CLS token
        features = features[:, 1:, :]  # [B, num_patches, embed_dim]
        
        # Reshape to spatial feature map
        features = features.transpose(1, 2)  # [B, embed_dim, num_patches]
        features = features.reshape(B, -1, self.grid_size, self.grid_size)
        
        # === SHARED EARLY DECODER ===
        # Both tasks benefit from common low-level features
        x = features
        for layer in self.shared_early_layers:
            x = layer(x)
        # x is now [B, 256, 56, 56] - shared features at mid-resolution
        
        # === SPLIT INTO TASK-SPECIFIC BRANCHES ===
        # Occluded branch - specialized path for hidden region detection
        x_occluded = x
        for layer in self.occluded_late_layers:
            x_occluded = layer(x_occluded)
        # x_occluded is now [B, 64, 224, 224] - specialized occluded features
        
        # Amodal branch - specialized path for complete shape reasoning
        x_amodal = x
        for layer in self.amodal_late_layers:
            x_amodal = layer(x_amodal)
        # x_amodal is now [B, 64, 224, 224] - specialized amodal features
        
        # === PENULTIMATE FEATURES ===
        occluded_penult = self.occluded_penultimate(x_occluded)  # [B, 32, 224, 224]
        amodal_penult = self.amodal_penultimate(x_amodal)        # [B, 32, 224, 224]
        
        # === OCCLUDED BRANCH (INDEPENDENT) ===
        occluded_mask = self.occluded_final(occluded_penult)  # [B, 1, 224, 224]
        
        # === AMODAL BRANCH (FUSED) ===
        # FUSION: Concatenate specialized features from both branches
        fused = torch.cat([amodal_penult, occluded_penult], dim=1)  # [B, 64, 224, 224]
        fused = self.fusion(fused)  # [B, 32, 224, 224]
        
        # Final amodal prediction from fused specialized features
        amodal_mask = self.amodal_final(fused)  # [B, 1, 224, 224]
        
        return {
            'amodal': amodal_mask,
            'occluded': occluded_mask,
            'amodal_penultimate': amodal_penult,
            'occluded_penultimate': occluded_penult
        }


class HybridFusedDualHeadAmodalViT(nn.Module):
    """
    Complete hybrid+fused dual-head ViTA-Seg model.
    
    Combines hybrid architecture (task-specific branches) with fusion (cross-task collaboration).
    """
    def __init__(
        self,
        img_size: int = 224,
        patch_size: int = 16,
        in_channels: int = 4,
        embed_dim: int = 768,
        depth: int = 12,
        num_heads: int = 12,
        mlp_ratio: float = 4.0,
        dropout: float = 0.1,
        shared_channels: list = [512, 256],
        task_specific_channels: list = [128, 64],
        pretrained_model: str = None,
        freeze_pretrained: bool = False,
        freeze_backbone: bool = False
    ):
        super().__init__()
        
        if not BASE_MODEL_AVAILABLE:
            raise ImportError("Base model not available. Make sure model.py is accessible.")
        
        # Create base model to reuse encoder with pretrained support
        self.base_model = BaseAmodalViT(
            img_size=img_size,
            patch_size=patch_size,
            in_channels=4,
            embed_dim=embed_dim,
            num_layers=depth,
            num_heads=num_heads,
            mlp_ratio=int(mlp_ratio),
            dropout=dropout,
            num_decoder_layers=4,
            pretrained_model=pretrained_model,
            freeze_pretrained=freeze_pretrained
        )
        
        # Reuse encoder from base model
        self.encoder = self.base_model.encoder
        
        # Store pretrained info
        self.pretrained_model = pretrained_model

        # ============================================================
        # 🛑 [已修改] 移除 SGRF，替换为因果干预模块 (CIM)
        # ============================================================
        
        # 1. 删除旧的 SGRF (或者注释掉)
        # self.srg = SpectralGeometricReliabilityGate(...) 

        # 2. [新增] 几何嵌入层 (Geo Patch Embed)
        # 作用：把输入的 Visible Mask (B,1,H,W) 变成 Token (B,N,C)，从而能作为 Query
        self.geo_patch_embed = nn.Conv2d(
            in_channels=1,         # Mask 是单通道
            out_channels=embed_dim, # 维度对齐 ViT (例如 768)
            kernel_size=patch_size, # 例如 16
            stride=patch_size       # 例如 16
        )

        # 3. [新增] 因果干预模块 (Causal Intervention Module)
        # 作用：利用 Geometry Token 清洗 RGB Token
        self.cim = CausalInterventionModule(
            dim=embed_dim, 
            num_heads=num_heads # 使用和主干一样的头数，或者默认4
        )
        # ============================================================
        
        num_patches = (img_size // patch_size) ** 2
        
        # Create hybrid+fused dual-head decoder
        self.decoder = HybridFusedDualHeadDecoder(
            encoder_dim=embed_dim,
            shared_channels=shared_channels,
            task_specific_channels=task_specific_channels,
            num_patches=num_patches,
            img_size=img_size,
            patch_size=patch_size
        )
        
        # Freeze backbone if requested
        if freeze_backbone:
            self._freeze_encoder()
    
    def _freeze_encoder(self):
        """Freeze encoder parameters"""
        for param in self.encoder.parameters():
            param.requires_grad = False
        print("✅ Encoder frozen")

    def forward(self, image: Tensor, visible_mask: Tensor) -> Dict[str, Tensor]:
        # 1. Input Concatenation (保持原样：RGB + Mask Early Fusion)
        x = torch.cat([image, visible_mask], dim=1)
        
        # 2. Encoder Pass
        # encoded_features_raw: [B, N+1, C] (包含 CLS token)
        encoded_features_raw, skip_features = self.encoder(x)
        
        # ============ 🛑 因果干预逻辑 (CIM) - 已修复 & 已启用 🛑 ============
        
        # A. 准备 Tokens
        cls_token = encoded_features_raw[:, 0:1, :]  # [B, 1, C]
        rgb_spatial = encoded_features_raw[:, 1:, :] # [B, N, C]
        
        # B. 准备 Geometry Tokens (Query)
        # 将 Visible Mask 编码成 Token 序列
        geo_feat = self.geo_patch_embed(visible_mask) 
        geo_tokens = geo_feat.flatten(2).transpose(1, 2) # [B, N, C]
        
        # 🔥🔥🔥【核心修复：变量名修正】🔥🔥🔥
        # 原代码报错因为 model.py 里叫 pos_embedding，而不是 pos_embed
        # 注意：skip CLS token (index 0)
        geo_tokens = geo_tokens + self.encoder.pos_embedding[:, 1:, :] 
        
        # C. 执行因果干预 (CIM) - Residual Mode (Gamma)
        # 这一步会执行：out = rgb + gamma * attention(mask, rgb)
        refined_spatial = self.cim(rgb_spatial, geo_tokens)
        
        # D. 拼回 CLS token
        encoded_features_refined = torch.cat([cls_token, refined_spatial], dim=1)
        
        # 给 reliability 一个占位值
        reliability_score = torch.tensor(1.0, device=x.device)
        
        # ============ 🛑 因果干预逻辑结束 🛑 ============
        
        # 6. Decoder Pass (使用清洗后的特征进行解码)
        predictions = self.decoder(encoded_features_refined)
        
        # 附带 reliability
        predictions['reliability'] = reliability_score
        
        return predictions


    
    # #########################################  消融 ####################################################  
    # def forward(self, image: Tensor, visible_mask: Tensor) -> Dict[str, Tensor]:
    #     # 1. Input Concatenation (保持原样：RGB + Mask Early Fusion)
    #     # 这是强 Baseline 的基础，保留它确保下限
    #     x = torch.cat([image, visible_mask], dim=1)
        
    #     # 2. Encoder Pass
    #     # encoded_features_raw: [B, N+1, C] (包含 CLS token)
    #     encoded_features_raw, skip_features = self.encoder(x)
        
    #     # ============ 🛑 因果干预逻辑 (Ablation: ON) 🛑 ============
        
    #     # A. 准备 RGB Tokens
    #     cls_token = encoded_features_raw[:, 0:1, :]  # [B, 1, C]
    #     rgb_spatial = encoded_features_raw[:, 1:, :] # [B, N, C]
        
    #     # B. 准备 Geometry Tokens 
    #     # (虽然 Baseline 不用，但为了避免修改 __init__ 报错，这几行保留也无所谓，
    #     #  或者你可以注释掉以节省微量的计算，但不影响结果)
    #     # geo_feat = self.geo_patch_embed(visible_mask) 
    #     # geo_tokens = geo_feat.flatten(2).transpose(1, 2) 
        
    #     # C. 执行因果干预 (CIM) ---> 【核心修改点：Baseline 模式】
    #     # ---------------------------------------------------------
    #     # [Ablation Mode: ON] 开启消融模式 -> 禁用 CIM
        
    #     # ❌ (Ours) 必须注释掉！绝不能让数据流经 self.cim
    #     # refined_spatial = self.cim(rgb_spatial, geo_tokens)
        
    #     # ✅ (Baseline) 必须启用！直接赋值，跳过处理
    #     refined_spatial = rgb_spatial  
    #     # --------------------------------------------------------
        
    #     # D. 拼回 CLS token
    #     # 此时 refined_spatial 就是原始的 rgb_spatial
    #     encoded_features_refined = torch.cat([cls_token, refined_spatial], dim=1)
        
    #     # 给 reliability 一个占位值
    #     reliability_score = torch.tensor(1.0, device=x.device)
        
    #     # ============ 🛑 因果干预逻辑结束 🛑 ============
        
    #     # 6. Decoder Pass (解码原始特征)
    #     predictions = self.decoder(encoded_features_refined)
        
    #     predictions['reliability'] = reliability_score
        
    #     return predictions
        

   

    
    def load_pretrained_encoder(self, checkpoint_path: str):
        """Load pretrained encoder weights"""
        checkpoint = torch.load(checkpoint_path, map_location='cpu')
        
        if 'model_state_dict' in checkpoint:
            state_dict = checkpoint['model_state_dict']
        else:
            state_dict = checkpoint
        
        # Filter encoder weights
        encoder_dict = {}
        for k, v in state_dict.items():
            if any(key in k for key in ['patch_embed', 'cls_token', 'pos_embed', 'encoder_blocks', 'encoder_norm']):
                encoder_dict[k] = v
        
        # Load encoder weights
        missing, unexpected = self.load_state_dict(encoder_dict, strict=False)
        
        print(f"✅ Loaded pretrained encoder from {checkpoint_path}")
        print(f"   Missing keys (expected - decoder): {len(missing)}")
        print(f"   Unexpected keys: {len(unexpected)}")
    
    def get_trainable_params(self) -> Dict[str, int]:
        """Get count of trainable parameters by component"""
        encoder_params = sum(p.numel() for p in self.encoder.parameters() if p.requires_grad)
        decoder_params = sum(p.numel() for p in self.decoder.parameters() if p.requires_grad)
        
        # Break down decoder params
        shared_params = sum(p.numel() for layer in self.decoder.shared_early_layers for p in layer.parameters())
        occluded_params = sum(p.numel() for layer in self.decoder.occluded_late_layers for p in layer.parameters())
        occluded_params += sum(p.numel() for p in self.decoder.occluded_penultimate.parameters())
        occluded_params += sum(p.numel() for p in self.decoder.occluded_final.parameters())
        amodal_params = sum(p.numel() for layer in self.decoder.amodal_late_layers for p in layer.parameters())
        amodal_params += sum(p.numel() for p in self.decoder.amodal_penultimate.parameters())
        fusion_params = sum(p.numel() for p in self.decoder.fusion.parameters())
        fusion_params += sum(p.numel() for p in self.decoder.amodal_final.parameters())
        
        return {
            'encoder': encoder_params,
            'decoder_shared_early': shared_params,
            'decoder_occluded_branch': occluded_params,
            'decoder_amodal_branch': amodal_params,
            'decoder_fusion': fusion_params,
            'decoder_total': decoder_params,
            'total': encoder_params + decoder_params
        }


class HybridFusedDualHeadLoss(nn.Module):
    """
    Loss function for hybrid+fused dual-head model.
    
    Same as standard dual-head loss.
    """
    
    def __init__(self, weights: Optional[Dict[str, float]] = None):
        super().__init__()
        
        # Default weights
        default_weights = {
            'amodal': 1.0,
            'occluded': 1.5,
            'dice': 1.0,
            'bce': 1.0
        }
        
        self.weights = weights if weights is not None else default_weights
        
        self.bce = nn.BCEWithLogitsLoss(reduction='mean')
    
    def dice_loss(self, pred: Tensor, target: Tensor, smooth: float = 1e-6) -> Tensor:
        """Compute Dice loss"""
        pred = torch.sigmoid(pred)
        pred = pred.contiguous().view(-1)
        target = target.contiguous().view(-1)
        
        intersection = (pred * target).sum()
        dice = (2. * intersection + smooth) / (pred.sum() + target.sum() + smooth)
        
        return 1 - dice
    
    def forward(
        self,
        predictions: Dict[str, Tensor],
        amodal_target: Tensor,
        visible_target: Tensor
    ) -> Dict[str, Tensor]:
        """
        Compute hybrid+fused dual-head loss.
        
        Args:
            predictions: Dict with 'amodal' and 'occluded' predictions
            amodal_target: Ground truth amodal mask [B, 1, H, W]
            visible_target: Ground truth visible mask [B, 1, H, W]
            
        Returns:
            Dict with individual losses and total loss
        """
        pred_amodal = predictions['amodal']
        pred_occluded = predictions['occluded']
        
        # Compute occluded target
        amodal_bool = amodal_target > 0.5
        visible_bool = visible_target < 0.5
        occluded_target = (amodal_bool & visible_bool).float()
        
        # Amodal losses (fused prediction)
        amodal_bce = self.bce(pred_amodal, amodal_target)
        amodal_dice = self.dice_loss(pred_amodal, amodal_target)
        
        # Occluded losses
        occluded_bce = self.bce(pred_occluded, occluded_target)
        occluded_dice = self.dice_loss(pred_occluded, occluded_target)
        
        # Weighted combination
        amodal_loss = (
            self.weights['bce'] * amodal_bce +
            self.weights['dice'] * amodal_dice
        )
        
        occluded_loss = (
            self.weights['bce'] * occluded_bce +
            self.weights['dice'] * occluded_dice
        )
        
        total_loss = (
            self.weights['amodal'] * amodal_loss +
            self.weights['occluded'] * occluded_loss
        )
        
        return {
            'total': total_loss,
            'amodal': amodal_loss,
            'occluded': occluded_loss,
            'amodal_bce': amodal_bce,
            'amodal_dice': amodal_dice,
            'occluded_bce': occluded_bce,
            'occluded_dice': occluded_dice
        }


if __name__ == "__main__":
    # Test the hybrid+fused dual-head model
    print("Testing Hybrid+Fused Dual-Head ViTA-Seg Model...")
    print("=" * 70)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")
    
    # Create model
    model = HybridFusedDualHeadAmodalViT(
        img_size=224,
        patch_size=16,
        in_channels=4,
        embed_dim=768,
        depth=12,
        num_heads=12,
        dropout=0.1,
        shared_channels=[512, 256],
        task_specific_channels=[128, 64],
        pretrained_model=None
    ).to(device)
    
    # Count parameters
    params = model.get_trainable_params()
    print(f"\nTrainable parameters:")
    for name, count in params.items():
        print(f"  {name}: {count:,}")
    
    # Test forward pass
    batch_size = 2
    image = torch.randn(batch_size, 3, 224, 224).to(device)
    visible_mask = torch.randn(batch_size, 1, 224, 224).sigmoid().to(device)
    amodal_mask = torch.randn(batch_size, 1, 224, 224).sigmoid().to(device)
    
    print(f"\nInput shapes:")
    print(f"  Image: {image.shape}")
    print(f"  Visible mask: {visible_mask.shape}")
    print(f"  Amodal mask (target): {amodal_mask.shape}")
    
    # Forward pass
    predictions = model(image, visible_mask)
    
    print(f"\nOutput shapes:")
    print(f"  Amodal (fused): {predictions['amodal'].shape}")
    print(f"  Occluded: {predictions['occluded'].shape}")
    print(f"  Amodal penultimate: {predictions['amodal_penultimate'].shape}")
    print(f"  Occluded penultimate: {predictions['occluded_penultimate'].shape}")
    
    # Test loss
    criterion = HybridFusedDualHeadLoss()
    losses = criterion(predictions, amodal_mask, visible_mask)
    
    print(f"\nLosses:")
    for key, value in losses.items():
        print(f"  {key}: {value.item():.4f}")
    
    print("\n" + "=" * 70)
    print("Key Architecture Features:")
    print("  1. Shared early decoder (768→512→256) - Common low-level features")
    print("  2. Split into task-specific branches at 256 channels")
    print("  3. Occluded late decoder (256→128→64) - Specialized occluded features")
    print("  4. Amodal late decoder (256→128→64) - Specialized amodal features")
    print("  5. FUSION: Occluded penultimate + Amodal penultimate → Final amodal")
    print("  6. Best of both worlds: Specialization + Collaboration!")
    print("=" * 70)
    
    print("\n✅ Hybrid+Fused dual-head model test completed successfully!")
