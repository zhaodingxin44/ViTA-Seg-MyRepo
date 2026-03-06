import torch
import torch.nn as nn
import torchvision.models as models
from torch import Tensor
from typing import Dict

# 🔥 直接导入你原汁原味的 CIM 和 Decoder
from model_dual_head_hybrid_fused import HybridFusedDualHeadDecoder, CausalInterventionModule

class CNNAmodalBaseline(nn.Module):
    """
    Ultimate Model: CNN Backbone + Causal Intervention Module (CIM) + Hybrid Fused Decoder
    """
    def __init__(
        self,
        backbone: str = 'resnet50', 
        use_cim: bool = True,       # 🔥 CIM 开关，默认开启！
        img_size: int = 224,
        num_classes: int = 1,
        embed_dim: int = 768,
        shared_channels: list = [512, 256],
        task_specific_channels: list = [128, 64],
        pretrained: bool = True
    ):
        super().__init__()
        
        self.backbone_name = backbone
        self.use_cim = use_cim
        print(f"🏗️ Initializing Model | Backbone: {backbone.upper()} | CIM Enabled: {use_cim}")

        # ================= 1. CNN Encoder =================
        if backbone == 'resnet101':
            resnet = models.resnet101(pretrained=pretrained, replace_stride_with_dilation=[False, False, True])
        else:
            resnet = models.resnet50(pretrained=pretrained, replace_stride_with_dilation=[False, False, True])
        
        # 第一层卷积改为 4 通道输入 (RGB + Visible Mask)
        self.encoder_stem = nn.Sequential(
            nn.Conv2d(4, 64, kernel_size=7, stride=2, padding=3, bias=False),
            resnet.bn1,
            resnet.relu,
            resnet.maxpool
        )
        if pretrained:
            with torch.no_grad():
                self.encoder_stem[0].weight[:, :3] = resnet.conv1.weight
                self.encoder_stem[0].weight[:, 3] = resnet.conv1.weight.mean(dim=1)
            
        self.layer1 = resnet.layer1
        self.layer2 = resnet.layer2
        self.layer3 = resnet.layer3
        self.layer4 = resnet.layer4 # 输出 [B, 2048, 14, 14]
        
        # 降维层：2048 -> 768
        self.proj = nn.Conv2d(2048, embed_dim, kernel_size=1)
        
        num_patches = (img_size // 16) ** 2 # 14x14 = 196
        
        # ================= 2. Causal Intervention Module (CIM) =================
        if self.use_cim:
            # 提取可见掩码的几何特征 (Geo Token)
            self.geo_patch_embed = nn.Conv2d(1, embed_dim, kernel_size=16, stride=16)
            
            # 🔥 绝对位置编码：给 CNN 特征赋予空间顺序意识
            self.pos_embed = nn.Parameter(torch.randn(1, num_patches, embed_dim) * .02)
            
            # 直接调用你写的 CIM 模块
            self.cim = CausalInterventionModule(dim=embed_dim, num_heads=12)
            print("✅ Successfully plugged in Causal Intervention Module (CIM)!")

        # Dummy CLS Token 适配 Decoder 的切片操作
        self.dummy_cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        
        # ================= 3. Hybrid Fused Decoder =================
        self.decoder = HybridFusedDualHeadDecoder(
            encoder_dim=embed_dim,
            shared_channels=shared_channels,
            task_specific_channels=task_specific_channels,
            num_patches=num_patches,
            img_size=img_size,
            patch_size=16
        )

    def forward(self, image: Tensor, visible_mask: Tensor) -> Dict[str, Tensor]:
        # 1. CNN 提取特征
        x = torch.cat([image, visible_mask], dim=1)
        x = self.encoder_stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x) 
        
        x = self.proj(x) # [B, 768, 14, 14]
        rgb_tokens = x.flatten(2).transpose(1, 2) # [B, 196, 768]
        
        # 2. 因果干预 (CIM)
        if self.use_cim:
            # 获取几何 Tokens
            geo_feat = self.geo_patch_embed(visible_mask) 
            geo_tokens = geo_feat.flatten(2).transpose(1, 2) # [B, 196, 768]
            
            # 加上位置编码
            rgb_tokens_pos = rgb_tokens + self.pos_embed
            geo_tokens_pos = geo_tokens + self.pos_embed
            
            # 喂入你的 CIM 模块进行因果干预
            refined_spatial = self.cim(rgb_tokens_pos, geo_tokens_pos)
        else:
            refined_spatial = rgb_tokens
        
        # 3. 拼接 CLS 并解码
        B = refined_spatial.shape[0]
        cls_tokens = self.dummy_cls_token.expand(B, -1, -1)
        x_with_cls = torch.cat([cls_tokens, refined_spatial], dim=1) 
        
        predictions = self.decoder(x_with_cls)
        return predictions

    def get_trainable_params(self) -> Dict[str, int]:
        total_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
        decoder_params = sum(p.numel() for p in self.decoder.parameters() if p.requires_grad)
        
        cim_params = 0
        if self.use_cim:
            cim_params += sum(p.numel() for p in self.cim.parameters() if p.requires_grad)
            cim_params += sum(p.numel() for p in self.geo_patch_embed.parameters() if p.requires_grad)
            
        encoder_params = total_params - decoder_params - cim_params
        
        return {
            'backbone': encoder_params,
            'cim_module': cim_params,
            'decoder': decoder_params,
            'total': total_params
        }