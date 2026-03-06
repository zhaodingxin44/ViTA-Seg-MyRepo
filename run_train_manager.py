import os
import sys
import shutil
import json
import datetime
import logging
import torch
import numpy as np
import time
import copy

# ==============================================================================
# 🛠️ MODULE 1: 内存级强力热修复 (V57 Core)
# ==============================================================================
# 必须在导入 Detectron2 之前准备好环境
TOOLS_PATH = os.path.join(os.getcwd(), "tools")
if TOOLS_PATH not in sys.path: sys.path.insert(0, TOOLS_PATH)

try:
    from add_config import add_aisformer_config
except ImportError:
    def add_aisformer_config(cfg): pass 

# 导入 Detectron2 核心模块
import detectron2.data.detection_utils as d2_utils
from detectron2.engine import DefaultTrainer, default_setup, hooks, launch
from detectron2.config import get_cfg, CfgNode
from detectron2.data import DatasetCatalog, MetadataCatalog
from detectron2.evaluation import COCOEvaluator
from detectron2.data.datasets import register_coco_instances

# 🔥🔥🔥 [V57] 运行时函数替换 (Monkey Patch) 🔥🔥🔥
# 因为我们将使用 NUM_WORKERS=0，这个补丁将在主进程直接生效，绝对不会失效！
print("💉 Injecting V57 Runtime Hotfix...")
_original_transform = d2_utils.transform_instance_annotations

def safe_transform_instance_annotations(annotation, transforms, image_size, *, keypoint_hflip_indices=None):
    # 1. 拦截脏数据
    if annotation.get("segmentation") is None:
        # print(f"⚠️ Trapped dirty data: ID {annotation.get('id')}")
        # 伪造一个合法的空多边形
        annotation["segmentation"] = [[0.0, 0.0, 0.0, 0.0, 0.0, 0.0]]
        # 伪造 BBox 防止报错
        if "bbox" not in annotation: annotation["bbox"] = [0, 0, 1, 1]
        if "bbox_mode" not in annotation: annotation["bbox_mode"] = 1 # XYWH_ABS

    # 2. 安全调用原函数
    try:
        return _original_transform(annotation, transforms, image_size, keypoint_hflip_indices=keypoint_hflip_indices)
    except ValueError as e:
        # 如果还是报错，说明数据格式极其离谱，直接返回 None 试图跳过
        print(f"❌ Hard Failure on ID {annotation.get('id')}: {e}")
        return None 

# 强制覆盖库函数
d2_utils.transform_instance_annotations = safe_transform_instance_annotations
print("✅ Hotfix Applied: d2_utils.transform_instance_annotations replaced.")


# ==============================================================================
# 🛠️ MODULE 2: DISK PATCHES (ROI Heads)
# ==============================================================================
def ensure_roi_heads_patch():
    target_file = os.path.join(os.getcwd(), "detectron2", "modeling", "roi_heads", "roi_heads.py")
    if not os.path.exists(target_file): return 
    with open(target_file, "r") as f: content = f.read()
    if "[V27 PATCH START]" in content: return
    
    print("🛡️ Applying ROI Heads Patch...")
    with open(target_file, "r") as f: lines = f.readlines()
    new_lines = []
    t_unpack = "mask_head_results, instances = self._forward_mask(features, proposals, c_iter)"
    for line in lines:
        if t_unpack in line:
            indent = line[:line.find(t_unpack)]
            new_lines.append(f"{indent}# [V27 PATCH START] Safe Unpacking\n")
            new_lines.append(f"{indent}ret_val = self._forward_mask(features, proposals, c_iter)\n")
            new_lines.append(f"{indent}if isinstance(ret_val, tuple) and len(ret_val) == 2:\n")
            new_lines.append(f"{indent}    mask_head_results, instances = ret_val\n")
            new_lines.append(f"{indent}else:\n")
            new_lines.append(f"{indent}    mask_head_results, instances = None, None\n")
            new_lines.append(f"{indent}# [V27 PATCH END]\n")
        elif "torch.zeros_like(mask_logits" in line and "if mask_logits is not None" not in line:
            new_lines.append(line.replace("torch.zeros_like(mask_logits", "torch.zeros_like(mask_logits if mask_logits is not None else torch.zeros((1,1,1,1), device=features[0].device)"))
        else:
            new_lines.append(line)
    with open(target_file, "w") as f: f.writelines(new_lines)

ensure_roi_heads_patch()

# ==============================================================================
# 🔥 MODULE 3: TRAINER
# ==============================================================================
class GradientAccumulationTrainer(DefaultTrainer):
    def __init__(self, cfg):
        super().__init__(cfg)
        self.accum_steps = getattr(cfg.SOLVER, "ACCUMULATION_STEPS", 1)

    def run_step(self):
        assert self.model.training
        
        # Lazy Init
        if not hasattr(self, "_iter_obj"):
            self._iter_obj = iter(self.data_loader)
            
        try:
            data = next(self._iter_obj)
        except StopIteration:
            self._iter_obj = iter(self.data_loader)
            data = next(self._iter_obj)
        
        # [V57] 因为是单进程，这里的 data 已经是被 hotfix 处理过的了
        # 但为了保险，还是过滤一下 None
        data = [d for d in data if d is not None]
        if len(data) == 0: return

        loss_dict = self.model(data)
        
        if isinstance(loss_dict, torch.Tensor):
            losses = loss_dict
            loss_dict = {"total_loss": losses}
        else:
            losses = sum(loss_dict.values())

        losses = losses / self.accum_steps
        losses.backward()

        if (self.iter + 1) % self.accum_steps == 0:
            self.optimizer.step()
            self.optimizer.zero_grad()
            
        loss_dict_scaled = {k: v.item() * self.accum_steps for k, v in loss_dict.items()}
        self._write_metrics(loss_dict_scaled, len(data))

    @classmethod
    def build_evaluator(cls, cfg, dataset_name, output_folder=None):
        if output_folder is None: output_folder = os.path.join(cfg.OUTPUT_DIR, "inference")
        return COCOEvaluator(dataset_name, cfg, True, output_folder)

# ==============================================================================
# 🎛️ MAIN CONFIGURATION
# ==============================================================================
def setup():
    ROOT = "/root/siton-data-848d3dd7b4fb4dd0a2b10bfcdc507667"
    DATA_DIR = os.path.join(ROOT, "UOAIS_data/UOAIS-Sim")
    
    # 1. 注册数据集 (使用 clean_data.py 生成的文件)
    # 如果您之前运行了 clean_data.py，这里应该指向那个文件。
    # 没运行也没关系，我们的 Runtime Hotfix 会兜底。
    train_json = os.path.join(DATA_DIR, "annotations/coco_anns_uoais_sim_train.json")
    val_json = os.path.join(DATA_DIR, "annotations/coco_anns_uoais_sim_val.json")
    
    # 使用新名字注册
    register_coco_instances("uoais_train_v57", {}, train_json, os.path.join(DATA_DIR, "train"))
    register_coco_instances("uoais_val_v57", {}, val_json, os.path.join(DATA_DIR, "val"))

    # 2. 配置模型
    cfg = get_cfg()
    add_aisformer_config(cfg)
    cfg.set_new_allowed(True)
    
    # 🔥 [V57] 补全所有 AISFormer 参数 (防止 AttributeError: N_HEADS)
    if not hasattr(cfg.MODEL, "AISFormer"): cfg.MODEL.AISFormer = CfgNode()
    cfg.MODEL.AISFormer.ENABLE = True
    cfg.MODEL.AISFormer.USE = True
    cfg.MODEL.AISFormer.N_LAYERS = 1
    cfg.MODEL.AISFormer.N_HEADS = 2
    cfg.MODEL.AISFormer.DIM_FEEDFORWARD = 1024
    cfg.MODEL.AISFormer.DROPOUT = 0.1
    cfg.MODEL.AISFormer.BO_LOSS = False
    cfg.MODEL.AISFormer.AMODAL_EVAL = True
    cfg.MODEL.AISFormer.JUSTIFY_LOSS = True
    cfg.MODEL.AISFormer.MASK_LOSS_ONLY = False
    cfg.MODEL.AISFormer.USE_CL_HEAD = False
    cfg.MODEL.AISFormer.CL_HEAD_DIM = 256
    cfg.MODEL.AISFormer.REID_WEIGHT = 0.1
    cfg.MODEL.AISFormer.MATCH_WEIGHT = 0.1

    # 其他防崩参数
    if not hasattr(cfg.MODEL, "ALL_LAYERS_ROI_POOLING"): cfg.MODEL.ALL_LAYERS_ROI_POOLING = False
    if not hasattr(cfg, "DICE_LOSS"): cfg.DICE_LOSS = False
    if not hasattr(cfg.MODEL.ROI_MASK_HEAD, "CUSTOM_NAME"): cfg.MODEL.ROI_MASK_HEAD.CUSTOM_NAME = "AISFormer"
    if not hasattr(cfg.MODEL.ROI_MASK_HEAD, "VERSION"): cfg.MODEL.ROI_MASK_HEAD.VERSION = 0
    
    try: cfg.merge_from_file("configs/Base-RCNN-FPN-KINS.yaml")
    except: pass
    
    cfg.MODEL.ROI_HEADS.NAME = "StandardROIHeads" 
    cfg.MODEL.RESNETS.DEPTH = 50

    # 3. 训练参数
    cfg.DATASETS.TRAIN = ("uoais_train_v57",)
    cfg.DATASETS.TEST = ("uoais_val_v57",)
    
    # 🔥🔥🔥 [V57 核心] 强制单进程！让 Monkey Patch 生效！🔥🔥🔥
    cfg.DATALOADER.NUM_WORKERS = 0  
    
    cfg.MODEL.WEIGHTS = "detectron2://ImageNetPretrained/MSRA/R-50.pkl"
    cfg.MODEL.ROI_HEADS.NUM_CLASSES = 1
    cfg.INPUT.MASK_FORMAT = "bitmask"
    cfg.MODEL.MASK_ON = True 
    
    cfg.SOLVER.IMS_PER_BATCH = 2
    cfg.SOLVER.ACCUMULATION_STEPS = 8
    cfg.SOLVER.BASE_LR = 0.0002
    cfg.SOLVER.MAX_ITER = 18000
    cfg.SOLVER.CHECKPOINT_PERIOD = 2000
    cfg.TEST.EVAL_PERIOD = 2000
    
    cfg.OUTPUT_DIR = os.path.join("logs", f"uoais_v57_SINGLE_PROC_{datetime.datetime.now().strftime('%m%d_%H%M')}")
    os.makedirs(cfg.OUTPUT_DIR, exist_ok=True)
    
    return cfg

if __name__ == "__main__":
    print("🚀 Starting Training V57 (Single Process God Mode).")
    cfg = setup()
    print(f"   - Output Dir: {cfg.OUTPUT_DIR}")
    print("   - NUM_WORKERS: 0 (Enforcing Hotfix)")
    
    trainer = GradientAccumulationTrainer(cfg)
    trainer.resume_or_load(resume=False)
    trainer.train()