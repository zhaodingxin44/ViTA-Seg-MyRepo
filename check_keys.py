import json
import os

# 修改为你的实际路径
files = {
    "KINS": "/root/ViTA-Seg/data/KINS/update_test_2020.json",
    "UOAIS": "/root/ViTA-Seg/data/UOAIS-Sim/annotations/coco_anns_uoais_sim_val.json",
    "COCOA": "/root/ViTA-Seg/data/COCOA/COCO_amodal_val2014.json"
}

for name, path in files.items():
    print(f"\n🔍 Inspecting {name}...")
    if not os.path.exists(path):
        print(f"❌ File not found: {path}")
        continue
        
    with open(path, 'r') as f:
        data = json.load(f)
        anns = data['annotations']
        if not anns: print("Empty annotations!"); continue
        
        # 检查前 5 个样本的 keys
        print(f"Sample Keys in {name}:")
        sample = anns[0]
        keys = list(sample.keys())
        print(f"  keys: {keys}")
        
        # 专门检查 mask 相关的字段
        has_vis = any(k in sample for k in ['visible_mask', 'i_segm', 'inmodal_seg', 'regions'])
        has_occ = 'occluded_mask' in sample
        print(f"  Has Visible Key? {'✅' if has_vis else '❌'}")
        print(f"  Has Occluded Key? {'✅' if has_occ else '❌'}")
        
        if name == 'COCOA' and 'regions' in sample:
            print(f"  Regions sample: {sample['regions'][0]}")