import json
import os

# ✅ 这里填入刚刚找到的正确路径
json_path = "/root/ViTA-Seg/data/COCOA/COCO_amodal_train2014_with_classes.json"

print(f"Loading {json_path}...")
try:
    with open(json_path, 'r') as f:
        data = json.load(f)
    print("✅ Loaded successfully.")
    
    # 打印前 3 个含有 regions 的标注，确保看到的不是个例
    count = 0
    for ann in data['annotations']:
        if 'regions' in ann:
            print(f"\n🔍 Annotation ID: {ann['id']}")
            regions = ann['regions']
            if len(regions) > 0:
                first_region = regions[0]
                print(f"🔑 Keys in region: {list(first_region.keys())}")
                print(f"📄 Sample region data: {first_region}")
                count += 1
                if count >= 3: break
    
    if count == 0:
        print("❌ No 'regions' found! Checking top-level keys...")
        # 如果没有 regions，打印 annotation 顶层的 keys
        if len(data['annotations']) > 0:
            print(f"🔑 Annotation Top-Level Keys: {list(data['annotations'][0].keys())}")

except Exception as e:
    print(f"❌ Error: {e}")