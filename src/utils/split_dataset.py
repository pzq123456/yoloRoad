import shutil
import random
from pathlib import Path

def split_dataset(source_dir, target_dir, train_ratio=0.8):
    # 路径初始化
    SOURCE_ROOT = Path(source_dir)
    TARGET_ROOT = Path(target_dir)
    
    IMG_SOURCE = SOURCE_ROOT / "images"
    LBL_SOURCE = SOURCE_ROOT / "labels-YOLO"
    
    # 目标目录定义
    TRAIN_IMG = TARGET_ROOT / "train/images"
    TRAIN_LBL = TARGET_ROOT / "train/labels"
    VAL_IMG = TARGET_ROOT / "val/images"
    VAL_LBL = TARGET_ROOT / "val/labels"
    
    # 创建目录
    for folder in [TRAIN_IMG, TRAIN_LBL, VAL_IMG, VAL_LBL]:
        folder.mkdir(parents=True, exist_ok=True)
    
    # 获取所有图片并打乱
    images = list(IMG_SOURCE.glob("*.jpg"))
    random.shuffle(images)
    
    # 切分逻辑
    split_idx = int(len(images) * train_ratio)
    train_set = images[:split_idx]
    val_set = images[split_idx:]
    
    def process_files(file_list, target_img_dir, target_lbl_dir):
        for img_path in file_list:
            lbl_path = LBL_SOURCE / (img_path.stem + ".txt")
            
            # 复制图片
            shutil.copy(img_path, target_img_dir / img_path.name)
            
            # 复制标签
            if lbl_path.exists():
                shutil.copy(lbl_path, target_lbl_dir / lbl_path.name)
            else:
                print(f"⚠️ 警告: 找不到标签文件 {lbl_path.name}")

    print(f"🚀 开始数据集切分，共 {len(images)} 张图片...")
    process_files(train_set, TRAIN_IMG, TRAIN_LBL)
    process_files(val_set, VAL_IMG, VAL_LBL)
    print(f"✅ 完成！数据集已生成至: {target_dir}")

if __name__ == "__main__":
    # 在 main 中硬编码路径配置
    SOURCE_DATA_PATH = "data"          # 你的原始数据存放路径
    OUTPUT_DATASET_PATH = "datasets/road_damage" # 目标训练集路径
    TRAIN_SPLIT_RATIO = 0.8
    
    split_dataset(
        source_dir=SOURCE_DATA_PATH,
        target_dir=OUTPUT_DATASET_PATH,
        train_ratio=TRAIN_SPLIT_RATIO
    )