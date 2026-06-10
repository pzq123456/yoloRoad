import cv2
import glob
from pathlib import Path

def visualize_first_image(dataset_root):
    # 路径配置
    DATASET_ROOT = Path(dataset_root)
    TRAIN_IMG_DIR = DATASET_ROOT / "train/images"
    TRAIN_LBL_DIR = DATASET_ROOT / "train/labels"
    
    # 获取第一张图片及其对应标签
    image_files = list(TRAIN_IMG_DIR.glob("*.jpg"))
    if not image_files:
        print(f"❌ 未在 {TRAIN_IMG_DIR} 中找到图片")
        return
    
    img_path = image_files[0]
    lbl_path = TRAIN_LBL_DIR / (img_path.stem + ".txt")
    
    if not lbl_path.exists():
        print(f"❌ 未找到对应的标签文件: {lbl_path}")
        return
    
    # 加载图像
    img = cv2.imread(str(img_path))
    h, w, _ = img.shape
    
    # 类别颜色映射 (BGR 格式)
    colors = {0: (0, 0, 255), 1: (0, 255, 0), 2: (255, 0, 0)}
    class_names = {0: "Pothole", 1: "Crack", 2: "Manhole"}
    
    # 读取并绘制标注框
    with open(lbl_path, "r") as f:
        for line in f.readlines():
            cls, x_c, y_c, bw, bh = map(float, line.split())
            
            # 将归一化坐标转换为像素坐标
            x_min = int((x_c - bw / 2) * w)
            y_min = int((y_c - bh / 2) * h)
            x_max = int((x_c + bw / 2) * w)
            y_max = int((y_c + bh / 2) * h)
            
            # 绘制矩形框
            color = colors.get(int(cls), (255, 255, 255))
            cv2.rectangle(img, (x_min, y_min), (x_max, y_max), color, 2)
            
            # 标注文字
            label_text = class_names.get(int(cls), "Unknown")
            cv2.putText(img, label_text, (x_min, y_min - 10), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
    
    # 显示结果
    print(f"🖼️ 正在显示图像: {img_path.name}")
    print(f"📊 标注文件: {lbl_path.name}")
    cv2.imshow("Road Damage Detection - Preview", img)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

if __name__ == "__main__":
    # 在 main 中硬编码路径
    DATASET_ROOT = "datasets/road_damage"
    
    visualize_first_image(dataset_root=DATASET_ROOT)