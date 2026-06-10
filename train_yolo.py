from ultralytics import YOLO

def main():
    # 1. 载入模型
    # 我们选择 YOLO11n (nano)，它是轻量级模型，适合车载场景下的快速部署
    # 第一次运行会自动从服务器下载预训练权重
    model = YOLO("yolo11n.pt")

    # 2. 开始训练
    # data 参数指向我们之前整理好的 yaml 配置文件
    model.train(
        data="datasets/road_damage/data.yaml", 
        epochs=100,          # 建议初次训练设为 100
        imgsz=640,           # 输入图像尺寸为 640x640
        batch=16,            # 显存够大可以设为 32 或 64
        name="road_defect_model", # 训练结果保存的文件夹名称
        device=0,            # 自动选择 GPU，若没显卡会报错，请确保环境安装了 pytorch-cuda
        patience=20          # 20 个 epoch 精度无提升则自动提前停止，防止过拟合
    )

if __name__ == "__main__":
    main()