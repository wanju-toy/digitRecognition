import warnings, os
warnings.filterwarnings('ignore')
os.environ.setdefault('YOLO_CONFIG_DIR', r'C:\Users\hp.LAPTOP-EF3AKNRE\Documents\deepseek-harness\default-workspace\人工智能识别实践作业说明\ultralytics_config')
os.environ.setdefault('MPLCONFIGDIR', r'C:\Users\hp.LAPTOP-EF3AKNRE\Documents\deepseek-harness\default-workspace\人工智能识别实践作业说明\mplconfig')
from ultralytics import YOLO
import torch

DATA = r'C:\Users\hp.LAPTOP-EF3AKNRE\Documents\deepseek-harness\default-workspace\人工智能识别实践作业说明\ai_dataset\train_data.yaml'

if __name__ == '__main__':
    device = 0 if torch.cuda.is_available() else 'cpu'
    print('device:', device)
    model = YOLO('ultralytics/cfg/models/v5/yolov5.yaml')
    model.train(
        data=DATA,
        epochs=30,
        imgsz=640,
        batch=16,
        workers=4,
        optimizer='SGD',
        device=device,
        project='runs/train',
        name='YOLOv5_improved',
        exist_ok=True,
        seed=0,
        deterministic=True,
        cache=False,
        close_mosaic=10,
        fliplr=0.0,          # digits are not horizontally symmetric; do not mirror them
        pretrained=False,
        split='val',
    )
