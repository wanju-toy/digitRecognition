import argparse, json, os, warnings
warnings.filterwarnings('ignore')
os.environ.setdefault('YOLO_CONFIG_DIR', r'C:\Users\hp.LAPTOP-EF3AKNRE\Documents\deepseek-harness\default-workspace\人工智能识别实践作业说明\ultralytics_config')
os.environ.setdefault('MPLCONFIGDIR', r'C:\Users\hp.LAPTOP-EF3AKNRE\Documents\deepseek-harness\default-workspace\人工智能识别实践作业说明\mplconfig')
import numpy as np
from ultralytics import YOLO

DATA = r'C:\Users\hp.LAPTOP-EF3AKNRE\Documents\deepseek-harness\default-workspace\人工智能识别实践作业说明\ai_dataset\data.yaml'

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True)
    ap.add_argument('--name', required=True)
    ap.add_argument('--split', default='test')
    ap.add_argument('--imgsz', type=int, default=640)
    ap.add_argument('--batch', type=int, default=8)
    ap.add_argument('--augment', action='store_true')
    ap.add_argument('--data', default=DATA)
    ap.add_argument('--device', default='0')
    ap.add_argument('--plots', action='store_true')
    args = ap.parse_args()

    model = YOLO(args.model)
    result = model.val(
        data=args.data,
        split=args.split,
        imgsz=args.imgsz,
        batch=args.batch,
        augment=args.augment,
        device=args.device,
        project='runs/test',
        name=args.name,
        exist_ok=True,
        plots=args.plots,
        verbose=True,
    )
    names = result.names
    n = len(names)
    rows = []
    for i in range(n):
        rows.append({
            'class_id': i,
            'class_name': names[i],
            'precision': float(result.box.p[i]),
            'recall': float(result.box.r[i]),
            'f1': float(result.box.f1[i]),
            'map50': float(result.box.ap50[i]),
            'map50_95': float(result.box.ap[i]),
        })
    overall = {k: float(v) for k, v in result.results_dict.items()}
    out = {
        'model': args.model,
        'split': args.split,
        'imgsz': args.imgsz,
        'augment': bool(args.augment),
        'overall': overall,
        'per_class': rows,
        'save_dir': str(result.save_dir),
    }
    os.makedirs('reports', exist_ok=True)
    with open(os.path.join('reports', args.name + '_metrics.json'), 'w', encoding='utf-8') as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print(json.dumps(out, ensure_ascii=False, indent=2))
