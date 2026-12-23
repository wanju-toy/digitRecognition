import os, sys, json, argparse, warnings
warnings.filterwarnings('ignore')
import matplotlib
matplotlib.use('Agg')
os.environ.setdefault('YOLO_CONFIG_DIR', r'C:\Users\hp.LAPTOP-EF3AKNRE\Documents\deepseek-harness\default-workspace\人工智能识别实践作业说明\ultralytics_config')
os.environ.setdefault('MPLCONFIGDIR', r'C:\Users\hp.LAPTOP-EF3AKNRE\Documents\deepseek-harness\default-workspace\人工智能识别实践作业说明\mplconfig')
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from ultralytics import YOLO

BASE = r'C:\Users\hp.LAPTOP-EF3AKNRE\Documents\deepseek-harness\default-workspace\人工智能识别实践作业说明'
DATA = os.path.join(BASE, 'ai_dataset')
IMGDIR = os.path.join(DATA, 'images', 'test_clean')
LBLDIR = os.path.join(DATA, 'labels', 'test_clean')

def iou_matrix(a, b):
    # a: N x 4 xyxy, b: M x 4 xyxy
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    union = area_a[:, None] + area_b[None, :] - inter
    return inter / np.maximum(union, 1e-9)

def load_gt(path, w, h):
    boxes, cls = [], []
    if not os.path.exists(path):
        return np.zeros((0, 4)), np.zeros((0,), dtype=int)
    for line in open(path, encoding='utf-8'):
        p = line.split()
        if len(p) != 5:
            continue
        c = int(p[0]); x, y, bw, bh = map(float, p[1:])
        boxes.append([(x-bw/2)*w, (y-bh/2)*h, (x+bw/2)*w, (y+bh/2)*h])
        cls.append(c)
    return np.array(boxes, dtype=float), np.array(cls, dtype=int)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True)
    ap.add_argument('--name', required=True)
    ap.add_argument('--device', default='0')
    ap.add_argument('--conf', type=float, default=0.25)
    ap.add_argument('--out', default=os.path.join(BASE, 'report-pics'))
    args = ap.parse_args()
    m = YOLO(args.model)
    names = m.names
    imgs = sorted([f for f in os.listdir(IMGDIR) if f.lower().endswith(('.jpg', '.jpeg', '.png'))])
    preds = m.predict(source=[os.path.join(IMGDIR, f) for f in imgs], imgsz=640, conf=args.conf,
                      iou=0.6, device=args.device, batch=16, save=False, stream=False, verbose=False)
    records = []
    all_center = []
    all_iou = []
    all_w = []
    all_h = []
    center_by_class = {i: [] for i in range(len(names))}
    for fn, r in zip(imgs, preds):
        stem = os.path.splitext(fn)[0]
        im = Image.open(os.path.join(IMGDIR, fn)).convert('RGB')
        w, h = im.size
        gt, gtc = load_gt(os.path.join(LBLDIR, stem + '.txt'), w, h)
        pb = r.boxes.xyxy.cpu().numpy() if r.boxes is not None else np.zeros((0,4))
        pc = r.boxes.cls.cpu().numpy().astype(int) if r.boxes is not None else np.zeros((0,), dtype=int)
        pconf = r.boxes.conf.cpu().numpy() if r.boxes is not None else np.zeros((0,))
        ious = iou_matrix(gt, pb)
        # Greedy match by IoU, threshold 0.5, any class first
        pairs = [(ious[i, j], i, j) for i in range(len(gt)) for j in range(len(pb)) if ious[i, j] >= 0.5]
        pairs.sort(reverse=True)
        mg, mp = set(), set()
        tp = 0; cls_err = 0
        matched_pairs = []
        for v, i, j in pairs:
            if i in mg or j in mp:
                continue
            mg.add(i); mp.add(j)
            matched_pairs.append((i, j, v))
            if gtc[i] == pc[j]:
                tp += 1
                gc = (gt[i, 0] + gt[i, 2]) / 2, (gt[i, 1] + gt[i, 3]) / 2
                pcc = (pb[j, 0] + pb[j, 2]) / 2, (pb[j, 1] + pb[j, 3]) / 2
                ce = float(np.hypot(gc[0]-pcc[0], gc[1]-pcc[1]))
                all_center.append(ce); all_iou.append(float(v))
                center_by_class[int(gtc[i])].append(ce)
                all_w.append(abs((gt[i,2]-gt[i,0]) - (pb[j,2]-pb[j,0])))
                all_h.append(abs((gt[i,3]-gt[i,1]) - (pb[j,3]-pb[j,1])))
            else:
                cls_err += 1
        fn_boxes = [i for i in range(len(gt)) if i not in mg]
        fp_boxes = [j for j in range(len(pb)) if j not in mp]
        # localization: same-class pred with 0.2 <= IoU < 0.5 for a GT not counted as TP/cls error
        loc = []
        for i in range(len(gt)):
            if i in mg:
                continue
            same = [(ious[i, j], j) for j in range(len(pb)) if pc[j] == gtc[i] and 0.2 <= ious[i, j] < 0.5]
            if same:
                v, j = max(same)
                loc.append((i, j, float(v)))
        records.append({
            'file': fn, 'gt': len(gt), 'pred': len(pb), 'tp': tp, 'cls_err': cls_err,
            'fn': len(fn_boxes), 'fp': len(fp_boxes), 'loc': len(loc),
            'mean_conf': float(pconf.mean()) if len(pconf) else 0.0,
            'mean_iou_tp': float(np.mean([v for i, j, v in matched_pairs if gtc[i] == pc[j]])) if tp else 0.0,
            'loc_boxes': loc,
        })
    # examples: choose candidates
    def find(predicate):
        for rec in sorted(records, key=lambda x: (-x['gt'], -x['tp'])):
            if predicate(rec):
                return rec
        return None
    correct = find(lambda r: r['gt'] >= 6 and r['tp'] == r['gt'] and r['cls_err'] == 0 and r['fn'] == 0 and r['mean_iou_tp'] > 0.85)
    mis = find(lambda r: r['cls_err'] >= 1)
    miss = find(lambda r: r['tp'] == 0 and r['fn'] >= 1 and r['cls_err'] == 0)
    loc = None
    for rec in sorted(records, key=lambda x: (-x['gt'], -x['tp'])):
        if rec['gt'] >= 6 and rec['pred'] >= rec['gt'] and rec['loc'] >= 1 and rec['cls_err'] == 0:
            if miss is None or rec['file'] != miss['file']:
                loc = rec
                break

    def draw_example(rec, outpath):
        fn = rec['file']; stem = os.path.splitext(fn)[0]
        im = Image.open(os.path.join(IMGDIR, fn)).convert('RGB')
        w, h = im.size
        gt, gtc = load_gt(os.path.join(LBLDIR, stem + '.txt'), w, h)
        r = m.predict(source=os.path.join(IMGDIR, fn), imgsz=640, conf=args.conf, iou=0.6,
                      device=args.device, verbose=False)[0]
        pb = r.boxes.xyxy.cpu().numpy(); pc = r.boxes.cls.cpu().numpy().astype(int); pconf = r.boxes.conf.cpu().numpy()
        draw = ImageDraw.Draw(im)
        try: font = ImageFont.truetype('C:/Windows/Fonts/arial.ttf', 16)
        except Exception: font = ImageFont.load_default()
        # GT green
        for b, c in zip(gt, gtc):
            draw.rectangle([(float(b[0]), float(b[1])), (float(b[2]), float(b[3]))], outline=(0,180,0), width=2)
            draw.text((float(b[0])+2, max(0,float(b[1])-18)), f'GT:{c+1}', fill=(0,140,0), font=font)
        # Pred red
        for b, c, cf in zip(pb, pc, pconf):
            draw.rectangle([(float(b[0]), float(b[1])), (float(b[2]), float(b[3]))], outline=(220,30,30), width=2)
            draw.text((float(b[0])+2, min(h-18,float(b[3])+2)), f'P:{c+1} {cf:.2f}', fill=(200,20,20), font=font)
        im.save(outpath)

    for rec, name in [(correct,'example_correct.jpg'), (mis,'example_misclass.jpg'), (miss,'example_missed.jpg'), (loc,'example_localization.jpg')]:
        if rec is not None:
            draw_example(rec, os.path.join(args.out, name))
    summary = {
        'model': args.model, 'conf': args.conf, 'images': len(records),
        'gt_boxes': int(sum(r['gt'] for r in records)),
        'pred_boxes': int(sum(r['pred'] for r in records)),
        'tp': int(sum(r['tp'] for r in records)),
        'cls_err': int(sum(r['cls_err'] for r in records)),
        'fn': int(sum(r['fn'] for r in records)),
        'fp': int(sum(r['fp'] for r in records)),
        'loc_errors': int(sum(r['loc'] for r in records)),
        'center_error_px': {'mean': float(np.mean(all_center)) if all_center else None,
                            'median': float(np.median(all_center)) if all_center else None,
                            'std': float(np.std(all_center)) if all_center else None,
                            'p90': float(np.percentile(all_center, 90)) if all_center else None,
                            'p95': float(np.percentile(all_center, 95)) if all_center else None},
        'iou_tp': {'mean': float(np.mean(all_iou)) if all_iou else None,
                   'median': float(np.median(all_iou)) if all_iou else None,
                   'p10': float(np.percentile(all_iou, 10)) if all_iou else None},
        'center_by_class': {names[i]: ({'mean': float(np.mean(v)), 'median': float(np.median(v))} if v else None)
                            for i, v in center_by_class.items()},
        'size_error_px': {'width_mean': float(np.mean(all_w)) if all_w else None,
                          'height_mean': float(np.mean(all_h)) if all_h else None},
        'examples': {k: (v['file'] if v else None) for k,v in [('correct',correct),('misclass',mis),('missed',miss),('localization',loc)]},
        'records': records,
    }
    os.makedirs(os.path.join(BASE, 'digitRecognition-git', 'reports'), exist_ok=True)
    with open(os.path.join(BASE, 'digitRecognition-git', 'reports', args.name + '_center.json'), 'w', encoding='utf-8') as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    # plots
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6,3.5))
    ax.hist(all_center, bins=30, color='#2b7bba', edgecolor='white')
    ax.set_xlabel('Center error / pixel'); ax.set_ylabel('Count')
    fig.tight_layout(); fig.savefig(os.path.join(args.out, 'center_error_hist.png'), dpi=160)
    fig, ax = plt.subplots(figsize=(6,3.5))
    ax.hist(all_iou, bins=30, color='#3a9d5d', edgecolor='white')
    ax.set_xlabel('IoU of matched boxes'); ax.set_ylabel('Count')
    fig.tight_layout(); fig.savefig(os.path.join(args.out, 'iou_hist.png'), dpi=160)
    print(json.dumps({k:v for k,v in summary.items() if k!='records'}, ensure_ascii=False, indent=2))

if __name__ == '__main__':
    main()
