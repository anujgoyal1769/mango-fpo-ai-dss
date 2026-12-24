"""Train a five-class linear head on frozen MobileNetV3 Small features."""
import argparse
import csv
import hashlib
import random
from collections import Counter
from datetime import datetime
from pathlib import Path

LABELS = ['Unripe', 'Semi Ripe', 'Fully Ripe', 'Over Ripe', 'Rotten']
DEFAULT = Path('reports/v2/vision/split_20261224_215857_798942')

def read(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))

def partitions(folder, exclude):
    rows = read(folder / 'splits.csv')
    pairs = read(folder / 'pairs.csv')
    index = {r['path']: r for r in rows}
    if len(index) != len(rows) or len({r['pixel_sha256'] for r in rows}) != len(rows):
        raise ValueError('Repeated image or path')
    groups = {}
    for r in rows:
        if groups.setdefault(r['group'], r['split']) != r['split']:
            raise ValueError('Group crosses partitions')
        if r['label'] not in LABELS:
            raise ValueError('Unknown class')
    if Counter(r['split'] for r in rows) != dict(train=1712, validation=369, test=367):
        raise ValueError('Expected the reviewed 2448-image manifest')
    skip = set()
    for p in pairs:
        a, b = p['image_a'], p['image_b']
        if index[a]['group'] != index[b]['group'] or index[a]['split'] != p['split']:
            raise ValueError('Pair grouping mismatch')
        if int(p['id']) in exclude:
            if p['split'] != 'train':
                raise ValueError('Only training pairs can be excluded')
            skip.update([a,b])
    if not exclude.issubset({int(p['id']) for p in pairs}):
        raise ValueError('Unknown pair ID')
    return [[r for r in rows if r['split']==s and r['path'] not in skip]
            for s in ('train','validation')]

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--folder', type=Path, default=DEFAULT)
    parser.add_argument('--exclude', type=int, nargs='+', default=[])
    parser.add_argument('--cpu', action='store_true')
    parser.add_argument('--check', action='store_true', help='Check CSV files only')
    args = parser.parse_args()
    train, val = partitions(args.folder, set(args.exclude))
    print('Train',len(train),'Validation',len(val),'Test reserved',367)
    if args.check:
        return
    import torch
    from torch import nn
    from torchvision.models import mobilenet_v3_small, MobileNet_V3_Small_Weights
    from PIL import Image, ImageOps
    from sklearn.metrics import classification_report, confusion_matrix, f1_score
    import json
    random.seed(42)
    torch.manual_seed(42)
    device = 'mps' if not args.cpu and torch.backends.mps.is_available() else 'cpu'
    print('Feature extraction device',device,flush=True)
    weights = MobileNet_V3_Small_Weights.DEFAULT
    transform = weights.transforms()
    model = mobilenet_v3_small(weights=weights)
    dim = model.classifier[-1].in_features
    model.classifier[-1] = nn.Identity()
    model.eval().to(device)

    @torch.no_grad()
    def features(rows):
        parts = []
        for start in range(0,len(rows),32):
            batch = []
            for r in rows[start:start+32]:
                with Image.open(r['path']) as im:
                    rgb = ImageOps.exif_transpose(im).convert('RGB')
                if hashlib.sha256(str(rgb.size).encode()+rgb.tobytes()).hexdigest()!=r['pixel_sha256']:
                    raise ValueError('Image changed since audit '+r['path'])
                batch.append(transform(rgb))
            parts.append(model(torch.stack(batch).to(device)).cpu())
            if start%320==0 or start+32>=len(rows):
                print('Encoded',min(start+32,len(rows)),'/',len(rows),flush=True)
        return torch.cat(parts), torch.tensor([LABELS.index(r['label']) for r in rows])

    x,y = features(train)
    vx,vy = features(val)
    head = nn.Linear(dim,len(LABELS))
    counts = torch.bincount(y,minlength=len(LABELS)).float()
    if counts.min()==0:
        raise ValueError('Missing training class')
    loss = nn.CrossEntropyLoss(weight=(counts.sum()/counts).sqrt())
    opt = torch.optim.AdamW(head.parameters(),lr=0.002)
    run = datetime.now().strftime('mobilenet_%Y%m%d_%H%M%S_%f')
    out = Path('reports/v2/vision')/run
    dest = Path('models/v2/vision')/run
    for directory in (out,dest):
        directory.mkdir(parents=True)
    best = -1
    with (out/'history.csv').open('w',newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['epoch','validation_macro_f1','validation_accuracy'])
        for epoch in range(1,31):
            for idx in torch.randperm(len(y)).split(32):
                opt.zero_grad()
                loss(head(x[idx]),y[idx]).backward()
                opt.step()
            with torch.no_grad():
                pred = head(vx).argmax(1).tolist()
            score = f1_score(vy.tolist(),pred,average='macro',zero_division=0)
            acc = sum(a==b for a,b in zip(vy.tolist(),pred))/len(pred)
            print(f'Epoch {epoch}  validation macro F1 {score:.4f}  accuracy {acc:.4f}',flush=True)
            writer.writerow([epoch,score,acc])
            f.flush()
            if score>best:
                best,best_epoch,best_pred = score,epoch,pred
                model.classifier[-1] = head
                torch.save(dict(state_dict={k:v.cpu() for k,v in model.state_dict().items()},labels=LABELS,epoch=epoch,
                                weights=weights.name,excluded_pairs=args.exclude,
                                manifest=str(args.folder/'splits.csv')),dest/'best.pt')
                model.classifier[-1] = nn.Identity()
            elif epoch-best_epoch>=5:
                break
    report = classification_report(vy.tolist(),best_pred,target_names=LABELS,output_dict=True,zero_division=0)
    (out/'validation.json').write_text(json.dumps(report,indent=2))
    with (out/'confusion.csv').open('w',newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['actual / predicted']+LABELS)
        for name,row in zip(LABELS,confusion_matrix(vy.tolist(),best_pred)):
            writer.writerow([name,*row])
    print('Best epoch',best_epoch,'Validation macro F1',round(best,4))
    print('Model',dest/'best.pt')
    print('Reports',out)

if __name__=='__main__':
    main()
