"""Evaluate the fixed epoch 4 checkpoint and optionally classify one photo."""
from train_mango_vision import LABELS, DEFAULT, read, partitions
from pathlib import Path
from PIL import Image, ImageOps
import csv, hashlib, json, sys
import torch
from torchvision.models import mobilenet_v3_small, MobileNet_V3_Small_Weights
from sklearn.metrics import classification_report, confusion_matrix

run = 'mobilenet_20261224_220424_388635'
file = Path('models/v2/vision') / run / 'best.pt'
ck = torch.load(file, map_location='cpu', weights_only=True)
if ck['labels'] != LABELS or ck['epoch'] != 4 or ck['excluded_pairs']:
    sys.exit('Unexpected checkpoint. Check the run folder.')
model = mobilenet_v3_small(weights=None, num_classes=len(LABELS))
model.load_state_dict(ck['state_dict'])
model.eval()
transform = MobileNet_V3_Small_Weights[ck['weights']].transforms()

def load(path, digest=None):
    with Image.open(path) as im:
        rgb = ImageOps.exif_transpose(im).convert('RGB')
    if digest and hashlib.sha256(str(rgb.size).encode()+rgb.tobytes()).hexdigest()!=digest:
        sys.exit('Image differs from audit '+path)
    return transform(rgb)

@torch.inference_mode()
def predict(images):
    return model(torch.stack(images)).argmax(1).tolist()

if len(sys.argv)>1:
    print('Predicted class', LABELS[predict([load(sys.argv[1])])[0]])
    sys.exit()

_, val = partitions(DEFAULT, set())
test = [r for r in read(DEFAULT/'splits.csv') if r['split']=='test']
for name,rows in [('validation',val),('test',test)]:
    truth = [LABELS.index(r['label']) for r in rows]
    preds = []
    for i in range(0,len(rows),32):
        preds.extend(predict([load(r['path'],r['pixel_sha256']) for r in rows[i:i+32]]))
    report = classification_report(truth,preds,target_names=LABELS,output_dict=True,zero_division=0)
    acc, f1 = report['accuracy'],report['macro avg']['f1-score']
    print(f'{name} n={len(rows)} accuracy={acc:.4f} macro F1={f1:.4f}',flush=True)
    if name=='validation' and (abs(acc-.8482)>.00006 or abs(f1-.8923)>.00006):
        sys.exit('Validation mismatch. Test evaluation stopped.')
print(classification_report(truth,preds,target_names=LABELS,digits=4,zero_division=0))
out = Path('reports/v2/vision')/run/'test'
out.mkdir(exist_ok=True,parents=True)
(out/'metrics.json').write_text(json.dumps(report,indent=2))
with (out/'confusion.csv').open('w',newline='') as f:
    w=csv.writer(f)
    w.writerow(['actual / predicted']+LABELS)
    for label,row in zip(LABELS,confusion_matrix(truth,preds)):
        w.writerow([label,*row])
with (out/'predictions.csv').open('w',newline='') as f:
    w=csv.writer(f)
    w.writerow(['path','actual','predicted'])
    for r,p in zip(rows,preds):
        w.writerow([r['path'],r['label'],LABELS[p]])
print('Saved',out)
