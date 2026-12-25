"""Train a separate binary mango-presence gate; keep the existing ripeness model unchanged."""
import argparse
import csv
import hashlib
import json
from collections import Counter
from datetime import datetime
from itertools import combinations
from pathlib import Path

SPLIT = Path("reports/v2/vision/split_20261224_215857_798942")
REVIEW = Path("reports/v2/vision/presence_candidates/reviewed_candidates.csv")
NEG = Path("data/raw/mango_presence/negative")
NAMES = ("Non-mango", "Mango")
PARTS = ("train", "validation", "test")


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write(path, rows):
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def dataset():
    from train_mango_vision import partitions
    from audit_mango_images import inspect
    partitions(SPLIT, set())
    positives = read(SPLIT / "splits.csv")
    reviewed = read(REVIEW)
    assert len(reviewed) == len({r["image_id"] for r in reviewed}) == 180
    negatives = [r for r in reviewed if r["review"] == "ACCEPTED_CONTACT_SHEET"]
    assert Counter(r["split"] for r in negatives) == dict(train=112, validation=28, test=28)
    assert len({r["sha256"] for r in negatives}) == len(negatives)
    rows = []
    for i, r in enumerate(positives, 1):
        p = Path(r["path"])
        _, h, d = inspect(p)
        if h != r["pixel_sha256"]:
            raise ValueError("Positive image changed: " + str(p))
        rows.append(dict(path=str(p), split=r["split"], label=1, category=r["label"],
                         pixel_sha256=h, dhash=d, source_id=r["group"]))
        if i % 500 == 0:
            print("Audit mango images", i, "/", len(positives), flush=True)
    nrows = []
    for r in negatives:
        p = NEG / r["split"] / r["file_name"]
        if r["download_status"] != "OK" or hashlib.sha256(p.read_bytes()).hexdigest() != r["sha256"]:
            raise ValueError("Negative image changed: " + str(p))
        _, h, d = inspect(p)
        nrows.append(dict(path=str(p), split=r["split"], label=0, category=r["group"],
                          pixel_sha256=h, dhash=d, source_id=r["image_id"]))
    excluded, flags = set(), []
    # Conservative heuristic: exclude negative candidates implicated in any close
    # cross-label or cross-split pair, before model fitting or evaluation.
    for a in nrows:
        for b in rows:
            distance = (a["dhash"] ^ b["dhash"]).bit_count()
            if a["pixel_sha256"] == b["pixel_sha256"] or distance <= 4:
                excluded.add(a["path"])
                flags.append(dict(a=a["path"], b=b["path"], distance=distance,
                                  reason="cross_label_candidate"))
    for a, b in combinations(nrows, 2):
        distance = (a["dhash"] ^ b["dhash"]).bit_count()
        if a["pixel_sha256"] == b["pixel_sha256"] or distance <= 4:
            if a["split"] != b["split"]:
                excluded.update([a["path"], b["path"]])
                reason = "cross_split_candidate"
            else:
                # Retain at most one of similar negatives in the same split.
                excluded.add(b["path"])
                reason = "within_split_candidate"
            flags.append(dict(a=a["path"], b=b["path"], distance=distance, reason=reason))
    rows += [r for r in nrows if r["path"] not in excluded]
    for s in PARTS:
        counts = Counter(r["label"] for r in rows if r["split"] == s)
        if min(counts[0], counts[1]) < 10:
            raise ValueError("Insufficient class counts after audit: " + s)
        print(s, "Mango", counts[1], "Non-mango", counts[0], flush=True)
    print("Negative images excluded by similarity audit:", len(excluded), flush=True)
    return rows, flags


def select_threshold(y, scores):
    import numpy as np
    from sklearn.metrics import balanced_accuracy_score
    grid = np.linspace(.05, .95, 91)
    # Fixed rule: maximize balanced accuracy on validation, tie -> higher threshold.
    values = [(float(balanced_accuracy_score(y, scores >= t)), float(t)) for t in grid]
    return max(values)[1]


def evaluation(y, scores, threshold):
    from sklearn.metrics import classification_report, balanced_accuracy_score, confusion_matrix, roc_auc_score
    pred = (scores >= threshold).astype(int)
    report = classification_report(y, pred, labels=[0,1], target_names=NAMES,
                                   output_dict=True, zero_division=0)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0,1]).ravel()
    return dict(accuracy=float(report["accuracy"]),
                balanced_accuracy=float(balanced_accuracy_score(y, pred)),
                macro_f1=float(report["macro avg"]["f1-score"]),
                roc_auc=float(roc_auc_score(y, scores)), threshold=float(threshold),
                non_mango_false_accept_rate=float(fp/(tn+fp)),
                mango_false_reject_rate=float(fn/(tp+fn)),
                confusion_matrix=[[int(tn),int(fp)],[int(fn),int(tp)]],
                class_report=report)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args()
    rows, flags = dataset()
    run = datetime.now().strftime("presence_%Y%m%d_%H%M%S_%f")
    out = Path("reports/v2/vision") / run
    dest = Path("models/v2/vision") / run
    out.mkdir(parents=True)
    dest.mkdir(parents=True)
    write(out / "split_manifest.csv", rows)
    (out / "similarity_audit.json").write_text(json.dumps(flags, indent=2))
    import numpy as np
    import torch
    from torch import nn
    from PIL import Image, ImageOps
    from torchvision.models import mobilenet_v3_small, MobileNet_V3_Small_Weights
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    torch.manual_seed(42)
    np.random.seed(42)
    device = "mps" if not args.cpu and torch.backends.mps.is_available() else "cpu"
    weights = MobileNet_V3_Small_Weights.DEFAULT
    model = mobilenet_v3_small(weights=weights)
    model.classifier[-1] = nn.Identity()
    model.eval().to(device)
    transform = weights.transforms()
    print("Feature extraction device:", device, flush=True)

    @torch.inference_mode()
    def encode(split):
        subset = [r for r in rows if r["split"] == split]
        parts = []
        for i in range(0, len(subset), 32):
            batch = []
            for r in subset[i:i+32]:
                with Image.open(r["path"]) as im:
                    rgb = ImageOps.exif_transpose(im).convert("RGB")
                if hashlib.sha256(str(rgb.size).encode() + rgb.tobytes()).hexdigest() != r["pixel_sha256"]:
                    raise ValueError("Image changed during run " + r["path"])
                batch.append(transform(rgb))
            parts.append(model(torch.stack(batch).to(device)).cpu().numpy())
            if i % 320 == 0 or i+32 >= len(subset):
                print(split, min(i+32,len(subset)), "/", len(subset), flush=True)
        return subset, np.concatenate(parts), np.array([r["label"] for r in subset])

    _, x, y = encode("train")
    scaler = StandardScaler().fit(x)
    classifier = LogisticRegression(class_weight="balanced", C=1.0, max_iter=2000,
                                    random_state=42).fit(scaler.transform(x), y)
    vrows, vx, vy = encode("validation")
    vscores = classifier.predict_proba(scaler.transform(vx))[:, 1]
    threshold = select_threshold(vy, vscores)
    # Freeze model, scaler and decision threshold before test inference.
    ck = dict(version=1, architecture="mobilenet_v3_small_frozen_logistic",
              labels=list(NAMES), weights=weights.name, threshold=threshold,
              feature_state={k:v.detach().cpu() for k,v in model.state_dict().items()},
              mean=torch.tensor(scaler.mean_, dtype=torch.float64),
              scale=torch.tensor(scaler.scale_, dtype=torch.float64),
              coefficient=torch.tensor(classifier.coef_[0], dtype=torch.float64),
              intercept=float(classifier.intercept_[0]))
    torch.save(ck, dest / "presence.pt")
    valid = evaluation(vy, vscores, threshold)
    (out / "validation_metrics.json").write_text(json.dumps(valid, indent=2))
    print("Validation threshold:", threshold, "balanced accuracy:", valid["balanced_accuracy"], flush=True)
    trows, tx, ty = encode("test")
    tscores = classifier.predict_proba(scaler.transform(tx))[:, 1]
    test = evaluation(ty, tscores, threshold)
    (out / "test_metrics.json").write_text(json.dumps(test, indent=2))
    for name, rr, ss in [("validation",vrows,vscores),("test",trows,tscores)]:
        write(out / (name+"_predictions.csv"), [
            dict(path=r["path"], category=r["category"], actual=NAMES[r["label"]],
                 mango_score=float(s), predicted=NAMES[int(s >= threshold)]) for r,s in zip(rr,ss)])
    print("Test images:", len(ty))
    print("Test accuracy:", round(test["accuracy"]*100,2), "%")
    print("Test balanced accuracy:", round(test["balanced_accuracy"]*100,2), "%")
    print("Test macro F1:", round(test["macro_f1"]*100,2), "%")
    print("Non-mango false accept rate:", round(test["non_mango_false_accept_rate"]*100,2), "%")
    print("Mango false reject rate:", round(test["mango_false_reject_rate"]*100,2), "%")
    print("Confusion matrix [Non-mango, Mango]:", test["confusion_matrix"])
    print("Model:", dest / "presence.pt")
    print("Reports:", out)
    print("Research limitation: source/background bias and small negative test set; independent field testing is required.")


if __name__ == "__main__":
    main()
