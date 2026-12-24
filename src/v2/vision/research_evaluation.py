"""Reproduce research tables and compare a pre-specified HSV baseline with MobileNetV3.

Run from the Mango FPO project root. Never changes the existing model or dashboard.
"""
from pathlib import Path
from datetime import datetime, timezone
import hashlib
import json
import platform
import sys
import zipfile

import numpy as np
import pandas as pd
from PIL import Image, ImageOps
import sklearn
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix,
    f1_score, mean_absolute_error, mean_squared_error, r2_score,
)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

LABELS = ["Unripe", "Semi Ripe", "Fully Ripe", "Over Ripe", "Rotten"]
HORIZONS = [1, 3, 5, 7]
MARKET_MODELS = ["Persistence", "Linear", "Hybrid"]
VISION_MODELS = ["HSV + Logistic", "MobileNetV3"]
VISION_RUN = "mobilenet_20261224_220424_388635"
SPLIT_REL = Path("reports/v2/vision/split_20261224_215857_798942/splits.csv")
VISION_REL = Path("reports/v2/vision") / VISION_RUN
MARKET_REL = Path("reports/v2/final_holdout/20261224_202118_329635")
COLORS = ["#8b98a8", "#438cbb", "#d78b29"]

plt.rcParams.update({
    "font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
    "axes.titleweight": "bold", "axes.grid": True, "axes.axisbelow": True,
    "grid.alpha": .2, "figure.dpi": 110, "savefig.dpi": 300,
    "pdf.fonttype": 42,
})


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def manifest(root):
    d = pd.read_csv(root / SPLIT_REL, dtype=str, keep_default_na=False)
    expected = {"train": 1712, "validation": 369, "test": 367}
    if d["split"].value_counts().to_dict() != expected:
        raise ValueError("Unexpected split counts. Use the reviewed, fixed split.")
    if d["path"].duplicated().any() or d["pixel_sha256"].duplicated().any():
        raise ValueError("Repeated image in manifest.")
    if d.groupby("group")["split"].nunique().max() != 1:
        raise ValueError("Image group crosses splits.")
    if set(d["label"]) != set(LABELS):
        raise ValueError("Unexpected labels.")
    for split in expected:
        if set(d.loc[d["split"] == split, "label"]) != set(LABELS):
            raise ValueError(f"Not all classes present in {split}.")
    return d


def hsv_features(path, digest):
    with Image.open(path) as im:
        rgb = ImageOps.exif_transpose(im).convert("RGB")
    actual = hashlib.sha256(str(rgb.size).encode() + rgb.tobytes()).hexdigest()
    if actual != digest:
        raise ValueError(f"Image differs from audit: {path}")
    hsv = np.asarray(rgb.convert("HSV"))
    # Three marginal, normalized histograms; 16 bins per channel.
    hist = [
        np.bincount(hsv[:, :, i].ravel() // 16, minlength=16) / (hsv.shape[0] * hsv.shape[1])
        for i in range(3)
    ]
    return np.concatenate(hist)


def metrics(truth, pred):
    return {
        "accuracy": float(accuracy_score(truth, pred)),
        "macro_f1": float(f1_score(truth, pred, labels=LABELS, average="macro", zero_division=0)),
        "n": len(truth),
    }


def read_market(root):
    report = pd.read_csv(root / MARKET_REL / "metrics.csv")
    pred = pd.read_csv(root / MARKET_REL / "predictions.csv")
    if set(report["days"]) != set(HORIZONS) or set(report["model"]) != set(MARKET_MODELS):
        raise ValueError("Unexpected market horizons or models.")
    if len(report) != 12 or report.duplicated(["days","model"]).any():
        raise ValueError("Expected one row per horizon/model.")
    rows = []
    for days in HORIZONS:
        q = pred.loc[pred["forecast_horizon_days"] == days]
        for model in MARKET_MODELS:
            old = report.loc[(report["days"] == days) & (report["model"] == model)].iloc[0]
            new = {
                "days": days, "model": model, "n": len(q),
                "MAE": mean_absolute_error(q["target_price"], q[model]),
                "RMSE": np.sqrt(mean_squared_error(q["target_price"], q[model])),
                "R2": r2_score(q["target_price"], q[model]),
                "first_target": str(q["target_date"].min()),
                "last_target": str(q["target_date"].max()),
            }
            for key in ["MAE", "RMSE", "R2"]:
                if not np.isclose(new[key], old[key], atol=1e-6, rtol=1e-8):
                    raise ValueError(f"Forecast report mismatch: {days} {model} {key}")
            if new["n"] != old["n"] or new["first_target"] != old["first_target"] or new["last_target"] != old["last_target"]:
                raise ValueError("Forecast count or date mismatch.")
            rows.append(new)
    d = pd.DataFrame(rows)
    base = d.loc[d["model"] == "Persistence"].set_index("days")["MAE"]
    d["MAE_reduction_vs_persistence_pct"] = [
        100 * (base[day] - error) / base[day] for day,error in zip(d["days"],d["MAE"])
    ]
    return d


def read_vision(root, d):
    path = root / VISION_REL
    val_report = json.loads((path / "validation.json").read_text())
    test_report = json.loads((path / "test/metrics.json").read_text())
    mobile = pd.read_csv(path / "test/predictions.csv", dtype=str)
    test = d.loc[d["split"] == "test", ["path", "label"]].rename(columns={"label": "reference"})
    if mobile["path"].duplicated().any() or set(mobile["path"]) != set(test["path"]):
        raise ValueError("MobileNet test predictions do not match the fixed test partition.")
    test = test.merge(mobile, on="path", validate="one_to_one")
    if not (test["reference"] == test["actual"]).all() or not set(test["predicted"]).issubset(LABELS):
        raise ValueError("Invalid MobileNet reference labels or predictions.")
    computed = metrics(test["reference"], test["predicted"])
    if not np.isclose(computed["accuracy"], test_report["accuracy"]) or not np.isclose(computed["macro_f1"], test_report["macro avg"]["f1-score"]):
        raise ValueError("MobileNet metrics do not match saved test predictions.")
    if int(val_report["macro avg"]["support"]) != 369 or not np.isclose(val_report["macro avg"]["f1-score"], .8923, atol=.00006):
        raise ValueError("Unexpected MobileNet validation report.")
    return val_report, test_report, test.set_index("path")


def save_fig(fig, out, name):
    fig.tight_layout()
    fig.savefig(out / f"{name}.png", dpi=300, bbox_inches="tight")
    fig.savefig(out / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)


def figures(out, market, overall, perclass, matrices, history):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, metric in zip(axes, ["MAE", "RMSE"]):
        for name,col in zip(MARKET_MODELS,COLORS):
            sub = market[market.model==name].set_index("days").loc[HORIZONS]
            ax.plot(HORIZONS, sub[metric], marker="o", label=name, color=col, linewidth=2)
        ax.set(title=metric + " on 2026 holdout", xlabel="Forecast horizon (days)",
               ylabel="INR / quintal", xticks=HORIZONS, ylim=(0,None))
    axes[0].legend(frameon=False, loc="upper left")
    save_fig(fig,out,"01_forecast_errors")

    fig, axes = plt.subplots(1,2,figsize=(9,4))
    x = np.arange(2)
    for ax,metric in zip(axes,["accuracy","macro_f1"]):
        for i,model in enumerate(VISION_MODELS):
            sub = overall[overall.model==model].set_index("split").loc[["validation","test"]]
            bars=ax.bar(x+(i-.5)*.32,100*sub[metric],.32,color=COLORS[i+1],label=model)
            ax.bar_label(bars,fmt="%.1f",padding=3,fontsize=9)
        ax.set(title=metric.replace("_"," ").title(),xticks=x,xticklabels=["Validation","Test"],
               ylabel="Percent",ylim=(0,112))
    axes[0].legend(frameon=False,loc="lower right")
    save_fig(fig,out,"02_vision_comparison")

    fig, axes = plt.subplots(1,2,figsize=(10,4.6))
    vmax=max(int(m.max()) for m in matrices.values())
    for ax,model in zip(axes,VISION_MODELS):
        m=matrices[model]
        ax.imshow(m,cmap="Blues",vmin=0,vmax=vmax)
        ax.grid(False)
        for i in range(5):
            for j in range(5):
                ax.text(j,i,str(m[i,j]),ha="center",va="center",color="white" if m[i,j]>vmax*.52 else "#18222c")
        ax.set(title=model,xlabel="Predicted",ylabel="Actual",xticks=range(5),yticks=range(5))
        ax.set_xticklabels(LABELS,rotation=40,ha="right")
        ax.set_yticklabels(LABELS)
    save_fig(fig,out,"03_confusion_matrices")

    fig,ax=plt.subplots(figsize=(9,4))
    x=np.arange(5)
    for i,model in enumerate(VISION_MODELS):
        sub=perclass[perclass.model==model].set_index("label").loc[LABELS]
        bars=ax.bar(x+(i-.5)*.34,100*sub["f1-score"],.34,color=COLORS[i+1],label=model)
        ax.bar_label(bars,fmt="%.1f",padding=2,fontsize=8)
    ax.set(title="Held-out class-wise F1",xticks=x,xticklabels=LABELS,ylabel="F1 (%)",ylim=(0,112))
    ax.legend(frameon=False,loc="lower right")
    save_fig(fig,out,"04_classwise_f1")

    fig,ax=plt.subplots(figsize=(7,4))
    ax.plot(history["epoch"],100*history["validation_macro_f1"],marker="o",label="Macro F1",color=COLORS[2])
    ax.plot(history["epoch"],100*history["validation_accuracy"],marker="s",label="Accuracy",color=COLORS[1])
    ax.axvline(4,linestyle="--",color="#555",label="Selected epoch 4")
    ax.set(title="MobileNetV3 validation learning curve",xlabel="Epoch",ylabel="Percent",ylim=(0,100))
    ax.legend(frameon=False,loc="lower right")
    save_fig(fig,out,"05_validation_learning_curve")


def main():
    root = Path.cwd()
    if not (root / SPLIT_REL).exists():
        sys.exit("Run from your original Mango FPO project root. Fixed split manifest not found.")
    d = manifest(root)
    market = read_market(root)
    val_report, test_report, mobile = read_vision(root,d)
    history = pd.read_csv(root / VISION_REL / "history.csv")
    if not {4}.issubset(set(history["epoch"])) or int(history.loc[history["validation_macro_f1"].idxmax(),"epoch"]) != 4:
        raise ValueError("Unexpected vision training history.")

    print("Verified fixed split and existing evaluation records.", flush=True)
    # Pre-specified baseline. No test tuning or retraining of MobileNetV3.
    X=[]
    for i,r in enumerate(d.itertuples(index=False),1):
        X.append(hsv_features(root / r.path,r.pixel_sha256))
        if i % 250 == 0 or i == len(d):
            print(f"Color features {i}/{len(d)}",flush=True)
    X=np.stack(X)
    train=(d["split"]=="train").to_numpy()
    model=make_pipeline(StandardScaler(),LogisticRegression(C=1.0,class_weight="balanced",max_iter=3000,random_state=42))
    model.fit(X[train],d.loc[train,"label"])

    overall=[]
    predictions={}
    for split,report in [("validation",val_report),("test",test_report)]:
        mask=(d["split"]==split).to_numpy()
        actual=d.loc[mask,"label"].tolist()
        pred=model.predict(X[mask])
        overall.append({"model":VISION_MODELS[0],"split":split,**metrics(actual,pred)})
        overall.append({"model":VISION_MODELS[1],"split":split,"accuracy":report["accuracy"],
                        "macro_f1":report["macro avg"]["f1-score"],"n":len(actual)})
        predictions[split]=pd.DataFrame({"path":d.loc[mask,"path"],"actual":actual,"baseline":pred})
    paired=predictions["test"].copy()
    paired["mobilenet"]=paired["path"].map(mobile["predicted"])
    if paired["mobilenet"].isna().any():
        raise ValueError("Missing paired predictions.")
    perclass=[]
    matrices={}
    for name,col in zip(VISION_MODELS,["baseline","mobilenet"]):
        r=classification_report(paired["actual"],paired[col],labels=LABELS,output_dict=True,zero_division=0)
        for label in LABELS:
            perclass.append({"model":name,"label":label,**r[label]})
        matrices[name]=confusion_matrix(paired["actual"],paired[col],labels=LABELS)
    overall=pd.DataFrame(overall)
    perclass=pd.DataFrame(perclass)
    stamp=datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    out=root/"reports/v2/research"/f"paper_results_{stamp}"
    out.mkdir(parents=True)
    market.to_csv(out/"forecast_holdout_metrics.csv",index=False)
    overall.to_csv(out/"vision_model_comparison.csv",index=False)
    perclass.to_csv(out/"vision_class_metrics.csv",index=False)
    paired.to_csv(out/"paired_test_predictions.csv",index=False)
    predictions["validation"].to_csv(out/"baseline_validation_predictions.csv",index=False)
    for name,m in matrices.items():
        pd.DataFrame(m,index=LABELS,columns=LABELS).to_csv(out/("confusion_"+("baseline" if name==VISION_MODELS[0] else "mobilenet")+".csv"))
    figures(out,market,overall,perclass,matrices,history)

    sources=[SPLIT_REL,MARKET_REL/"metrics.csv",MARKET_REL/"predictions.csv",VISION_REL/"validation.json",
             VISION_REL/"history.csv",VISION_REL/"test/metrics.json",VISION_REL/"test/predictions.csv",
             Path("models/v2/vision")/VISION_RUN/"best.pt"]
    metadata={
        "generated_utc":datetime.now(timezone.utc).isoformat(),
        "versions":{"python":platform.python_version(),"numpy":np.__version__,"pandas":pd.__version__,
                    "scikit_learn":sklearn.__version__,"matplotlib":matplotlib.__version__},
        "source_sha256":{str(p):sha(root/p) for p in sources if (root/p).is_file()},
        "baseline":"Whole-image HSV normalized marginal histograms (16 bins/channel), StandardScaler, balanced LogisticRegression C=1, fixed seed 42. Train partition only.",
        "interpretation":"Exploratory same-split comparison after MobileNet test was previously inspected. No new independent holdout. No confidence calibration or linked fruit quality-to-price validation.",
        "market_units":"INR/quintal",
    }
    (out/"provenance.json").write_text(json.dumps(metadata,indent=2))
    (out/"limitations.txt").write_text(
        "Market: historical July 2026 holdout, horizon-specific sample sizes and dates. "
        "Persistence is a strong reference. MAE and RMSE can select different models. "
        "No live-data performance or profit impact is established.\n"
        "Vision: one grouped dataset split, with only 13 rotten test photos. Flagged pairs do not cross partitions. "
        "Other photos of the same fruit may remain. Class labels may be subjective. HSV may use background information. "
        "The test set had already been viewed for MobileNetV3 before this comparison. "
        "Fresh, independently labelled local field photos are required for confirmation.\n"
        "The two modules have separate evaluation datasets. No validated price adjustment based on fruit quality is available.\n"
    )
    archive=out.with_suffix(".zip")
    with zipfile.ZipFile(archive,"x",compression=zipfile.ZIP_DEFLATED) as z:
        for f in sorted(out.iterdir()):
            z.write(f,f.name)
    print("\nFORECAST HOLDOUT\n"+market.round(4).to_string(index=False))
    print("\nVISION COMPARISON\n"+overall.round(4).to_string(index=False))
    print("\nUPLOAD THIS ZIP:",archive,flush=True)

if __name__=="__main__":
    main()
