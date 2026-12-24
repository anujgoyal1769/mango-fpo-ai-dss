"""Run from project root. Verify against the frozen holdout before publishing models."""
from pathlib import Path
from datetime import datetime
import tempfile, json, platform
import joblib, sklearn
import pandas as pd
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LinearRegression
from evaluate_holdout_v2 import split, KEY, FEATURES, features

REFERENCE = Path("reports/v2/final_holdout/20261224_202118_329635")

def predict(bundle, frame):
    x = frame.reset_index(drop=True)
    gate = bundle["gate"]
    prob = pd.DataFrame(gate.predict_proba(features(x)), columns=gate.classes_)
    linear = bundle["linear"].predict(x[bundle["columns"]])
    base = x.modal_price.to_numpy()
    threshold = bundle["threshold"]
    use = ((prob[1] > threshold) & (linear > base)) | ((prob[-1] > threshold) & (linear < base))
    return pd.DataFrame(dict(Persistence=base, Linear=linear, Hybrid=np.where(use, linear, base),
                             use_linear=use, up_score=prob[1], down_score=prob[-1]))

def main():
    ref = pd.read_csv(REFERENCE/"predictions.csv", parse_dates=["date","target_date"])
    metrics = pd.read_csv(REFERENCE/"metrics.csv")
    root = Path("models/v2")
    root.mkdir(parents=True,exist_ok=True)
    dest = root / datetime.now().strftime("verified_%Y%m%d_%H%M%S_%f")
    manifest = dict(reference=str(REFERENCE), python=platform.python_version(),
                    sklearn=sklearn.__version__, numpy=np.__version__, pandas=pd.__version__,
                    joblib=joblib.__version__, runs=[])
    with tempfile.TemporaryDirectory(dir=root) as temp:
        folder=Path(temp)/"output"
        folder.mkdir()
        for h in (1,3,5,7):
            t,v=split(h)
            expected=ref[ref.forecast_horizon_days==h].sort_values(KEY).reset_index(drop=True)
            cols=KEY+["target_date","target_price"]
            pd.testing.assert_frame_equal(v[cols],expected[cols],check_dtype=False)
            gate=HistGradientBoostingClassifier(max_iter=70,max_leaf_nodes=8,
                min_samples_leaf=50,learning_rate=.05,early_stopping=False,random_state=42)
            gate.fit(features(t),np.sign(t.target_price-t.modal_price))
            linear=LinearRegression().fit(t[FEATURES],t.target_price)
            bundle=dict(days=h,gate=gate,linear=linear,columns=FEATURES,threshold=.60)
            path=folder/f"mango_{h}day.joblib"
            joblib.dump(bundle,path,compress=3)
            pred=predict(joblib.load(path),v)
            for col in pred:
                np.testing.assert_allclose(pred[col],expected[col],rtol=1e-8,atol=1e-7,
                    err_msg=f"{h} day {col} mismatch",equal_nan=False)
            for name in ("Persistence","Linear","Hybrid"):
                row=metrics[(metrics.days==h)&(metrics.model==name)].iloc[0]
                err=pred[name]-v.target_price
                actual=[err.abs().mean(),np.sqrt((err**2).mean()),1-(err**2).sum()/((v.target_price-v.target_price.mean())**2).sum()]
                np.testing.assert_allclose(actual,[row.MAE,row.RMSE,row.R2],rtol=1e-8)
            manifest["runs"].append(dict(days=h,train=len(t),last_train_target=str(t.target_date.max().date()),verified=len(v)))
            print(f"{h} day verified | {len(v)} forecasts")
        (folder/"manifest.json").write_text(json.dumps(manifest,indent=2))
        folder.rename(dest)
    print("Saved verified models in",dest)

if __name__=="__main__":
    main()
