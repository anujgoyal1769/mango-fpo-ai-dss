"""Run from the project root. Load only your own locally verified joblib files."""
from pathlib import Path
from datetime import datetime
import json
import joblib
import sklearn
import numpy as np
import pandas as pd
from save_verified_models import predict
from compare_price_changes import FEATURES, KEY

def forecast(data, folder):
    meta=json.loads((folder/'manifest.json').read_text())
    if sklearn.__version__ != meta['sklearn']:
        raise ValueError('Use the same scikit-learn environment that saved the models.')
    df=pd.read_csv(data,parse_dates=['date'])
    if df.empty or df[KEY].isna().any().any() or df.duplicated(KEY).any():
        raise ValueError('Missing or duplicate market observations')
    day=df.date.max()
    x=df.loc[df.date==day].sort_values(KEY).reset_index(drop=True)
    if not np.isfinite(x[FEATURES].to_numpy()).all() or (x.modal_price<=0).any():
        raise ValueError('Invalid latest prices or model features')
    results=[]
    for h in (1,3,5,7):
        bundle=joblib.load(folder/f'mango_{h}day.joblib')
        if bundle['days']!=h or bundle['columns']!=FEATURES:
            raise ValueError('Model metadata mismatch')
        pred=predict(bundle,x)
        if not np.isfinite(pred.Hybrid).all() or (pred.Hybrid<=0).any():
            raise ValueError('Invalid forecast. Review model output.')
        out=x[KEY].copy()
        out['target_date']=day+pd.Timedelta(days=h)
        out['days']=h
        out['observed_Rs_per_quintal']=x.modal_price
        out['forecast_Rs_per_quintal']=pred.Hybrid
        out['forecast_Rs_per_kg']=pred.Hybrid/100
        out['method']=np.where(pred.use_linear,'Linear','Persistence')
        out['model_folder']=folder.name
        results.append(out)
    return pd.concat(results,ignore_index=True).sort_values(KEY+['days'])

def main():
    folders=sorted(Path('models/v2').glob('verified_*/manifest.json'))
    if not folders:
        raise SystemExit('No verified models found. Run from the project root.')
    result=forecast('data/processed/v2/mango_features_v2.csv',folders[-1].parent)
    dest=Path('reports/v2/forecast_snapshots')
    dest.mkdir(parents=True,exist_ok=True)
    path=dest/datetime.now().strftime('snapshot_%Y%m%d_%H%M%S_%f.csv')
    result.to_csv(path,index=False,mode='x')
    print('Historical snapshot | latest eligible observation:',result.date.max().date())
    print('Market-variety combinations:',len(result)//4,'| Forecasts:',len(result))
    print(result.drop(columns='model_folder').head(4).to_string(index=False, float_format=lambda x: f"{x:.2f}"))
    print('Saved:',path)
if __name__=='__main__':
    main()
