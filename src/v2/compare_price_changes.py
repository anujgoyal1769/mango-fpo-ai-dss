"""Historical validation only. Run from project root."""
from datetime import datetime
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
FEATURES = """min_price max_price modal_price lag_1_price lag_3_price lag_7_price
lag_1_age_days lag_3_age_days lag_7_age_days rolling_mean_3 rolling_mean_7
rolling_std_7 day_of_year day_of_week""".split()
KEY = ['state','district','market','variety','date']

def load(h, part):
    path = Path('data/processed/v2/splits') / f'mango_{h}day_{part}.csv'
    df = pd.read_csv(path, parse_dates=['date','target_date'])
    if (df.empty or df.duplicated(KEY).any() or df[KEY].isna().any().any()
        or not df.forecast_horizon_days.eq(h).all()
        or not (df.target_date-df.date).eq(pd.Timedelta(days=h)).all()
        or df.target_date.max() >= pd.Timestamp('2026-01-01')
        or not np.isfinite(df[FEATURES+['target_price']].to_numpy()).all()):
        raise ValueError(f'Invalid dates, duplicates or values in {path}')
    return df



def features(d):
    p = d.modal_price
    if (p <= 0).any():
        raise ValueError('Expected positive prices')
    x = d[['lag_1_age_days','lag_3_age_days','lag_7_age_days','day_of_week']].copy()
    for col in ['min_price','max_price','lag_1_price','lag_3_price','lag_7_price','rolling_mean_3','rolling_mean_7']:
        x[col] = d[col]/p - 1
    x['volatility'] = d.rolling_std_7/p
    x['spread'] = (d.max_price-d.min_price)/p
    return x

def main():
    scores, rows = [], []
    for h in (1,3,5,7):
        t,v = load(h,'train'),load(h,'validation')
        if t.target_date.max() >= v.date.min():
            raise ValueError('Overlapping periods')
        model = HistGradientBoostingRegressor(loss='absolute_error',max_iter=100,
            max_leaf_nodes=10,min_samples_leaf=40,learning_rate=.06,
            random_state=42,early_stopping=False)
        model.fit(features(t), t.target_price-t.modal_price)
        y=v.target_price
        out=v[KEY+['target_date','target_price','forecast_horizon_days']].copy()
        out['Persistence']=v.modal_price
        out['ChangeModel']=np.maximum(0,v.modal_price+model.predict(features(v)))
        base=mean_absolute_error(y,v.modal_price)
        for name in ('Persistence','ChangeModel'):
            pred=out[name]
            mae=mean_absolute_error(y,pred)
            scores.append(dict(days=h,model=name,rows=len(y),MAE=mae,
                RMSE=np.sqrt(mean_squared_error(y,pred)),R2=r2_score(y,pred),
                MAE_reduction_pct=100*(1-mae/base) if base else np.nan))
        rows.append(out)
    dest=Path('reports/v2/change_validation')/datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    dest.mkdir(parents=True)
    metrics=pd.DataFrame(scores)
    metrics.to_csv(dest/'change_metrics.csv',index=False)
    pd.concat(rows).to_csv(dest/'change_predictions.csv',index=False)
    print(metrics.round(3).to_string(index=False))
    print('Saved in',dest)

if __name__=='__main__':
    main()
