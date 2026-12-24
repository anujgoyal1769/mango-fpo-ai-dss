"""Run from project root. Historical validation only, after daily prices are published."""
from pathlib import Path
from datetime import datetime
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from xgboost import XGBRegressor

# Pooled numeric models avoid relying on unresolved market names.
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

def main():
    scores, predictions = [], []
    for h in (1,3,5,7):
        train, val = load(h,'train'), load(h,'validation')
        if train.target_date.max() >= val.date.min():
            raise ValueError('Training target overlaps validation')
        print(f'{h} day | training {len(train)} | validation {len(val)}', flush=True)
        pred = val[KEY+['target_date','target_price','forecast_horizon_days']].copy()
        models = {
            'Persistence': None,
            'Linear': LinearRegression(),
            'Forest': RandomForestRegressor(n_estimators=100,min_samples_leaf=5,random_state=42,n_jobs=2),
            'XGBoost': XGBRegressor(n_estimators=150,max_depth=4,learning_rate=.05,
                objective='reg:squarederror',tree_method='hist',random_state=42,n_jobs=2)
        }
        for name, model in models.items():
            if model is None:
                p = val.modal_price.to_numpy()
            else:
                model.fit(train[FEATURES],train.target_price)
                p = model.predict(val[FEATURES])
            pred[name] = p
            y = val.target_price
            scores.append(dict(days=h,model=name,train_rows=len(train),validation_rows=len(val),
                validation_start=val.date.min().date(),validation_end=val.date.max().date(),
                MAE=mean_absolute_error(y,p),RMSE=np.sqrt(mean_squared_error(y,p)),R2=r2_score(y,p)))
        predictions.append(pred)
    result = pd.DataFrame(scores).sort_values(['days','MAE'])
    out = Path('reports/v2/forecast_validation') / datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    out.mkdir(parents=True)
    result.to_csv(out/'validation_metrics.csv',index=False)
    pd.concat(predictions).to_csv(out/'validation_predictions.csv',index=False)
    print(result[['days','model','MAE','RMSE','R2']].round(3).to_string(index=False))
    print('Validation complete. Test files untouched. Results in',out)

if __name__ == '__main__':
    main()
