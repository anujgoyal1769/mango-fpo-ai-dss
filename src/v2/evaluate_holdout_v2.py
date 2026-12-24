"""Fixed directional gate. 2026 holdout. Primary metric MAE, secondary RMSE and R2. Run beside compare_price_changes.py."""
from compare_price_changes import load, features, KEY, FEATURES
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error,mean_squared_error,r2_score
from datetime import datetime
from pathlib import Path
import pandas as pd
import numpy as np
import sklearn, platform


def split(h):
    root=Path('data/processed/v2')
    def read(path):
        return pd.read_csv(path,parse_dates=['date','target_date'])
    full=read(root/f'mango_ml_{h}day_v2.csv')
    test=read(root/'splits'/f'mango_{h}day_test.csv')
    cutoff=pd.Timestamp('2026-01-01')
    train=full.loc[full.target_date<cutoff].copy()
    expected=full.loc[full.date>=cutoff]
    def ordered(d):
        return d.sort_values(KEY).reset_index(drop=True)
    pd.testing.assert_frame_equal(ordered(expected),ordered(test),check_dtype=False)
    for d in (train,test):
        if (len(d)<2 or d.duplicated(KEY).any() or d[KEY].isna().any().any()
            or not (d.target_date-d.date).eq(pd.Timedelta(days=h)).all()
            or not d.forecast_horizon_days.eq(h).all()
            or not np.isfinite(d[FEATURES+['target_price']].to_numpy()).all()):
            raise ValueError(f'Invalid {h}-day data')
    if train.target_date.max()>=test.date.min() or not test.target_date.dt.year.eq(2026).all():
        raise ValueError('Invalid holdout boundary')
    return ordered(train),ordered(test)

def main():
    rows,metrics=[],[]
    for h in [1,3,5,7]:
        t,v=split(h)
        if t.target_date.max()>=v.date.min():
            raise ValueError("Overlapping dates")
        gate=HistGradientBoostingClassifier(max_iter=70,max_leaf_nodes=8,
            min_samples_leaf=50,learning_rate=.05,early_stopping=False,random_state=42)
        gate.fit(features(t),np.sign(t.target_price-t.modal_price))
        prob=pd.DataFrame(gate.predict_proba(features(v)),columns=gate.classes_)
        linear=LinearRegression().fit(t[FEATURES],t.target_price).predict(v[FEATURES])
        base=v.modal_price.to_numpy()
        use=((prob[1]>.60)&(linear>base))|((prob[-1]>.60)&(linear<base))
        out=v[KEY+['target_date','forecast_horizon_days','target_price']].copy()
        out['Persistence']=base
        out['Linear']=linear
        out['Hybrid']=np.where(use,linear,base)
        out['use_linear']=use
        out['up_score']=prob[1]
        out['down_score']=prob[-1]
        rows.append(out)
        y=v.target_price
        for name in ['Persistence','Linear','Hybrid']:
            p=out[name]
            metrics.append(dict(days=h,model=name,n=len(y),MAE=mean_absolute_error(y,p),
                RMSE=np.sqrt(mean_squared_error(y,p)),R2=r2_score(y,p),train_rows=len(t),gate_rows=int(use.sum()),first_target=str(v.target_date.min().date()),last_target=str(v.target_date.max().date())))
    folder=Path('reports/v2/final_holdout')/datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    folder.mkdir(parents=True)
    scores=pd.DataFrame(metrics)
    scores.to_csv(folder/'metrics.csv',index=False)
    pd.concat(rows).to_csv(folder/'predictions.csv',index=False)
    versions=f'Python {platform.python_version()}, sklearn {sklearn.__version__}, numpy {np.__version__}, pandas {pd.__version__}'
    (folder/'versions.txt').write_text(versions)
    print(versions)
    print(scores.round(3).to_string(index=False))
    print('Saved in',folder)
if __name__=='__main__':
    main()
