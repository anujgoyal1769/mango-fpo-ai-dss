"""Fixed directional gate. Historical validation only. Run beside compare_price_changes.py."""
from compare_price_changes import load, features, KEY, FEATURES
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error,mean_squared_error,r2_score
from datetime import datetime
from pathlib import Path
import pandas as pd
import numpy as np
import sklearn, platform

def main():
    rows,metrics=[],[]
    for h in [1,3,5,7]:
        t,v=load(h,'train'),load(h,'validation')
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
                RMSE=np.sqrt(mean_squared_error(y,p)),R2=r2_score(y,p),gate_rows=int(use.sum())))
    folder=Path('reports/v2/hybrid_validation')/datetime.now().strftime('%Y%m%d_%H%M%S_%f')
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
