"""Recompute the V2 review checks from frozen local records."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score, confusion_matrix
from numba import njit

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'Research Paper Draft' / 'manuscript' / 'audit_outputs'
OUT.mkdir(exist_ok=True)
data = pd.read_parquet(ROOT / 'data/v2/dataset_v2.parquet')
pred = pd.read_parquet(ROOT / 'results/v2/test_predictions_v2.parquet')
assert len(data) == 1870690 and int(data.fire_detected.sum()) == 935345
assert len(pred) == 510308 and int(pred.fire_detected.sum()) == 255154
assert (pred.pred_balanced.to_numpy() == (pred.calibrated_prob.to_numpy() >= .44186)).all()

year=data.acq_date.dt.year
split=np.select([year<=2022,(year==2023)&(data.acq_date.dt.month<=9),year==2023,year>=2024],['train','validation','calibration','test'],default='invalid')
assert (split!='invalid').all()
row_ids=data[['cell_id','acq_date','fire_detected','pair_id']].copy()
row_ids.insert(0,'row_index',np.arange(len(data),dtype=np.int32))
row_ids['split']=split
row_ids.to_parquet(OUT/'v2_split_row_ids.parquet',index=False)

dates = pd.date_range('2018-02-01', '2025-12-31')
observed = pd.DatetimeIndex(data.acq_date.unique())
missing = dates.difference(observed)
pd.DataFrame({'missing_date': missing.strftime('%Y-%m-%d')}).to_csv(OUT/'missing_dates.csv', index=False)

bins = np.minimum((pred.calibrated_prob.to_numpy()*10).astype(int), 9)
rows=[]
for k in range(10):
    s=pred.loc[bins==k]
    rows.append(dict(bin=k+1, low=k/10, high=(k+1)/10, n=len(s), positives=int(s.fire_detected.sum()), mean_prediction=float(s.calibrated_prob.mean()), observed_fraction=float(s.fire_detected.mean())))
pd.DataFrame(rows).to_csv(OUT/'calibration_bins_with_counts.csv', index=False)

abl=pd.read_csv(ROOT/'results/v2/tables/ablation_results.csv')
abl['reference_auc']=abl.perturbation_auc-abl.perturbation_delta_auc
abl['retrained_reference_auc']=abl.retrained_auc-abl.retrained_delta_auc
abl.to_csv(OUT/'ablation_corrected.csv', index=False)

y=pred.fire_detected.to_numpy(dtype=np.int8)
score=pred.calibrated_prob.to_numpy()
tn,fp,fn,tp=confusion_matrix(y,pred.pred_balanced,labels=[0,1]).ravel()
summary={'dataset': {'rows':len(data),'positive':int(data.fire_detected.sum()),'negative':int((data.fire_detected==0).sum()),'unique_dates':len(observed),'missing_calendar_dates':len(missing)},'test':{'rows':len(pred),'positive':int(y.sum()),'negative':int((y==0).sum()),'auc_raw':float(roc_auc_score(y,pred.raw_score)),'auc_calibrated':float(roc_auc_score(y,score)),'ap_calibrated':float(average_precision_score(y,score)),'threshold':.44186,'tn':int(tn),'fp':int(fp),'fn':int(fn),'tp':int(tp),'precision':float(tp/(tp+fp)),'recall':float(tp/(tp+fn)),'fpr':float(fp/(fp+tn))},'ablation_reference_auc':float(abl.reference_auc.iloc[0])}

# Reuse the saved scores. A monthly block is drawn with replacement, preserving
# every observation in that month and the fixed threshold. Scores are sorted once.
month = pred.acq_date.dt.to_period('M').astype(str)
month_id = pd.factorize(month)[0].astype(np.int32)
order = np.argsort(score, kind='mergesort')
ys = y[order]
ss = score[order]
ms = month_id[order]
@njit
def auc_from_month_counts(labels, scores, blocks, counts):
    pos=0.0; neg=0.0
    for i in range(len(labels)):
        w=counts[blocks[i]]
        if labels[i]: pos += w
        else: neg += w
    if pos==0 or neg==0: return np.nan
    cumulative_neg=0.0; numerator=0.0; i=0
    while i<len(labels):
        j=i+1; group_pos=0.0; group_neg=0.0
        while j<len(labels) and scores[j]==scores[i]: j+=1
        for k in range(i,j):
            w=counts[blocks[k]]
            if labels[k]: group_pos+=w
            else: group_neg+=w
        numerator+=group_pos*(cumulative_neg+0.5*group_neg)
        cumulative_neg+=group_neg
        i=j
    return numerator/(pos*neg)
rng=np.random.default_rng(42)
replicates=np.empty(2000)
for i in range(2000):
    counts=np.bincount(rng.integers(0,24,24),minlength=24).astype(np.int32)
    replicates[i]=auc_from_month_counts(ys,ss,ms,counts)
np.save(OUT/'bootstrap_auc_2000.npy',replicates)
summary['test']['monthly_block_bootstrap_auc_2000']={'seed':42,'replicates':2000,'ci_95':[float(v) for v in np.quantile(replicates,[.025,.975])]}
(OUT/'verified_metrics.json').write_text(json.dumps(summary,indent=2))
print(json.dumps(summary,indent=2))
