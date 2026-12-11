"""Record fit windows and available artifacts for V2 side experiments."""
from pathlib import Path
import hashlib,json,pandas as pd

root=Path(__file__).resolve().parents[1]
out=root/'Research Paper Draft/manuscript/supplementary/experiment_lineage.json'
def sha(p):
    h=hashlib.sha256()
    with (root/p).open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
    return h.hexdigest()
model=pd.read_csv(root/'results/v2/tables/model_comparison_2024_2025.csv')
sampling=pd.read_csv(root/'results/v2/tables/sampling_comparison_overall.csv')
lozo=pd.read_csv(root/'results/v2/tables/lozo_results.csv')
doc={'source_script':'scripts/train_and_eval_v2.py','source_sha256':sha('scripts/train_and_eval_v2.py'),'config':'configs/pipeline_v2.yaml','config_sha256':sha('configs/pipeline_v2.yaml'),'main':{'fit_dates':'2018-02-01..2022-12-31','validation_dates':'2023-01-01..2023-09-30','isotonic_and_threshold_fit_dates':'2023-10-01..2023-12-31','test_dates':'2024-01-01..2025-12-31','thresholds':{str(r.model):{'balanced':float(r.thr_balanced),'high_precision':float(r.thr_high_prec)} for r in model.itertuples()},'saved_test_prediction_file':'results/v2/test_predictions_v2.parquet'},'dcns_ru':{'fit_dates':'2018-02-01..2023-12-31','validation_dates':None,'calibration_dates':None,'test_dates':'2024-01-01..2025-12-31','threshold':0.5,'includes_main_validation_and_calibration_dates_in_fit':True,'saved_row_level_predictions':False,'saved_model_files':False,'strategies':sampling.strategy.tolist(),'results_file':'results/v2/tables/sampling_comparison_overall.csv'},'lozo':{'fit_dates':'2018-02-01..2023-12-31','validation_dates':None,'calibration_dates':None,'test_dates':'2024-01-01..2025-12-31','threshold':0.5,'includes_main_validation_and_calibration_dates_in_fit':True,'train_row_cap':500000,'spatial_buffer_degrees':0.5,'saved_row_level_predictions':False,'saved_fold_models':False,'zones':lozo.zone.tolist(),'results_file':'results/v2/tables/lozo_results.csv'},'interpretation':'Side experiments do not fit isotonic mappings or select thresholds; they use a fixed 0.5 raw-score threshold. Their aggregates are historical and cannot be independently reconstructed without retraining.'}
out.write_text(json.dumps(doc,indent=2),encoding='utf-8')
print(out)
