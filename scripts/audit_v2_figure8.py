from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1]
out=ROOT/'Research Paper Draft/manuscript/audit_outputs'
d=pd.read_csv(out/'ablation_corrected.csv')
d['short']=['Meteorology','Vegetation','Topography','Calendar']
d=d.set_index('short').loc[['Meteorology','Topography','Calendar','Vegetation']].reset_index()
fig,ax=plt.subplots(figsize=(4.4,3.1))
y=range(len(d))
ax.barh([i-.18 for i in y],d.perturbation_delta_auc,height=.34,label='Coupled perturbation')
ax.barh([i+.18 for i in y],d.retrained_delta_auc,height=.34,label='Retrained removal')
ax.set_yticks(list(y),d.short)
ax.invert_yaxis()
ax.set_xlim(-.16,.01)
ax.set_xlabel('Change in ROC-AUC vs. XGBoost (0.91107)',fontsize=9)
ax.axvline(0,color='black',linewidth=.8)
ax.grid(axis='x',alpha=.25)
ax.tick_params(labelsize=9)
ax.legend(loc='lower right',fontsize=7.5)
fig.tight_layout()
fig.savefig(out/'corrected_figure8.pdf')
fig.savefig(out/'corrected_figure8.png',dpi=220)
