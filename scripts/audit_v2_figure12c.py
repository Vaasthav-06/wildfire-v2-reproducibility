from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

root=Path(__file__).resolve().parents[1]
src=root/'Kukrail_Case_Study/drive-download-20261209T135942Z-1-001/Kukrail_400m_Grid_Statistics.csv'
out=root/'Research Paper Draft/manuscript/audit_outputs'
d=pd.read_csv(src).sort_values('enc_ha',ascending=False).head(10)
fig,ax=plt.subplots(figsize=(4.4,2.8))
ax.bar(d.grid_id.astype(str),d.enc_ha,color='#b94b4b')
ax.set_ylabel('Candidate disturbed area (ha)')
ax.set_xlabel('400 m monitoring grid ID')
ax.tick_params(axis='x',labelrotation=45,labelsize=8)
ax.tick_params(axis='y',labelsize=9)
ax.grid(axis='y',alpha=.25)
fig.tight_layout()
fig.savefig(out/'corrected_figure12c.pdf')
fig.savefig(out/'corrected_figure12c.png',dpi=220)
print('Top 10 area (ha):',d.enc_ha.sum())
