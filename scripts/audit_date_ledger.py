"""Cross-check V2 absent dates against archived data and NASA records."""
from pathlib import Path
from io import StringIO
import pandas as pd
import requests

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'Research Paper Draft/manuscript/supplementary'
OUT.mkdir(exist_ok=True)
missing=pd.read_csv(ROOT/'Research Paper Draft/manuscript/audit_outputs/missing_dates.csv')
url='https://firms.modaps.eosdis.nasa.gov/api/missing_data/?action=fetch_data'
data=requests.get(url,headers={'X-Requested-With':'XMLHttpRequest'},timeout=30).json()
assert data['success']
t=pd.read_html(StringIO('<table>'+data['html']+'</table>'))[0]
official=set(t.loc[t.iloc[:,1].eq('Suomi NPP (VIIRS)'),0].dropna().astype(str))
modaps='https://modaps.modaps.eosdis.nasa.gov/services/production/outages_suomi_npp.html'
manual={
 '2023-07-26':'SNPP lock-up outage, July 26-27, 2023',
 '2024-07-24':'CDP reset anomaly, July 24-29, 2024',
 '2025-07-07':'L0 data gap, July 7-8, 2025',
}
filtered={'2019-07-26':1,'2020-07-05':3}
rows=[]
for day in missing.missing_date:
    if day in filtered:
        status='archived_detections_below_frp_1mw'; raw=filtered[day]; source='local raw FIRMS archives'; detail=f'{raw} raw detections, all FRP < 1 MW'
    elif day in official:
        status='nasa_firms_missing_data';raw=0;source='https://firms.modaps.eosdis.nasa.gov/api/missing_data/';detail='NASA FIRMS lists standard Suomi NPP (VIIRS) data missing on this date'
    elif day in manual:
        status='nasa_modaps_outage';raw=0;source=modaps;detail=manual[day]
    else:
        raise AssertionError(f'Unexplained date: {day}')
    rows.append(dict(date=day,reason_category=status,local_raw_detection_count=raw,evidence=detail,source=source))
pd.DataFrame(rows).to_csv(OUT/'missing_39_date_evidence.csv',index=False)
print(pd.DataFrame(rows).reason_category.value_counts().to_string())
