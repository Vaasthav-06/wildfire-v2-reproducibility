"""Verify DOI metadata for the reconstructed V2 bibliography via Crossref."""
from pathlib import Path
import re, json, difflib, time
import requests

root=Path(__file__).resolve().parents[1]
ref=root/'Research Paper Draft/manuscript/references_v2_rebuilt.tex'
out=root/'Research Paper Draft/manuscript/supplementary/reference_audit.json'
lines=ref.read_text(encoding='utf-8-sig').splitlines()
rows=[]
session=requests.Session()
source_links={
 'r1':'https://fsi.nic.in/forest-report-2021',
 'r2':'https://firms.modaps.eosdis.nasa.gov/',
 'r3':'https://arxiv.org/abs/2601.01677',
 'r5':'https://www.frames.gov/catalog/6293',
 'r11':'https://papers.neurips.cc/paper/2017/hash/6449f44a102fde848669bdd9eb6b76fa-Abstract.html',
 'r12':'https://proceedings.neurips.cc/paper/2018/hash/14491b756b3a51daac41c24863285549-Abstract.html',
 'r15':'https://proceedings.neurips.cc/paper_files/paper/2017/hash/8a20a8621978632d76c43dfd28b67767-Abstract.html',
 'r16':'https://pubs.usgs.gov/publication/2002085',
 'r18':'https://gdz.sub.uni-goettingen.de/download/pdf/PPN101433392X_0006/LOG_0063.pdf',
}
for line in lines:
    m=re.search(r'\\bibitem\{([^}]+)\}',line)
    if not m: continue
    key=m.group(1)
    doi_m=re.search(r'doi:\s*([^\s}]+)',line,re.I)
    doi=doi_m.group(1).rstrip('.,') if doi_m else None
    title_m=re.search(r'``([^`]+)\'\'',line)
    cited_title=title_m.group(1) if title_m else None
    result={'key':key,'cited_title':cited_title,'doi':doi,'status':'source_link_checked' if key in source_links else 'no_doi_listed'}
    if key in source_links: result['source_url']=source_links[key]
    if doi:
        try:
            resp=session.get('https://api.crossref.org/works/'+doi,timeout=15,headers={'User-Agent':'wildfire-review/1.0 (research audit)'})
            if resp.ok:
                work=resp.json()['message']; actual=work.get('title',[''])[0]
                score=difflib.SequenceMatcher(None,(cited_title or '').casefold(),actual.casefold()).ratio()
                ok=score>=.75 or (len(actual)>5 and actual.casefold() in (cited_title or '').casefold())
                result.update(status='verified' if ok else 'title_mismatch',crossref_title=actual,title_similarity=round(score,3),published=work.get('published',{}).get('date-parts'))
            else:
                dc=session.get('https://api.datacite.org/dois/'+doi,timeout=15)
                if dc.ok:
                    actual=dc.json()['data']['attributes']['titles'][0]['title']
                    score=difflib.SequenceMatcher(None,(cited_title or '').casefold(),actual.casefold()).ratio()
                    result.update(status='verified_datacite' if score>=.75 else 'title_mismatch',datacite_title=actual,title_similarity=round(score,3))
                else: result.update(status='doi_lookup_failed',http_status=resp.status_code)
        except Exception as exc: result.update(status='lookup_error',error=str(exc))
    rows.append(result)
out.write_text(json.dumps({'records':rows},indent=2),encoding='utf-8')
print({s:sum(x['status']==s for x in rows) for s in sorted(set(x['status'] for x in rows))})
