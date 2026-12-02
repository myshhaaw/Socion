"""Extract reports into historical state-week features; never infer missing coverage."""
import argparse
import json
from pathlib import Path
import pandas as pd
from src.extraction.service import extract

TEXT_FEATURES = ['text_reports','text_occurrences','text_planned','text_uncertain','text_clashes']

def build_features(reports):
    required={'text','published_at','state'}
    if not required <= set(reports): raise ValueError(f'Required columns: {sorted(required)}')
    d=reports.copy()
    if d.text.isna().any(): raise ValueError('Missing text')
    d['published_at']=pd.to_datetime(d.published_at,errors='raise',utc=True).dt.tz_localize(None)
    if d.published_at.isna().any(): raise ValueError('Publication timestamps cannot be empty')
    d['state']=d.state.astype(str).str.strip().str.lower()
    if d.state.isin(['','nan','unknown']).any(): raise ValueError('Provide a broad state explicitly; do not guess unknown locations')
    results=d.text.map(extract)
    d['hash']=results.map(lambda r:r['record_hash'])
    # Count distinct reports, not distinct real-world events.
    # Select the earliest publication irrespective of input order: a later duplicate
    # must never suppress a report that was available in an earlier week.
    d=d.sort_values('published_at', kind='stable').drop_duplicates(['state','hash'])
    results=d.text.map(extract)
    d['week']=d.published_at.dt.normalize()-pd.to_timedelta((d.published_at.dt.weekday-5)%7,unit='D')
    d['text_reports']=results.map(lambda r:int(r['relevance']=='event_report'))
    d['text_occurrences']=results.map(lambda r:int(r['reported_occurrence']))
    d['text_planned']=results.map(lambda r:int(r['relevance']=='event_report' and r['event_status']=='planned'))
    d['text_uncertain']=results.map(lambda r:int(r['relevance']=='uncertain'))
    d['text_clashes']=results.map(lambda r:int(r['event_type'] in ('clash','riot') and r['relevance']=='event_report'))
    out=d.groupby(['state','week'],as_index=False)[TEXT_FEATURES].sum()
    out['source_report_count']=d.groupby(['state','week']).size().to_numpy()
    return out

def attach_features(base,text):
    b=base.copy(); b['week']=pd.to_datetime(b.week); b['state']=b.state.str.lower().str.strip()
    return b.merge(text,on=['state','week'],how='inner',validate='one_to_one')

def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('reports_csv'); p.add_argument('--base',default='data/processed/forecasting_dataset.csv'); p.add_argument('--out',default='reports/integrated'); a=p.parse_args()
    out=Path(a.out); out.mkdir(parents=True,exist_ok=True)
    features=build_features(pd.read_csv(a.reports_csv)); features.to_csv(out/'text_features.csv',index=False)
    merged=attach_features(pd.read_csv(a.base),features); merged.to_csv(out/'linked_dataset.csv',index=False)
    (out/'coverage.json').write_text(json.dumps({'report_input':a.reports_csv,'covered_state_weeks':len(features),'matched_rows':len(merged),'counts':'distinct reports, not verified events','cutoff':'end of Saturday-Friday feature week','missing_coverage':'excluded, not zero-filled','evaluation':'Run python -m src.research.evaluate --data reports/integrated/linked_dataset.csv for same-row aggregate/text/combined comparison'},indent=2))
    print(f'{len(features)} state-weeks; {len(merged)} historical matches')
if __name__=='__main__': main()
