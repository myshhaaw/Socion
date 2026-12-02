"""SOCION light research dashboard. Run: streamlit run dashboard.py"""
import html
import json
from pathlib import Path
from datetime import datetime, timezone
import pandas as pd
import joblib
import streamlit as st
from fastapi.testclient import TestClient
from src.api.main import app
from src.extraction.service import extract, VERSION
from src.extraction.bridge import build_features

ROOT=Path(__file__).parent
st.set_page_config(page_title='Socion · Research workspace',layout='wide')
st.markdown('''<style>.stApp{background:#fafbf9;color:#25342f} [data-testid=stSidebar]{background:#f0f4ef} h1,h2,h3{font-family:Georgia,serif;color:#25342f} .block-container{padding-top:2rem;max-width:1180px} [data-testid=stMetric]{background:#f0f5f0;padding:16px;border-radius:8px} .stButton button{border-radius:7px} </style>''',unsafe_allow_html=True)
st.title('Socion')
st.caption('Offline research workspace · Synthetic extraction and retrospective historical analysis')
page=st.sidebar.radio('Research workspace',['Analyze report','Batch analysis','Review annotations','Historical replay','Experiments','Data & methods'])
st.sidebar.caption(f'Extraction {VERSION} · provisional rules')
model_options=['Evidence rules']+[p.stem for p in (ROOT/'artifacts/extraction').glob('*.joblib')]
selected_model=st.sidebar.selectbox('Relevance model',model_options)
def analyze(text):
    r=extract(text)
    if selected_model!='Evidence rules':
        rule_relevance=r['relevance']
        bundle=joblib.load(ROOT/'artifacts/extraction'/f'{selected_model}.joblib')
        m=bundle['model']; probabilities=m.predict_proba([text])[0]; index=int(probabilities.argmax())
        r['relevance']=str(m.classes_[index]) if probabilities[index]>=.7 else 'uncertain'
        r['confidence']=float(probabilities[index]); r['model_version']=bundle['metadata']['version']
        r['confidence_note']='Uncalibrated classifier score; spans and arguments supplied by separate evidence rules.'
        r['evidence_rule_relevance']=rule_relevance
        if r['relevance']!=rule_relevance:
            r['review_reasons'].append('Classifier and evidence rules disagree; event details come from the rules.')
        r['reported_occurrence']=r['relevance']=='event_report' and r['event_status'] in ('ongoing','historical')
    return r
st.sidebar.caption('Historical research. A report describes a claim; model output does not verify it.')

def csv_bytes(d):
    d=d.copy()
    # Prevent spreadsheet formula execution in text fields.
    for col in d.select_dtypes(include=['object','string']):
        d[col]=d[col].map(lambda x:"'"+x if isinstance(x,str) and x.startswith(('=','+','-','@')) else x)
    return d.to_csv(index=False).encode('utf-8-sig')

def highlight(text,spans):
    trigger=next((x for x in spans if x['role']=='trigger'),None)
    if not trigger: return html.escape(text)
    a,b=trigger['start'],trigger['end']
    return html.escape(text[:a])+'<mark style="background:#E1EBCB">'+html.escape(text[a:b])+'</mark>'+html.escape(text[b:])

if page=='Analyze report':
    st.subheader('Analyze text')
    st.caption('Explore candidate evidence in a single text. Review every result before drawing conclusions.')
    trigger_choice=st.selectbox('Trigger evidence source',['Evidence rules','Synthetic BERT-tiny'],help='The transformer is an experimental trigger model trained only on synthetic text.')
    argument_choice=st.selectbox('Argument evidence source',['Evidence rules','Synthetic BERT-tiny arguments'],help='Experimental model trained on generated actor, location, time and cause spans.')
    if argument_choice=='Synthetic BERT-tiny arguments':
        st.warning('Synthetic argument spans can appear in non-event text. This model does not link arguments to individual events; review all spans.')
    text=st.text_area('Public report text',height=160)
    if st.button('Extract event information',type='primary'):
        if not text.strip(): st.error('Enter a report first.')
        else:
            r=analyze(text)
            if trigger_choice=='Synthetic BERT-tiny':
                try:
                    from src.extraction.synthetic_transformer import extract_triggers
                    checkpoint=ROOT/'reports/synthetic_multiseed/seed42/model_seed42_lr5e-05.pt'
                    prediction=extract_triggers(text,checkpoint)
                    r['spans']=[s for s in r['spans'] if s['role']!='trigger']+prediction['spans']
                    r['trigger_model']=prediction['model']; r['trigger_model_synthetic_only']=True
                except Exception as exc:
                    st.error(f'Trigger model unavailable: {exc}'); st.stop()
            else: r['trigger_model']='evidence rules'
            if argument_choice=='Synthetic BERT-tiny arguments':
                try:
                    from src.extraction.synthetic_arguments import extract_arguments
                    args=extract_arguments(text,ROOT/'reports/synthetic_arguments/argument_model.pt')
                    r['spans']=[s for s in r['spans'] if s['role'] not in ('actor','location','time','cause')]+args['spans']
                    r['argument_model']='synthetic BERT-tiny'; r['argument_model_synthetic_only']=True
                except Exception as exc:
                    st.error(f'Argument model unavailable: {exc}'); st.stop()
            else: r['argument_model']='evidence rules'
            r['span_status']='unvalidated_candidate'; r['event_association']='not established'; r['human_reviewed']=False
            st.session_state['last_report']={'text':text,**r}
    if 'last_report' in st.session_state:
        r=st.session_state.last_report
        cols=st.columns(3)
        for c,k in zip(cols,['relevance','event_type','event_status']): c.metric(k.replace('_',' ').title(),r[k])
        st.markdown('#### Candidate evidence spans')
        st.caption('Unvalidated text matches, not verified event arguments. No spans are linked to individual events. Negative or ambiguous inputs may still produce candidates.')
        st.markdown(highlight(r['text'],r['spans']),unsafe_allow_html=True)
        st.dataframe(pd.DataFrame(r['spans']),hide_index=True)
        with st.expander('Rule-derived summary · requires review'):
            st.write({k:r[k] for k in ['location','event_time','actor','target','scale']})
        st.caption(r['confidence_note']); st.caption(f"Trigger source: {r.get('trigger_model','evidence rules')}; argument span source: {r.get('argument_model','evidence rules')}. Summary fields remain rule-derived. Synthetic model outputs are experimental."); st.write('Review reasons:',r['review_reasons'] or ['Routine human review pending'])
        st.download_button('Download structured result',json.dumps(r,indent=2),'socion_report.json')

elif page=='Batch analysis':
    st.subheader('Process a collection')
    st.write('Required column: text. For historical aggregation also supply published_at and state. Dates must represent publication availability, not an invented event date.')
    file=st.file_uploader('CSV, up to 5,000 rows',type='csv')
    if file:
        try:
            if file.size>10_000_000: raise ValueError('Maximum file size is 10 MB')
            d=pd.read_csv(file)
            if 'text' not in d or len(d)>5000: raise ValueError('Supply text and no more than 5,000 rows')
            output=[]
            for i,row in d.iterrows():
                if pd.isna(row.text) or not str(row.text).strip(): output.append({'row':i,'error':'Empty text'}); continue
                r=analyze(row.text); output.append({'row':i,**{k:json.dumps(v) if isinstance(v,(list,dict)) else v for k,v in r.items()}})
            results=pd.concat([d.reset_index(drop=True),pd.DataFrame(output).add_prefix('socion_')],axis=1)
            st.dataframe(results); st.download_button('Download predictions',csv_bytes(results),'socion_predictions.csv')
            if {'published_at','state'}<=set(d):
                features=build_features(d); st.write('Historical report features',features)
                st.download_button('Download text features',csv_bytes(features),'text_features.csv')
        except Exception as e: st.error(str(e))

elif page=='Review annotations':
    st.subheader('Review a report')
    text=st.text_area('Report text',value=st.session_state.get('last_report',{}).get('text',''))
    relevance=st.selectbox('Relevance',['event_report','not_event_report','uncertain'])
    status=st.selectbox('Status',['planned','ongoing','historical','unknown'])
    category=st.selectbox('Category',['protest','demonstration','strike','riot','clash','civil_disruption','other','unknown','none'])
    role=st.selectbox('Evidence role',['trigger','location','time','actor','target','scale'])
    start=st.number_input('Span start (zero-based)',min_value=0,step=1)
    end=st.number_input('Span end (exclusive)',min_value=0,step=1)
    reviewer=st.text_input('Reviewer'); notes=st.text_area('Correction rationale')
    if st.button('Add span'):
        if not 0<=start<end<=len(text): st.error('Select valid text offsets.')
        else:
            st.session_state.setdefault('review_spans',[]).append({'role':role,'start':start,'end':end,'text':text[start:end]})
    if st.button('Clear spans'): st.session_state['review_spans']=[]
    spans=st.session_state.get('review_spans',[]); st.write(spans)
    if st.button('Save review to session'):
        if not text.strip() or not reviewer.strip(): st.error('Text and reviewer are required.')
        elif any(text[s['start']:s['end']]!=s['text'] for s in spans): st.error('Text changed; clear and reselect spans.')
        else:
            st.session_state.setdefault('reviews',[]).append(dict(text=text,relevance=relevance,event_type=category,event_status=status,spans=list(spans),annotation_method='human',review_status='reviewed',annotator=reviewer,reviewer_notes=notes,reviewed_at=datetime.now(timezone.utc).isoformat(),model_version=VERSION))
            st.success('Review saved in session. Export before closing.')
    if st.session_state.get('reviews'): st.download_button('Export review history (JSONL)','\n'.join(json.dumps(r) for r in st.session_state.reviews),'reviewed_spans.jsonl')

elif page=='Historical replay':
    st.subheader('Replay the historical model')
    st.caption('Local calls use the same FastAPI application as /predict. No external service is required.')
    try:
        d=pd.read_csv(ROOT/'data/processed/forecasting_dataset.csv',parse_dates=['week'])
        state=st.selectbox('State',sorted(d.state.unique())); rows=d[d.state==state].sort_values('week')
        week=st.selectbox('Historical feature week starts',rows.week.dt.strftime('%Y-%m-%d').tolist())
        row=rows[rows.week==pd.Timestamp(week)].iloc[0]
        cutoff=pd.Timestamp(week)+pd.Timedelta(days=6)
        st.write(f'Feature cutoff: {cutoff.date()}. Target interval: {(cutoff+pd.Timedelta(days=1)).date()} to {(cutoff+pd.Timedelta(days=7)).date()}.')
        st.caption('Retrospective data replay. Event dates alone do not establish publication/revision availability at cutoff.')
        if st.button('Run historical estimate'):
            from src.forecasting.prepare_data import FEATURES
            response=TestClient(app).post('/predict',json={k:row[k] for k in FEATURES})
            if response.status_code!=200: st.error(response.json())
            else:
                st.metric('Uncalibrated model probability',response.json()['event_probability'])
                st.write({'observed_target':int(row.target),'persistence_prediction':int(row.acled_1w>0),'split':row['split']})
        st.line_chart(rows.set_index('week')[['acled_1w','gdelt_1w']])
    except Exception as e: st.error(f'Historical artifacts unavailable: {e}')

elif page=='Experiments':
    st.subheader('Experiment results')
    st.caption('Historical forecasting and synthetic extraction use different data, tasks, splits, and metrics; compare only results within the same experiment.')
    p=ROOT/'reports/research/comparison.json'
    if p.exists():
        r=json.loads(p.read_text()); table=[]
        for model,splits in r['models'].items():
            for split,m in splits.items(): table.append({'model':model,'split':split,**{k:v for k,v in m.items() if not isinstance(v,(dict,list))}})
        st.dataframe(pd.DataFrame(table),hide_index=True); st.json({k:v for k,v in r.items() if k!='models'})
        model=st.selectbox('Inspect model',list(r['models'])); st.json(r['models'][model]['test'])
        st.download_button('Download full experiment',p.read_bytes(),'comparison.json')
        failures=ROOT/'reports/research/failure_examples.csv'
        if failures.exists(): st.dataframe(pd.read_csv(failures).head(100))
    else: st.info('Run python -m src.research.evaluate to generate reproducible comparisons.')
    synthetic=ROOT/'reports/synthetic_multiseed/seed42/metrics.json'
    if synthetic.exists():
        with st.expander('Synthetic trigger benchmark · grouped validation'):
            sr=json.loads(synthetic.read_text(encoding='utf-8'))
            selected=max(sr['transformers']['5e-05'],key=lambda h:h['validation']['f1'])
            st.caption('Generator labels; validation-selected checkpoint. These results do not measure real-world performance.')
            st.json({'seed':sr['seed'],'validation_rows':sr['validation_rows'],'split_method':sr['split_method'],
                     'transformer_epoch':selected['epoch'],'transformer_validation':selected['validation'],
                     'tfidf_validation':sr['tfidf_validation']})
    argument_metrics=ROOT/'reports/synthetic_arguments/metrics.json'
    if argument_metrics.exists():
        with st.expander('Synthetic argument candidates · held-out generated templates'):
            ar=json.loads(argument_metrics.read_text(encoding='utf-8'))
            st.caption('Generated annotations, 120 test sentences; simple templates and shared vocabulary. No real-world claims or event-link evaluation.')
            st.dataframe(pd.DataFrame([{'role':role,**{k:v for k,v in metric.items() if k in ('precision','recall','f1')}} for role,metric in ar['test'].items()]),hide_index=True)
    historical=ROOT/'artifacts/forecasting/all_models_fair_comparison.json'
    if historical.exists():
        with st.expander('Historical forecasting · separate retrospective experiment'):
            hr=json.loads(historical.read_text(encoding='utf-8'))
            st.caption('Historical state-week data; 1,440 comparison rows. These results are separate from synthetic extraction.')
            st.dataframe(pd.DataFrame([{'model':name,'precision':v.get('test_precision'),'recall':v.get('test_recall'),'f1':v.get('test_f1')} for name,v in hr.items()]),hide_index=True)
    st.caption('Neural model comparisons and previous ablations are documented in docs/VALIDATION_REPORT.md. Text-feature benefit remains unmeasured until publication-dated reports are linked.')

else:
    st.subheader('Methods and research status')
    st.write('Text → evidence spans → publication-dated report features → historical state-week comparison.')
    st.write('Planned activity can be relevant while reported_occurrence is false. Ambiguous wording is queued for review. Report frequency and real-world event frequency are different quantities.')
    st.write('Span evaluation: python -m src.research.evaluate_spans reviewed_spans.jsonl. The evaluator requires explicit human-review metadata.')
    for path in ['reports/data_quality_report.md','docs/INTEGRATED_RUNBOOK.md']:
        p=ROOT/path
        if p.exists():
            with st.expander(p.name): st.markdown(p.read_text(encoding='utf-8'))
