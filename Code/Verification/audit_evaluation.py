from pathlib import Path
import zipfile, gzip, json, hashlib, re, base64, io
import pandas as pd, numpy as np
ROOT=Path(__file__).resolve().parents[2]; OUT=ROOT/'Results/04_Verification/evaluation'; OUT.mkdir(parents=True,exist_ok=True)
z=zipfile.ZipFile(ROOT/'Results/03_Retrieval/helaws_stage09_results.zip'); a=zipfile.ZipFile(ROOT/'Dataset/03_retrieval/helaws_stage08_retrieval_artifacts.zip')
assert z.testzip() is None and a.testzip() is None
rd=lambda n:pd.read_csv(z.open(n),keep_default_na=False,dtype=str)
q=rd('test_questions_ai_reviewed.csv'); r=rd('retrieval_results.csv'); sc=rd('query_scores.csv'); e=rd('reference_evidence.csv'); met=pd.read_csv(z.open('retrieval_metrics.csv'))
m=json.loads(z.read('run_manifest.json')); assert m['artifact_manifest']==json.loads(a.read('manifest.json')); assert m['test_csv_sha256']==hashlib.sha256(z.read('test_questions_ai_reviewed.csv')).hexdigest()
qfinal=pd.read_csv(ROOT/'Dataset/04_evaluation/test_questions.csv',keep_default_na=False,dtype=str)
cols=['question_id','pair_id','language','question_type','question','reference_answer','answerable','reference_act','reference_sections','document_version','target_section_ids','reason_unanswerable']
assert q[cols].equals(qfinal[cols]); assert q.question_id.is_unique and len(q)==100
mapping={d['chunk_id']:d for l in gzip.decompress(a.read('index_mapping.jsonl.gz')).splitlines() if (d:=json.loads(l))}; sections={d['candidate_id']:d for l in gzip.decompress(a.read('snapshot_sections.jsonl.gz')).splitlines() if (d:=json.loads(l))}
assert len(mapping)==23022 and len(sections)==22846
assert len(r)==1000 and set(r.question_id)==set(q.question_id)
fields=['section_id','chunk_id','official_identifier','section','language','heading','title','dataset_date','source_url','source_url_date','date_metadata_check','document_coverage','text']
for x in r.to_dict('records'):
 d=mapping[x['chunk_id']]; assert all(x[k]==str(d[k]) for k in fields),x['chunk_id']
ctx=[json.loads(l) for l in z.read('shared_llm_context_top5.jsonl').splitlines()]; assert len(ctx)==100
qd=q.set_index('question_id').to_dict('index'); sd=sc.set_index('question_id').to_dict('index'); rg={k:v.sort_values('rank',key=lambda x:x.astype(int)) for k,v in r.groupby('question_id')}
for c in ctx:
 id=c['question_id']; assert c['question']==qd[id]['question'] and c['language']==qd[id]['language']; assert set(c)=={'question_id','question','language','scope','retrieved_context'}
 assert len(c['retrieved_context'])==5
 for x,y in zip(c['retrieved_context'],rg[id].head(5).to_dict('records')):
  assert set(x)==set(fields+['rank','score']); assert all(str(x[k])==y[k] for k in fields+['rank']); assert np.isclose(x['score'],float(y['score']))
for x in e.to_dict('records'):
 d=sections[x['section_id']]; assert x['section_id'] in json.loads(qd[x['question_id']]['target_section_ids']); assert x['reference_text']==d['normalized_text']; assert hashlib.sha256(x['reference_text'].encode()).hexdigest()==x['text_sha256']; assert hashlib.sha256(x['original_source_span'].encode()).hexdigest()==x['source_span_sha256']; assert x['document_version']==d['dataset_date']
rows=[]; errors=[]
for id,x in qd.items():
 g=set(json.loads(x['target_section_ids'])); arows=rg[id]; ids=arows.section_id.tolist(); assert len(ids)==len(set(ids))==10 and arows['rank'].astype(int).tolist()==list(range(1,11)); assert arows.language.eq(x['language']).all(); assert np.all(np.diff(arows.score.astype(float))<=1e-12)
 if not g:
  assert x['answerable']=='NO'; assert arows.gold_match.eq('').all(); continue
 assert x['answerable']=='YES'; assert all(float(y)==int(s in g) for s,y in zip(ids,arows.gold_match)); assert set(e.loc[e.question_id==id,'section_id'])==g
 out={'question_id':id,'language':x['language'],'question_type':x['question_type']}; ranks=[i for i,s in enumerate(ids,1) if s in g]; fr=int(float(sd[id]['first_gold_rank'])); assert (fr==min(ranks) if ranks else fr>10); out['reciprocal_rank']=1/fr; out['mrr_at_10']=1/min(ranks) if ranks else 0
 for k in [1,3,5,10]:
  n=len(set(ids[:k])&g); out.update({f'hit_at_{k}':int(n>0),f'recall_at_{k}':n/len(g),f'precision_at_{k}':n/k,f'all_gold_at_{k}':int(n==len(g))})
 for k,v in out.items():
  if k not in ['question_id','language','question_type','mrr_at_10']: assert np.isclose(v,float(sd[id][k])),(id,k,v,sd[id][k])
 rows.append(out)
 if not out['all_gold_at_5']:
  errors.append({'question_id':id,'language':x['language'],'type':x['question_type'],'question':x['question'],'expected_act':x['reference_act'],'expected_sections':x['reference_sections'],'top1_act':arows.iloc[0].official_identifier,'top1_section':arows.iloc[0].section,'first_gold_rank_reported':fr,'gold_count':len(g),'gold_in_top5':len(set(ids[:5])&g),'gold_in_top10':len(set(ids)&g),'error_category':'no_gold_top5' if not out['hit_at_5'] else 'partial_gold_top5'})
df=pd.DataFrame(rows); summary=[]
for name,part in [('all_answerable',df),*[(f'language:{k}',v) for k,v in df.groupby('language')],*[(f'type:{k}',v) for k,v in df.groupby('question_type')]]:
 vals=part.select_dtypes('number').mean().to_dict(); expected=met.set_index('group').loc[name]; assert all(np.isclose(v,expected[k]) for k,v in vals.items() if k!='mrr_at_10'); summary.append({'group':name,'n':len(part),**vals})
pd.DataFrame(summary).to_csv(OUT/'recomputed_metrics.csv',index=False);pd.DataFrame(errors).to_csv(OUT/'error_analysis_top5.csv',index=False);df.to_csv(OUT/'recomputed_query_metrics.csv',index=False)
# Check the 20 explicitly designated absence conditions against the frozen corpus.
for row in q.to_dict('records'):
 if row['answerable']=='YES': continue
 a=row['reference_act']; reason=row['reason_unanswerable']
 if reason=='ACT_ABSENT': assert not any(x['official_identifier']==a for x in sections.values())
 elif reason=='SECTION_ABSENT': assert not any(x['official_identifier']==a and x['section']==row['reference_sections'] for x in sections.values())
 elif reason=='REQUESTED_EDITION_ABSENT': assert not any(x['official_identifier']==a and x['dataset_date']==row['document_version'] for x in sections.values())
 else: raise ValueError(reason)
print('Explicit absence checks passed:', (q.answerable=='NO').sum())
print('AUDIT PASS',len(r),len(ctx),len(e),len(df)); print(pd.DataFrame(summary).to_string(index=False));print('errors',len(errors));print('latency',sc[['encode_ms','faiss_search_ms','filter_ms']].astype(float).sum(axis=1).agg(['mean','median']));print('run vs custom content equal; old review metadata retained in source archive')
