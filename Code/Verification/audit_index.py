import zipfile,gzip,json,hashlib,struct,collections,csv,io
import numpy as np
from pathlib import Path
base=Path(__file__).resolve().parents[2]; p=base/'Dataset/03_retrieval/helaws_stage08_retrieval_artifacts.zip'; out=base/'Results/04_Verification/index'; out.mkdir(parents=True,exist_ok=True)
sha=lambda s:hashlib.sha256(s.encode()).hexdigest()
with zipfile.ZipFile(p) as z, zipfile.ZipFile(base/'Results/03_Retrieval/helaws_stage08_review.zip') as rev:
 assert z.testzip() is None
 m=json.loads(z.read('manifest.json')); assert m==json.loads(rev.read('manifest.json'))
 def read(n):
  with gzip.GzipFile(fileobj=z.open(n)) as f: return [json.loads(l) for l in f]
 s=read('snapshot_sections.jsonl.gz'); c=read('index_mapping.jsonl.gz'); by={r['candidate_id']:r for r in s}
 assert len(s)==len(by)==m['sections']; assert len(c)==m['chunks']==len({r['chunk_id'] for r in c})
 fp=sha(json.dumps(s,ensure_ascii=False,sort_keys=True,separators=(',',':'))); assert fp==m['corpus_fingerprint']
 assert all(sha(r['normalized_text'])==r['cleaned_sha256'] for r in s)
 groups=collections.defaultdict(list)
 fields=['law_id','official_identifier','language','title','section','dataset_date','source_url','dataset_revision','parent_sha256','document_version_date','document_date_label','date_metadata_check','source_url_date','document_coverage','snapshot_text_check','legal_currentness','official_comparison_url','current_law_eligible','usage','footer_removal_count']
 for i,r in enumerate(c):
  q=by[r['section_id']]; a,b=r['section_char_start'],r['section_char_end']; assert r['faiss_id']==i and 0<=a<b<=len(q['normalized_text']); assert q['normalized_text'][a:b]==r['text']; assert r['section_text_sha256']==q['cleaned_sha256']; assert all(r[k]==q[k] for k in fields); assert r['heading']==q['toc_heading']; assert 0<r['input_tokens']<=m['token_budget']; groups[r['section_id']].append((a,b));
 assert set(groups)==set(by)
 for k,g in groups.items():
  end=0
  for a,b in sorted(g): assert a<=end; end=max(end,b)
  assert end==len(by[k]['normalized_text'])
 assert max(r['input_tokens'] for r in c)==m['max_input_tokens']; assert sum(len(g)>1 for g in groups.values())==m['sections_split']
 lookup={r['chunk_id']:r for r in c}; reviews=list(csv.DictReader(io.StringIO(rev.read('development_retrieval_results.csv').decode())))
 for r in reviews:
  q=lookup[r['chunk_id']]; assert all(r[k]==str(q[k]) for k in ['text','source_url','dataset_date','language','section','heading','legal_currentness','document_coverage','snapshot_text_check','date_metadata_check','source_url_date']); assert r['act']==q['official_identifier']
 raw=z.read('snapshot_research.index'); tag,d,n,_,_,trained,metric,nfloats=struct.unpack_from('<4siqqq?iQ',raw)
 assert tag==b'IxFI' and d==1024 and n==len(c) and trained and metric==0 and nfloats==d*n and len(raw)==45+4*nfloats
 v=np.frombuffer(raw,dtype='<f4',offset=45).reshape(n,d); assert np.isfinite(v).all(); norms=np.linalg.norm(v,axis=1); assert np.allclose(norms,1,atol=1e-4)
 # Self-query exact inner product using stored vectors; not natural-language retrieval.
 ids=np.linspace(0,n-1,100,dtype=int); scores=v[ids]@v.T; maxima=scores.max(axis=1); self_scores=scores[np.arange(len(ids)),ids]; assert np.allclose(self_scores,maxima,atol=1e-5)
 report={'zip_crc':'PASS','manifest_matches_review':True,'sections':len(s),'section_hashes_passed':len(s),'corpus_fingerprint':fp,'chunks':len(c),'mapping_text_metadata_passed':len(c),'section_character_coverage_passed':len(groups),'split_sections':sum(len(g)>1 for g in groups.values()),'review_rows_matched':len(reviews),'index_type_header':tag.decode(),'vector_count':n,'dimensions':d,'finite_vectors':n,'norm_min':float(norms.min()),'norm_max':float(norms.max()),'self_search_top_score_ties_allowed':int(np.isclose(self_scores,maxima,atol=1e-5).sum()),'self_search_count':len(ids),'self_search_exact_argmax_count':int((scores.argmax(axis=1)==ids).sum()),'current_law_eligible':sum(r['current_law_eligible'] for r in s),'limitations':'Raw FAISS flat-index format inspected via NumPy; FAISS library and BGE-M3 model not available locally. Text-to-vector semantic alignment and natural-language ranking not independently rerun.'}
 print(json.dumps(report,indent=2));(out/'artifact_audit.json').write_text(json.dumps(report,indent=2))
