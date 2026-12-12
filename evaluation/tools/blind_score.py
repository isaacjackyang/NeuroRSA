"""Read-only benchmark verifier and exact-match scorer; no network or model calls."""
import argparse
from collections import Counter
from hashlib import file_digest
from pathlib import Path
import json
import re

EVAL=Path(__file__).resolve().parents[1]
DATASET=EVAL.parent/'dataset'
BANK=EVAL/'blind_eval_v1'
PROFILES={128,256,512,1024,2048,3072,4096}
TASKS={'factor','multiply','complete_a','complete_b','validate'}
STATUSES={'RSA','not RSA','not_solved','unsupported','invalid_request','error'}
FIELDS='abc'
def req(condition, msg):
 if not condition:raise ValueError(msg)
def sha(path):
 with path.open('rb') as stream:return file_digest(stream,'sha256').hexdigest()
def jget(path):return json.loads(path.read_text(encoding='utf-8-sig'))
def under(root, rel):
 path=(root/rel).resolve()
 req(path.is_relative_to(root.resolve()),'path outside expected root')
 return path
def lines(path):
 with path.open(encoding='utf-8-sig') as f:
  return [json.loads(x) for x in f if x.strip()]
def getint(x):
 req(isinstance(x,str) and re.fullmatch(r'[0-9]{1,1234}',x),'expected decimal integer string')
 return int(x)
def load_profile(manifest,bits):
 expected=manifest['profiles'][str(bits)]
 req(set(expected)==TASKS,'invalid task list')
 for task,item in expected.items():
  q,k=(under(BANK,item[x]) for x in ('questions','answers'))
  req(sha(q)==item['questions_sha256'] and sha(k)==item['answers_sha256'],f'{bits}/{task}: file hash mismatch')
  qr,kr=lines(q),lines(k)
  req(len(qr)==len(kr)==item['positive']+item['negative'],f'{bits}/{task}: row count mismatch')
  counts=Counter(a['label'] for a in kr)
  req(counts=={'RSA':item['positive'],'not RSA':item['negative']},f'{bits}/{task}: labels mismatch')
  for question,key in zip(qr,kr,strict=True):
   req(set(question)=={'id','modulus_bits','task','input'} and set(question['input'])==set(FIELDS)
       and question['task']==task and question['modulus_bits']==bits
       and question['id']==key['id'],f'{bits}/{task}: schema/token leakage')
   yield question,key
def verify(manifest, check_dataset):
 ids=set()
 num=0
 req({int(i) for i in manifest['profiles']}==PROFILES,'wrong profiles')
 for bits in sorted(PROFILES):
  subset=list(load_profile(manifest,bits))
  for q,k in subset:
   req(q['id'] not in ids,'duplicate question ID')
   ids.add(q['id']);num+=1
 if check_dataset:
  for relative,e in manifest['compared_files'].items():
   req(sha(under(DATASET,relative))==e['sha256'],'dataset changed vs baseline: '+relative)
  current={p.relative_to(DATASET).as_posix() for p in DATASET.rglob('*') if p.is_file()
           and p.suffix.lower() in {'.jsonl','.ndjson','.zip','.csv'}}
  req(current==set(manifest['compared_files']),'dataset file list changed; recheck benchmark overlap')
 return {'profiles':len(PROFILES),'blind_questions':num,
         'compared_dataset_hashes_checked':len(manifest['compared_files']) if check_dataset else 0}
def exact(q,k,pred):
 if pred['status']!=k['label']: return False
 if k['label']!='RSA':return True
 inp=q['input'];target=k['target']
 # For factor both A/B are missing and either factor order is accepted.
 try:
  if q['task']=='factor':
   return sorted(getint(pred.get(x)) for x in 'ab')==sorted(getint(target[x]) for x in 'ab')
  return all(getint(pred.get(x))==getint(target[x]) for x in FIELDS if inp[x] is None)
 except ValueError:return False
def score(rows,predictions):
 expected={q['id'] for q,k in rows}
 ps={}
 for row in predictions:
  i=row.get('id'); req(isinstance(i,str) and i in expected and i not in ps,'unknown or repeated prediction ID')
  req(row.get('status') in STATUSES,'unknown prediction status')
  ps[i]=row
 stats={}
 for q,k in rows:
  i=q['id'];t=q['task'];g=stats.setdefault(t,Counter())
  g['total']+=1
  g['positive' if k['label']=='RSA' else 'negative']+=1
  if i not in ps:g['missing']+=1;continue
  p=ps[i]
  if p['status'] not in ('RSA','not RSA'):g[p['status']]+=1
  g['label_correct']+=int(p['status']==k['label'])
  ok=exact(q,k,p)
  g['exact_correct']+=int(ok)
  g['exact_positive' if k['label']=='RSA' else 'exact_negative']+=int(ok)
 return {t:dict(v)|{'exact_rate':v['exact_correct']/v['total']} for t,v in stats.items()}
def main():
 ap=argparse.ArgumentParser(description=__doc__)
 sub=ap.add_subparsers(dest='action',required=True)
 v=sub.add_parser('verify');v.add_argument('--check-dataset',action='store_true')
 s=sub.add_parser('score');s.add_argument('--bits',type=int,choices=sorted(PROFILES),required=True)
 s.add_argument('--predictions',type=Path,required=True)
 s.add_argument('--save-as',help='New .json filename under evaluation/results; no overwrite')
 a=ap.parse_args()
 m=jget(BANK/'manifest.json')
 if a.action=='verify':print(json.dumps(verify(m,a.check_dataset),indent=2));return
 result=score(list(load_profile(m,a.bits)),lines(a.predictions))
 rendered=json.dumps({'profile_bits':a.bits,'tasks':result},indent=2)
 print(rendered)
 if a.save_as:
  req(re.fullmatch(r'[A-Za-z0-9_-]+\.json',a.save_as),'invalid result filename')
  root=under(EVAL,'results');root.mkdir(exist_ok=True)
  with under(root,a.save_as).open('x',encoding='utf8') as out:out.write(rendered+'\n')
if __name__=='__main__':main()
