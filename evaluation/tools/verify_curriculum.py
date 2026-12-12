"""Verify curriculum, fixed gate blocks and independent blind banks without running a model."""
import argparse
import json
import stat
from pathlib import Path

import blind_score as core

EVAL=Path(__file__).resolve().parents[1]
DATASET=EVAL.parent/'dataset'
GATE=EVAL/'gate_pool_v1'
BLIND16=EVAL/'blind_eval_16_v1'
WIDTHS={16,128,256,512,1024,2048,3072,4096}

def locked(path,expected=None):
    core.req(path.is_file(),f'missing file: {path.name}')
    if expected is not None:
        core.req(core.sha(path)==expected,f'hash mismatch: {path.name}')
    attrs=getattr(path.stat(),'st_file_attributes',None)
    if attrs is not None:
        core.req(attrs&stat.FILE_ATTRIBUTE_READONLY,f'not read-only: {path.name}')
    return path

def read_pack(folder,entry,bits):
    files={k:locked(core.under(folder,entry[k]),entry[k+'_sha256']) for k in ('questions','answers')}
    q,k=(core.lines(files[x]) for x in ('questions','answers'))
    core.req(len(q)==len(k)==entry['rows'],'row mismatch')
    rows=[]
    for question,key in zip(q,k,strict=True):
        core.req(set(question)=={'id','modulus_bits','task','input'},'unexpected question fields')
        core.req(question['modulus_bits']==bits and question['task']=='factor','wrong profile/task')
        core.req(question['id']==key['id'],'mismatched ID')
        x=question['input']
        core.req(set(x)==set('abc') and x['a'] is None and x['b'] is None,'visible answer in question')
        n=core.getint(x['c'])
        core.req(n.bit_length()<=bits and (bits==16 or n.bit_length()==bits),'wrong modulus width')
        if key['label']=='RSA':
            a,b,c=(core.getint(key['target'][v]) for v in 'abc')
            core.req(1<a<b and a*b==c==n and a.bit_length()<=bits//2 and b.bit_length()<=bits//2,'wrong relation')
        else:
            core.req(key['label']=='not RSA' and key['target'] is None,'invalid label')
            ev=key['negative_evidence']
            if key['negative_reason']=='square_modulus':
                u=core.getint(ev['square_root']);core.req(u>1 and u*u==n,'invalid square proof')
            else:
                a,b,c=map(core.getint,ev['multiplicands'])
                core.req(min(a,b,c)>1 and a*b*c==n,'invalid composite proof')
        rows.append((question,key))
    return rows

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--through',choices=list('ABCDE'),default='E')
    a=p.parse_args()
    curr=core.jget(locked(DATASET/'CURRICULUM_DATASET.json'))
    core.req(set(curr['curriculum_bits'])==WIDTHS,'curriculum profiles missing')
    locked(DATASET/'TRAINING_INDEX.json',curr['train_only_index_sha256'])
    toy=curr['toy16_frozen_train']
    arr=core.lines(locked(core.under(DATASET,toy['file']),toy['sha256']))
    seen_train16={int(row['target'][k]) for row in arr if row['target'] for k in 'ab'}
    for x in curr['full_training_source_profiles'].values():
        locked(core.under(DATASET,x['path']),x['sha256'])
    gate=core.jget(locked(GATE/'manifest.json'))
    blind16=core.jget(locked(BLIND16/'manifest.json'))
    rows16=read_pack(BLIND16,blind16['files'],16)
    core.req(sum(k['label']=='RSA' for q,k in rows16)==16 and len(rows16)==32,'16-bit blind size')
    blind16_factors={int(k['target'][f]) for q,k in rows16 if k['target'] for f in 'ab'}
    core.req(not(blind16_factors&seen_train16),'16-bit blind overlaps training factors')
    moduli={int(q['input']['c']) for q,k in rows16}
    ids={q['id'] for q,k in rows16}
    for bits in sorted(WIDTHS):
        for s in 'ABCDE':
            rows=read_pack(GATE,gate['profiles'][str(bits)][s],bits)
            core.req(len(rows)==3 and all(k['label']=='RSA' for q,k in rows),'wrong gate block')
            for q,k in rows:
                n=int(q['input']['c'])
                core.req(n not in moduli and q['id'] not in ids,'repeated gate question')
                moduli.add(n);ids.add(q['id'])
                if bits==16:
                    core.req(not({int(k['target'][f]) for f in 'ab'}&(seen_train16|blind16_factors)),'16-bit gate factor overlap')
    original=core.verify(core.jget(core.BANK/'manifest.json'),True)
    group_count=ord(a.through)-ord('A')+1
    print(json.dumps({'verified_profiles':sorted(WIDTHS),'prepared_gate_questions':120,
        'selected_blocks':list('ABCDE')[:group_count],'required_per_width':group_count*3,
        'required_total':group_count*24,'independent_blind_questions':original['blind_questions']+len(rows16),
        'original_dataset_hashes':original['compared_dataset_hashes_checked']},indent=2))
if __name__=='__main__':main()
