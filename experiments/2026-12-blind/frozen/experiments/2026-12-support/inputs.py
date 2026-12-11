"""Create separate predictions and evaluation labels. Never opens official test splits.

See README.md for acquisition and independent manifest verification.
"""
import argparse,csv,hashlib,itertools,json,math,re,urllib.request
from decimal import Decimal,ROUND_HALF_UP
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np,sklearn
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits

L=('BEFORE','AFTER','EQUAL','VAGUE'); INV={'BEFORE':'AFTER','AFTER':'BEFORE','EQUAL':'EQUAL','VAGUE':'VAGUE'}
OM=('AlonEirew/event-relation-resources','e4ea4055fbfeae79ac570252a18f198acaf2da5a'); NR=('qiangning/NeuralTemporalRelation-EMNLP19','f3015d5588b74341d98668d5a04897bea467c2ea')
SCORES='output/proposed_elmo_lr0.001_seed102.tcr.output'; GOLD='data/tcr-temprel.xml'
CUES=set('before after following since earlier later during while when then now previously already until as meanwhile first next once simultaneously subsequently finally prior soon last began ended started'.split())

def files():
    return [(OM,'tre_datasets/OmniTemp/'+s,'omni/'+s) for s in ['README.md','LICENSE.txt']+['train/%d_final.json'%i for i in range(11,31)]]+[(NR,s,'ning/'+s) for s in [SCORES,GOLD,'README.md','exp_myLSTM.py','TemporalDataSet.py','reproduce_proposed_elmo_eval.sh']]

def dump(p,v):p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(v,sort_keys=True,indent=2,ensure_ascii=False,allow_nan=False)+'\n')

def records(raw,fetch):
    out=[]
    for (repo,revision),src,dst in files():
        p=raw/dst
        if fetch and not p.is_file():
            p.parent.mkdir(parents=True,exist_ok=True)
            p.write_bytes(urllib.request.urlopen(f'https://raw.githubusercontent.com/{repo}/{revision}/{src}',timeout=30).read())
        data=p.read_bytes();out.append(dict(repo=repo,revision=revision,path=src,local_alias=dst,bytes=len(data),sha256=hashlib.sha256(data).hexdigest(),git_blob=hashlib.sha1(b'blob '+str(len(data)).encode()+b'\0'+data).hexdigest()))
    return out

def wt(p):return int((1000*Decimal(str(p))).quantize(Decimal(1),rounding=ROUND_HALF_UP))

def omni_features(tokens,x,y):
    # Only token sequence, span indices and surface strings enter here.
    a,b=x; c,d=y; left=' '.join(tokens[a:b+1]);right=' '.join(tokens[c:d+1]); middle=tokens[b+1:c]
    f={'bias':1.,'left_word':left,'right_word':right,'left_head':tokens[b], 'right_head':tokens[d],
       'same_surface':int(left==right),'log_distance':math.log1p(max(0,c-b)),
       'left_pos':a/len(tokens),'right_pos':c/len(tokens),'local_gap':str(min(10,max(0,c-b))),'periods':str(min(3,sum(t in {'.','!','?'} for t in middle)))}
    for a0,b0,pr in [(a,b,'l'),(c,d,'r')]:
        for j,z in [(-2,a0-2),(-1,a0-1),(1,b0+1),(2,b0+2)]:f[pr+str(j)]=tokens[z] if 0<=z<len(tokens) else '<bound>'
    for cue in set(middle)&CUES:f['between:'+cue]=1
    return f

def omni(raw):
    docs={};grams={}
    for i in range(11,31):
        x=json.loads((raw/'omni/train'/f'{i}_final.json').read_text());t=[str(z).casefold() for z in x['tokens']]
        spans={str(m['m_id']):(min(m['tokens_ids']),max(m['tokens_ids'])) for m in x['allMentions']}
        assert len(spans)==len(x['allMentions']) and len(set(spans.values()))==len(spans)
        assert all(0<=a<=b<len(t) for a,b in spans.values())
        ids=sorted(spans,key=lambda z:spans[z]);pairs=list(itertools.combinations(ids,2));gold={}
        for r in x['allPairs']:
            a,b,y=str(r['_firstId']),str(r['_secondId']),r['_relation'].upper()
            if spans[a]>spans[b]:a,b,y=b,a,INV[y]
            assert y in L and (a,b) not in gold;gold[a,b]=y
        assert set(gold)==set(pairs)
        docs[i]=(ids,pairs,[omni_features(t,spans[a],spans[b]) for a,b in pairs],[gold[k] for k in pairs]);grams[i]=set(zip(*(t[j:] for j in range(5))))
    overlaps=[(len(grams[i]&grams[j])/len(grams[i]|grams[j]),i,j) for i,j in itertools.combinations(docs,2)]
    assert max(overlaps)[0]<1.,'duplicate training texts'
    predictions={}; truth={};folds=[]
    for k in range(5):
        train=[i for i in docs if i%5!=k];evals=[i for i in docs if i%5==k];assert len(train)==16 and len(evals)==4 and not set(train)&set(evals)
        vec=DictVectorizer();X=vec.fit_transform([f for i in train for f in docs[i][2]]);Y=[y for i in train for y in docs[i][3]]
        with threadpool_limits(1):
            model=LogisticRegression(C=1.,solver='lbfgs',max_iter=1000,tol=1e-6).fit(X,Y)
            assert max(model.n_iter_)<1000
            ix=[list(model.classes_).index(y) for y in L]
            for i in evals:
                ids,keys,fs,ys=docs[i];pr=model.predict_proba(vec.transform(fs))[:,ix];name=f'omni-{i}';rows=[]
                for (a,b),ps in zip(keys,pr):
                    j=int(np.argmax(ps));rows.append([a,b,L[j],wt(float(ps[j])),list(map(float,ps))])
                predictions[name]={'events':ids,'rows':rows};truth[name]=[[a,b,y] for (a,b),y in zip(keys,ys)]
        folds.append({'fit':train,'predict':evals})
    return predictions,truth,{'folds':folds,'max_token_fivegram_jaccard_within_corpus':max(overlaps),'source':'out-of-fold logistic; supplied mentions; no original relation/coreference/annotation index features'}

def tcr(raw):
    # Score file alone constructs predictions. XML loaded separately afterward.
    pred={}; gold={};keys=set()
    with (raw/'ning'/SCORES).open() as f:
        for row in csv.reader(f):
            doc,a,b,ix,*fields=row;assert len(fields)==4 and a!=b and a and b;ix=int(ix);ps=[float(s) for s in fields];assert 0<=ix<4 and all(0<=p<=1 for p in ps) and abs(sum(ps)-1)<3e-6 and ps[ix]>=max(ps)-1.1e-6
            key=(doc,*sorted((a,b)));assert key not in keys;keys.add(key)
            pred.setdefault('tcr-'+doc,[]).append([a,b,L[ix],wt(fields[ix]),ps])
    pred={k:{'events':sorted({z for r in rows for z in r[:2]}),'rows':sorted(rows,key=lambda r:(r[0],r[1]))} for k,rows in pred.items()}
    for el in ET.parse(raw/'ning'/GOLD).getroot():
        x=el.attrib; assert x['LABEL'] in L
        gold.setdefault('tcr-'+x['DOCID'],[]).append([x['SOURCE'],x['TARGET'],x['LABEL']])
    for d in gold:
        assert len({tuple(r[:2]) for r in gold[d]})==len(gold[d]);assert {tuple(r[:2]) for r in gold[d]}=={tuple(r[:2]) for r in pred[d]['rows']}
    assert set(gold)==set(pred)
    return pred,gold

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--raw',type=Path,required=True);p.add_argument('--scratch',type=Path,required=True);p.add_argument('--fetch',action='store_true');p.add_argument('--manifest',type=Path,required=True);p.add_argument('--expected',type=Path,help='check source and generated data hashes against a previous manifest');a=p.parse_args()
    expected=json.loads(a.expected.read_text()) if a.expected else None
    sources=records(a.raw,a.fetch)
    if expected and sources!=expected['inputs']:raise ValueError('upstream file/hash mismatch')
    op,og,audit=omni(a.raw);tp,tg=tcr(a.raw);pred=op|tp;gold=og|tg
    dump(a.scratch/'predictions.json',pred);dump(a.scratch/'evaluation_only.json',gold)
    out=dict(inputs=sources,labels_in_score_order=L,versions=dict(numpy=np.__version__,sklearn=sklearn.__version__),omni=audit,prediction_manifest_sha256=hashlib.sha256((a.scratch/'predictions.json').read_bytes()).hexdigest(),gold_manifest_sha256=hashlib.sha256((a.scratch/'evaluation_only.json').read_bytes()).hexdigest(),candidate_counts={'OmniTemp train OOF':sum(len(d['rows']) for d in op.values()),'TCR published scores':sum(len(d['rows']) for d in tp.values())})
    # Kernel-robust fingerprints: winning labels never changed across the OpenBLAS kernels tested,
    # whereas integer weights can move by one unit. Check labels strictly, weights and raw scores as warnings.
    canon=lambda k:json.dumps([[d,*r[:2],r[k]] for d in sorted(pred) for r in pred[d]['rows']],separators=(',',':')).encode()
    out['prediction_labels_sha256']=hashlib.sha256(canon(2)).hexdigest();out['prediction_weights_sha256']=hashlib.sha256(canon(3)).hexdigest()
    if expected:
        import sys
        for field in ('gold_manifest_sha256','prediction_labels_sha256'):
            if field in expected and out[field]!=expected[field]:raise ValueError('generated '+field+' differs: the frozen inputs were NOT reproduced; investigate before interpreting results')
        for field in ('prediction_weights_sha256','prediction_manifest_sha256'):
            if field in expected and out[field]!=expected[field]:
                if 'prediction_labels_sha256' not in expected:raise ValueError('generated '+field+' differs; check package versions/numerical environment. The frozen predictions used OPENBLAS_CORETYPE=SkylakeX (AVX-512 x86-64 only); see the supplement README.')
                print('WARNING: '+field+' differs although every predicted label matches. This is expected on a different OpenBLAS kernel (the frozen inputs used SkylakeX): some OmniTemp integer weights may differ by one unit, so summed deletion costs may differ slightly. See the supplement README.',file=sys.stderr)
        out['matches_expected']={f:out[f]==expected.get(f) for f in ('gold_manifest_sha256','prediction_labels_sha256','prediction_weights_sha256','prediction_manifest_sha256')}
    dump(a.manifest,out)
