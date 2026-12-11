"""Post-hoc, sharp gold-oracle diagnostic on the frozen TCR predictions.

Enumerates maximal feasible assertion sets twice independently: all edge subsets
with a DAG test, and all vertex orders with transitive-closure maximality.
No gold or confidence enters either enumerator. Counts use Python integers.
Only this release's strict-only small blocks are supported by the second check.
"""
import argparse,itertools,json,math
from collections import Counter
from fractions import Fraction
from pathlib import Path
from pilot import makeinst,decompose,indexed
from inputs import dump

def local_sets(n,uv):
    m=len(uv);full=(1<<m)-1
    if n>8 or m>18:raise ValueError('outside exhaustive audit limits')
    ok=bytearray(1<<m)
    for mask in range(1<<m):
        indeg=[0]*n;adj=[[] for _ in range(n)]
        for j,(a,b) in enumerate(uv):
            if mask>>j&1:adj[a].append(b);indeg[b]+=1
        stack=[i for i,t in enumerate(indeg) if t==0];cnt=0
        while stack:
            u=stack.pop();cnt+=1
            for v in adj[u]:
                indeg[v]-=1
                if not indeg[v]:stack.append(v)
        ok[mask]=cnt==n
    powers=[1<<j for j in range(m)]
    maximal={k for k in range(full+1) if ok[k] and not any(not k&b and ok[k|b] for b in powers)}
    # For a maximal feasible strict set, *every* topological order agrees with
    # exactly its retained edges. A dropped arc must have a reverse kept path.
    by_order=set()
    for order in itertools.permutations(range(n)):
        rank=[0]*n
        for i,u in enumerate(order):rank[u]=i
        keep=sum(1<<j for j,(a,b) in enumerate(uv) if rank[a]<rank[b])
        if keep in by_order:continue
        reach=[0]*n
        for a in reversed(order):
            for j,(u,b) in enumerate(uv):
                if u==a and keep>>j&1:reach[a]|=1<<b|reach[b]
        if all(keep>>j&1 or reach[b]>>a&1 for j,(a,b) in enumerate(uv)):by_order.add(keep)
    assert maximal==by_order and maximal
    return {full^k for k in maximal}

def multiply(a,b):
    out=Counter()
    for (k,x),c in a.items():
        for (l,y),d in b.items():out[k+l,x+y]+=c*d
    return out

def report(h,p,g,t):
    def point(k,x):
        f=Fraction(2*(t-x),p+g-k)
        return dict(edits=k,correct_lost=x,f1=float(f),fraction=str(f))
    def rate(z):return Fraction(2*(t-z[1]),p+g-z[0])
    best=max(h,key=rate);worst=min(h,key=rate)
    return dict(count=sum(h.values()),best=point(*best),worst=point(*worst),by_edits=[
        dict(edits=k,min_correct_lost=min(x for l,x in h if k==l),
             max_correct_lost=max(x for l,x in h if k==l),count=sum(z for (l,_),z in h.items() if l==k))
        for k in sorted({k for k,x in h})])

def run(private,out):
    pred=json.loads((private/'predictions.json').read_text())
    gold=json.loads((private/'evaluation_only.json').read_text())
    logs=json.loads((private/'edit_logs.json').read_text())
    hist=Counter({(0,0):1});fixed=hist.copy();g=p=t=0;docs=[]
    for name,d in sorted(pred.items()):
        if not name.startswith('tcr-'):continue
        ins=makeinst(name,d);ed=indexed(ins);assert all(not e for _,_,e in ed)
        truth={(u,v):y for u,v,y in gold[name]};correct=[truth[a.source,a.target]==a.relation for a in ins.assertions]
        g+=sum(y!='VAGUE' for y in truth.values());p+=len(ed);t+=sum(correct)
        blocks,_=decompose(len(d['events']),ed);h=Counter({(0,0):1});counts=[]
        actual={int(i) for i in logs[name]['methods']['block_order_dp']['deleted']}
        inside=set()
        for block in blocks:
            ids=sorted(block);vertices=sorted({u for i in ids for u in ed[i][:2]});ix={v:i for i,v in enumerate(vertices)}
            uv=[(ix[ed[i][0]],ix[ed[i][1]]) for i in ids];ds=local_sets(len(vertices),uv)
            c=sum(1<<j for j,i in enumerate(ids) if correct[i])
            chosen=sum(1<<j for j,i in enumerate(ids) if int(ins.assertions[i].id) in actual)
            assert chosen in ds
            inside.update(int(ins.assertions[i].id) for i in ids)
            h=multiply(h,Counter((s.bit_count(),(s&c).bit_count()) for s in ds))
            counts.append(dict(events=len(vertices),assertions=len(ids),minimal_repairs=len(ds)))
        assert actual<=inside
        hist=multiply(hist,h);fixed=multiply(fixed,Counter({(k,x):z for (k,x),z in h.items() if k==len(actual)}))
        docs.append(dict(document=name,blocks=counts,repairs=sum(h.values()),exact_cost_solution_edits=len(actual)))
    assert len(docs)==25 and sum(hist.values())==math.prod(d['repairs'] for d in docs)
    base=Fraction(2*t,p+g);r=report(hist,p,g,t);f=report(fixed,p,g,t)
    dump(out,dict(scope='TCR: all 25 documents, all nonredundant deletion-only repairs, no relabeling or closure',raw={'f1':float(base),'fraction':str(base),'P':p,'G':g,'T':t},unconstrained=r,matching_exact_edits_per_document=f,documents=docs,change_best_vs_raw_f1_points=100*float(Fraction(r['best']['fraction'])-base)))
    print('repairs',r['count'],'achievable',r['worst'],r['best'],'fixed count',f['best'])

if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--scratch',type=Path,required=True);a.add_argument('--out',type=Path,required=True);args=a.parse_args();run(args.scratch,args.out)
