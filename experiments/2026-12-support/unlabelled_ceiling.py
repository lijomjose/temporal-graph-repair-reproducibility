"""Upper-bound the gain in decisive micro-F1 from predictions alone.

Only reads the predictions file: no confidence weights, fitted parameters,
gold labels or edit logs. Global nonlinear bound uses pooled counts.
"""
from collections import Counter
from fractions import Fraction
from pathlib import Path
import argparse, itertools, json, math, sys
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'priority_one'))
from conflict_support import decompose
from series_repairs import profile_block

def gain_bound(P,U):
    assert 0<=U<=P
    return Fraction(U,2*P-U) if P else Fraction(0)

def profile(n,edges):
    blocks,_=decompose(n,edges)
    t=[(len(b),len({v for j in b for v in edges[j][:2]})) for b in blocks]
    # Cheap ablation: cycle rank of the whole underlying graph, before
    # locating conflicts. Isolated events do not change the rank.
    adj=[[] for _ in range(n)]
    for u,v,_ in edges:
        adj[u].append(v);adj[v].append(u)
    components=0;seen=bytearray(n)
    for u in range(n):
        if seen[u]:continue
        components+=1;seen[u]=1;stack=[u]
        while stack:
            for v in adj[stack.pop()]:
                if not seen[v]:seen[v]=1;stack.append(v)
    global_rank=len(edges)-n+components
    local_rank=sum(m-v+1 for m,v in t);assert local_rank<=global_rank
    return blocks,dict(P=len(edges),whole_graph_cycle_rank=global_rank,support=sum(m for m,_ in t),U=local_rank,blocks=len(t))

def strict_max_deletions(ids,edges):
    # Any maximal acyclic subset consists of exactly the forward edges of
    # any of its topological orders; each omitted arc must have a reverse path.
    vv=sorted({v for j in ids for v in edges[j][:2]});n=len(vv)
    if n>8 or any(edges[j][2] for j in ids):return None
    ix={v:i for i,v in enumerate(vv)};es=[(ix[edges[j][0]],ix[edges[j][1]]) for j in ids]
    best=-1
    for perm in itertools.permutations(range(n)):
        pos=[0]*n
        for r,u in enumerate(perm):pos[u]=r
        forward=[[] for _ in range(n)];back=[]
        for u,v in es:
            if pos[u]<pos[v]:forward[u].append(v)
            else:back.append((u,v))
        if len(back)<=best:continue
        reach=[0]*n
        for u in reversed(perm):
            for v in forward[u]:reach[u]|=(1<<v)|reach[v]
        if all(reach[v]>>u&1 for u,v in back):best=len(back)
    assert best>=0
    return best

def corpus(data):
    totals={};docs={};counts={}
    for name,d in sorted(data.items()):
        ix={v:i for i,v in enumerate(d['events'])};es=[]
        if len(ix)!=len(d['events']):raise ValueError('event IDs must be unique')
        candidates=set()
        for a,b,label,*_ in d['rows']:
            pair=frozenset((a,b))
            if a not in ix or b not in ix or a==b or pair in candidates:
                raise ValueError('expected one candidate per unordered pair of distinct known events')
            candidates.add(pair)
            if label=='VAGUE':continue
            u,v=ix[a],ix[b]
            if label=='AFTER':u,v=v,u
            if label not in ('BEFORE','AFTER','EQUAL'):raise ValueError('unsupported point-algebra label')
            es.append((u,v,label=='EQUAL'))
        bs,z=profile(len(ix),es)
        # If capped, preserve a proven upper bound instead of dropping a block.
        k=0;unresolved=0;number=1;local_reports=[]
        for block in bs:
            series=profile_block(block,es)
            strict=strict_max_deletions(block,es)
            if series and strict is not None:assert strict==series['maximum_edits']
            local=series['maximum_edits'] if series else strict
            if local is None:
                unresolved+=1;local=len(block)-len({v for j in block for v in es[j][:2]})+1
            number=number*series['concrete_repairs'] if number is not None and series else None
            local_reports.append(series)
            k+=local
        assert k<=z['U'];z.update(partially_enumerated_cap=k,unenumerated_blocks=unresolved)
        docs[name]=dict(z,concrete_repairs=number,series_profiles=local_reports)
        tag=name.split('-',1)[0];totals.setdefault(tag,Counter()).update(z)
        counts.setdefault(tag,[]).append(number)
    out={}
    for tag,d in totals.items():
        z=dict(d);p=z['P']
        for key in ['whole_graph_cycle_rank','support','U','partially_enumerated_cap']:
            val=gain_bound(p,z[key]);z[key+'_gain_fraction']=str(val);z[key+'_gain_F1_points']=float(100*val)
        z['exact_concrete_repairs']=None if None in counts[tag] else math.prod(counts[tag])
        out[tag]=z
    return dict(scope='Original decisive micro-F1, nonredundant deletion only; prediction file only; no gold-dependent assumption.',corpora=out,documents=docs)

def independent_checks():
    checks=[]
    for n in [3,4]:
        pairs=list(itertools.combinations(range(n),2));cases=repairs=equal_cases=0
        # Enumerate all rank assignments, then all maximal satisfaction masks.
        # No SCCs or graph verifier are used to produce the reference masks.
        types={tuple(1 if t[u]<t[v] else 2 if t[u]>t[v] else 3 for u,v in pairs) for t in itertools.product(range(n),repeat=n)}
        for labs in itertools.product(range(4),repeat=len(pairs)):
            es=[(u,v,y==3) if y!=2 else (v,u,False) for (u,v),y in zip(pairs,labs) if y]
            blocks,z=profile(n,es)
            masks={sum((1<<j) for j,(x,y) in enumerate(zip(labs,t)) if x and x==y) for t in types}
            maximal=[]
            for m in sorted(masks,key=int.bit_count,reverse=True):
                if not any(m&s==m for s in maximal):maximal.append(m)
            mx=len(es)-min(m.bit_count() for m in maximal);assert mx<=z['U']<=z['support']<=len(es)
            hist=Counter({0:1})
            for bb in blocks:
                local=profile_block(bb,es)['edit_histogram'];combined=Counter()
                for i,a in hist.items():
                    for j,b in local.items():combined[i+j]+=a*b
                hist=combined
            assert hist==Counter(len(es)-m.bit_count() for m in maximal)
            if 3 not in labs:
                assert sum(strict_max_deletions(bb,es) for bb in blocks)==mx
            cases+=1;repairs+=len(maximal);equal_cases+=int(mx==z['U'])
        checks.append(dict(n=n,graphs=cases,nonredundant_repairs=repairs,cycle_rank_cap_attained=equal_cases))
    arithmetic=0
    for p in range(1,17):
        for k in range(p+1):
            a=p-k;ub=gain_bound(p,k)
            for t in range(a+1):
                for x in range(k+1):
                    for g in range(t+x,p+5):
                        after=Fraction(2*t,a+g) if a+g else Fraction(0)
                        before=Fraction(2*(t+x),p+g)
                        assert after-before<=ub;arithmetic+=1
            if a:assert Fraction(1)-Fraction(2*a,p+a)==ub
    # Three internally disjoint, equally long chains impose mutually
    # incompatible endpoint relations <, >, =. Keep exactly one chain whole.
    length=400;es=[]
    for mode in range(3):
        path=[0]+list(range(2+mode*(length-1),2+(mode+1)*(length-1)))+[1]
        es.extend((v,u,False) if mode==1 else (u,v,mode==2) for u,v in zip(path,path[1:]))
    n=2+3*(length-1);blocks,z=profile(n,es);assert len(blocks)==1
    sr=profile_block(blocks[0],es);assert sr['edit_histogram']=={2:3*length**2} and sr['chains']==3
    return dict(graphs=checks,integer_F1_configurations=arithmetic,mismatches=0,
                known_mixed_family=dict(vertices=n,edges=len(es),cycle_rank=z['U'],chains=sr['chains'],subset_masks=2**sr['chains'],exact_repair_count=sr['concrete_repairs'],maximum_edits=sr['maximum_edits']))

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--predictions',type=Path,required=True);ap.add_argument('--out',type=Path,required=True)
    a=ap.parse_args();result=corpus(json.loads(a.predictions.read_text()));result['checks']=independent_checks()
    a.out.parent.mkdir(exist_ok=True,parents=True);a.out.write_text(json.dumps(result,sort_keys=True,indent=2)+'\n')
    print(json.dumps({'corpora':result['corpora'],'checks':result['checks']},indent=2))
