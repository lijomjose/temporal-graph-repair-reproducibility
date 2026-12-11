"""Run a paired deletion-only repair pilot; gold is opened AFTER all repairs finish.

Per-document outputs contain counts, not source text. Private working directory
also gets the original-id edit lists to make individual cases reviewable.
"""
from pathlib import Path
import argparse,json,sys,time,itertools,math,platform,warnings,hashlib
import numpy as np,scipy
from scipy.optimize import Bounds,LinearConstraint,milp
from scipy.sparse import coo_matrix
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'priority_one'))
from temporal_repair import Instance,Assertion,all_indices,feasible,cost,greedy_mixed,primal_dual,implicit_hitting_set,reinsert
from conflict_support import decompose,indexed
from tie_block_dp import solve as order_dp
from inputs import dump


def makeinst(name,data):
    items=[Assertion(str(i),u,v,y,w) for i,(u,v,y,w,_) in enumerate(data['rows']) if y!='VAGUE']
    assert all(a.weight>0 for a in items) and len({frozenset((a.source,a.target)) for a in items})==len(items)
    return Instance(name,tuple(data['events']),tuple(items))

def accepted(inst):
    k=set()
    for j in sorted(all_indices(inst),key=lambda i:(-inst.assertions[i].weight,i)):
        if feasible(inst,k|{j}):k.add(j)
    return all_indices(inst)-k

def mip(inst,ids,fall,deadline,k=None):
    # Continuous witness ranks suffice: any feasible order has an integer
    # representative in [0,n-1]. Only assertion deletion flags are integer.
    if not ids:return set(),0,'empty'
    ids=sorted(ids);vs=sorted({x for i in ids for x in inst.assertions[i].endpoints()});ind={x:i for i,x in enumerate(vs)};n=len(vs);m=len(ids)
    ub=cost(inst,fall);weights=[inst.assertions[i].weight for i in ids];rows=[];cols=[];vals=[];lo=[];hi=[]
    def add(term,l,h):
        idx=len(lo);lo.append(l);hi.append(h)
        for j,val in term:rows.append(idx);cols.append(j);vals.append(val)
    for j,i in enumerate(ids):
        a=inst.assertions[i];u,v=(ind[x] for x in a.endpoints());drop=n+j
        if a.relation!='EQUAL':add([(v,1),(u,-1),(drop,n)],1,np.inf)
        else:
            add([(v,1),(u,-1),(drop,n-1)],0,np.inf);add([(u,1),(v,-1),(drop,n-1)],0,np.inf)
    if k is not None:add([(n+j,1) for j in range(m)],k,k)
    add([(n+j,w) for j,w in enumerate(weights)],-np.inf,ub)
    A=coo_matrix((vals,(rows,cols)),shape=(len(lo),n+m)).tocsc();lim=deadline-time.perf_counter()
    if lim<=0:return fall,0,'deadline'
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore',message='Unrecognized options detected.*',category=RuntimeWarning)
        rr=milp(np.r_[np.zeros(n),weights],integrality=np.r_[np.zeros(n),np.ones(m)],bounds=Bounds(np.zeros(n+m),np.r_[np.full(n,n-1),np.ones(m)]),constraints=LinearConstraint(A,lo,hi),options={'time_limit':lim,'mip_rel_gap':0.,'threads':1,'random_seed':0})
    if rr.status not in {0,1}:raise RuntimeError((inst.document_id,k,rr.status,rr.message))
    lb=getattr(rr,'mip_dual_bound',None);lb=0 if lb is None or not np.isfinite(lb) else max(0,math.ceil(float(lb)-1e-5))
    chosen=set(fall)
    if rr.x is not None:
        drops=rr.x[n:];assert np.max(abs(drops-np.rint(drops)))<1e-5
        d={ids[j] for j,t in enumerate(drops) if t>.5};assert (k is None or len(d)==k) and feasible(inst,set(ids)-d)
        if cost(inst,d)<ub:chosen=d
    assert 0<=lb<=cost(inst,chosen);return chosen,lb,'optimal' if rr.status==0 else 'limit'

def run_mip(inst,kind,fallback,seconds):
    deadline=time.perf_counter()+seconds;allids=all_indices(inst)
    if feasible(inst,allids):return set(),0,{'solver_calls':0}
    if kind=='full':blocks=[allids]
    else:
        parts,_=decompose(len(inst.events),indexed(inst));blocks=[set(b) for b in parts]
        if kind=='matched':blocks=[set().union(*blocks)]
    dropped=set();lower=0;statuses=[]
    for b in blocks:
        f=fallback&b;d,l,st=mip(inst,b,f,deadline,len(fallback) if kind=='matched' else None)
        dropped|=d;lower+=l;statuses.append(st)
    assert feasible(inst,allids-dropped);return dropped,lower,{'solver_calls':len(blocks),'statuses':statuses}

def repair(name,d,seconds):
    inst=makeinst(name,d);allids=all_indices(inst);edges=indexed(inst);blocks,coarse=decompose(len(inst.events),edges);sup=set(itertools.chain.from_iterable(blocks));ix={a.id:i for i,a in enumerate(inst.assertions)}
    sv={'support_decisive_ids':sorted(int(inst.assertions[j].id) for j in sup),'coarse_scc':coarse,'blocks':len(blocks),'block_event_sizes':[len({x for i in b for x in edges[i][:2]}) for b in blocks],'block_edge_sizes':[len(b) for b in blocks],'equal_decisive':sum(e[2] for e in edges),'equal_in_support':sum(edges[j][2] for j in sup),'strict_only_feasible':feasible(inst,{i for i in allids if not edges[i][2]})}
    out={}
    def reg(label,fun,check=True):
        st=time.perf_counter();rem,lb,extra=fun();yes=feasible(inst,allids-rem);val=cost(inst,rem);elapsed=time.perf_counter()-st
        if check:assert yes and lb<=val
        out[label]=dict(deleted=sorted(int(inst.assertions[j].id) for j in rem),cost=val,lb=lb,feasible=yes,elapsed=elapsed,**extra);return rem
    def origmethod(f):
        z=f(inst);return {ix[k] for k in z['deleted_ids']},z['lower_bound'],{}
    reg('raw',lambda:(set(),0,{}),False)
    greedy=reg('greedy',lambda:origmethod(greedy_mixed));assert greedy<=sup
    reg('insertion',lambda:(accepted(inst),0,{}));reg('primal_dual',lambda:origmethod(primal_dual))
    reg('ihs',lambda:origmethod(lambda ins:implicit_hitting_set(ins,seconds)))
    def dp():
        rem,value,stats=order_dp(inst);return rem,value,{'transitions':sum(s['transitions'] for s in stats),'tie_class_counts':[s['candidate_tie_classes'] for s in stats]}
    opt=reg('block_order_dp',dp)
    # Same fallback+cutoff for MILPs; switch order deterministically between documents.
    methods=['full','blocks'];
    if hashlib.sha256(name.encode()).digest()[0]%2: methods.reverse()
    for method in [*methods,'matched']:
        reg(method+'_mip',lambda method=method:run_mip(inst,method,greedy,seconds))
    ov=cost(inst,opt)
    for m in ('full_mip','blocks_mip','ihs','primal_dual'):assert out[m]['lb']<=ov<=out[m]['cost']
    for m in ('insertion','greedy'):assert ov<=out[m]['cost']
    assert len(out['matched_mip']['deleted'])==len(greedy) and out['matched_mip']['cost']<=cost(inst,greedy)
    return {'structure':sv,'methods':out}

def score(name,d,g,r):
    rows=d['rows']; gm={(u,v):y for u,v,y in g};truth=[gm[u,v] for u,v,*_ in rows];assert len(truth)==len(gm)
    decisive={i for i,row in enumerate(rows) if row[2]!='VAGUE'};correct={i for i in decisive if rows[i][2]==truth[i]};support=set(r['structure']['support_decisive_ids']);gs=sum(y!='VAGUE' for y in truth)
    ins=makeinst(name,d);correct_subset={j for j,a in enumerate(ins.assertions) if int(a.id) in correct&support};cs=feasible(ins,correct_subset)
    doc={'id':name,'corpus':'OmniTemp' if name.startswith('omni-') else 'TCR','pairs':len(rows),'decisive':len(decisive),'events':len(d['events']),'gold_decisive':gs,'support':len(support),'wrong_in_support':len(support-correct),'correct_supported_feasible':cs,**{k:v for k,v in r['structure'].items() if k!='support_decisive_ids'},'methods':{}}
    for k,z in r['methods'].items():
        de=set(z['deleted']);doc['methods'][k]={'edits':len(de),'removed_correct':len(de&correct),'tp':len(correct-de),'asserted':len(decisive-de),'deleted_outside_support':len(de-support),**{a:b for a,b in z.items() if a!='deleted'}}
    return doc

def aggregate(docs):
    out={}
    for corp in sorted({d['corpus'] for d in docs}):
        xs=[d for d in docs if d['corpus']==corp];keys=['pairs','decisive','gold_decisive','support','coarse_scc','wrong_in_support','equal_decisive','equal_in_support','blocks'];z={k:sum(d[k] for d in xs) for k in keys};z.update(docs=len(xs),affected=sum(d['support']>0 for d in xs),equal_essential_for_infeasibility=sum(d['support']>0 and d['strict_only_feasible'] for d in xs),all_correct_supported_feasible=all(d['correct_supported_feasible'] for d in xs),methods={})
        for k in xs[0]['methods']:
            vals=[d['methods'][k] for d in xs];agg={j:sum(v[j] for v in vals) for j in ['edits','removed_correct','tp','asserted','cost','lb','elapsed']};tp=agg['tp'];aa=agg['asserted'];gg=z['gold_decisive'];agg.update(micro_f1=2*tp/(aa+gg),precision=tp/aa if aa else None,recall=tp/gg,coverage=aa/z['pairs'],feasible_docs=sum(v['feasible'] for v in vals),integer_optimal_docs=sum(v['cost']==d['methods']['block_order_dp']['cost'] and v['feasible'] for v,d in zip(vals,xs)),strictly_more_costly_than_exact_docs=sum(v['cost']>d['methods']['block_order_dp']['cost'] for v,d in zip(vals,xs)),solver_gap_closed_docs=sum(v['lb']==v['cost'] and v['feasible'] for v in vals));z['methods'][k]=agg
        raw=z['methods']['raw'];z['optimistic_support_only_f1']=2*raw['tp']/(z['decisive']+z['gold_decisive']-z['wrong_in_support']);out[corp]=z
    return out

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--scratch',type=Path,required=True);ap.add_argument('--out',type=Path,required=True);ap.add_argument('--seconds',type=float,default=3.);a=ap.parse_args()
    data=json.loads((a.scratch/'predictions.json').read_text());rs={}
    for name,v in data.items():rs[name]=repair(name,v,a.seconds)
    dump(a.scratch/'edit_logs.json',rs)
    gold=json.loads((a.scratch/'evaluation_only.json').read_text());docs=[score(name,d,gold[name],rs[name]) for name,d in data.items()];dump(a.out/'documents.json',docs);dump(a.out/'summary.json',aggregate(docs));dump(a.out/'runtime.json',dict(python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__,arch=platform.machine(),scipy_milp_threads=1,seconds_per_doc_per_mip_or_ihs=a.seconds,dp_limits={'max_vertices_per_block':18,'max_transitions_per_block':5000000}));print('Completed',len(docs),'documents')
