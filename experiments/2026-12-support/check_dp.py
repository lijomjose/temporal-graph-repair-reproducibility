"""Independent complete-assignment and greedy-gap bounds on tiny weighted graphs."""
from pathlib import Path
import sys,itertools,random,json,argparse
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'priority_one'))
from temporal_repair import Instance,Assertion
from conflict_support import decompose
from tie_block_dp import local_order,solve

def check():
    rng=random.Random(20261202);total=0;weighted=0
    for n,reps in [(3,64),(4,512),(5,96),(6,12)]:
        pairs=list(itertools.combinations(range(n),2));orders=list(itertools.product(range(n),repeat=n))
        for k in range(reps):
            labels=[(k>>(2*i))&3 for i in range(len(pairs))] if n==3 else [rng.randrange(4) for _ in pairs]
            es=[((u,v,False) if a==1 else (v,u,False) if a==2 else (u,v,True)) for (u,v),a in zip(pairs,labels) if a]
            w=[rng.randrange(10) for _ in es];opt=min(sum(c for (u,v,e),c in zip(es,w) if (t[u]!=t[v] if e else t[u]>=t[v])) for t in orders)
            ids=[str(i) for i in range(n)]; inst=Instance('test',tuple(ids),tuple(Assertion(str(i),str(u),str(v),'EQUAL' if e else 'BEFORE',ww) for i,((u,v,e),ww) in enumerate(zip(es,w))))
            d,c,_,_=local_order(n,es,w);db,cb,_=solve(inst);assert c==cb==opt,(es,w,opt,c,cb)
            total+=1;weighted+=any(e for _,_,e in es)
    return {'seed':20261202,'instances':total,'instances_with_equality':weighted,'mismatches':0,'reference':'exhaustive rank assignments on 3-6 vertices; integer weights 0-9; direct and block DP both checked'}
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path);a=p.parse_args();v=json.dumps(check(),indent=2)+'\n';print(v)
    if a.output:a.output.write_text(v)
