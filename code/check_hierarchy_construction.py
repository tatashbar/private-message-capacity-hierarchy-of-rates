"""Exact rational check of the integer BAS alphabet hierarchy."""
from collections import defaultdict
from fractions import Fraction as Q
from itertools import permutations

def table(L):
    A,B=0,1
    C=lambda j: 2+2*(j-1)
    D=lambda j: C(j)+1
    d={
        "G":((A,B),(1,1),Q(1)),
        "M":((B,A),(-1,-1),Q(3)),
        "W":((B,),(-1,),Q(1)),
        "H":((A,C(1)),(-2,1),Q(1,2)),
    }
    for j in range(1,L+1):
        adj=((C(j+1),),(1,)) if j<L else ((),())
        d[f"E{j}"]=((C(j),D(j)),(-1,1),Q(1))
        d[f"F{j}"]=((D(j),A,C(j))+adj[0],(-1,-(2 if j<L else 1),1)+adj[1],Q(1))
        d[f"U{j}"]=((C(j),),(-1,),Q(2))
    return d

def gap(T,s,i,S):
    I,c,_=T[s]
    if i not in I: return -10
    k=I.index(i)
    return c[k]-10*len(set(I[:k])-S)

def value(T,s,S):
    I,_,v=T[s]
    return Q(len(S),10)+(v-Q(len(I),10) if set(I)<=S else 0)

def weight(i):
    return 2 if i%2==0 else 1

def ordered_dual(T,L):
    """Exhaust all distinct ordered partial action paths, incl. outsider insertion."""
    players=tuple(range(2+2*L))
    cases=0
    for s,(I,c,V) in T.items():
        top=4 if s=="G" else 0
        for k in range(len(players)+1):
            for path in permutations(players,k):
                S=set(); val=Q(0)
                for i in path:
                    val+=weight(i)*gap(T,s,i,S)
                    S.add(i)
                val+=value(T,s,S)
                allowed=(path==I and s!="H") or (not path and s!="G")
                assert (val==top if allowed else val<top),(s,path,val,top)
                cases+=1
    return cases

def build_and_check(L,q,lam):
    A,B=0,1
    T=table(L); p=Q(1,len(T))
    C=lambda j: 2+2*(j-1)
    D=lambda j: C(j)+1
    a=lambda j: 2 if j<L else 1
    u=p/q; h=u/(2+sum(a(j)*q**j for j in range(1,L+1)))
    actual=[]; alloc=defaultdict(Q); serial=0
    def label(i):
        nonlocal serial
        serial+=1
        return i,serial
    def add(s,m,labels):
        assert m>0 and tuple(i for i,t in labels)==T[s][0]
        assert all(t>0 for i,t in labels)
        alloc[s]+=m
        actual.append((s,m,dict(labels)))
    # H seed's A action is funded by the first 2h of actual G.
    A0=label(A)
    openG=[(A0,2*h)]
    tier_first={j:None for j in range(1,L+1)}
    parents=[]
    Hmass=lam*h
    for j in range(1,L+1):
        c,d=C(j),D(j)
        entering=h*q**(j-1)
        previous_actual=None
        oldF=[]
        for r in range(q):
            cr=label(c)
            if r==0:
                tier_first[j]=cr
                if j==1:
                    add("H",Hmass,[A0,cr])
                    donation=Hmass
                else:
                    donation=sum(row[0] for row in parents)
                    for m,dr,ar,cr_end in parents:
                        add(f"F{j-1}",m,[dr,ar,cr_end,cr])
            else:
                donation=previous_actual
                m,dr,ar,_=oldF[-1]
                oldF[-1]=(m,dr,ar,cr)
            er=lam*donation
            dr=label(d)
            add(f"E{j}",er,[cr,dr])
            fr=lam*er
            ar=label(A)
            openG.append((ar,a(j)*entering))
            oldF.append((fr,dr,ar,None))
            previous_actual=fr
        tail=label(c)
        add(f"U{j}",lam*previous_actual,[tail])
        m,dr,ar,_=oldF[-1]
        oldF[-1]=(m,dr,ar,tail)
        parents=oldF
    for m,dr,ar,cr_end in parents:
        add(f"F{L}",m,[dr,ar,cr_end])
    # The accumulated real G cohort has unscaled mass u.
    assert sum(m for _,m in openG)==u
    for r in range(q):
        br=label(B)
        for ar,m in openG: add("G",m,[ar,br])
        if r<q-1:
            ar=label(A)
            add("M",lam*u,[br,ar])
            openG=[(ar,u)]
        else:
            add("W",lam*u,[br])
    # All leftover prior mass has all-low labels.
    for s in T:
        assert alloc[s]<=p
        if alloc[s]<p:
            actual.append((s,p-alloc[s],{}))
            alloc[s]=p
    assert set(alloc.values())=={p} and sum(alloc.values())==1
    # Start from raw label tuples; direct unnormalized ordered gains, then
    # independently reconstruct synchronous strict smallest equilibrium.
    active=defaultdict(Q); low=defaultdict(Q); source=defaultdict(list)
    obj=Q(0)
    for s,m,labels in actual:
        assert m>0
        obj+=m*value(T,s,set(labels))
        for i in range(2+2*L):
            t=labels.get(i,0)
            source[i,t].append((s,m,labels))
            if t:
                earlier={k for k,z in labels.items() if z<t}
                active[i,t]+=m*gap(T,s,i,earlier)
            else:
                low[i]+=m*gap(T,s,i,set(labels))
    assert len(active)==serial
    assert all(v>0 if lam<1 else v>=0 for v in active.values())
    assert all(v<=0 for v in low.values())
    if lam<1:
        live=set()
        while True:
            add_live=set()
            for k,rows in source.items():
                if k in live: continue
                i,t=k
                if sum(m*gap(T,s,i,{j for j,lbl in labels.items() if (j,lbl) in live})
                       for s,m,labels in rows)>0:
                    add_live.add(k)
            if not add_live: break
            live |= add_live
        assert live==set(active)
    weak_or_lower=4*p-obj
    if lam==1:
        assert weak_or_lower == Q(3,2)*h, (L,q,h,weak_or_lower)
    else:
        assert weak_or_lower>Q(3,2)*h
        if lam==1-h:
            assert weak_or_lower <= (20+12*L)*h
    K=max(sum(i==j for i,t in source) for j in range(2+2*L))
    assert K <= (L+1)*q+1
    return K,weak_or_lower,h

def main():
    for l in (1,2):
        print("ordered cases",l,ordered_dual(table(l),l))
    for l in range(1,5):
        for q in (3,4,10):
            K,weak,h=build_and_check(l,q,Q(1))
            K0,strict,_=build_and_check(l,q,1-h)
            assert K0<=K+1
            print(f"tiers={l} q={q} max_alphabet={K0} weak_gap={weak} strict_gap={float(strict):.12g}")
    print("PASS")

if __name__=="__main__":
    main()
