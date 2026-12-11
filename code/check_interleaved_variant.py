"""Exact rational check of the all-integer fractional-rate family, no dependencies."""
from collections import defaultdict
from fractions import Fraction as Q
from itertools import permutations
from math import comb

def plant(l):
    A,B=0,1
    C=lambda j: 2*j
    D=lambda j: 2*j+1
    rows={
      'G':((A,B),(1,1),Q(1)),
      'M':((B,A),(-1,-1),Q(3)),
      'W':((B,),(-1,),Q(1)),
      'H':((A,C(1)),(-2,1),Q(1,2)),
    }
    for j in range(1,l+1):
        rows['E'+str(j)]=((C(j),D(j)),(-1,1),Q(1))
        rows['U'+str(j)]=((C(j),),(-1,),Q(2))
        if j<l:
            rows['F'+str(j)]=((D(j),A,C(j+1),C(j)),(-1,-2,1,1),Q(1))
        else:
            rows['F'+str(j)]=((D(j),A,C(j)),(-1,-1,1),Q(1))
    lam=[2,1]* (l+1)
    def gain(s,i,P):
        a,v,w=rows[s]
        if i not in a:return -10
        k=a.index(i)
        return v[k]-10*sum(j not in P for j in a[:k])
    def payoff(s,S):
        a,v,w=rows[s]
        return Q(len(S),10)+(w-Q(len(a),10))*int(set(a)<=set(S))
    return len(lam),rows,lam,gain,payoff
def build_and_check(l,m,quiet=False):
    n,rows,lam,gain,payoff=plant(l)
    p=Q(1,len(rows)); x=p/m
    A,B=0,1
    C=lambda j:2*j
    D=lambda j:2*j+1
    a=lambda j:2 if j<l else 1
    b=lambda j,t:comb(t+j-2,j-1)
    scale=2+sum(a(j)*b(j,t) for j in range(1,l+1) for t in range(1,m+1))
    e=x/scale
    xi=1-e/(10*(m+l+1))
    def mk(strict):
        z=xi if strict else Q(1)
        atoms=defaultdict(Q)
        def add(s,mass,coords):
            assert mass>0
            row=tuple(coords.get(i,('low',)) for i in range(n))
            atoms[s,row]+=mass
        b_type=lambda t:('bm',t)
        cf=lambda j,t:('c',t)
        af=lambda j,t:('af',j,t)
        am=lambda t:('am',t)
        add('H',z*e,{A:('a0',),C(1):cf(1,1)})
        add('G',2*e,{A:('a0',),B:b_type(1)})
        f={}
        for t in range(1,m+1):
            for j in range(1,l+1):
                Y=f.get((j,t-1),0)+(z*e if j==1 and t==1 else 0)
                if j>1:Y+=f[j-1,t]
                aE=z*Y
                aF=z*aE
                if strict:
                    assert 0<aF<b(j,t)*e
                    assert aF>=xi**(2*(t+j-1)+1)*b(j,t)*e
                else: assert aF==b(j,t)*e
                add('E'+str(j),aE,{C(j):cf(j,t),D(j):('d',t)})
                labels={D(j):('d',t),A:af(j,t),C(j):cf(j,t+1)}
                if j<l:labels[C(j+1)]=cf(j+1,t)
                add('F'+str(j),aF,labels)
                add('G',a(j)*b(j,t)*e,{A:af(j,t),B:b_type(1)})
                f[j,t]=aF
        for j in range(1,l+1):
            add('U'+str(j),z*f[j,m],{C(j):cf(j,m+1)})
        for t in range(1,m):
            add('M',z*x,{A:am(t),B:b_type(t)})
            add('G',x,{A:am(t),B:b_type(t+1)})
        add('W',z*x,{B:b_type(m)})
        for s in rows:
            rest=p-sum(w for (state,_),w in atoms.items() if state==s)
            assert rest>=0
            if rest:add(s,rest,{})
        return atoms
    def objective(atoms):
        return sum(w*payoff(s,{i for i,t in enumerate(row) if t!=('low',)}) for (s,row),w in atoms.items())
    weak=mk(False)
    assert 4*p-objective(weak)==Q(3,2)*e
    strict=mk(True)
    incidence=defaultdict(list)
    for (s,row),mass in strict.items():
        assert mass>0
        for i,t in enumerate(row):
            incidence[i,t].append((s,row,mass))
    order=[(A,('a0',))]
    for t in range(1,m+1):
        for j in range(1,l+1):
            order += [(C(j),('c',t)),(D(j),('d',t)),(A,('af',j,t))]
    order += [(C(j),('c',m+1)) for j in range(1,l+1)]
    for t in range(1,m):
        order += [(B,('bm',t)),(A,('am',t))]
    order += [(B,('bm',m))]
    hi=set()
    def score(v,hi):
        i,_=v
        return sum(w*gain(s,i,{k for k,t in enumerate(row) if k!=i and (k,t) in hi})
                   for s,row,w in incidence[v])
    for v in order:
        assert v not in hi and score(v,hi)>0
        hi.add(v)
    assert hi=={v for v in incidence if v[1]!=('low',)}
    assert all(score(v,hi)<0 for v in incidence if v not in hi)
    # Independently find the actual smallest equilibrium rather than merely use listed chronology.
    actual=set()
    while True:
        new={v for v in incidence if v not in actual and score(v,actual)>0}
        if not new:break
        actual|=new
    assert actual==hi
    assert max(sum(v[0]==i for v in incidence) for i in range(n))<=(l+1)*m+1
    loss=4*p-objective(strict)
    assert Q(3,2)*e < loss < 3*e, (l,m,loss/e)
    return len(hi),loss/e

if __name__=='__main__':
    checked=0
    for l in range(1,9):
        n,rows,lam,gain,w=plant(l)
        for s,(a,_,_) in rows.items():
            for k in range(len(a)+1):
                for R in permutations(a,k):
                    value=w(s,R)+sum(lam[i]*gain(s,i,R[:j]) for j,i in enumerate(R))
                    top=4 if s=='G' else 0
                    exposed=(R==a and s!='H') or (not R and s!='G')
                    assert value<=top and (value==top)==exposed
                    checked+=1
            # An outsider is score strictly costly and irrelevant to other gains.
            for i in range(n):
                if i not in a:
                    assert gain(s,i,set(a))==-10
                    assert w(s,set(a)|{i})-w(s,set(a))==Q(1,10)
        for m in [2,3,5,9,16]:
            build_and_check(l,m)
    print('Exact sparse exposed-path checks:',checked)
    print('True weak welfare, strict legal schedules and independently computed smallest equilibrium:',40)
