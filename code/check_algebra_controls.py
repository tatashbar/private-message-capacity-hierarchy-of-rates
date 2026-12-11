"""Exact controls for the logarithmic certificate and the fixed-offset index."""
from collections import defaultdict
from fractions import Fraction as Q
from itertools import permutations, product

def add(*terms):
    out=defaultdict(Q)
    for a in terms:
        for k,v in a.items(): out[k]+=v
    return {k:v for k,v in out.items() if v}

def sc(a,c):
    return {k:c*v for k,v in a.items() if c*v}

def mul(a,b):
    out=defaultdict(Q)
    for i,v in a.items():
        for j,w in b.items(): out[i+j]+=v*w
    return {k:v for k,v in out.items() if v}

def determinant(M):
    n=len(M)
    out={}
    for p in permutations(range(n)):
        f={0:(-1)**sum(p[i]>p[j] for i in range(n) for j in range(i+1,n))}
        for i in range(n): f=mul(f,M[i][p[i]])
        out=add(out,f)
    return out

def verify_quadratic():
    gains=[(1,1,-2),(1,-2,1),(-2,1,1)]
    offsets=[(0,1,2),(0,1,2),(0,2,1)]
    M=[[{offsets[j][i]:gains[j][i]} for j in range(3)] for i in range(3)]
    D=determinant(M)
    assert D=={2:-3,3:6,4:-3}
    assert all(sum(sum(M[i][j].values()) for j in range(3))==0 for i in range(3))
    assert determinant([[M[i][j] for j in (0,1)] for i in (0,1)])=={1:-3}
    print("Fixed-offset determinant: -3 X^2 (X-1)^2; anchored obstruction order 2")

def open_log():
    p=Q(1,10); goal=Q(16,25)
    A,B=0,1
    G,L,R=0,1,2
    states=[G,L,L]
    orders=[(B,A),(A,B),(B,A)]
    masses=[p,Q(17,150),Q(8,75)]
    def gain(s,i,other_high):
        return (Q(6,5) if i==A else Q(11,10)) if s==G and other_high else (
            1 if s==G or other_high else -2)
    # Order score: exact exposed atoms, and no score tie for a proper high set.
    for s in (G,L):
        for order in [(),(A,),(B,),(A,B),(B,A)]:
            value=len(order)+2*sum(gain(s,i,j==1) for j,i in enumerate(order))
            efficient=(s==G and order==(B,A)) or (s==L and len(order) in (0,2))
            top=Q(32,5) if s==G else Q(0)
            assert (value==top if efficient else value<top)
    M=[[{orders[j].index(i):masses[j]*gain(states[j],i,orders[j].index(i)==1)}
        for j in (0,1,2)] for i in (A,B)]
    assert all(sum(sum(P.values()) for P in row)==0 for row in M)
    b0,b1=M[0][1],M[0][2]
    c0,c1=M[1][1],M[1][2]
    D=determinant([[b0,b1],[c0,c1]])
    scale=1/sum(D.values())
    q=[sc(D,scale),sc(add(mul(b1,M[1][0]),sc(mul(c1,M[0][0]),-1)),scale),
        sc(add(mul(c0,M[0][0]),sc(mul(b0,M[1][0]),-1)),scale)]
    assert all(sum(f.values())==1 for f in q)
    assert not any(add(*(mul(x,y) for x,y in zip(row,q))) for row in M)
    assert any(v<0 for f in q for v in f.values()), q

    def do(T, strict):
        r=Q(6,5)
        rho=lambda t: (r-1)/(r+1)*r**(-abs(t))
        law=defaultdict(Q)
        for j,(m,f) in enumerate(zip(masses,q)):
            seq={t:sum(v*rho(t-k) for k,v in f.items()) for t in range(-T,T+1)}
            assert min(seq.values())>0
            z=sum(seq.values())
            for t,v in seq.items():
                ab=tuple(t+orders[j].index(i) for i in (A,B))
                law[states[j],ab]+=m*v/z
        law[L,(None,None)]+=1-sum(masses)
        assert sum(law.values())==1
        def ordered_gains(table):
            g=[defaultdict(Q),defaultdict(Q)]
            for (s,ab),v in table.items():
                if ab[0] is None: continue
                for i in (A,B):
                    g[i][ab[i]]+=v*gain(s,i,ab[1-i]<ab[i])
            return g
        g=ordered_gains(law)
        b=sum(max(Q(0),-v) for row in g for v in row.values())
        assert b>0 and b<20*rho(T)
        if not strict: return b
        small=rho(T)
        delta=20*(b+small)
        assert 0<delta<1
        patched=defaultdict(Q,{k:(1-delta)*v for k,v in law.items()})
        patched[L,(None,None)]+=delta*(1-p)
        margins=[]
        for row in g:
            w={t:max(Q(0),-v)+small/len(row) for t,v in row.items()}
            assert sum(w.values())<delta*p
            w[min(w)]+=delta*p-sum(w.values())
            margins.append(w)
        for a,bb in product(*margins):
            patched[G,(a,bb)]+=margins[0][a]*margins[1][bb]/(delta*p)
        assert sum(v for (s,_),v in patched.items() if s==G)==p
        assert min(v for row in ordered_gains(patched) for v in row.values())>0
        assert all(s==L and gain(s,0,False)<0 and gain(s,1,False)<0
                   for s,ab in patched if ab==(None,None))
        actual=sum(len([a for a in ab if a is not None])*v for (_,ab),v in patched.items())
        assert goal-actual==delta*(goal-2*p)>0
        return b

    before=do(16,False)
    after=do(32,True)
    assert after<before/5, (float(before),float(after))
    print("Open logarithmic control: exact exposure, signed kernel and actual strict repair PASS")

if __name__=='__main__':
    verify_quadratic()
    open_log()
