"""Exact checks of the finite-price chamber and contrasting rate controls."""
from fractions import Fraction as Q
from itertools import product

def gains(s,early):
    # Intended (A,B). An omitted actor has gain zero in the score.
    if s==0:
        return (Q(1), Q(1) if early==0 else Q(1,2))
    return (Q(-2) if early==0 else Q(-1),Q(-1))

def linear_control(k):
    # The reverse bad order and forward good order generate the crossing strip.
    t=Q(1,100*k)
    tau=(Q(3,2)-t,Q(1,2)-t)
    x=[Q(1,4)+2*t*i for i in range(k)]
    y=[Q(1,2)-t-v for v in x]
    assert min(x+y)>0
    for s in (0,1):
        assert tau[s]>=0
        for i in range(k):
            assert tau[s]>=x[i]*gains(s,0)[0]
            assert tau[s]>=y[i]*gains(s,1)[1] if s==1 else tau[s]>=y[i]/2
        for i,j in product(range(k),repeat=2):
            a,b=gains(s,0 if i<=j else 1)
            assert tau[s]>=1+a*x[i]+b*y[j], (s,i,j)
    assert sum(tau)/2==1-t
    # Static upper/lower coincide at 1: two opposite crossing rows, equal prior.
    assert sum((1+Q(1,4)+Q(1,4),1-Q(1,4)-Q(1,4)))/2==1

def no_cross_slope():
    # Open logarithmic control from the paper, now as a chamber test.
    P=[(Q(1),Q(11,10)),(Q(-2),Q(1))]
    Qrows=[(Q(6,5),Q(1)),(Q(1),Q(-2))]
    assert all(a*d-b*c for (a,b),(c,d) in product(P,Qrows))

if __name__=='__main__':
    for k in range(2,41): linear_control(k)
    no_cross_slope()
    print("Two-player price geometry: all cross inequalities on 39 inverse-rate charts PASS")
    print("Open logarithmic control: no crossing parallel pair PASS")
