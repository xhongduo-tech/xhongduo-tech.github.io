"""Recheck the conditional mixture, demand and scaling examples. Python 3.12, stdlib."""
from math import comb, log, sqrt, isclose
from statistics import mean, stdev
from random import Random


def ce(q, p):
    return -q*log(p)-(1-q)*log(1-p)


def root(f, a, b):
    assert f(a)<0<f(b)
    for _ in range(60):
        m=(a+b)/2
        if f(m)<0:
            a=m
        else:
            b=m
    return (a+b)/2


def mix(target):
    def risk(x):
        return (ce(target[0],.1+.8*x)+ce(target[1],.3+.4*x))/2
    def derivative(x):
        p=.1+.8*x
        t=.3+.4*x
        return .4*(p-target[0])/(p*(1-p))+.2*(t-target[1])/(t*(1-t))
    optimum=root(derivative,0,1)
    assert risk(optimum)<=min(risk(i/1000) for i in range(1001))+1e-12
    # Counts by category for a fixed 2,000-example classroom list.
    for n in (0,25,50,75,100):
        a=(9*n+1*(100-n))/1000
        b=(7*n+3*(100-n))/1000
        assert isclose(risk(n/100),(ce(target[0],a)+ce(target[1],b))/2)
    print(target, "optimum", round(optimum,7),round(risk(optimum),7),
          "grid", [round(risk(i/4),7) for i in range(5)])
    return risk


def loss(n,fee):
    d=16/n-fee
    return 1.5+.4/sqrt(n)+.4/sqrt(d)


def demand():
    switch=root(lambda f:loss(4,f)-loss(2,f),0,3)
    print('fee, readers, loss',switch,switch*1e6/3,loss(2,switch))
    for f in (0,.3,switch,3):
        # Loss derivative has the sign of 16*n-(16-f*n)**1.5.
        n=root(lambda n:16*n-(16-f*n)**1.5,0,min(8,16/f) if f else 8)
        assert loss(n,f)<=min(loss(i/1000,f) for i in range(1,5001))
        print('fee, n, d, loss', f,n,16/n-f,loss(n,f))
    print('regret 2,4',loss(2,.3)-loss(4,.3),loss(4,3)-loss(2,3))
    for n in (2,4):
        expected=.8*loss(n,.3)+.2*loss(n,3)
        print('n, mean fee loss, mean loss',n,loss(n,.84),expected)


def exact(q,m,copies=1):
    """m is charged positions per category, with m/copies independent trials."""
    assert m%copies==0
    u=m//copies
    pmf=[comb(u,k)*q**k*(1-q)**(u-k) for k in range(u+1)]
    assert isclose(sum(pmf),1.,rel_tol=1e-12)
    ys=[(copies*k+1)/(m+2) for k in range(u+1)]
    mse=sum(w*(y-q)**2 for y,w in zip(ys,pmf))
    assert isclose(mse,(copies*m*q*(1-q)+(1-2*q)**2)/(m+2)**2,rel_tol=1e-12)
    return sum(w*ce(q,y) for y,w in zip(ys,pmf))


def forecast():
    qs=[.2+.6*(i+.5)/64 for i in range(64)]
    h=mean(ce(q,q) for q in qs)
    print('entropy', h)
    print('d, additive (printed coefficients), asymptotic, quadratic, exact, two copies, scale gap')
    for d in (128,256,512,1024,2048,4096):
        m=d//64
        additive=.63624+.05178/64**3+2.40589/d
        approx=h+1/(2*m)
        corrected=h+mean((m*q*(1-q)+(1-2*q)**2)/(2*q*(1-q)*(m+2)**2) for q in qs)
        truth=mean(exact(q,m) for q in qs)
        copies=mean(exact(q,m,2) for q in qs)
        print(d, *(round(x,7) for x in (additive, approx,corrected,truth,copies,truth-h)))


def check_forecast():
    # The repeated condition copies the first half. Only then is the single
    # pseudo-count per outcome applied to the whole training set.
    rng = Random(6403)
    qs = [.2+.6*(i+.5)/64 for i in range(64)]
    for m in (2,64):
        xs,ys=[],[]
        for _ in range(512):
            independent=repeat=0.
            for q in qs:
                a=sum(rng.random()<q for _ in range(m//2))
                b=sum(rng.random()<q for _ in range(m//2))
                independent+=ce(q,(a+b+1)/(m+2))
                repeat+=ce(q,(2*a+1)/(m+2))
            xs.append(independent/64)
            ys.append(repeat/64)
        diff=[y-x for x,y in zip(xs,ys)]
        print('d, fresh, repeat, diff, standard error, positive',
              m*64,mean(xs),mean(ys),mean(diff),stdev(diff)/sqrt(len(diff)),sum(d>0 for d in diff))


if __name__=='__main__':
    a=mix((.45,.85))
    b=mix((.85,.45))
    print('break-even',root(lambda x:a(x)-b(x),0,1))
    mix((.65,.65))
    demand()
    forecast()
    check_forecast()
