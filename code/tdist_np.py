import math
def _betacf(a,b,x):
    MAXIT=300;EPS=3e-14;FPMIN=1e-300
    qab=a+b;qap=a+1;qam=a-1;c=1.0;d=1-qab*x/qap
    if abs(d)<FPMIN:d=FPMIN
    d=1/d;h=d
    for m in range(1,MAXIT+1):
        m2=2*m;aa=m*(b-m)*x/((qam+m2)*(a+m2));d=1+aa*d
        if abs(d)<FPMIN:d=FPMIN
        c=1+aa/c
        if abs(c)<FPMIN:c=FPMIN
        d=1/d;h*=d*c;aa=-(a+m)*(qab+m)*x/((a+m2)*(qap+m2));d=1+aa*d
        if abs(d)<FPMIN:d=FPMIN
        c=1+aa/c
        if abs(c)<FPMIN:c=FPMIN
        d=1/d;de=d*c;h*=de
        if abs(de-1)<EPS:break
    return h
def betainc(a,b,x):
    if x<=0:return 0.0
    if x>=1:return 1.0
    bt=math.exp(math.lgamma(a+b)-math.lgamma(a)-math.lgamma(b)+a*math.log(x)+b*math.log(1-x))
    return bt*_betacf(a,b,x)/a if x<(a+1)/(a+b+2) else 1-bt*_betacf(b,a,1-x)/b
def t_sf(tv,df):
    x=df/(df+tv*tv); p=0.5*betainc(df/2,0.5,x)
    return p if tv>0 else 1-p
def t_ppf(p,df):
    lo,hi=0.0,50.0
    for _ in range(200):
        mid=(lo+hi)/2
        if 1-t_sf(mid,df)<p: lo=mid
        else: hi=mid
    return (lo+hi)/2
