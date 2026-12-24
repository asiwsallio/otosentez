import numpy as np, json, sys
R=sys.argv[1]
c=json.load(open(R+'/kalibrasyon/kalibrasyon.json'))
Rm=np.array(c['R_robot_from_kamera']); O=np.array(c['robot_orijini_kamerada_m'])
cam=(Rm@(-O))*1000
def reproj(P,ztrue):
    P=np.array(P,float); d=P-cam; t=(ztrue-cam[2])/d[2]; return cam+t*d
pts={'A':([145.7,-290.1,166.6],-295.5,None),'B':([390.5,-165.5,169.5],-176.5,(396,400)),'D2':([295.5,-233.4,167.1],None,None)}
for k,(P,yt,xt) in pts.items():
    Q=reproj(P,182.4)
    s=f'{k}: RS {P} -> gercek yukseklikle {Q.round(1)}'
    if yt is not None: s+=f' | Y hatasi once {P[1]-yt:+.1f}, sonra {Q[1]-yt:+.1f}'
    if xt: s+=f' | X hatasi once {P[0]-xt[0]:+.1f}..{P[0]-xt[1]:+.1f}, sonra {Q[0]-xt[0]:+.1f}..{Q[0]-xt[1]:+.1f}'
    print(s)
# base screws check
print('taban merkezi tahmini', c['kontrol_taban_merkezi_tahmini_robot_mm'])
# Fit 2D similarity (scale s, rot th, translation) correction: true = s*Rot(th)*(meas - ref) + ref, ref fixed at (0,-200) (verified directly)
ref=np.array([0,-200.])
Aq=reproj([145.7,-290.1,166.6],182.4)[:2]; Bq=reproj([390.5,-165.5,169.5],182.4)[:2]
obs=[ (np.array([-11.2,-0.1]), np.array([0,0.]), (1,1)),   # base center est -> (0,0)
      (Bq, np.array([398.,-176.5]), (1,1)),
      (Aq, np.array([np.nan,-295.5]), (0,1)) ]
from scipy.optimize import least_squares
def f(p):
    s,th=p; Rt=np.array([[np.cos(th),-np.sin(th)],[np.sin(th),np.cos(th)]]); r=[]
    for m,t,w in obs:
        pr=s*Rt@(m-ref)+ref
        for i in range(2):
            if w[i]: r.append(pr[i]-t[i])
    return r
sol=least_squares(f,[1,0])
print('benzerlik duzeltmesi: olcek %.4f, donme %.2f deg, artiklar'%(sol.x[0],np.degrees(sol.x[1])),np.round(sol.fun,1))
# without base point
obs2=obs[1:]
def f2(p):
    s,th=p; Rt=np.array([[np.cos(th),-np.sin(th)],[np.sin(th),np.cos(th)]]); r=[]
    for m,t,w in obs2:
        pr=s*Rt@(m-ref)+ref
        for i in range(2):
            if w[i]: r.append(pr[i]-t[i])
    return r
sol2=least_squares(f2,[1,0]); print('taban noktasi olmadan: olcek %.4f, donme %.2f deg, artik'%(sol2.x[0],np.degrees(sol2.x[1])),np.round(sol2.fun,1))
# What rotation alone (about ref) would produce at base center
for th in (1.6,2.0,3.2):
    t=np.radians(th); print(f' {th} deg donme (ref etrafinda) -> taban merkezinde X kaymasi {200*np.sin(t):.1f} mm')
