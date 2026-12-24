import json,numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation as Ro
K=json.load(open('/tmp/w/kose.json'))
FX,FY,CX,CY=1366.56,1366.97,949.19,None
import sys;sys.path.insert(0,'/tmp/up/r/robot');import geometri as g,yan_kamera as yk
u=g.Kamera.ust_kamera_json(); y=yk.yan_kamera()[0]; IU=[u.fx,u.fy,u.cx,u.cy]
def prj(rv,C,I,k1,P):
    q=(P-C)@Ro.from_rotvec(rv).as_matrix(); n=q[:,:2]/q[:,2:]; r=(n**2).sum(1,keepdims=True); n=n*(1+k1*r); return n*[I[0],I[1]]+[I[2],I[3]]
def tahta(ids,sx,sy,p):  # p: x,y,aci ; robot: tahta x->-X, y->+Y
    ids=np.array(ids); a=(ids%6+1)*sx; b=(ids//6+1)*sy; c,s=np.cos(p[2]),np.sin(p[2]); X=-a*c-b*s*0; 
    ex=np.array([-c,-s]);ey=np.array([-s,c]); xy=np.array(p[:2])+a[:,None]*ex+b[:,None]*ey; return np.c_[xy,np.full(len(ids),-9.335)]
SX=36.857
def coz(sy_serbest=True,k1=True,cxcy=False):
    def ac(q): return q[:3],q[3:6]*100,q[6:9],q[9:12]*100,q[12]*1000,q[13],[q[14]*100,q[15]*100,q[16]],[q[17]*100,q[18]*100,q[19]],(q[20]*SX if sy_serbest else SX),(q[21:23]*100 if cxcy else np.zeros(2))
    def f(q,ayri=False):
        ru,Cu,ry,Cy,f_,k,bs,bl,sy,dc=ac(q); r=[]
        for kk,v in K.items():
            v=np.array(v); P=tahta(v[:,0].astype(int),SX,sy,bs if 'SAG' in kk else bl)
            e=(prj(ru,Cu,IU,0,P) if 'UST' in kk else prj(ry,Cy,[f_,f_,960+dc[0],540+dc[1]],k if k1 else 0,P))-v[:,1:]; r.append(e)
        if ayri: return {kk:round(float(np.sqrt((e**2).sum(1).mean())),2) for kk,e in zip(K,r)}
        # ust kamera pozunu eski kalibrasyona sabitle (gauge)
        return np.r_[np.concatenate(r).ravel(),(ru-ru0)*20,(Cu-Cu0)*.02]
    ru0=Ro.from_matrix(u.T[:3,:3] if hasattr(u,'T') else u.R).as_rotvec(); Cu0=u.merkez
    Ry=y.T[:3,:3] if hasattr(y,'T') else y.R
    q0=np.r_[ru0,Cu0/100,Ro.from_matrix(Ry).as_rotvec(),y.merkez/100,1.45,0,.445,-4.90,0,3.4,-4.9,0,1.,0,0]
    s=least_squares(f,q0,x_scale='jac'); q=s.x; ru,Cu,ry,Cy,f_,k,bs,bl,sy,dc=ac(q)
    a=Ro.from_rotvec(ry).as_matrix()[:,2]
    print('sy/sx %.4f'%(sy/SX),'yan f %.0f k1 %.3f'%(f_,k),'C',Cy.round(0),'egim %.1f'%np.degrees(np.arcsin(-a[2])),'dc',dc.round(0)); print('  hata px',f(q,True)); 
    for n,b in(('SAG',bs),('SOL',bl)):
        P=tahta([14,15,32,33,38,39],SX,sy,b); m=np.array(b[:2])+3.5*SX*np.array([-np.cos(b[2]),-np.sin(b[2])])+5*sy*np.array([-np.sin(b[2]),np.cos(b[2])]); print('  ',n,'merkez',m.round(1),'donme %.2f'%np.degrees(b[2]))
    return q
print([a for a in dir(u) if not a.startswith('_')])
coz(); coz(cxcy=True)
