src=open('/tmp/w/masa.py').read().split("def dene")[0]; exec(src)
import json,sys
C=json.load(open('/tmp/up/r/kalibrasyon/kalibrasyon.json')); 
from scipy.spatial.transform import Rotation as Ro
def rotz(a): return np.array([[np.cos(a),-np.sin(a),0],[np.sin(a),np.cos(a),0],[0,0,1]])
def tahta(cx,cy,nx,ny,k):
    X,Y=np.meshgrid((np.arange(nx-1)-(nx-2)/2)*k,(np.arange(ny-1)-(ny-2)/2)*k); return np.c_[X.ravel(),Y.ravel(),0*X.ravel()],np.array([cx,cy,-9.3])
def gor(g,P):
    uv=proj(g,P); return (abs(uv[:,0])<930)&(abs(uv[:,1])<510)
D={'2xA3 7x10/40':[(-90,-290,7,10,40),(210,-290,7,10,40)],'1xA3 10x7/40':[(0,-270,10,7,40)],'1xA4 7x5/20':[(0,-270,7,5,20)],'3xA4 9x6/28':[(-110,-300,6,9,28),(80,-300,6,9,28),(60,-230,6,9,28)][:1]+[(75,-300,6,9,28)]+[(260,-270,6,9,28)],
'A3 13x9/30':[(0,-265,13,9,30)],'A3 kaydirilmis':[(40,-265,13,9,30)],'2xA3':[(-90,-265,9,13,30),(200,-265,9,13,30)]}
def sim(bs,dok=4,sd=.5,tut=0,st=.3,bask=.001,n=25,yk=True):
    E=[];gs=[gercek(c,k) for c,k in zip(cams,(.02,-.05))]
    say=None
    for _ in range(n):
        B=[tahta(*b) for b in bs]
        # her tahta kucuk rastgele durusla yapistirilir; dokunuslarla bulunur (2B katı)
        dur=[(rng.normal(0,3),rng.normal(0,3),rng.normal(0,.01)) for _ in B]
        W=[L@rotz(d[2]).T+o+[d[0],d[1],0] for (L,o),d in zip(B,dur)]
        obs=[[ (gor(g,w)) for w in W] for g in gs]
        uvs=[[proj(g,w)+rng.normal(0,.25,(len(w),2)) for w in W] for g in gs]
        say=[[int(m.sum()) for m in o] for o in obs]
        tch=[]
        for (L,o),w in zip(B,W):
            nxy=[0,len(L)-1,L[:,0].argmax(),L[:,0].argmin()]; idx=[np.argmin(((L-p)**2).sum(1)) for p in ([L[:,0].min(),L[:,1].min(),0],[L[:,0].max(),L[:,1].max(),0],[L[:,0].min(),L[:,1].max(),0],[L[:,0].max(),L[:,1].min(),0])][:dok]
            idx=[i for i in idx]; tch.append((idx,w[idx]+rng.normal(0,sd,(len(idx),3))))
        off=[np.array([45.,5,-60]),np.array([20.,10,-50])]
        G=[]
        if tut:
            for g,o in zip(gs,off):
                P=np.c_[rng.uniform(-150,170,tut),rng.uniform(-350,-190,tut),rng.uniform(90,260,tut)]
                R=Ro.from_euler('xyz',np.c_[180+rng.uniform(-15,15,tut),rng.uniform(-15,15,tut),rng.uniform(-35,35,tut)],degrees=True).as_matrix()
                G.append((P,R,proj(g,P+R@o+rng.normal(0,st,(tut,3)))+rng.normal(0,.4,(tut,2))))
        nb=len(B); s0=1+rng.normal(0,bask)*0
        def f(q):
            r=[]; ps=[q[:8],q[8:16]]; bp=q[16:16+4*nb].reshape(nb,4); of=q[16+4*nb:].reshape(-1,3)
            for j,((L,o),b) in enumerate(zip(B,bp)):
                w=L@rotz(b[2]).T+o+[b[0],b[1],b[3]]
                for i in range(2):
                    m=obs[i][j]
                    if m.sum()>=4: r.append(((proj(ps[i],w[m])-uvs[i][j][m])/.25).ravel())
                r.append(((w[tch[j][0]]-tch[j][1])/sd).ravel())
            r.append([(q[6]-1366)/5,(q[7]-.02)/.005,q[15]/.1])
            for i,(P,R,u) in enumerate(G): r+= [((proj(ps[i],P+R@of[i])-u)/.6).ravel(),(of[i]-off[i])/20]
            return np.concatenate(r)
        x0=np.r_[gs[0],gs[1],np.zeros(4*nb)]; sc=np.r_[np.tile(np.r_[np.ones(3)*.05,np.ones(3)*50,500,.1],2),np.tile([3,3,.01,1],nb)]
        if tut: x0=np.r_[x0,off[0],off[1]]; sc=np.r_[sc,np.ones(6)*10]
        q=least_squares(f,x0,x_scale=sc).x; ps=[q[:8],q[8:16]]
        for t in T: E.append(ucg(ps,[proj(g,t[None])[0]+rng.normal(0,.5,2) for g in gs])-t)
    E=np.array(E); return say,np.sqrt((E**2).mean(0)).round(2),round(float(np.percentile(np.linalg.norm(E,axis=1),95)),2)
if __name__=='__main__':
    for ad,b in D.items():
        for tut in(0,12): print(ad,'tutucu poz',tut,*sim(b,tut=tut),flush=True)
