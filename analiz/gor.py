import sys,cv2,numpy as np
sys.path[:0]=['/tmp/up/r/robot','/tmp/up/r/kalibrasyon']
import geometri as geo,yan_kamera as yk
ust=geo.Kamera.ust_kamera_json(); yan=yk.yan_kamera()[0]; Z=-9.335
print('ust merkez',ust.merkez, ust.fx, ust.bozulma if hasattr(ust,'bozulma') else '')
d=cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_5X5_100)
def kur(nx,ny,k,m,ilk):
    n=(nx*ny)//2; return cv2.aruco.CharucoBoard((nx,ny),k,m,d,np.arange(ilk,ilk+n))
rng=np.random.default_rng(0)
def dene(nx,ny,k,m,mer,bul=1.2):
    im={'ust':np.full((1080,1920),150,np.uint8),'yan':np.full((1080,1920),150,np.uint8)}; B=[]
    for j,(cx,cy) in enumerate(mer):
        b=kur(nx,ny,k,m,j*((nx*ny)//2)); B.append(b); s=8
        g=b.generateImage((nx*k*s,ny*k*s)); g=cv2.copyMakeBorder(g,64,64,64,64,cv2.BORDER_CONSTANT,value=255)
        h,w=g.shape
        def R(px,py): return [cx+(px-w/2)/s*-1, cy+(py-h/2)/s, Z]   # goruntude sag=-X, asagi=+Y
        src=np.float32([[0,0],[w,0],[w,h],[0,h]])
        for ad,kam in(('ust',ust),('yan',yan)):
            dst=np.float32(kam.izdusum(np.array([R(*p) for p in src])))
            H=cv2.getPerspectiveTransform(src,dst)
            ss=cv2.warpPerspective(cv2.GaussianBlur(g,(0,0),3),H,(1920,1080),flags=cv2.INTER_AREA,borderValue=0)
            mm=cv2.warpPerspective(np.full_like(g,255),H,(1920,1080))
            im[ad]=np.where(mm>127,ss,im[ad])
    for ad,i in im.items():
        x=cv2.GaussianBlur(i,(0,0),bul).astype(float)*.6+50+rng.normal(0,4,i.shape); x=x.clip(0,255).astype(np.uint8); im[ad]=x
        r=[]
        for b in B:
            c,ids,_,_=cv2.aruco.CharucoDetector(b).detectBoard(x); r.append(0 if ids is None else len(ids))
        print(nx,ny,k,m,mer,ad,'kose',r,'/',(nx-1)*(ny-1))
    return im
for p in((7,10,38,28),):
    for mer in([(-88.5,-300),(208.5,-300)],): im=dene(*p,mer)
print(); dene(10,7,40,30,[(0,-270)])
im=dene(7,10,40,30,[(-90,-290),(210,-290)])
cv2.imwrite('/tmp/w/gor.png',cv2.resize(np.hstack([im['ust'],im['yan']]),None,fx=.4,fy=.4,interpolation=cv2.INTER_AREA))
