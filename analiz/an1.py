import numpy as np, json, sys
from PIL import Image
R=sys.argv[1]
c=json.load(open(R+'/kalibrasyon/kalibrasyon.json'))
Rm=np.array(c['R_robot_from_kamera']); O=np.array(c['robot_orijini_kamerada_m'])
n=np.array(c['masa_duzlemi_kamerada']['n']); d=c['masa_duzlemi_kamerada']['d']
K=c['intrinsics']; fx,fy,cx,cy=K['fx'],K['fy'],K['ppx'],K['ppy']
cam_robot=(Rm@(-O))*1000
print('kamera merkezi robotta mm', cam_robot.round(1))
def to_robot(u,v,z):
    P=np.stack([(u-cx)/fx*z,(v-cy)/fy*z,z],-1)
    return ((P-O)@Rm.T)*1000
def rgb_hsv(img):
    hsv=np.array(img.convert('HSV')).astype(float)
    return hsv[...,0]*180/255, hsv[...,1], hsv[...,2]
res={}
# A. table plane in robot frame per capture
import glob
caps=sorted(glob.glob(R+'/veri/realsense_yakalamalari/*'))+[R+'/kalibrasyon/data']
for cp in caps:
    D=np.load(cp+'/depth_m.npy')
    vs,us=np.mgrid[0:1080:4,0:1920:4]; z=D[vs,us]; ok=z>0
    P=to_robot(us[ok],vs[ok],z[ok])
    r=np.hypot(P[:,0],P[:,1])
    m=(np.abs(P[:,2]+9.3)<12)&(r<440)&(r>150)&(P[:,1]<-60)
    Q=P[m]
    A=np.c_[Q[:,0],Q[:,1],np.ones(len(Q))]
    coef,*_=np.linalg.lstsq(A,Q[:,2],rcond=None)
    rr=Q[:,2]-A@coef
    # robust refit
    k=np.abs(rr)<3*np.std(rr)
    coef,*_=np.linalg.lstsq(A[k],Q[k,2],rcond=None); rr=Q[k,2]-A[k]@coef
    tx=np.degrees(np.arctan(coef[0])); ty=np.degrees(np.arctan(coef[1]))
    name=cp.split('/')[-1]
    print(f'{name:32s} masa z = {coef[0]:+.5f}x {coef[1]:+.5f}y {coef[2]:+.2f} | egim x {tx:+.2f} deg, y {ty:+.2f} deg | RMS {np.sqrt(np.mean(rr**2)):.2f} mm | n={k.sum()}')
    # z at specific points
    for (x,y) in [(0,-200),(150,-300),(390,-170),(-150,-390)]:
        print('    z@(%d,%d)=%.2f'%(x,y,coef[0]*x+coef[1]*y+coef[2]))
    res[name]=dict(coef=coef.tolist(),rms=float(np.sqrt(np.mean(rr**2))))
# depth repeatability between captures (table region, same pixels)
D1=np.load(caps[0]+'/depth_m.npy'); D2=np.load(caps[1]+'/depth_m.npy')
reg=(slice(380,1000),slice(900,1700))
a,b=D1[reg],D2[reg]; ok=(a>0)&(b>0)&(np.abs(a-b)<0.02)
df=(a-b)[ok]*1000
print('1634 vs 1647 ayni pikseller (masa): ort %.2f mm, std %.2f mm, p95 |fark| %.2f'%(df.mean(),df.std(),np.percentile(np.abs(df),95)))
json.dump(res,open('/tmp/an/plane.json','w'))
