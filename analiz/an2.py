import numpy as np, json, sys
from PIL import Image
R=sys.argv[1]
c=json.load(open(R+'/kalibrasyon/kalibrasyon.json'))
Rm=np.array(c['R_robot_from_kamera']); O=np.array(c['robot_orijini_kamerada_m'])
K=c['intrinsics']; fx,fy,cx,cy=K['fx'],K['fy'],K['ppx'],K['ppy']
def to_robot(u,v,z):
    P=np.stack([(u-cx)/fx*z,(v-cy)/fy*z,z],-1)
    return ((P-O)@Rm.T)*1000
cp=R+'/veri/realsense_yakalamalari/1701_sise_ilk_olcum'
img=Image.open(cp+'/color.png').convert('RGB'); D=np.load(cp+'/depth_m.npy')
hsv=np.array(img.convert('HSV')).astype(float); H=hsv[...,0]*180/255; S=hsv[...,1]; V=hsv[...,2]
mask=(H>=95)&(H<=130)&(S>=120)&(V>=60)
u0,v0=937,718
win=(slice(v0-40,v0+41),slice(u0-40,u0+41))
m=mask[win]
ys,xs=np.nonzero(m)
print('blob px',m.sum(),'bbox u',xs.min()+u0-40,xs.max()+u0-40,'v',ys.min()+v0-40,ys.max()+v0-40)
uu=xs+u0-40; vv=ys+v0-40
z=D[vv,uu]; ok=z>0
print('blob valid depth frac %.2f'%ok.mean())
P=to_robot(uu[ok],vv[ok],z[ok])
zr=P[:,2]
print('robot z of blob pixels: median %.1f, p75 %.1f, p90 %.1f, p95 %.1f, max %.1f, min %.1f'%tuple(np.percentile(zr,[50,75,90,95,100,0])))
# eroded mask
from scipy import ndimage
for it in (1,2,3,4):
    me=ndimage.binary_erosion(m,iterations=it)
    ys2,xs2=np.nonzero(me); z2=D[ys2+v0-40,xs2+u0-40]; ok2=z2>0
    if ok2.sum()==0: print('erode',it,'empty'); continue
    P2=to_robot(xs2[ok2]+u0-40,ys2[ok2]+v0-40,z2[ok2])
    print('erode %d: n=%d median z %.1f  p90 %.1f'%(it,ok2.sum(),np.median(P2[:,2]),np.percentile(P2[:,2],90)))
# depth profile across cap row
row=D[v0,u0-40:u0+41]
Pr=to_robot(np.arange(u0-40,u0+41),np.full(81,v0),row)
print('row profile robot z:',' '.join('%.0f'%t if r>0 else 'nan' for t,r in zip(Pr[:,2],row)))
print('mask row       :',''.join('#' if t else '.' for t in mask[v0,u0-40:u0+41]))
# known geometry: true cap top ~182.4 robot z. table -9.3 => height ~191.7
# where is the blob centroid in robot (median depth) and with true height?
uc,vc=uu.mean(),vv.mean()
zc=np.median(z[ok])
Pm=to_robot(np.array(uc),np.array(vc),np.array(zc))
print('centroid px (%.1f,%.1f) depth med %.4f -> robot %s'%(uc,vc,zc,Pm.round(1)))
# intersect pixel ray with plane z_robot = 182.4
cam=(Rm@(-O))*1000
ray_c=np.array([(uc-cx)/fx,(vc-cy)/fy,1.0]); ray_r=Rm@ray_c
t=(182.4-cam[2])/ray_r[2]; Pt=cam+t*ray_r
print('same pixel with true cap height 182.4 -> robot',Pt.round(1))
# save crop figure data
np.save('/tmp/an/cap_crop_depth.npy',D[win]); 
img.crop((u0-40,v0-40,u0+41,v0+41)).resize((324,324),Image.NEAREST).save('/tmp/an/cap_crop.png')
