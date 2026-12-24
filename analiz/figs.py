import numpy as np, json, sys, re
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
R=sys.argv[1]; OUT='/tmp/an/fig/'
B1,B2,B3,G='#257de0','#f47230','#00b894','#8a8a8a'
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'axes.grid':True,'grid.color':'#e6e6e6','grid.linewidth':0.6,'axes.edgecolor':'#999','axes.labelcolor':'#333','xtick.color':'#555','ytick.color':'#555'})
c=json.load(open(R+'/kalibrasyon/kalibrasyon.json'))
Rm=np.array(c['R_robot_from_kamera']); O=np.array(c['robot_orijini_kamerada_m'])
K=c['intrinsics']; fx,fy,cx,cy=K['fx'],K['fy'],K['ppx'],K['ppy']
def to_robot(u,v,z):
    P=np.stack([(u-cx)/fx*z,(v-cy)/fy*z,z],-1); return ((P-O)@Rm.T)*1000
# 1 cap profile
D=np.load(R+'/veri/realsense_yakalamalari/1701_sise_ilk_olcum/depth_m.npy')
u0,v0=937,718; us=np.arange(u0-60,u0+61); dd=D[v0,us].astype(float); P=to_robot(us,np.full(us.size,v0),dd); P[dd<=0]=np.nan
x=(us-u0)/1.55
fig,ax=plt.subplots(figsize=(7,3.6))
ax.plot(x,P[:,2],color=B1,lw=2,label='RealSense (15 kare medyanı)')
ax.axhline(182.4,color=B2,lw=2,ls='--'); ax.text(-38,185,'gerçek kapak üstü ≈ 182 mm (yan kamera)',color='#333')
ax.axhline(-9.3,color=G,lw=1.5); ax.text(-38,-4,'masa −9,3 mm',color='#333')
ax.axvspan(-14.5,14.5,color=B1,alpha=0.08); ax.text(-14,10,'kapak (≈ 29 mm)',color='#333')
ax.set_xlabel('kapak merkezinden uzaklık (mm, yaklaşık)'); ax.set_ylabel('robot z (mm)')
ax.set_title('Kapağın en yüksek noktası bile ≈ 17 mm alçak ölçülüyor (D2, 17:01)',loc='left',fontsize=11)
ax.set_ylim(-20,200); fig.tight_layout(); fig.savefig(OUT+'1_kapak_derinlik.png',dpi=150)
# 2 workspace & errors
fig,ax=plt.subplots(figsize=(7,5.2))
th=np.linspace(-np.pi,0.2,300)
for r,ls,l in [(400,'--','r = 400 (önerilen sınır)'),(434,':','r ≈ 434 (ölçülen erişim)')]:
    ax.plot(r*np.cos(th),r*np.sin(th),color=G,ls=ls,lw=1.2); 
ax.text(-385,-60,'400',color='#555'); ax.text(-445,15,'434',color='#555')
ax.plot(0,0,'s',color='#333',ms=8); ax.text(8,8,'taban',color='#333')
ax.plot(0,-200,'P',color='#333',ms=9); ax.text(8,-195,'referans (0, −200)',color='#333')
pts=[('A',(145.7,-290.1),(148.4,-291.2),(None,-295.5)),('B',(390.5,-165.5),(389.1,-168.3),(398,-176.5))]
for nm,m,q,t in pts:
    tx=t[0] if t[0] else q[0]
    ax.plot(*m,'o',color=B1,ms=8); ax.plot(*q,'o',color=B3,ms=8); ax.plot(tx,t[1],'x',color=B2,ms=10,mew=2.5)
    ax.text(m[0]+6,m[1]+8,nm,color='#333',fontsize=11)
ax.plot(-11.2,-0.1,'o',color=B1,ms=8)
ax.annotate('taban merkezi tahmini (−11,2, −0,1)',(-11.2,-0.1),(-330,70),arrowprops=dict(arrowstyle='-',color=G),color='#333')
ax.plot([],[],'o',color=B1,label='RealSense + kalibrasyon'); ax.plot([],[],'o',color=B3,label='aynı piksel, gerçek kapak yüksekliğiyle')
ax.plot([],[],'x',color=B2,mew=2.5,label='doğrulanan konum (yan kamera / operatör)')
ax.legend(loc='lower left',frameon=False); ax.set_aspect('equal'); ax.set_xlim(-450,450); ax.set_ylim(-460,110)
ax.set_xlabel('robot X (mm)'); ax.set_ylabel('robot Y (mm)')
ax.set_title('Hata uzak bölgede büyüyor: B’de Y −11 mm, X ≈ −8 mm',loc='left',fontsize=11)
fig.tight_layout(); fig.savefig(OUT+'2_hata_haritasi.png',dpi=150)
# 2b zoom B
fig,ax=plt.subplots(figsize=(4.2,3.6))
ax.plot(390.5,-165.5,'o',color=B1,ms=9); ax.plot(389.1,-168.3,'o',color=B3,ms=9); ax.plot([396,400],[-176.5,-176.5],color=B2,lw=3); ax.plot(398,-176.5,'x',color=B2,ms=10,mew=2.5)
ax.annotate('',(389.1,-168.3),(390.5,-165.5),arrowprops=dict(arrowstyle='->',color=G))
ax.text(391,-164,'RealSense',color='#333'); ax.text(376,-170.5,'yükseklik\ndüzeltmesi',color='#333'); ax.text(393,-179.5,'kavranan / gerçek X 396–400',color='#333')
ax.set_aspect('equal'); ax.set_xlim(372,410); ax.set_ylim(-182,-160); ax.set_title('B noktası yakın plan (mm)',loc='left',fontsize=11)
fig.tight_layout(); fig.savefig(OUT+'2b_B_yakin.png',dpi=150)
# 3 dry run timeline
L=open(R+'/robot/beher_tasi.log',encoding='utf-8').read().splitlines()
ev=[]
for i,l in enumerate(L):
    if 'Kontrolcu sifirlandi' in l:
        ok=any('Kuru calistirma tamam' in L[j] for j in range(i+1,min(i+3,len(L))))
        h,mi,s=map(int,l[11:19].split(':')); ev.append((h*60+mi+s/60,ok))
fig,ax=plt.subplots(figsize=(7,2.4))
t=np.array([e[0] for e in ev]); o=np.array([e[1] for e in ev])
ax.scatter(t[o],np.ones(o.sum()),color=B3,s=60,label=f'tamamlandı ({o.sum()})',zorder=3)
ax.scatter(t[~o],np.zeros((~o).sum()),color=B2,s=60,marker='X',label=f'atlandı ({(~o).sum()})',zorder=3)
ax.set_yticks([0,1]); ax.set_yticklabels(['atlandı','tamam']); ax.set_ylim(-0.6,1.6)
xt=np.arange(16*60+50,17*60+56,10); ax.set_xticks(xt); ax.set_xticklabels([f'{int(v//60)}:{int(v%60):02d}' for v in xt])
ax.legend(loc='upper left',frameon=False,ncol=2); ax.set_title('Kuru çalıştırma 35 denemenin 26’sında atlandı',loc='left',fontsize=11)
fig.tight_layout(); fig.savefig(OUT+'3_kuru_calistirma.png',dpi=150)
# 4 table z drift
pl=json.load(open('/tmp/an/plane.json'))
names=['data','1634_referans_canli_derinlik','1647_sahne_tasima_oncesi','1653_hava_kosusu_sonrasi','1701_sise_ilk_olcum','1706_ilk_deneme_sonrasi']
lab=['16:15\nkalibrasyon','16:34','16:47','16:53','17:01','17:06']
zr=[pl[n]['coef'][0]*0+pl[n]['coef'][1]*-200+pl[n]['coef'][2] for n in names]
fig,ax=plt.subplots(figsize=(6,2.8))
ax.plot(range(6),zr,'o-',color=B1,lw=2,ms=8); ax.axhline(-9.3,color=G,ls='--'); ax.text(3.2,-9.0,'robottan okunan masa −9,3',color='#333')
for i,v in enumerate(zr): ax.text(i,v-0.7,f'{v:.1f}',ha='center',color='#333')
ax.set_xticks(range(6)); ax.set_xticklabels(lab); ax.set_ylabel('masa z, (0,−200) (mm)'); ax.set_ylim(-16.5,-8)
ax.set_title('Kamera ısındıkça masa ≈ 4 mm daha derin okunuyor',loc='left',fontsize=11)
fig.tight_layout(); fig.savefig(OUT+'4_derinlik_kaymasi.png',dpi=150)
print('ok')
