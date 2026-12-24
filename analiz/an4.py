import numpy as np, re, sys, pandas as pd
R=sys.argv[1]
# E. side camera pinhole: scale vs distance
xc=-370
for x,s in [(146,3.4),(390,2.25),(145.7,3.5),(390,2.33)]:
    print(f'x={x}: olcek {s} px/mm, uzaklik {x-xc:.0f} mm -> f = {s*(x-xc):.0f} px')
f=np.mean([3.4*(146-xc),2.25*(390-xc)])
print('f ~ %.0f px; 31 mm kapak x=390 de %.1f px, x=400 de %.1f px (10 mm X farki = %.2f px)'%(f,f*31/(390-xc),f*31/(400-xc),f*31/(390-xc)-f*31/(400-xc)))
print('yatay goruş acisi ~ %.0f deg'%(2*np.degrees(np.arctan(960/f))))
# F. time per experiment from log
L=open(R+'/robot/beher_tasi.log',encoding='utf-8').read().splitlines()
t=[l[:19] for l in L]
ts=pd.to_datetime([x for x in t if re.match(r'\d{4}-',x)])
print('log suresi', ts.min(), ts.max())
df=pd.read_csv(R+'/veri/deneyler.csv')
print(df.groupby('deney').size())
print(df['sonuc'].str.contains('BASARILI|KAVRADI|hatasiz',case=False).sum(),'basarili satir;', df['sonuc'].str.contains('TUTMADI|KAVRAYAMADI').sum(),'basarisiz')
# grasp attempts
att=df[df['komut'].str.contains('kaldir_test|sise_tut.py|tutucu kapat',na=False)]
print(att[['saat','deney','sonuc']].to_string())
