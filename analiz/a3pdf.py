import cv2,numpy as np
from reportlab.pdfgen import canvas
from reportlab.lib.units import mm
from reportlab.lib.utils import ImageReader
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from PIL import Image
pdfmetrics.registerFont(TTFont('F','/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'))
d=cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_5X5_100)
c=canvas.Canvas('/mnt/project-files/robot-kol-baski/masa-damalari-A3.pdf',pagesize=(297*mm,420*mm)); c.setTitle('Masa damaları A3')
for ad,ilk in(('SAĞ dama',0),('SOL dama',35)):
    b=cv2.aruco.CharucoBoard((7,10),38.,28.,d,np.arange(ilk,ilk+35))
    c.drawImage(ImageReader(Image.fromarray(b.generateImage((7*532,10*532),marginSize=0,borderBits=1))),15.5*mm,20*mm,266*mm,380*mm)
    c.setFont('F',9)
    c.drawString(16*mm,408*mm,f'{ad} (işaret {ilk}-{ilk+34}). %100 ölçekle bas, "sığdır" seçme. Kareler 38 mm.')
    c.drawString(125*mm,10*mm,'Çizgi tam 100 mm olmalı.  Bu kenar robotun tabanına bakar.')
    c.setLineWidth(.4); c.line(16*mm,9*mm,116*mm,9*mm)
    for i in range(11): c.line((16+10*i)*mm,9*mm,(16+10*i)*mm,(14 if i%5==0 else 12)*mm)
    c.showPage()
c.save()
