"""Combine rate-matched points from two actual training runs and regenerate plots.
Run after sar_lic.py and sar_lic_first.py. The low-rate refinement is not needed.
"""
from pathlib import Path
import csv, shutil
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
P=Path(__file__).resolve().parent; O=P/'sar_results'; F=P/'first_results'
rows=list(csv.DictReader(open(O/'lic_rd.csv'))); first=list(csv.DictReader(open(F/'lic_rd.csv')))
for i,row in enumerate(rows):
 t=float(row['target_bpp'])
 if t<=1:
  rows[i]=next(x for x in first if float(x['target_bpp'])==t)
  for f in F.glob(f'lic_{t:g}bpp*'):shutil.copy2(f,O/f.name)
with open(O/'lic_rd.csv','w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
l=np.genfromtxt(O/'lic_rd.csv',delimiter=',',skip_header=1);j=np.genfromtxt(O/'jpeg_rd.csv',delimiter=',',skip_header=1);j=j[np.argsort(j[:,1])]
plt.figure(figsize=(7.6,4.8));plt.plot(j[:,1],j[:,3],'-',label='JPEG (file bpp)');plt.plot(l[:,3],l[:,5],'o-',label='LIC (estimated entropy bpp)');plt.xlabel('Bit rate (bits/pixel)');plt.ylabel('PSNR (dB)');plt.title('Rate–distortion: two SAR images');plt.grid(alpha=.3);plt.xlim(0,3.2);plt.legend();plt.tight_layout();plt.savefig(O/'sar_rd_curve.png',dpi=200);plt.close()
fig,axes=plt.subplots(2,7,figsize=(14,4.5))
for i,f in enumerate(['Gotcha435588.webp','Gotcha435918.webp']):
 axes[i,0].imshow(Image.open(P/f).convert('L'),cmap='gray',vmin=0,vmax=255);axes[i,0].set_title('Original')
 for k,row in enumerate(l):
  t=row[0];axes[i,k+1].imshow(Image.open(O/f'lic_{t:g}bpp_image{i+1}.png'),cmap='gray',vmin=0,vmax=255);axes[i,k+1].set_title(f'{t:g} bpp')
 for ax in axes[i]:ax.axis('off')
fig.tight_layout();fig.savefig(O/'sar_reconstructions.png',dpi=160);plt.close(fig)
for row in l:
 near=j[np.argmin(abs(j[:,1]-row[3]))]; print('LIC',row.tolist(),'JPEG',near.tolist())
