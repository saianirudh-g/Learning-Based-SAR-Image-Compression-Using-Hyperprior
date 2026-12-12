from pathlib import Path
import io,csv,math
import numpy as np
from PIL import Image
import torch
from torch import nn
import torch.nn.functional as F
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
P=Path(__file__).resolve().parent; O=P/'sar_results'; O.mkdir(exist_ok=True)
torch.manual_seed(42); torch.set_num_threads(3); rng=np.random.default_rng(42)
X=torch.tensor(np.stack([np.asarray(Image.open(P/f).convert('L'),dtype=np.float32)/255 for f in ['Gotcha435588.webp','Gotcha435918.webp']]))[:,None]
T=[3.,2.5,2.,1.5,1.,.5]
def net(a,b,c):return nn.Sequential(nn.Conv2d(a,b,3,padding=1),nn.LeakyReLU(.1),nn.Conv2d(b,c,3,padding=1))
def prob(v,m,s):
 s=F.softplus(s)+.04
 return (torch.sigmoid((v+.5-m)/s)-torch.sigmoid((v-.5-m)/s)).clamp_min(1e-9)
class LIC(nn.Module):
 def __init__(self):
  super().__init__(); self.a=net(4,16,4);self.s=net(4,16,4);self.ha=nn.Conv2d(4,4,3,stride=2,padding=1);self.hs=net(4,16,8);self.ctx=net(2,12,4);self.zmu=nn.Parameter(torch.zeros(1,4,1,1));self.zscale=nn.Parameter(torch.zeros(1,4,1,1));self.register_buffer('H',torch.tensor([[1,1,1,1],[1,-1,1,-1],[1,1,-1,-1],[1,-1,-1,1]],dtype=torch.float32)[:,:,None,None]/2)
  for m in [self.a[-1],self.s[-1],self.ha,self.hs[-1],self.ctx[-1]]:nn.init.zeros_(m.weight);nn.init.zeros_(m.bias)
  with torch.no_grad():self.hs[-1].bias[4:]=1.
 def forward(self,x,q=1.,training=False):
  Q=lambda v:(v+(torch.round(v)-v).detach()) if training=="ste" else (v+torch.rand_like(v)-.5 if training else torch.round(v))
  u=F.pixel_unshuffle(x-.5,2);y=(F.conv2d(u,self.H)+self.a(u))*8/q;z=Q(self.ha(y));h=self.hs(F.interpolate(z,size=y.shape[-2:],mode='nearest'));m,s=h[:,:4],h[:,4:];y1=Q(y[:,:2]);y2=Q(y[:,2:]);c=self.ctx(y1)
  r=-(torch.log2(prob(z,self.zmu,self.zscale)).sum()+torch.log2(prob(y1,m[:,:2],s[:,:2])).sum()+torch.log2(prob(y2,m[:,2:]+c[:,:2],s[:,2:]+c[:,2:])).sum())/x.numel()
  v=torch.cat([y1,y2],1)*q/8;rec=(F.pixel_shuffle(F.conv2d(v,self.H.transpose(0,1))+self.s(v),2)+.5).clamp(0,1)
  return rec,r
def patches():
 out=[]
 for _ in range(6):
  i=int(rng.integers(2));a,b=rng.integers(0,225,size=2);p=X[i,:,a:a+32,b:b+32]
  if rng.random()<.5:p=p.flip(-1)
  if rng.random()<.5:p=p.flip(-2)
  out.append(p)
 return torch.stack(out)
@torch.no_grad()
def measure(model,q):
 rec,r=model(X,q);rec=(rec*255).round()/255;d=(rec-X).square().mean().item();return r.item(),d,rec
def calibrate(model,target):
 best=None
 # Search the range first: conditional entropy can be non-monotonic.
 candidates=np.geomspace(.08,64,33)
 rates=[]
 for q in candidates:
  r,d,rec=measure(model,float(q));rates.append(r)
  if best is None or abs(r-target)<abs(best[1]-target):best=(float(q),r,d,rec)
 crossings=[i for i in range(len(rates)-1) if (rates[i]-target)*(rates[i+1]-target)<=0]
 if not crossings:return best
 i=min(crossings,key=lambda i:abs(np.log(candidates[i]/best[0])))
 low,high=candidates[i],candidates[i+1]
 decreasing=rates[i]>rates[i+1]
 for _ in range(17):
  q=(low*high)**.5;r,d,rec=measure(model,q)
  if best is None or abs(r-target)<abs(best[1]-target):best=(q,r,d,rec)
  if (r>target)==decreasing:low=q
  else:high=q
 return best
def main():
 model=LIC();rows=[]
 for target in T:
  # Fix the rate-distortion multiplier for each operating point; alternate
  # training with quantization-step calibration. Warm-start from higher rate.
  lam={3.:5000.,2.5:3000.,2.:1500.,1.5:800.,1.:400.,.5:150.}[target]
  if target<=1.5:
   model=LIC();q0={1.5:1.8,1.:2.8,.5:4.5}[target]
  else:q0=calibrate(model,target)[0]
  opt=torch.optim.Adam(model.parameters(),lr=.001)
  for cycle in range(7 if target<=1.5 else 4):
   for step in range(120):
    x=patches();rec,r=model(x,q0,True);d=(rec-x).square().mean();loss=r+lam*d;opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(model.parameters(),5);opt.step()
   if target<=1.5:
    # Update gradually to avoid jumping to a region with an untrained prior.
    rr=measure(model,q0)[0];q0*=float(np.clip(np.exp(.55*(rr-target)),.8,1.25))
   else:q0=calibrate(model,target)[0]
  q,r,d,rec=calibrate(model,target);row=[target,lam,q,r,d,-10*math.log10(d)];rows.append(row);print('LIC',row,flush=True)
  torch.save({'state_dict':model.state_dict(),'q':q,'lambda':lam},O/f'lic_{target:g}bpp.pt')
  for i in range(2):Image.fromarray((rec[i,0].numpy()*255).round().astype('uint8')).save(O/f'lic_{target:g}bpp_image{i+1}.png')
 rows.sort()
 with open(O/'lic_rd.csv','w',newline='') as f:
  w=csv.writer(f);w.writerow(['target_bpp','lambda_normalized_mse','quant_step','estimated_bpp','mse_normalized','psnr_db']);w.writerows(rows)
 jpeg=[]
 for quality in range(1,101):
  total=0;err=0
  for a in X[:,0].numpy():
   im=Image.fromarray(np.rint(a*255).astype('uint8'));b=io.BytesIO();im.save(b,format='JPEG',quality=quality,optimize=True);total+=len(b.getvalue())*8;b.seek(0);dec=np.asarray(Image.open(b),dtype=np.float32)/255;err+=np.square(a-dec).sum(dtype=np.float64)
  r=total/X.numel();d=err/X.numel();jpeg.append([quality,r,d,-10*math.log10(d)])
 with open(O/'jpeg_rd.csv','w',newline='') as f:
  w=csv.writer(f);w.writerow(['quality','actual_bpp','mse_normalized','psnr_db']);w.writerows(jpeg)
 j=np.array(jpeg);l=np.array(rows);j=j[np.argsort(j[:,1])]
 plt.figure(figsize=(7.6,4.8));plt.plot(j[:,1],j[:,3],'-',label='JPEG (file bpp)');plt.plot(l[:,3],l[:,5],'o-',label='LIC (estimated entropy bpp)');plt.xlabel('Bit rate (bits/pixel)');plt.ylabel('PSNR (dB)');plt.title('Rate–distortion: two SAR images');plt.grid(alpha=.3);plt.xlim(0,3.2);plt.legend();plt.tight_layout();plt.savefig(O/'sar_rd_curve.png',dpi=200);plt.close()
 for a in l:print('JPEG nearest',a[0],j[np.argmin(abs(j[:,1]-a[3]))].tolist(),flush=True)
 fig,axes=plt.subplots(2,7,figsize=(14,4.5))
 for i in range(2):
  axes[i,0].imshow(X[i,0],cmap='gray',vmin=0,vmax=1);axes[i,0].set_title('Original')
  for k,t in enumerate(sorted(T)):
   a=np.asarray(Image.open(O/f'lic_{t:g}bpp_image{i+1}.png'));axes[i,k+1].imshow(a,cmap='gray',vmin=0,vmax=255);axes[i,k+1].set_title(f'{t:g} bpp')
  for ax in axes[i]:ax.axis('off')
 fig.tight_layout();fig.savefig(O/'sar_reconstructions.png',dpi=160);plt.close(fig)
if __name__=='__main__':main()
