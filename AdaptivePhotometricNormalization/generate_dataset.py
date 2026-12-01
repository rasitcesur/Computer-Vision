"""Deterministic synthetic photometric fixtures. Real JPEGs are supplied separately."""
from pathlib import Path
import json, hashlib
import numpy as np
from PIL import Image
ROOT=Path(__file__).resolve().parent
D=ROOT/'dataset'; N=256

def encode(a):
    a=np.clip(a,0,1);return np.floor(255*np.where(a<=.0031308,12.92*a,1.055*a**(1/2.4)-.055)+.5).astype(np.uint8)
def save(a,path):
    path.parent.mkdir(parents=True,exist_ok=True);Image.fromarray(a).save(path)
def main():
    rng=np.random.default_rng(20261201); y,x=np.mgrid[:N,:N]; u=x/(N-1);v=y/(N-1)
    scenes={}
    chart=np.empty((N,N,3)); colors=np.array([[.025,.025,.025],[.09,.09,.09],[.25,.25,.25],[.72,.72,.72],[.60,.11,.08],[.08,.45,.12],[.07,.16,.65],[.75,.56,.10],[.40,.16,.48],[.09,.50,.56],[.30,.19,.12],[.63,.40,.24]])
    chart[:]=colors[np.minimum(y//86,2)*4+np.minimum(x//64,3)];scenes['color_chart']=chart
    geo=np.full((N,N,3),.23);geo[x<80]=[.035,.035,.035];geo[(x>105)&(y<140)]=[.63,.63,.63];geo[(x-165)**2+(y-179)**2<40**2]=[.45,.12,.08];geo[(abs(x-0.42*y-32)<1.2)&(y>40)]=[.12,.12,.12];scenes['geometry_black_white']=geo
    tex=(.23+.065*np.sin(2*np.pi*x/7)*np.sin(2*np.pi*y/11)+.014*np.cos(2*np.pi*x/3))[...,None]*np.array([1,.83,.65]);tex=np.where((x>130)[...,None],tex*np.array([.6,1.3,1.6]),tex);scenes['fine_texture']=tex
    micro=np.full((N,N,3),.28);micro[(x>y*.37+100)]=[.38,.33,.29]
    for i,width in enumerate(range(1,6)):
        xx=18+i*41;micro[55:205,xx:xx+width]-=.032;micro[35:35+width,xx:xx+24]+=.045
    scenes['microstructure']=micro
    cases=[]
    for name,ref in scenes.items():
        refpath=D/'clean'/f'{name}.png';save(encode(ref),refpath)
        hard=np.where(x<128,.22,1.)[...,None];soft=(.20+.80/(1+np.exp(-(x-128)/10)))[...,None];gradient=(.23+.88*u)[...,None];vignette=np.clip(1-.90*((u-.5)**2+(v-.5)**2)*2,.16,1)[...,None]
        spot=np.exp(-((u-.70)**2+(v-.28)**2)/.014)[...,None];mix=np.stack([.55+.6*u,.80+0*u,1.12-.68*u],axis=2)
        cast=np.array([.72,1.,.53]); low=ref*.18;noise=lambda a: rng.poisson(np.clip(a,0,None)*400)/400+rng.normal(0,.0025,a.shape)
        # Clipping fixtures set exact channel counts in a known region; no unique physical recovery is assumed.
        partial=ref.copy();partial[40:110,65:140,0]=1.25;partial[110:165,65:140,:2]=1.25
        full=ref.copy();full[50:125,65:145,:]=1.5
        variants={'clean_control':ref,'illumination_gradient':ref*gradient,'hard_shadow':ref*hard,'soft_shadow':ref*soft,'color_cast':ref*cast,'mixed_illuminants':ref*mix,'vignetting':ref*vignette,'glare_proxy':ref*(1-.45*spot)+.68*spot*np.array([1,.94,.83]),'partial_clipping':partial,'full_clipping':full,'low_light_noise':noise(low),'combined':noise(ref*soft*mix+.45*spot)}
        for kind,im in variants.items():
            ident=f'{name}__{kind}'; path=D/'synthetic'/f'{ident}.png';save(encode(im),path)
            clip=(im>=1);truth=D/'truth'/f'{ident}.npz';truth.parent.mkdir(exist_ok=True);np.savez_compressed(truth,physical_clipped=clip,physical_underflow=im<0)
            cases.append(dict(id=ident,kind=kind,input=str(path.relative_to(ROOT)),reference=str(refpath.relative_to(ROOT)),truth=str(truth.relative_to(ROOT)),group='synthetic',illuminant=cast.tolist() if kind=='color_cast' else None))
    # Alpha values are deliberately non-constant. Alpha is not part of color quality metrics.
    ref=encode(scenes['microstructure']); rgba=np.dstack([ref,np.floor(u*255+.5).astype(np.uint8)]); p=D/'synthetic'/'rgba_control.png';save(rgba,p)
    cases.append(dict(id='rgba_control',kind='alpha_preservation',input=str(p.relative_to(ROOT)),reference=str(p.relative_to(ROOT)),group='synthetic'))
    for name in ('city','forest','glow_outdoor'):
        p=D/'real'/f'{name}.jpg';cases.append(dict(id=name,kind='real_no_reference',input=str(p.relative_to(ROOT)),reference=None,group='real'))
    (D/'manifest.json').write_text(json.dumps(dict(version='1.0.0',seed=20261201,synthetic_size=[N,N],cases=cases),indent=2)+'\n')
if __name__=='__main__':main()
