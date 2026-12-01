"""Quality metrics computed from exported RGB8 and diagnostic arrays, not from hidden buffers."""
import numpy as np
from scipy.ndimage import binary_dilation, laplace
from skimage.color import rgb2lab, deltaE_ciede2000
from skimage.metrics import structural_similarity

FLOAT_MAPS=('illumination_map','transmission_map','gain_map','rollback_alpha_map')
MASKS=('status_bitmask','validity_class')

def stats(x):
    x=np.asarray(x); good=x[np.isfinite(x)]; out={'nonfinite':int(x.size-good.size)}
    if good.size: out.update(min=float(good.min()),max=float(good.max()),mean=float(good.mean(dtype=np.float64)),p05=float(np.percentile(good,5)),p95=float(np.percentile(good,95)))
    return out

def lin(x):
    x=x.astype(np.float32)/255;return np.where(x<=.04045,x/12.92,((x+.055)/1.055)**2.4)

def luma(x):return lin(x)@np.array([.2126,.7152,.0722],np.float32)

def psnr(x,y,mask=None):
    d=x.astype(np.float64)-y.astype(np.float64)
    if mask is not None:d=d[mask]
    if not d.size:return None
    m=float(np.mean(d*d));return None if m==0 else float(10*np.log10(255**2/m))

def fidelity(x,y,observable):
    d=x.astype(np.float64)-y.astype(np.float64); de=deltaE_ciede2000(rgb2lab(x/255.),rgb2lab(y/255.));
    a={'psnr_db':psnr(x,y),'exact_rgb_match':bool(np.array_equal(x,y)), 'mae':float(np.abs(d).mean()),'ssim':float(structural_similarity(x,y,channel_axis=-1,data_range=255)), 'delta_e00_mean':float(de.mean()), 'delta_e00_p95':float(np.percentile(de,95)), 'observable_fraction':float(observable.mean())}
    if observable.any():a.update(observable_psnr_db=psnr(x,y,observable),observable_delta_e00_mean=float(de[observable].mean()),observable_delta_e00_p95=float(np.percentile(de[observable],95)))
    # Fixed-threshold linear-luminance gradient support; proxy, not AED/subpixel ground truth.
    gx,gy=np.gradient(luma(x)); rx,ry=np.gradient(luma(y));g=np.hypot(gx,gy);r=np.hypot(rx,ry); e=(g>=.008)&observable;ref=(r>=.008)&observable
    a['edge_recall_proxy']=float((ref&binary_dilation(e,iterations=1)).sum()/ref.sum()) if ref.any() else None
    a['edge_precision_proxy']=float((e&binary_dilation(ref,iterations=1)).sum()/e.sum()) if e.any() else None
    a['gradient_reversal_fraction']=float(((gx*rx+gy*ry<0)&ref&e).sum()/ref.sum()) if ref.any() else None
    # Full-image high-frequency energy ratio; not a validated microtexture retention metric.
    tex=np.square(laplace(luma(x)));truth=np.square(laplace(luma(y)));den=float(truth[observable].mean()) if observable.any() else 0
    a['laplacian_energy_ratio_proxy']=float(tex[observable].mean()/den) if den>1e-12 else None
    return a

def evaluate(inp,out,maps,ref=None,truth=None,illuminant=None,diagnostics=None):
    x=inp[...,:3];y=out[...,:3];m=maps['status_bitmask'];v=maps['validity_class'];expected=x>=254;full=expected.all(axis=2);under=(x<=2).all(axis=2);observed=~(expected.any(axis=2)|under)
    new=(y>=254)&~expected; expected_bits=expected[...,0].astype('u1')+2*expected[...,1]+4*expected[...,2]
    report={'input_mean_linear_luminance':float(luma(x).mean()),'output_mean_linear_luminance':float(luma(y).mean()),'changed_pixel_fraction':float(np.any(x!=y,axis=2).mean()),'mean_abs_rgb_change':float(np.abs(x.astype('i2')-y.astype('i2')).mean()),'new_encoded_clip_channel_fraction':float(new.mean()),'encoded_clip_bit_mismatch_pixels':int(((m&7)!=expected_bits).sum()),'full_encoded_clip_pixels':int(full.sum()),'full_encoded_clip_invalid_missed':int((full&(((m&128)==0)|(v!=5))).sum()),'underexposed_bit_mismatch_pixels':int((((m&8)!=0)!=under).sum()),'full_encoded_clip_rgb_changed':int((full&np.any(x!=y,axis=2)).sum()),'validity_counts':{str(i):int((v==i).sum()) for i in range(6)},'status_bit_counts':{str(i):int(((m&(1<<i))!=0).sum()) for i in range(8)},'unknown_validity_count':int((v>5).sum()),'map_stats':{k:stats(maps[k]) for k in FLOAT_MAPS},'alpha_exact':bool(np.array_equal(inp[...,3],out[...,3])) if inp.shape[2]==4 else None}
    if truth is not None:
        physical=truth['physical_clipped'];report['physical_clip_channel_fraction']=float(physical.mean());report['physical_full_clip_pixels']=int(physical.all(axis=2).sum());report['physical_full_clip_invalid_missed']=int((physical.all(axis=2)&((m&128)==0)).sum());observed &= ~physical.any(axis=2)
    if ref is not None:
        report['input_quality']=fidelity(x,ref[...,:3],observed);report['output_quality']=fidelity(y,ref[...,:3],observed)
        a=report['input_quality']['psnr_db'];b=report['output_quality']['psnr_db'];report['psnr_gain_db']=b-a if a is not None and b is not None else None
    if illuminant is not None and diagnostics is not None:
        a=np.asarray(illuminant);b=np.asarray(diagnostics[1:4]);den=np.linalg.norm(a)*np.linalg.norm(b)
        report['illuminant_angular_error_deg']=float(np.degrees(np.arccos(np.clip(a@b/den,-1,1)))) if den>0 else None
    checks={'finite_maps':all(s['nonfinite']==0 for s in report['map_stats'].values()),'finite_diagnostics':bool(np.isfinite(diagnostics).all()),'known_validity':report['unknown_validity_count']==0,'encoded_clip_bits':report['encoded_clip_bit_mismatch_pixels']==0,'full_clipping_invalid':report['full_encoded_clip_invalid_missed']==0,'underexposed_bit':report['underexposed_bit_mismatch_pixels']==0,'alpha_preserved':report['alpha_exact'] is not False,'rollback_range':bool(np.all((maps['rollback_alpha_map']>=-1e-6)&(maps['rollback_alpha_map']<=1+1e-6))),'transmission_range':bool(np.all((maps['transmission_map']>=-1e-6)&(maps['transmission_map']<=1+1e-6))),'positive_gain':bool(np.all(maps['gain_map']>0))}
    report['contract_checks']=checks;report['contract_pass']=all(checks.values())
    report['quality_flags']={'full_encoded_clip_changed':report['full_encoded_clip_rgb_changed']>0,'new_encoded_clipping':report['new_encoded_clip_channel_fraction']>0,'psnr_regression':report.get('psnr_gain_db') is not None and report['psnr_gain_db']<0,'clean_reference_changed':ref is not None and np.array_equal(x,ref[...,:3]) and not np.array_equal(x,y)}
    return report

def parity(ref,out,rm,om):
    d=np.abs(ref.astype(np.int16)-out.astype(np.int16));p={'exact_image':bool(not d.any()),'max_channel_error_u8':int(d.max()),'mae_u8':float(d.mean()),'fraction_channels_gt1':float((d>1).mean()),'within_one_u8':bool(d.max()<=1)}
    for k in FLOAT_MAPS:
        a,b=rm[k],om[k];finite=np.isfinite(a)&np.isfinite(b);delta=np.abs(a[finite].astype(np.float64)-b[finite]);p[k]={'nonfinite_pairs':int(a.size-finite.sum()),'max_abs':float(delta.max()) if delta.size else None,'mae':float(delta.mean()) if delta.size else None,'within_atol_1e-5_rtol_1e-4':bool(np.isfinite(a).all() and np.isfinite(b).all() and np.allclose(a,b,atol=1e-5,rtol=1e-4))}
    for k in MASKS:p[k]={'mismatched_pixels':int((rm[k]!=om[k]).sum()),'mismatch_fraction':float((rm[k]!=om[k]).mean())}
    return p
