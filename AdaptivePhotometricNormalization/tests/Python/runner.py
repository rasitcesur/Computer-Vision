import sys, time, os
from pathlib import Path
import numpy as np
sys.path.insert(0,os.environ.get('APN_EXTENSION_DIR',str(Path(__file__).resolve().parents[2]/'Python')))
from _apn import AdaptivePhotometricNormalization
src,out,w,h,c,warm,runs=sys.argv[1:]; w,h,c,warm,runs=map(int,(w,h,c,warm,runs));out=Path(out);out.mkdir(parents=True,exist_ok=True)
image=np.fromfile(src,dtype=np.uint8).reshape(h,w,c);engine=AdaptivePhotometricNormalization();times=[];result=None
for i in range(warm+runs):
    result=None;start=time.perf_counter_ns();result=engine.normalize_with_diagnostics(image);elapsed=(time.perf_counter_ns()-start)/1e6
    if i>=warm: times.append(elapsed)
(out/'timings.txt').write_text('\n'.join(map(str,times))+'\n')
for key in ['normalized_image','illumination_map','transmission_map','gain_map','rollback_alpha_map','status_bitmask','validity_class']:
    result[key].astype('<f4' if result[key].dtype.kind=='f' else 'u1',copy=False).tofile(out/(('image' if key=='normalized_image' else key)+'.bin'))
(out/'diagnostics.txt').write_text('\n'.join(map(str,[result['estimated_sigma'],*result['estimated_illuminant'],*result['estimated_airlight'],result['applied_polarizer_strength']]))+'\n')
