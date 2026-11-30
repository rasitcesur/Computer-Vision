"""Native Cython wrapper smoke test (called by run_tests.py)."""
import json, sys, time, statistics
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'Python'))
from adaptive_edge import PyAdaptiveEdgeDetection
w,h=int(sys.argv[1]),int(sys.argv[2])
rgb=np.fromfile(sys.argv[3],dtype=np.uint8).reshape(h,w,3)
engine=PyAdaptiveEdgeDetection()
if sys.argv[5].startswith('global'): engine.spatialAdaptation=False
if sys.argv[5].endswith('_ridge'): engine.ridgeDetection=True
first=engine.applyCanny(rgb,'RGB',copy=True)
assert first.shape==(h,w) and np.isin(first,[0,1]).all()
packed=engine.applyCanny(rgb,'RGB',returnBitPacked=True,copy=True)
assert packed.shape==(h,(w+7)//8)
assert np.array_equal(np.unpackbits(packed,axis=1,bitorder='big')[:,:w],first)
for _ in range(int(sys.argv[6])): engine.applyCanny(rgb,'RGB')
ms=[]
for _ in range(int(sys.argv[7])):
    t=time.perf_counter(); result=engine.applyCanny(rgb,'RGB'); ms.append((time.perf_counter()-t)*1000)
    assert np.array_equal(first,result)
for y,x in zip(*np.nonzero(first)):
    assert np.isfinite(engine.getSubPixelX(int(x),int(y))) and np.isfinite(engine.getSubPixelY(int(x),int(y)))
first.tofile(sys.argv[4])
print(json.dumps(dict(samples_ms=ms,median_ms=statistics.median(ms),min_ms=min(ms),max_ms=max(ms),noise_std=engine.lastNoiseStd,effective_sigma=engine.lastEffectiveSigma,estimated_gradient_density=engine.lastEdgeDensity)))
