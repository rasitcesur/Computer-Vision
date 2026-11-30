"""Regression checks for native exception translation and borrowed map ownership."""
import gc, sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'Python'))
from adaptive_edge import PyAdaptiveEdgeDetection

def main():
    a=np.zeros((95,129,3),dtype=np.uint8); a[:,64:]=255
    eng=PyAdaptiveEdgeDetection(); saved=eng.applyCanny(a,'RGB'); expected=saved.copy()
    eng.applyCanny(np.zeros((160,160),dtype=np.uint8)); assert np.array_equal(saved,expected)
    assert np.array_equal(eng.applyCanny(a[...,::-1],'BGR'),expected)
    borrowed=eng.applyCanny(a,'RGB',copy=False); assert not borrowed.flags.writeable
    sliced=borrowed[:,1:]; del borrowed; gc.collect()
    try: eng.applyCanny(a,'RGB')
    except RuntimeError: pass
    else: raise AssertionError('live borrowed slice did not protect buffer')
    assert np.array_equal(sliced,expected[:,1:]); del sliced; gc.collect()
    assert np.array_equal(eng.applyCanny(a,'RGB'),expected)
    borrowed=eng.applyCanny(a,'RGB',copy=False); del eng; gc.collect(); assert np.array_equal(borrowed,expected)
    eng=PyAdaptiveEdgeDetection(); eng.sigma=0.0
    try: eng.applyCanny(a,'RGB')
    except ValueError: pass
    else: raise AssertionError('invalid sigma accepted')
    eng.autoSigma=True
    try: eng.applyCanny(a,'XYZ')
    except ValueError: pass
    else: raise AssertionError('invalid color order accepted')
    print('PASS: snapshot, noncontiguous array, borrowed slice, lifetime, exception translation, color validation')
if __name__=='__main__': main()
