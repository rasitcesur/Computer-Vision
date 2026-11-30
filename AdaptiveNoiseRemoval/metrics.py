import numpy as np
from PIL import Image
from pathlib import Path

def read_image(path: Path):
    arr = np.array(Image.open(path))
    if arr.ndim == 3 and arr.shape[2] > 3:
        arr = arr[:, :, :3]
    return arr.astype(np.float32)


def psnr(ref, img):
    mse = np.mean((ref - img) ** 2)
    if mse <= 1e-12:
        return 99.0
    return 20.0 * np.log10(255.0 / np.sqrt(mse))


def mae(ref, img):
    return float(np.mean(np.abs(ref - img)))


def ssim_simple(ref, img):
    ref = ref.astype(np.float64)
    img = img.astype(np.float64)
    if ref.ndim == 2:
        ref = ref[..., None]
        img = img[..., None]
    scores = []
    c1 = (0.01 * 255) ** 2
    c2 = (0.03 * 255) ** 2
    for ch in range(ref.shape[2]):
        x = ref[..., ch]
        y = img[..., ch]
        mux = x.mean(); muy = y.mean()
        sigx = x.var(); sigy = y.var()
        sigxy = ((x - mux) * (y - muy)).mean()
        num = (2 * mux * muy + c1) * (2 * sigxy + c2)
        den = (mux * mux + muy * muy + c1) * (sigx + sigy + c2)
        scores.append(num / den)
    return float(np.mean(scores))


def sha256(path: Path):
    import hashlib
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


