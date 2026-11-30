
import argparse
import csv
import json
import os
import shutil
import subprocess
import sys
import time
import tempfile
import traceback
import platform
from datetime import datetime
from pathlib import Path
import zipfile

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent
DATASET = ROOT / "dataset" / "manifest.json"
RESULTS_DIR = ROOT / "results" / "runs"
DEFAULT_MSVC_CL = r"C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Tools\MSVC\14.34.31933\bin\Hostx64\x64\cl.exe"
LOG_PATH = None


def command_exists(cmd):
    return shutil.which(cmd) is not None


def run(cmd, cwd=None, env=None):
    print("[RUN]", " ".join(map(str, cmd)), flush=True)
    with LOG_PATH.open('a', encoding='utf-8') as log:
        log.write('COMMAND: ' + repr(cmd) + '\n'); log.flush()
        proc = subprocess.run(cmd, cwd=cwd, env=env, stdout=log, stderr=subprocess.STDOUT, timeout=1800)
        log.write('EXIT: ' + str(proc.returncode) + '\n')
        proc.check_returncode()
        return proc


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


def pinned_msvc(cl_path, log):
    """Initialize exactly the selected x64 MSVC toolset, including SDK and linker."""
    log.parent.mkdir(parents=True,exist_ok=True)
    notes=[]
    def note(message):
        notes.append(str(message))
        log.write_text('\n'.join(notes)+'\n',encoding='utf-8')
    cl=Path(cl_path)
    note('Requested compiler: '+str(cl))
    if not cl.is_file():
        raise RuntimeError(f'MSVC cl.exe not found: {cl}. Check --msvc-cl. See {log.name}')
    if cl.name.lower()!='cl.exe' or tuple(x.lower() for x in cl.parts[-4:-1])!=('bin','hostx64','x64'):
        raise RuntimeError('Expected an x64-host/x64-target MSVC path ending in bin/Hostx64/x64/cl.exe')
    toolset=cl.parents[3]; version=toolset.name
    vcvars=cl.parents[6]/'Auxiliary'/'Build'/'vcvars64.bat'
    note('Toolset: '+version); note('Environment script: '+str(vcvars))
    if not vcvars.is_file():
        raise RuntimeError(f'vcvars64.bat not found: {vcvars}. Repair Visual Studio C++ workload. See {log.name}')
    env={k.upper():v for k,v in os.environ.items()}
    # Prevent inherited compiler/linker options from silently altering benchmark flags.
    for k in ('CL','_CL_','LINK','_LINK_'):
        env.pop(k,None)
    # Run a separate cmd.exe process; never change the calling shell environment.
    with tempfile.TemporaryDirectory(prefix='anr_msvc_') as tmp:
        batch=Path(tmp)/'anr_msvc_env.cmd'
        batch.write_text('@echo off\ncall "'+str(vcvars)+'" -vcvars_ver='+version+'\nif errorlevel 1 exit /b 1\necho ANR_MSVC_ENV_BEGIN\nset\n',encoding='utf-8')
        proc=subprocess.run([env.get('COMSPEC','cmd.exe'),'/d','/c','anr_msvc_env.cmd'],cwd=tmp,env=env,capture_output=True,text=True,errors='replace',timeout=120)
    banner, marker, payload=proc.stdout.partition('ANR_MSVC_ENV_BEGIN')
    note('vcvars output: '+banner.strip()); note('vcvars exit: '+str(proc.returncode))
    if proc.stderr.strip(): note('vcvars stderr: '+proc.stderr.strip())
    if proc.returncode or not marker:
        raise RuntimeError(f'Could not initialize MSVC {version}. See {log.name}')
    vcenv={}
    for line in payload.splitlines():
        if '=' in line and not line.startswith('='):
            k,v=line.split('=',1); vcenv[k.upper()]=v
    def norm(path): return os.path.normcase(os.path.normpath(path))
    if norm(vcenv.get('VCTOOLSINSTALLDIR',''))!=norm(str(toolset)):
        note('Actual VCToolsInstallDir: '+vcenv.get('VCTOOLSINSTALLDIR','(missing)'))
        raise RuntimeError(f'vcvars selected a different toolset; expected {toolset}. See {log.name}')
    if not all(vcenv.get(k) for k in ('PATH','INCLUDE','LIB')):
        raise RuntimeError(f'Incomplete MSVC SDK environment. See {log.name}')
    env.update(vcenv)
    env['PATH']=str(cl.parent)+os.pathsep+env['PATH']
    link=cl.parent/'link.exe'
    if not link.is_file(): raise RuntimeError(f'MSVC linker not found: {link}')
    env['DISTUTILS_USE_SDK']='1'; env['MSSDK']='1'
    for k in ('VCTOOLSINSTALLDIR','WINDOWSSDKDIR','WINDOWSSDKVERSION','INCLUDE','LIB'):
        note(k+'='+env.get(k,'(missing)'))
    note('Selected cl.exe: '+str(cl)); note('Selected link.exe: '+str(link))
    return 'msvc',str(cl),env

def discover_cpp(requested, log, msvc_cl=None):
    if os.name=='nt' and requested in ('auto','msvc') and msvc_cl:
        return pinned_msvc(msvc_cl,log)
    env=os.environ.copy()
    notes=[]
    def note(message):
        notes.append(str(message))
        log.write_text('\n'.join(notes)+'\n',encoding='utf-8')
    if os.name=='nt' and requested in ('auto','msvc'):
        cl=shutil.which('cl.exe')
        if cl and env.get('INCLUDE') and env.get('LIB'):
            note('Initialized MSVC: '+cl)
            return 'msvc',cl,env
        # Same MSVC environment discovery used by setuptools for Python extensions.
        try:
            from setuptools._distutils._msvccompiler import _get_vc_env
            vcenv=_get_vc_env('x86_amd64' if sys.maxsize<=2**32 else 'amd64')
            env.update({k.upper():v for k,v in vcenv.items()})
            cl=shutil.which('cl.exe',path=env.get('PATH',''))
            if cl and env.get('INCLUDE') and env.get('LIB'):
                note('Discovered MSVC: '+cl)
                return 'msvc',cl,env
            note('MSVC environment returned without cl.exe, INCLUDE or LIB.')
        except Exception:
            note('MSVC auto-discovery failed:\n'+traceback.format_exc())
    if requested in ('auto','gcc'):
        gcc=shutil.which('g++')
        if gcc:
            note('GCC: '+gcc)
            return 'gcc',gcc,os.environ.copy()
        note('g++ not found on PATH.')
    note('No requested C++ compiler available.')
    raise RuntimeError('C++ compiler not found. Install Visual Studio Build Tools with Desktop development with C++ and Windows SDK, or open x64 Native Tools Command Prompt. For GCC, install MinGW-w64 and add g++ to PATH. See '+log.name)



def build_java():
    build_dir = ROOT / 'build' / 'java'
    build_dir.mkdir(parents=True, exist_ok=True)
    run(['javac', '-encoding', 'UTF-8', '-d', str(build_dir), str(ROOT/'Java/AdaptiveNoiseRemoval.java'), str(ROOT/'tests/Java/AnrJavaRunner.java')])
    return build_dir


def build_cpp(cpp_compiler, env=None):
    build_dir = ROOT / 'build' / 'cpp'
    build_dir.mkdir(parents=True, exist_ok=True)
    out = build_dir / ('anr_cpp_runner.exe' if os.name == 'nt' else 'anr_cpp_runner')
    src = [str(ROOT/'C++/AdaptiveNoiseRemoval.cpp'), str(ROOT/'tests/Cpp/anr_cpp_runner.cpp')]
    if Path(cpp_compiler).name.lower() in ('cl', 'cl.exe'):
        cmd = [cpp_compiler, '/std:c++17', '/O2', '/EHsc', '/arch:AVX2', '/I'+str(ROOT/'C++'), '/Fe:'+str(out)] + src
    else:
        cmd = [cpp_compiler, '-std=c++17', '-O3', '-mavx2', '-mfma', '-I'+str(ROOT/'C++'), '-o', str(out)] + src
    run(cmd, cwd=build_dir, env=env)
    return out


def build_python(env=None):
    py_dir = ROOT / 'Python'
    run([sys.executable, 'setup.py', 'build_ext', '--inplace', '--force'], cwd=py_dir, env=env)
    return ROOT / 'tests' / 'Python' / 'anr_python_runner.py'


def build_rust():
    run(['cargo', 'build', '--release', '--offline'], cwd=ROOT/'tests/Rust')
    return ROOT / 'tests' / 'Rust' / 'target' / 'release' / ('anr_rust_runner.exe' if os.name == 'nt' else 'anr_rust_runner')


def build_csharp():
    run(['dotnet', 'build', 'AnrRunner.csproj', '-c', 'Release'], cwd=ROOT/'tests/CSharp')
    return ROOT / 'tests' / 'CSharp' / 'bin' / 'Release' / 'net7.0' / ('AnrRunner.exe' if os.name == 'nt' else 'AnrRunner')


def run_engine(engine, exe, input_path, output_path, metrics_path, runs_n, warmup_n):
    if engine == 'java':
        cmd = ['java', '-cp', str(exe), 'AnrJavaRunner', str(input_path), str(output_path), str(metrics_path), str(runs_n), str(warmup_n)]
    elif engine == 'python':
        cmd = [sys.executable, str(exe), str(input_path), str(output_path), str(metrics_path), str(runs_n), str(warmup_n)]
    else:
        cmd = [str(exe), str(input_path), str(output_path), str(metrics_path), str(runs_n), str(warmup_n)]
    run(cmd)


def main():
    global LOG_PATH
    ap = argparse.ArgumentParser()
    ap.add_argument('--engines', nargs='*', default=['java', 'cpp', 'python', 'rust', 'csharp'])
    ap.add_argument('--quick', action='store_true')
    ap.add_argument('--runs', type=int, default=5)
    ap.add_argument('--synthetic-limit', type=int, default=None)
    ap.add_argument('--skip-real', action='store_true')
    ap.add_argument('--warmup', type=int, default=1)
    ap.add_argument('--cpp-compiler', default='auto')
    ap.add_argument('--msvc-cl', default=DEFAULT_MSVC_CL if os.name=='nt' and Path(DEFAULT_MSVC_CL).is_file() else None)
    args = ap.parse_args()

    runs_n = 2 if args.quick else args.runs
    warmup_n = 1 if args.quick else args.warmup
    manifest = json.loads(DATASET.read_text(encoding='utf-8'))
    synthetic = manifest['synthetic_pairs'][:4] if args.quick else manifest['synthetic_pairs']
    if args.synthetic_limit is not None:
        synthetic = synthetic[:args.synthetic_limit]
    real = [] if args.skip_real else manifest['real']

    ts = datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    session_dir = RESULTS_DIR / f'ANR_AllLanguages_TestResults_{ts}'
    logs = session_dir / 'logs'
    logs.mkdir(parents=True, exist_ok=True)
    builds = {}; failures = []; rows = []
    for eng in args.engines:
        LOG_PATH = logs / f'build_{eng}.log'; LOG_PATH.touch()
        try:
            if eng == 'java': builds[eng] = build_java()
            elif eng in ('cpp', 'python'):
                env = None
                if eng == 'cpp' or os.name == 'nt':
                    req = args.cpp_compiler; pin = args.msvc_cl
                    if req.lower().endswith('cl.exe'): pin = req; req = 'msvc'
                    if req == 'g++': req = 'gcc'
                    if req in ('auto','gcc','msvc'):
                        _, compiler, env = discover_cpp(req, logs / f'{eng}_compiler_discovery.log', pin)
                    else: compiler = shutil.which(req) or str(Path(req).resolve())
                    if eng == 'cpp': builds[eng] = build_cpp(compiler, env)
                if eng == 'python': builds[eng] = build_python(env)
            elif eng == 'rust': builds[eng] = build_rust()
            elif eng == 'csharp': builds[eng] = build_csharp()
            else: raise ValueError('Unknown engine: ' + eng)
        except Exception as e:
            with LOG_PATH.open('a', encoding='utf-8') as log: log.write(traceback.format_exc())
            failures.append({'engine':eng,'stage':'build','error':str(e)})
            print(f'[FAIL] {eng}: {e}', flush=True)

    for eng, exe in builds.items():
        eng_dir = session_dir / eng
        eng_dir.mkdir(parents=True, exist_ok=True)
        for item in synthetic + real:
            input_rel = item.get('noisy', item.get('input'))
            name = item['name']
            input_path = ROOT / input_rel
            output_path = eng_dir / f'{name}__denoised{input_path.suffix}'
            metrics_path = eng_dir / f'{name}__metrics.json'
            LOG_PATH = logs / f'{eng}__{name}.log'
            try:
                run_engine(eng, exe, input_path, output_path, metrics_path, runs_n, warmup_n)
                metrics = json.loads(metrics_path.read_text(encoding='utf-8'))
                row = {
                    'engine': eng,
                    'sample': name,
                    'category': 'synthetic' if 'clean' in item else 'real',
                    'input': input_rel,
                    'output': output_path.relative_to(session_dir).as_posix(),
                    'output_sha256': sha256(output_path),
                    'median_elapsed_ms': metrics['median_elapsed_ms'],
                }
                if 'clean' in item:
                    clean = read_image(ROOT / item['clean'])
                    noisy = read_image(ROOT / item['noisy'])
                    denoised = read_image(output_path)
                    row.update({
                        'noise_type': item['noise_type'],
                        'psnr_input': psnr(clean, noisy),
                        'psnr_output': psnr(clean, denoised),
                        'psnr_gain': psnr(clean, denoised) - psnr(clean, noisy),
                        'ssim_input': ssim_simple(clean, noisy),
                        'ssim_output': ssim_simple(clean, denoised),
                        'ssim_gain': ssim_simple(clean, denoised) - ssim_simple(clean, noisy),
                        'mae_input': mae(clean, noisy),
                        'mae_output': mae(clean, denoised),
                    })
                rows.append(row)
            except Exception as e:
                with LOG_PATH.open('a',encoding='utf-8') as log: log.write(traceback.format_exc())
                failures.append({'engine':eng,'stage':'case','sample':name,'error':str(e)})
                print(f'[FAIL] {eng} {name}: {e}',flush=True)

    # parity against Java if available
    parity_rows = []
    if any(r['engine'] == 'java' for r in rows):
        java_outputs = {r['sample']: session_dir / r['output'] for r in rows if r['engine'] == 'java'}
        for r in rows:
            if r['engine'] == 'java' or r['sample'] not in java_outputs:
                continue
            a = read_image(java_outputs[r['sample']])
            b = read_image(session_dir / r['output'])
            parity_rows.append({
                'sample': r['sample'],
                'engine': r['engine'],
                'identical_to_java': bool(np.array_equal(a, b)),
                'max_abs_channel_error': float(np.max(np.abs(a-b))),
                'mae_vs_java': mae(a, b),
                'psnr_vs_java': psnr(a, b),
            })

    with open(session_dir / 'benchmark.csv', 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=sorted({k for row in rows for k in row.keys()}))
        writer.writeheader(); writer.writerows(rows)
    with open(session_dir / 'parity_vs_java.csv', 'w', newline='', encoding='utf-8') as f:
        if parity_rows:
            writer = csv.DictWriter(f, fieldnames=sorted({k for row in parity_rows for k in row.keys()}))
            writer.writeheader(); writer.writerows(parity_rows)
        else:
            f.write('sample,engine,identical_to_java,mae_vs_java,psnr_vs_java\n')

    summary = {'timestamp': ts, 'engines_built': list(builds.keys()), 'num_result_rows': len(rows), 'quick': args.quick, 'failures': failures, 'runs':runs_n, 'warmup':warmup_n, 'platform':platform.platform(), 'engines_requested':args.engines}
    (session_dir / 'summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')

    zip_path = ROOT / f'ANR_AllLanguages_TestResults_{ts}.zip'
    with zipfile.ZipFile(zip_path, 'w', zipfile.ZIP_DEFLATED) as zf:
        for path in session_dir.rglob('*'):
            zf.write(path, path.relative_to(ROOT))
    print(f'[DONE] Results directory: {session_dir}')
    print(f'[DONE] Results archive:   {zip_path}')
    if failures: raise SystemExit(1)

if __name__ == '__main__':
    main()
