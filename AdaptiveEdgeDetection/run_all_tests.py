#!/usr/bin/env python3
"""Same-host cross-language AED tests. Always archive results, even on failure."""
import argparse, csv, datetime, hashlib, json, math, os, platform, shutil, statistics, subprocess, sys, tempfile, traceback, zipfile
from pathlib import Path
ROOT=Path(__file__).resolve().parent
DEFAULT_MSVC_CL=r'C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Tools\MSVC\14.34.31933\bin\Hostx64\x64\cl.exe'
DEFAULT_CSC=r'C:\Program Files\Microsoft Visual Studio\2022\Community\MSBuild\Current\Bin\Roslyn\csc.exe'
ENGINES=('java','cpp','python','rust','csharp')
MODES=('adaptive','global','adaptive_ridge','global_ridge')

def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def write_json(p,obj): p.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n',encoding='utf-8')
def command(cmd,log,cwd=ROOT,env=None,timeout=600):
    cmd=list(map(str,cmd)); log.parent.mkdir(parents=True,exist_ok=True)
    with log.open('w',encoding='utf-8') as f:
        f.write('COMMAND: '+repr(cmd)+'\n'); f.flush()
        try:
            p=subprocess.run(cmd,cwd=cwd,env=env,capture_output=True,text=True,errors='replace',timeout=timeout)
            f.write(p.stdout+'\n'+p.stderr+'\nEXIT: '+str(p.returncode)+'\n')
        except FileNotFoundError as e:
            f.write(traceback.format_exc()); raise RuntimeError(f"Executable or working directory not found: {cmd[0]} (cwd={cwd}). See {log.name}") from e
        except Exception:
            f.write(traceback.format_exc()); raise
    if p.returncode: raise RuntimeError(f'exit {p.returncode}: {log.name}')
    return p.stdout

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
    with tempfile.TemporaryDirectory(prefix='aed_msvc_') as tmp:
        batch=Path(tmp)/'aed_msvc_env.cmd'
        batch.write_text('@echo off\ncall "'+str(vcvars)+'" -vcvars_ver='+version+'\nif errorlevel 1 exit /b 1\necho AED_MSVC_ENV_BEGIN\nset\n',encoding='utf-8')
        proc=subprocess.run([env.get('COMSPEC','cmd.exe'),'/d','/c','aed_msvc_env.cmd'],cwd=tmp,env=env,capture_output=True,text=True,errors='replace',timeout=120)
    banner, marker, payload=proc.stdout.partition('AED_MSVC_ENV_BEGIN')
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

def summary(samples):
    s=sorted(samples); assert s and all(math.isfinite(v) and v>=0 for v in s)
    return dict(min_ms=s[0],median_ms=statistics.median(s),mean_ms=statistics.mean(s),p95_ms=s[math.ceil(.95*len(s))-1],max_ms=s[-1],std_ms=statistics.pstdev(s))

def main(a,out,report):
    import numpy as np
    from PIL import Image
    import cv2
    cv2.setNumThreads(1)
    build=ROOT/'.build'; build.mkdir(exist_ok=True)
    logs=out/'logs'; logs.mkdir()
    exe='.exe' if os.name=='nt' else ''
    report['environment'].update(numpy=np.__version__,opencv=cv2.__version__,opencv_threads=1)
    for key,cmd in {'java':['java','-version'],'javac':['javac','-version'],'rustc':['rustc','-vV'],'cargo':['cargo','--version'],'g++':['g++','--version'],'cl':['cl'],'dotnet':['dotnet','--info']}.items():
        try: command(cmd,logs/f'version_{key}.log',timeout=20)
        except Exception: pass
    manifest=json.loads((ROOT/'fixtures/manifest.json').read_text())
    cases={}
    for name,meta in manifest.items():
        if name=='photo' and not a.include_photo: continue
        w,h=meta['width'],meta['height']; p=ROOT/'fixtures'/f'{name}.rgb'
        assert sha(p)==meta['raw_sha256'],f'fixture integrity {name}'
        rgb=np.fromfile(p,dtype=np.uint8).reshape(h,w,3)
        cases[name]=(rgb,p,meta)
    if a.quick: cases={k:v for k,v in cases.items() if k in ('constant','step','photo')}
    active={}; runner_envs={}; rust_env=os.environ.copy()
    msvc_cache=None
    def get_msvc(log):
        nonlocal msvc_cache
        if msvc_cache is None:
            msvc_cache=discover_cpp('msvc',log,a.msvc_cl)
        else:
            log.write_text('Reusing initialized MSVC: '+msvc_cache[1]+'\n',encoding='utf-8')
        return msvc_cache
    # Do not inherit unrecorded optimization flags. Native tuning is explicit.
    rust_env.pop('CARGO_ENCODED_RUSTFLAGS',None)
    rust_env['RUSTFLAGS']='-C target-cpu=native' if a.native else ''
    report['rustflags']=rust_env['RUSTFLAGS']
    def build_one(name):
        if name=='csharp':
            target=build/'csharp'; target.mkdir(exist_ok=True)
            dll=target/'Aed.Test.dll'; dll.unlink(missing_ok=True)
            dotnet=shutil.which('dotnet')
            if not dotnet:
                message='dotnet not found. Install the x64 .NET 7 SDK and reopen the terminal.'
                (logs/'build_csharp.log').write_text(message+'\n',encoding='utf-8')
                raise RuntimeError(message)
            cs_env=os.environ.copy()
            cs_env.update(DOTNET_CLI_TELEMETRY_OPTOUT='1',DOTNET_NOLOGO='1')
            # Run with the default optimized JIT (no tiered compilation), consistently for every case.
            cs_env['DOTNET_TieredCompilation']='0'
            compiler_args=[]
            compiler_path=None
            if a.csharp_compiler=='roslyn' or (a.csharp_compiler=='auto' and os.name=='nt'):
                compiler=Path(a.csc_path or DEFAULT_CSC)
                if not compiler.is_file():
                    message=f'Roslyn compiler not found: {compiler}. Use --csc-path or --csharp-compiler sdk.'
                    (logs/'build_csharp.log').write_text(message+'\n',encoding='utf-8')
                    raise RuntimeError(message)
                compiler_path=str(compiler.resolve())
                command([compiler_path,'/version'],logs/'version_csc.log',env=cs_env)
                compiler_args=[f'-p:CscToolPath={compiler.parent.resolve()}',f'-p:CscToolExe={compiler.name}']
            report['csharp_runtime_environment']={'DOTNET_TieredCompilation':'0','target_framework':'net7.0','language_version':'11.0','compiler':compiler_path or 'SDK Roslyn','timing_input':'packed RGB int[]'}
            command([dotnet,'build',ROOT/'tests/CSharp/Aed.Test.csproj','-c','Release','--output',target,'--nologo','--no-incremental','-v:normal','-p:UseSharedCompilation=false','-p:RunAnalyzers=false',*compiler_args],logs/'build_csharp.log',env=cs_env)
            if not dll.is_file(): raise RuntimeError(f'C# compiler returned success but executable DLL is missing: {dll}')
            runner_envs[name]=cs_env
            return [dotnet,dll]
        if name=='java':
            command(['javac','-d',build,ROOT/'Java/AdaptiveEdgeDetection.java',ROOT/'tests/EdgeDetectionTest.java'],logs/'build_java.log')
            return ['java','-Djava.awt.headless=true','-cp',build,'EdgeDetectionTest']
        if name=='cpp':
            dest=build/('test_cpp'+exe)
            dest.unlink(missing_ok=True)
            compiler,compiler_exe,cpp_env=(get_msvc(logs/'cpp_discovery.log') if os.name=='nt' and a.cpp_compiler in ('auto','msvc') else discover_cpp(a.cpp_compiler,logs/'cpp_discovery.log',a.msvc_cl))
            report['cpp_compiler']=compiler
            report['cpp_compiler_path']=compiler_exe
            if compiler=='msvc':
                command([compiler_exe,'/nologo','/std:c++17','/O2','/EHsc','/fp:strict','/DNDEBUG',f'/I{ROOT/"C++"}',ROOT/'tests/test_cpp.cpp',ROOT/'C++/AdaptiveEdgeDetection.cpp',f'/Fe:{dest}'],logs/'build_cpp.log',cwd=build,env=cpp_env)
            else:
                command([compiler_exe,'-std=c++17','-O3','-ffp-contract=off','-DNDEBUG',*(['-march=native'] if a.native else []),'-I',ROOT/'C++',ROOT/'tests/test_cpp.cpp',ROOT/'C++/AdaptiveEdgeDetection.cpp','-o',dest],logs/'build_cpp.log',env=cpp_env)
            if not dest.is_file(): raise RuntimeError(f'C++ compiler returned success but executable is missing: {dest}')
            return [dest]
        if name=='python':
            py_env=None
            if os.name=='nt':
                if sys.maxsize<=2**32: raise RuntimeError('This MSVC x64 package requires 64-bit Python.')
                _,py_cl,py_env=get_msvc(logs/'python_msvc_discovery.log')
                report['python_msvc_path']=py_cl
            command([sys.executable,'setup.py','build_ext','--inplace','--force'],logs/'build_python.log',cwd=ROOT/'Python',env=py_env)
            command([sys.executable,'-c','import adaptive_edge'],logs/'import_python.log',cwd=ROOT/'Python',env=py_env)
            return [sys.executable,ROOT/'tests/test_python.py']
        if name in ('rust','rust_no_std'):
            src=ROOT/'Rust'
            target=build/name
            command(['cargo','build','--release','--offline','--manifest-path',src/'Cargo.toml','--target-dir',target,*(['--no-default-features'] if name=='rust_no_std' else [])],logs/f'build_{name}.log',env=rust_env)
            return [target/'release'/('aed-test'+exe)]
        raise ValueError(name)
    engines=list(a.engines)+(['rust_no_std'] if a.no_std else [])
    for name in engines:
        try: active[name]=build_one(name); report['builds'][name]={'status':'pass'}
        except Exception as e: report['builds'][name]={'status':'fail','error':str(e)}
        print(name,report['builds'][name],flush=True)
    rows=[]; comparisons=[]
    for case,(rgb,raw,meta) in cases.items():
        h,w=rgb.shape[:2]; folder=out/'cases'/case; folder.mkdir(parents=True)
        cr={'width':w,'height':h,'input_sha256':sha(raw),'methods':{},'parity':{}}; report['cases'][case]=cr
        Image.fromarray(rgb).save(folder/'input.png')
        # Interleave languages by mode; each process has its own warm-up; single-thread native AED.
        for mode in (MODES[:2] if a.quick else MODES):
            edge_maps={}
            for name,runner in active.items():
                key=f'{name}_{mode}'; dest=folder/f'{key}.bin'
                try:
                    s=command([*runner,w,h,raw,dest,mode,a.warmup,a.runs],folder/f'{key}.log',env=runner_envs.get(name),timeout=900)
                    stats=json.loads(s.strip().splitlines()[-1]); samples=stats['samples_ms']; assert len(samples)==a.runs
                    edge=np.fromfile(dest,dtype=np.uint8).reshape(h,w); assert np.isin(edge,[0,1]).all()
                    if case=='constant': assert not edge.any()
                    if case=='step': assert int(edge.sum())==95
                    if case=='photo': assert 0<edge.sum()<edge.size
                    n,_,cc,_=cv2.connectedComponentsWithStats(edge,connectivity=8)
                    rec={'status':'pass',**stats,**summary(samples),'edge_pixels':int(edge.sum()),'sha256':sha(dest),'components_8':n-1,'largest_component':int(cc[1:,cv2.CC_STAT_AREA].max()) if n>1 else 0}
                    edge_maps[name]=edge; Image.fromarray(edge*255).save(folder/f'{key}.png')
                    overlay=rgb.copy(); overlay[edge.astype(bool)]=[255,80,35]; Image.fromarray(overlay).save(folder/f'{key}_overlay.png')
                    cr['methods'][key]=rec
                    rows.append({'case':case,'mode':mode,'engine':name,**{k:v for k,v in rec.items() if k!='samples_ms'}})
                except Exception as e:
                    cr['methods'][key]={'status':'fail','error':str(e)}
                    (folder/f'{key}_error.log').write_text(traceback.format_exc(),encoding='utf-8')
            # Same-host Java is primary; frozen current release reference is an additional regression test.
            golden_file=ROOT/'reference'/f'{case}_{mode}.bin'
            golden=np.fromfile(golden_file,dtype=np.uint8).reshape(h,w) if golden_file.exists() else None
            assert golden is not None, f'Missing current reference: {golden_file}'
            assert sha(golden_file)==meta['golden'][mode]['sha256']
            ref=edge_maps.get('java'); parity={}; cr['parity'][mode]=parity
            for name,edge in edge_maps.items():
                d={}
                if golden is not None:
                    d['golden_different_pixels']=int(np.count_nonzero(edge!=golden))
                if ref is not None:
                    r=ref.astype(bool); b=edge.astype(bool); union=int(np.count_nonzero(r|b)); diff=int(np.count_nonzero(r!=b))
                    d.update(java_different_pixels=diff,java_iou=float(np.count_nonzero(r&b)/union) if union else 1.0,exact_java=(diff==0))
                    if name!='java':
                        pic=np.zeros((h,w,3),np.uint8); pic[r&b]=[192,192,192]; pic[b&~r]=[255,0,0]; pic[r&~b]=[0,180,255]
                        Image.fromarray(pic).save(folder/f'{name}_{mode}_diff.png')
                parity[name]=d; comparisons.append({'case':case,'mode':mode,'engine':name,**d})
            print(case,mode,{k:v.get('java_different_pixels') for k,v in parity.items()},flush=True)
    def table(path,records):
        if not records: return
        fields=list(dict.fromkeys(k for r in records for k in r));
        with path.open('w',newline='',encoding='utf-8') as f:
            w=csv.DictWriter(f,fieldnames=fields); w.writeheader(); w.writerows(records)
    table(out/'benchmark.csv',rows); table(out/'parity.csv',comparisons)
    required=engines
    modes=MODES[:2] if a.quick else MODES
    functional=all(report['builds'].get(e,{}).get('status')=='pass' for e in required) and all(c['methods'].get(f'{e}_{m}',{}).get('status')=='pass' for c in report['cases'].values() for m in modes for e in required)
    exact='java' in required and all(c['parity'].get(m,{}).get(e,{}).get('exact_java') is True for c in report['cases'].values() for m in modes for e in required)
    golden_ok=all(d.get('golden_different_pixels',0)==0 for c in report['cases'].values() for m,ds in c['parity'].items() for e,d in ds.items() if e in required)
    if not cases: raise RuntimeError('No fixtures selected')
    report['functional_pass']=functional; report['exact_java_pass']=exact; report['golden_pass']=golden_ok; report['status']='pass' if functional and exact and golden_ok else 'fail'

def entry():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--warmup',type=int,default=30); p.add_argument('--runs',type=int,default=100); p.add_argument('--engines',nargs='+',choices=ENGINES,default=list(ENGINES)); p.add_argument('--native',action='store_true'); p.add_argument('--no-std',action='store_true',help='Also test the Rust no_std configuration'); p.add_argument('--quick',action='store_true'); p.add_argument('--include-photo',action='store_true',help='Include the optional privately supplied storm fixture'); p.add_argument('--cpp-compiler',choices=['auto','gcc','msvc'],default='auto'); p.add_argument('--msvc-cl',default=DEFAULT_MSVC_CL if os.name=='nt' else None,help='Absolute x64 cl.exe path; Windows default is VS 2022 Community MSVC 14.34.31933'); p.add_argument('--csharp-compiler',choices=['auto','roslyn','sdk'],default='auto',help='Windows auto uses the specified Visual Studio Roslyn; sdk uses the dotnet SDK compiler'); p.add_argument('--csc-path',default=DEFAULT_CSC if os.name=='nt' else None,help='Absolute path to Visual Studio csc.exe'); a=p.parse_args()
    if a.warmup<0 or a.runs<1: p.error('invalid sample counts')
    stamp=datetime.datetime.now().strftime('%Y%m%d_%H%M%S_%f'); out=ROOT/'local-results'/stamp; out.mkdir(parents=True)
    report={'version':'1.0.0','test_kit':'public-csharp-net7-roslyn','environment':{'platform':platform.platform(),'machine':platform.machine(),'processor':platform.processor(),'cpu_identifier':os.environ.get('PROCESSOR_IDENTIFIER'),'logical_cpus':os.cpu_count(),'python':sys.version},'settings':vars(a),'builds':{},'cases':{},'status':'fail'}
    try: main(a,out,report)
    except Exception:
        report['fatal_error']=traceback.format_exc(); print(report['fatal_error'],file=sys.stderr)
    finally:
        write_json(out/'report.json',report)
        archive=ROOT/f'AED_AllLanguages_TestResults_{stamp}.zip'
        with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
            for f in sorted(out.rglob('*')):
                if f.is_file(): z.write(f,f.relative_to(out))
            for sub in ('Java','C++','Python','Rust','CSharp','tests','fixtures','reference'):
                for f in sorted((ROOT/sub).rglob('*')):
                    if f.is_file() and not any(part in ('build','bin','obj','target','__pycache__') for part in f.relative_to(ROOT).parts) and f.suffix in ('.java','.cpp','.h','.pyx','.rs','.toml','.lock','.py','.json','.rgb','.bin','.cs','.csproj') and f.name!='adaptive_edge.cpp': z.write(f,'reproducibility/'+str(f.relative_to(ROOT)))
            for f in ('run_all_tests.py','README.md','LICENSE','requirements-test.txt','CHANGES.md','run_all_tests.bat','run_quick_msvc.bat','NuGet.Config','VERSION'):
                if (ROOT/f).exists(): z.write(ROOT/f,'reproducibility/'+f)
        print('STATUS:',report['status'],'\nUPLOAD:',archive,flush=True)
    return 0 if report['status']=='pass' else 1
if __name__=='__main__': sys.exit(entry())
