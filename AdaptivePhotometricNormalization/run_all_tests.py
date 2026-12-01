"""Build and benchmark APN v1.0.0. An evidence ZIP is written even if builds or cases fail."""
import argparse, csv, hashlib, json, os, platform, shutil, subprocess, sys, tempfile, traceback, zipfile
from datetime import datetime
from pathlib import Path
import numpy as np
from PIL import Image
from metrics import FLOAT_MAPS,MASKS,evaluate,parity
from msvc_environment import msvc_environment
ROOT=Path(__file__).resolve().parent;SRC=ROOT;TEST=ROOT/'tests'
ENGINES=('java','cpp','python','rust','csharp');MSVC=r'C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Tools\MSVC\14.34.31933\bin\Hostx64\x64\cl.exe'

def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
    return h.hexdigest()
def write_json(p,data):p.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n',encoding='utf-8')
def run(cmd,log,cwd=ROOT,env=None,timeout=None):
    cmd=[str(x) for x in cmd];log.parent.mkdir(parents=True,exist_ok=True)
    with log.open('a',encoding='utf-8') as f:
        f.write('COMMAND: '+repr(cmd)+'\n');f.flush()
        proc=subprocess.run(cmd,cwd=cwd,env=env,stdout=f,stderr=subprocess.STDOUT,timeout=timeout);f.write(f'EXIT: {proc.returncode}\n')
    proc.check_returncode()
def compile_engine(engine,args,build,evidence):
    log=evidence/'logs'/f'build_{engine}.log';out=build/engine;out.mkdir(parents=True,exist_ok=True);env=None;exe=out/('runner.exe' if os.name=='nt' else 'runner')
    if engine=='java':
        run(['javac','-version'],log);run(['javac','-encoding','UTF-8','-d',out,SRC/'Java/AdaptivePhotometricNormalization.java',TEST/'Java/ApnRunner.java'],log);run(['java','-version'],log)
        return ['java',f'-Xmx{args.java_heap}','-Djava.awt.headless=true','-cp',out,'ApnRunner'],env
    if engine in ('cpp','python'):
        if os.name=='nt' and (args.cpp_compiler.lower()=='msvc' or args.cpp_compiler.lower().endswith('cl.exe')):
            cl,env=msvc_environment(args.msvc_cl if args.cpp_compiler=='msvc' else args.cpp_compiler,evidence/'logs'/f'msvc_{engine}.log')
            if engine=='cpp':
                run([cl,'/nologo','/O2','/std:c++17','/EHsc','/fp:precise',f'/I{SRC/"C++"}',TEST/'Cpp/runner.cpp',SRC/'C++/AdaptivePhotometricNormalization.cpp',f'/Fe:{exe}'],log,cwd=out,env=env);return [exe],env
            env.update(DISTUTILS_USE_SDK='1',MSSdk='1')
        elif engine=='cpp':
            compiler=args.cpp_compiler if args.cpp_compiler!='msvc' else 'g++';run([compiler,'--version'],log);run([compiler,'-O3','-std=c++17','-I',SRC/'C++',TEST/'Cpp/runner.cpp',SRC/'C++/AdaptivePhotometricNormalization.cpp','-o',exe],log,cwd=out);return [exe],env
        # Build in an isolated directory, never import an extension left over from another run.
        py_src=out/'src';shutil.copytree(SRC/'Python',py_src,ignore=shutil.ignore_patterns('build','*.so','*.pyd','_apn.cpp','__pycache__','*.egg-info'))
        run([sys.executable,'setup.py','build_ext','--inplace','--force'],log,cwd=py_src,env=env)
        pyenv=dict(env or os.environ);pyenv['APN_EXTENSION_DIR']=str(py_src);return [sys.executable,TEST/'Python/runner.py'],pyenv
    if engine=='rust':
        run(['rustc','--version'],log);run(['rustc','--edition=2021','-C','opt-level=3',TEST/'Rust/runner.rs','-o',exe],log,cwd=out);return [exe],env
    if engine=='csharp':
        run(['dotnet','--info'],log);run(['dotnet','build',TEST/'CSharp/ApnRunner.csproj','-c','Release','-o',out,'--nologo','--configfile',ROOT/'NuGet.Config'],log);return ['dotnet',out/'ApnRunner.dll'],env
    raise ValueError(engine)

def read_result(folder,h,w,c):
    im=np.fromfile(folder/'image.bin','u1').reshape(h,w,c);maps={k:np.fromfile(folder/f'{k}.bin','<f4').reshape(h,w) for k in FLOAT_MAPS};maps.update({k:np.fromfile(folder/f'{k}.bin','u1').reshape(h,w) for k in MASKS});times=np.loadtxt(folder/'timings.txt',ndmin=1);d=np.loadtxt(folder/'diagnostics.txt',ndmin=1)
    if d.size!=8:raise ValueError('Expected eight diagnostic scalars')
    return im,maps,times,d

def flatten(d,prefix=''):
    out={}
    for k,v in d.items():
        key=f'{prefix}{k}'
        if isinstance(v,dict):out.update(flatten(v,key+'.'))
        elif isinstance(v,(str,int,float,bool)) or v is None:out[key]=v
    return out

def write_csv(p,rows):
    fields=list(dict.fromkeys(k for row in rows for k in row));
    with p.open('w',newline='',encoding='utf-8') as f:
        if fields:w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--engines',nargs='+',choices=ENGINES,default=list(ENGINES));p.add_argument('--runs',type=int,default=20);p.add_argument('--warmup',type=int,default=5);p.add_argument('--quick',action='store_true');p.add_argument('--skip-real',action='store_true');p.add_argument('--real-only',action='store_true');p.add_argument('--case',action='append',help='Exact manifest case ID; may be repeated.');p.add_argument('--synthetic-limit',type=int);p.add_argument('--full-maps',action='store_true',help='Also retain full FP32 diagnostic maps for real photos. Can make the ZIP large.');p.add_argument('--cpp-compiler',default='msvc' if os.name=='nt' else 'g++');p.add_argument('--msvc-cl',default=MSVC);p.add_argument('--java-heap',default='4g');p.add_argument('--timeout',type=int,default=7200,help='Per-case timeout seconds.');args=p.parse_args()
    if args.quick:args.runs=2;args.warmup=1
    if args.runs<1 or args.warmup<0 or args.timeout<1:p.error('Invalid runs, warmup or timeout')
    if args.skip_real and args.real_only:p.error('Conflicting case filters')
    manifest=json.loads((ROOT/'dataset/manifest.json').read_text());cases=manifest['cases'];selected=[c for c in cases if (not args.case or c['id'] in args.case) and (not args.skip_real or c['group']!='real') and (not args.real_only or c['group']=='real')]
    if args.synthetic_limit is not None:selected=[c for c in selected if c['group']=='synthetic'][:args.synthetic_limit]+[c for c in selected if c['group']=='real']
    if args.quick and not args.case and not args.real_only:selected=[c for c in selected if c['group']=='synthetic'][:1]
    missing=[c for c in selected if not (ROOT/c['input']).is_file()]
    if missing:
        if args.case or any(c['group']!='real' for c in missing):p.error('Missing input: '+', '.join(c['input'] for c in missing))
        print('Skipping unavailable optional real inputs: '+', '.join(c['id'] for c in missing),flush=True)
        selected=[c for c in selected if c not in missing]
    if not selected:p.error('No matching cases')
    engines=[e for e in ENGINES if e in args.engines]; stamp=datetime.now().strftime('%Y%m%d_%H%M%S_%f');name='APN_AllLanguages_TestResults_'+stamp; evidence=ROOT/'results'/name;evidence.mkdir(parents=True);(evidence/'logs').mkdir();rows=[];pairs=[];errors=[];build_status={};timing_rows=[]
    hashes={str(q.relative_to(ROOT)):sha(q) for folder in (*(SRC/name for name in ('Java','C++','Python','Rust','CSharp')),ROOT/'dataset',TEST) for q in folder.rglob('*') if q.is_file() and not any(s in q.parts for s in ('build','obj','bin','__pycache__')) and q.suffix not in ('.so','.pyd','.pyc') and q.name!='_apn.cpp'}
    hashes.update({q.name:sha(q) for q in ROOT.iterdir() if q.is_file() and q.suffix in ('.py','.bat','.txt','.Config') and q.name!='SHA256SUMS'});write_json(evidence/'input_hashes.json',hashes);write_json(evidence/'manifest.json',{'version':'1.0.0','arguments':vars(args),'engines':engines,'cases':selected,'system':{'platform':platform.platform(),'machine':platform.machine(),'processor':platform.processor(),'cpu_count':os.cpu_count(),'python':sys.version,'numpy':np.__version__},'timing_scope':'normalize_with_diagnostics API including result allocation; Python includes Cython-to-NumPy map copies; excludes file I/O and metrics. New process per case.'})
    try:
        with tempfile.TemporaryDirectory(prefix='apn_') as tmp:
            tmp=Path(tmp);built={}
            for e in engines:
                print('BUILD',e,flush=True)
                try:built[e]=compile_engine(e,args,tmp/'build',evidence);build_status[e]='passed'
                except Exception as exc:build_status[e]='failed';errors.append({'engine':e,'stage':'build','error':str(exc)});(evidence/'logs'/f'build_{e}.log').open('a',encoding='utf-8').write(traceback.format_exc());print('BUILD FAILED',e,exc,flush=True)
            for case in selected:
                ident=case['id'];input_path=ROOT/case['input'];source=Image.open(input_path);inp=np.asarray(source.convert('RGBA' if source.mode=='RGBA' else 'RGB'));h,w,c=inp.shape
                ref=np.asarray(Image.open(ROOT/case['reference']).convert('RGBA' if c==4 else 'RGB')) if case.get('reference') else None
                truth=None
                if case.get('truth'):
                    with np.load(ROOT/case['truth']) as z:truth={k:z[k] for k in z.files}
                raw=tmp/'input.bin';inp.tofile(raw);java=None
                for e,(cmd,env) in built.items():
                    print('TEST',e,ident,f'{w}x{h}',flush=True);case_out=evidence/'outputs'/e/ident;case_out.mkdir(parents=True,exist_ok=True);scratch=tmp/'output';shutil.rmtree(scratch,ignore_errors=True);scratch.mkdir()
                    try:
                        run([*cmd,raw,scratch,w,h,c,args.warmup,args.runs],evidence/'logs'/e/f'{ident}.log',env=env,timeout=args.timeout)
                        im,maps,times,diag=read_result(scratch,h,w,c)
                        if times.size!=args.runs or not np.isfinite(times).all() or np.any(times<0):raise ValueError('Invalid timing samples')
                        Image.fromarray(im).save(case_out/'normalized.png');Image.fromarray(maps['status_bitmask']).save(case_out/'status_bitmask.png');Image.fromarray(maps['validity_class']).save(case_out/'validity_class.png')
                        if case['group']=='synthetic' or args.full_maps:np.savez_compressed(case_out/'physical_maps.npz',**{k:maps[k] for k in FLOAT_MAPS})
                        else:
                            # Explicitly labelled preview for auditing; full maps were compared before disposal.
                            stride=max(1,int(np.ceil(max(h,w)/512)));np.savez_compressed(case_out/'physical_maps_preview.npz',**{k:maps[k][::stride,::stride] for k in FLOAT_MAPS},stride=stride,original_shape=[h,w])
                        report=evaluate(inp,im,maps,ref,truth,case.get('illuminant'),diag);report.update(estimated_sigma=float(diag[0]),estimated_illuminant=diag[1:4].tolist(),estimated_airlight=diag[4:7].tolist(),applied_polarizer_strength=float(diag[7]),raw_output_hashes={k:sha(scratch/f'{k}.bin') for k in ('image',*FLOAT_MAPS,*MASKS)})
                        if e=='java':java=(im,maps)
                        elif java is not None:
                            pair=parity(java[0],im,java[1],maps);write_json(case_out/'parity_vs_java.json',pair);pairs.append({'engine':e,'case':ident,**flatten(pair)})
                        write_json(case_out/'quality.json',report);shutil.copy2(scratch/'timings.txt',case_out/'timings.txt');shutil.copy2(scratch/'diagnostics.txt',case_out/'diagnostics.txt')
                        rows.append({'engine':e,'case':ident,'kind':case['kind'],'group':case['group'],'width':w,'height':h,'channels':c,'runs':args.runs,'warmup':args.warmup,'median_ms':float(np.median(times)),'mean_ms':float(times.mean()),'p95_ms':float(np.percentile(times,95)),'min_ms':float(times.min()),'max_ms':float(times.max()),'normalized_png_sha256':sha(case_out/'normalized.png'),**flatten(report)})
                        timing_rows.extend({'engine':e,'case':ident,'sample':i+1,'elapsed_ms':float(t)} for i,t in enumerate(times))
                        print('  median ms:',round(float(np.median(times)),2),'contract:',report['contract_pass'],flush=True)
                    except Exception as exc:
                        errors.append({'engine':e,'case':ident,'stage':'test','error':str(exc)});(evidence/'logs'/e/f'{ident}.log').open('a',encoding='utf-8').write(traceback.format_exc());print('TEST FAILED',e,ident,exc,flush=True)
                del java
    except KeyboardInterrupt:errors.append({'stage':'interrupted','error':'User interrupted run'})
    except Exception as exc:errors.append({'stage':'orchestrator','error':str(exc),'traceback':traceback.format_exc()})
    finally:
        write_csv(evidence/'benchmark.csv',rows);write_csv(evidence/'parity_vs_java.csv',pairs);write_csv(evidence/'raw_timings.csv',timing_rows);write_json(evidence/'errors.json',errors);summary={'expected_cases':len(selected)*len(engines),'completed_cases':len(rows),'contract_passed_cases':sum(r['contract_pass'] for r in rows),'timing_samples':len(timing_rows),'build_status':build_status,'error_count':len(errors),'parity_pairs':len(pairs),'parity_within_one_u8':sum(r['within_one_u8'] for r in pairs),'quality_flag_counts':{k:sum(bool(r.get('quality_flags.'+k)) for r in rows) for k in ('full_encoded_clip_changed','new_encoded_clipping','psnr_regression','clean_reference_changed')}};write_json(evidence/'summary.json',summary)
        (evidence/'SHA256SUMS').write_text(''.join(f'{sha(q)}  {q.relative_to(evidence).as_posix()}\n' for q in sorted(evidence.rglob('*')) if q.is_file()),encoding='utf-8')
        archive=ROOT/(name+'.zip')
        with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED,compresslevel=3,allowZip64=True) as z:
            for q in sorted(evidence.rglob('*')):
                if q.is_file():z.write(q,q.relative_to(evidence).as_posix())
        print(json.dumps(summary,indent=2));print('RESULT ZIP:',archive,flush=True)
    return 1 if errors or summary['contract_passed_cases']!=summary['expected_cases'] else 0
if __name__=='__main__':sys.exit(main())
