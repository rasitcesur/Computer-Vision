"""Build and benchmark only the native ANR C++ implementation."""
import argparse
import csv
import json
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import traceback
import zipfile
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MSVC = r'C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Tools\MSVC\14.34.31933\bin\Hostx64\x64\cl.exe'


def run_logged(command, log, cwd=None, env=None, timeout=7200):
    print('[RUN]', ' '.join(map(str, command)), flush=True)
    with log.open('a', encoding='utf-8') as stream:
        stream.write('COMMAND: ' + repr(command) + '\n')
        stream.flush()
        proc = subprocess.run(command, cwd=cwd, env=env, stdout=stream, stderr=subprocess.STDOUT, timeout=timeout)
        stream.write(f'EXIT: {proc.returncode}\n')
    proc.check_returncode()


def msvc_environment(compiler, log):
    compiler = Path(compiler).resolve()
    if not compiler.is_file():
        raise FileNotFoundError(f'MSVC compiler not found: {compiler}')
    if tuple(p.lower() for p in compiler.parts[-4:]) != ('bin','hostx64','x64','cl.exe'):
        raise ValueError('Expected the x64 MSVC compiler under bin/Hostx64/x64/cl.exe.')
    toolset = compiler.parents[3]
    vcvars = compiler.parents[6] / 'Auxiliary' / 'Build' / 'vcvars64.bat'
    env = {k.upper(): v for k, v in os.environ.items()}
    for key in ('CL', '_CL_', 'LINK', '_LINK_'):
        env.pop(key, None)
    def normalized(path):
        return os.path.normcase(os.path.normpath(path))
    def valid(candidate):
        return normalized(candidate.get('VCTOOLSINSTALLDIR','')) == normalized(str(toolset)) and all(candidate.get(k) for k in ('INCLUDE','LIB','PATH'))
    with log.open('w', encoding='utf-8') as stream:
        stream.write(f'Compiler: {compiler}\nToolset: {toolset}\nEnvironment script: {vcvars}\n')
        if not valid(env):
            if not vcvars.is_file():
                raise FileNotFoundError(f'MSVC environment script not found: {vcvars}')
            # Full version first; some VS installations accept only the major/minor selector.
            for version in dict.fromkeys((toolset.name, '.'.join(toolset.name.split('.')[:2]))):
                with tempfile.TemporaryDirectory(prefix='anr_cpp_') as tmp:
                    batch = Path(tmp) / 'setup.cmd'
                    batch.write_text(f'@echo off\ncall "{vcvars}" -vcvars_ver={version}\nif errorlevel 1 exit /b 1\necho ANR_ENV_BEGIN\nset\n', encoding='utf-8')
                    proc = subprocess.run([env.get('COMSPEC','cmd.exe'),'/d','/c','setup.cmd'],cwd=tmp,env=env,capture_output=True,text=True,errors='replace',timeout=180)
                banner, marker, payload = proc.stdout.partition('ANR_ENV_BEGIN')
                stream.write(f'vcvars selector: {version}; exit: {proc.returncode}\n{banner}\n{proc.stderr}\n')
                candidate = dict(env)
                if marker and not proc.returncode:
                    for line in payload.splitlines():
                        if '=' in line and not line.startswith('='):
                            key,value=line.split('=',1)
                            candidate[key.upper()]=value
                    if valid(candidate):
                        env=candidate
                        break
                    stream.write('Unexpected toolset: '+candidate.get('VCTOOLSINSTALLDIR','missing')+'\n')
            else:
                raise RuntimeError('Cannot initialize the requested MSVC toolset. Open x64 Native Tools Command Prompt and check cpp_compiler_discovery.log.')
        if not (compiler.parent/'link.exe').is_file():
            raise FileNotFoundError('MSVC link.exe not found.')
        env['PATH']=str(compiler.parent)+os.pathsep+env['PATH']
        for key in ('VCTOOLSINSTALLDIR','WINDOWSSDKDIR','WINDOWSSDKVERSION','INCLUDE','LIB'):
            stream.write(key+'='+env.get(key,'(missing)')+'\n')
    return str(compiler),env


def write_csv(path, rows, default_fields):
    fields = list(dict.fromkeys(default_fields + [k for row in rows for k in row]))
    with path.open('w',newline='',encoding='utf-8') as stream:
        writer=csv.DictWriter(stream,fieldnames=fields)
        writer.writeheader(); writer.writerows(rows)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runs',type=int,default=100)
    parser.add_argument('--warmup',type=int,default=30)
    parser.add_argument('--quick',action='store_true',help='One synthetic image, two measurements, one warm-up.')
    parser.add_argument('--skip-real',action='store_true')
    parser.add_argument('--synthetic-limit',type=int)
    parser.add_argument('--msvc-cl',default=MSVC)
    parser.add_argument('--cpp-compiler',default='msvc' if os.name=='nt' else 'g++')
    args=parser.parse_args()
    if args.quick: args.runs,args.warmup=2,1
    if args.runs<1 or args.warmup<0 or (args.synthetic_limit is not None and args.synthetic_limit<0): parser.error('Invalid run counts.')
    stamp=datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    session=ROOT/'results'/'runs'/f'ANR_NativeCPP_TestResults_{stamp}'
    logs=session/'logs'; logs.mkdir(parents=True)
    outputs=session/'cpp'; outputs.mkdir()
    archive=ROOT/(session.name+'.zip')
    rows=[]; parity=[]; failures=[]; expected=0; build_ok=False; build_command=[]; compiler_version='unavailable'
    try:
        import numpy as np
        from metrics import read_image,psnr,mae,ssim_simple,sha256
        manifest=json.loads((ROOT/'dataset/manifest.json').read_text(encoding='utf-8'))
        references=json.loads((ROOT/'reference/manifest.json').read_text(encoding='utf-8'))['java_outputs']
        synthetic=manifest['synthetic_pairs'][:1] if args.quick else manifest['synthetic_pairs']
        if args.synthetic_limit is not None: synthetic=synthetic[:args.synthetic_limit]
        cases=synthetic+([] if args.skip_real or args.quick else manifest['real']); expected=len(cases)
        # Capture hashes of actual inputs and frozen references for reproducibility.
        (session/'input_hashes.json').write_text(json.dumps({p.relative_to(ROOT).as_posix():sha256(p) for p in sorted((ROOT/'dataset').rglob('*')) if p.is_file()},indent=2))
        build_dir=ROOT/'build'/stamp; build_dir.mkdir(parents=True)
        exe=build_dir/('anr_cpp_runner.exe' if os.name=='nt' else 'anr_cpp_runner')
        sources=[str(ROOT/'C++/AdaptiveNoiseRemoval.cpp'),str(ROOT/'tests/Cpp/anr_cpp_runner.cpp')]
        if args.cpp_compiler=='msvc':
            if os.name!='nt': raise RuntimeError('MSVC requires Windows.')
            compiler,env=msvc_environment(args.msvc_cl,logs/'cpp_compiler_discovery.log')
            build_command=[compiler,'/nologo','/std:c++17','/O2','/EHsc','/arch:AVX2','/I'+str(ROOT/'C++'),'/Fe:'+str(exe)]+sources
            # /Bv alone can return an error without a source file; record output without treating it as a build.
            version_command=[compiler,'/Bv']
        else:
            compiler=shutil.which(args.cpp_compiler) or args.cpp_compiler; env=os.environ.copy()
            build_command=[compiler,'-std=c++17','-O3','-mavx2','-mfma','-I'+str(ROOT/'C++'),'-o',str(exe)]+sources
            version_command=[compiler,'--version']
        version=subprocess.run(version_command,env=env,capture_output=True,text=True,errors='replace',timeout=60)
        compiler_version=version.stdout+'\n'+version.stderr
        (logs/'compiler_version.log').write_text(compiler_version,encoding='utf-8')
        run_logged(build_command,logs/'build_cpp.log',cwd=build_dir,env=env)
        if not exe.is_file(): raise RuntimeError('Compiler did not produce the test executable.')
        build_ok=True
        for item in cases:
            name=item['name']; input_rel=item.get('noisy',item.get('input')); input_path=ROOT/input_rel
            output=outputs/(name+'__denoised.ppm'); metrics=outputs/(name+'__metrics.json')
            try:
                run_logged([str(exe),str(input_path),str(output),str(metrics),str(args.runs),str(args.warmup)],logs/(name+'.log'),cwd=build_dir,env=env)
                data=json.loads(metrics.read_text()); samples=list(csv.DictReader(Path(str(metrics)+'.samples.csv').open()))
                values=np.array([float(row['elapsed_ms']) for row in samples]); assert len(values)==args.runs and np.isfinite(values).all() and (values>=0).all()
                denoised=read_image(output); noisy=read_image(input_path)
                if denoised.shape!=noisy.shape: raise ValueError('Output shape mismatch.')
                row={'engine':'cpp','sample':name,'category':'synthetic' if 'clean' in item else 'real','input':input_rel,'output':output.relative_to(session).as_posix(),'output_sha256':sha256(output),'median_elapsed_ms':data['median_elapsed_ms'],'min_elapsed_ms':float(values.min()),'p95_elapsed_ms':float(np.percentile(values,95)),'max_elapsed_ms':float(values.max()),'mean_elapsed_ms':float(values.mean()),'runs':args.runs,'warmup':args.warmup}
                if 'clean' in item:
                    clean=read_image(ROOT/item['clean']); pin=psnr(clean,noisy); pout=psnr(clean,denoised); sin=ssim_simple(clean,noisy); sout=ssim_simple(clean,denoised)
                    row.update(noise_type=item['noise_type'],psnr_input=pin,psnr_output=pout,psnr_gain=pout-pin,ssim_input=sin,ssim_output=sout,ssim_gain=sout-sin,mae_input=mae(clean,noisy),mae_output=mae(clean,denoised))
                ref=references[name]; ref_path=ROOT/ref['path']
                if sha256(ref_path)!=ref['sha256']: raise ValueError('Frozen Java reference hash mismatch.')
                java=read_image(ref_path); diff=np.abs(java-denoised)
                parity.append({'sample':name,'engine':'cpp','identical_to_java':bool(np.array_equal(java,denoised)),'mae_vs_java':mae(java,denoised),'psnr_vs_java':psnr(java,denoised),'max_abs_channel_difference':float(diff.max()),'different_channels':int(np.count_nonzero(diff)),'within_one_8bit_level':bool(diff.max()<=1)})
                rows.append(row)
                print(f'[PASS] {name}: {row["median_elapsed_ms"]:.3f} ms; max Java difference {diff.max():.0f}',flush=True)
            except Exception as error:
                failures.append({'stage':'test','sample':name,'error':str(error)})
                with (logs/(name+'.log')).open('a',encoding='utf-8') as stream: stream.write(traceback.format_exc())
                print(f'[FAIL] {name}: {error}',flush=True)
    except (Exception,KeyboardInterrupt) as error:
        failures.append({'stage':'build_or_setup' if not build_ok else 'interrupted','error':str(error)})
        (logs/'failure.log').write_text(traceback.format_exc(),encoding='utf-8')
        print('[FAIL]',error,flush=True)
    finally:
        write_csv(session/'benchmark.csv',rows,['engine','sample','category','input','output','output_sha256','median_elapsed_ms'])
        write_csv(session/'parity_vs_java.csv',parity,['sample','engine','identical_to_java','mae_vs_java','psnr_vs_java','max_abs_channel_difference','different_channels','within_one_8bit_level'])
        summary={'timestamp':stamp,'engines_built':['cpp'] if build_ok else [],'num_result_rows':len(rows),'expected_cases':expected,'quick':args.quick,'runs':args.runs,'warmup':args.warmup,'status':'pass' if build_ok and expected>0 and len(rows)==expected and not failures else 'fail','parity_status':'pass' if parity and all(row['within_one_8bit_level'] for row in parity) and len(parity)==expected else 'not_verified_or_different','failures':failures,'platform':platform.platform(),'processor':platform.processor(),'python':sys.version,'build_command':build_command,'compiler_version':compiler_version,'median_convention':'upper middle sample, matching previous Windows runners','reference_source':'ANR_AllLanguages_TestResults_20261130_124404_275477.zip'}
        (session/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
        # Include exact sources, test scripts, and reference provenance even on build failure.
        with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
            for p in session.rglob('*'):
                if p.is_file(): z.write(p,p.relative_to(ROOT))
            for rel in ['C++/AdaptiveNoiseRemoval.cpp','C++/AdaptiveNoiseRemoval.h','tests/Cpp/anr_cpp_runner.cpp','dataset/manifest.json','reference/manifest.json','run_cpp_tests.py','metrics.py']:
                z.write(ROOT/rel,'reproduction/'+rel)
        print('[DONE]',archive,flush=True)
    return 0 if summary['status']=='pass' else 1

if __name__=='__main__': raise SystemExit(main())
