import os, subprocess, tempfile
from pathlib import Path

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
                with tempfile.TemporaryDirectory(prefix='apn_cpp_') as tmp:
                    batch = Path(tmp) / 'setup.cmd'
                    batch.write_text(f'@echo off\ncall "{vcvars}" -vcvars_ver={version}\nif errorlevel 1 exit /b 1\necho APN_ENV_BEGIN\nset\n', encoding='utf-8')
                    proc = subprocess.run([env.get('COMSPEC','cmd.exe'),'/d','/c','setup.cmd'],cwd=tmp,env=env,capture_output=True,text=True,errors='replace',timeout=180)
                banner, marker, payload = proc.stdout.partition('APN_ENV_BEGIN')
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

