import csv, json, hashlib, subprocess, platform
from pathlib import Path
from collections import Counter
from measure import out,base,c,record,load
hardware=out/'hardware'
hardware.mkdir(exist_ok=True)
for item in ['raw.csv','summary.csv','environment.json']:
    (hardware/item).write_bytes((base/'hardware'/item).read_bytes())
rows=[]
for path in sorted((out/'raw').glob('audit*.json')):
    settings=json.loads(path.read_text());exe=Path(settings['cmd'][1]);sh=hashlib.sha256(exe.read_bytes()).hexdigest()
    for old in ('equal_cap','final_width'):
        assert sh==json.loads((base/old/'design.json').read_text())['sha256'][str(exe)]
    assert settings['observed']==[['1','8','1800000']]
    rows.append(dict(raw=path.stem+'.csv',samples=settings['samples'],observed_threads=1,cpu=8,khz=1800000,driver_sha256=sh,**settings['env']))
assert len(rows)==36
record('thread_check.csv',rows)
print('samples',sum(row['samples'] for row in rows))
info=dict(model=Path('/proc/device-tree/model').read_text().rstrip('\0'),mem_total=Path('/proc/meminfo').read_text().splitlines()[0],memory_reg_hex=Path('/proc/device-tree/memory@102000000/reg').read_bytes().hex(),kernel=platform.release(),faiss=subprocess.check_output(['git','-C','/opt/faiss','rev-parse','HEAD'],text=True).strip(),compiler=subprocess.check_output(['gcc','-dumpfullversion'],text=True).strip(),cpus={})
for i,block in enumerate(Path('/proc/cpuinfo').read_text().strip().split('\n\n')):
    vals=dict((line.split(':')[0].strip(),line.split(':')[1].strip()) for line in block.splitlines() if ':' in line)
    if 'processor' not in vals:continue
    freq=Path('/sys/devices/system/cpu')/('cpu'+vals['processor'])/'cpufreq'
    info['cpus'][vals['processor']]=dict(model=vals['model name'],**{f:(freq/f).read_text().strip() for f in ['scaling_setspeed','scaling_cur_freq','scaling_governor','cpuinfo_max_freq']})
(hardware/'system.json').write_text(json.dumps(info,indent=2))
old=load(base/'equal_cap/runs.csv')
record('sq8_original.csv',[r for r in old if r['backend'] in ('sq8','faiss') and r['dataset']!='turing'])
for row in load(out/'table4_runs.csv'):
    path=(base/'final_width/raw' if int(row['seed']) in (29,43) else out/'raw')/row['raw']
    assert hashlib.sha256(path.read_bytes()).hexdigest()==row['raw_sha256']
for name in ['sq8_runs','s1_runs']:
    for r in load(out/(name+'.csv')):
        path=(out/'s1/raw' if name=='s1_runs' else out/'raw')/r['raw']
        assert hashlib.sha256(path.read_bytes()).hexdigest()==r['raw_sha256']
print(info['compiler'],info['kernel'],info['cpus']['8'])
