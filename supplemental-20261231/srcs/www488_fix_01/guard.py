import sys,os,json,hashlib,time,subprocess,fcntl
from pathlib import Path
from env import worker_env
os.umask(0o077)
case=sys.argv[1]
assert case in ['lume_qwen','crapii_qwen']
src=Path('srcs/www488_fix_01')
log=Path('logs/www488_fix_01')
out=Path('outputs/www488_fix_01')
flag=out/'pilot'/case/'pilot.json'
lock=open(log/(case+'.lock'),'a')
fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
for _ in range(120):
 if flag.exists():break
 time.sleep(5)
proof=json.loads(flag.read_text())
print('PILOT',case,proof,flush=True)
assert proof['passed'] and proof['code']==hashlib.sha256((src/'revs_edit.py').read_bytes()).hexdigest()
assert not (out/case/'revs_edit/metrics/summary.json').exists()
for _ in range(180):
 free=int(subprocess.check_output(['nvidia-smi','--query-gpu=memory.free','--format=csv,noheader,nounits']).strip())
 if free>15500:break
 time.sleep(5)
assert free>15500
print("Launching full run",case,flush=True)
rc=subprocess.call(['.venvs/default/bin/python','-u',str(src/'launch.py'),case,'revs_edit','run'],env=worker_env(),stdin=subprocess.DEVNULL,pass_fds=(lock.fileno(),))
print('EXIT',rc,flush=True)
sys.exit(rc)
