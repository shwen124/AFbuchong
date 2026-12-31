import os,time,subprocess,sys,fcntl
from pathlib import Path
from env import worker_env
lock=Path("logs/www488_fix_01/lume_llama.lock").open("a")
fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
while True:
    free=int(subprocess.check_output(['nvidia-smi','--query-gpu=memory.free','--format=csv,noheader,nounits']).strip())
    available=int([l for l in Path('/proc/meminfo').read_text().splitlines() if l.startswith('MemAvailable:')][0].split()[1])//1024
    if free>11700 and available>4400: break
    print('Waiting for capacity',free,available,flush=True)
    time.sleep(35)
print('Starting Llama calibration',free,available,flush=True)
rc=subprocess.call(['.venvs/default/bin/python','-u','srcs/www488_fix_01/llama_compare.py','lume_llama','ldede','run'],env=worker_env(),stdin=subprocess.DEVNULL,pass_fds=(lock.fileno(),))
print('EXIT',rc,flush=True)
sys.exit(rc)
