"""Resume only unfinished, validated Qwen jobs; do not reopen Llama."""
from pathlib import Path
import time,sys,os,json,subprocess,hashlib,zipfile,fcntl,datetime
os.umask(0o077)
root=Path.cwd()
base='www488_fix_01'
src=root/'srcs'/base
logs=root/'logs'/base
sys.path.insert(0,str(src))
from env import worker_env
py=root/'.venvs/default/bin/python'
jobs=['crapii_qwen','lume_qwen']
def event(kind,**kw):
 print(json.dumps(dict(now=datetime.datetime.now(datetime.timezone.utc).isoformat(),event=kind,**kw)),flush=True)
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
 return h.hexdigest()
def work(c,job_folder):
 out=root/'outputs'/base/c/'revs_edit'
 ck=root/'checkpoints'/base/c/'revs_edit'
 if (out/'metrics/summary.json').is_file():
  event('already_complete',case=c);return
 with (logs/(c+'.lock')).open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  proof=json.loads((out.parent.parent/'pilot'/c/'pilot.json').read_bytes())
  state=json.loads((ck/'source.json').read_bytes())
  assert proof['passed'] and proof['code']==sha(src/'revs_edit.py')==state['implementation']
  assert state['driver']==sha(src/'launch.py')
  path=ck/('edit.pt' if (ck/'edit.pt').is_file() else 'revs_resume.pt')
  event('verifying',case=c,file=path.name,size=path.stat().st_size)
  with zipfile.ZipFile(path) as z:
   assert len(z.infolist())>3
   bad=z.testzip()
   if bad:raise ValueError('Checkpoint CRC failed: '+bad)
  try:
   (job_folder/(c+'-original.pt')).hardlink_to(path)
  except OSError as e:
   event('hardlink_unsupported',case=c,err=e.errno)
  event('verified',case=c)
  env=worker_env()
  with (job_folder/(c+'.log')).open('xb') as f:
   task=subprocess.Popen([str(py),'-u',str(src/'launch.py'),c,'revs_edit','run'],cwd=root,env=env,stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT,pass_fds=(lock.fileno(),))
   event('started',case=c,pid=task.pid)
   rc=task.wait()
  event('finished',case=c,rc=rc)
  if rc!=0:raise RuntimeError('worker exit '+str(rc))
  final=json.loads((out/'metrics/summary.json').read_bytes())
  assert final['greedy_records']==state['n_eval'] and len(final['metrics'])==5
  event('complete',case=c,metrics=final['metrics'])
def run():
 job_folder=Path(__file__).parent
 with (logs/'resume4090.lock').open('a') as lk:
  fcntl.flock(lk,fcntl.LOCK_EX|fcntl.LOCK_NB)
  for c in jobs:
   try:work(c,job_folder)
   except Exception as exc:
    event('failure',case=c,reason=str(exc)[:300])
  event('queue_end')
if __name__=='__main__':
 run()
