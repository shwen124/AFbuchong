from pathlib import Path
import os,sys,datetime,signal,math,time,json,fcntl
D=Path(__file__).resolve().parent
root=Path.cwd().resolve()
os.chdir(root)
O=Path('outputs/www488_fix_01')
pid=int((D/'queue.pid').read_text())
cases=['crapii_qwen','lume_qwen']
ref=json.loads(Path('results/guard_reference.json').read_bytes())['cases']
limit={c:2*float(ref[c]['baseline']['ppl']) for c in cases}
assert 16.5<limit['lume_qwen']<16.7 and 127.9<limit['crapii_qwen']<128.1
def log(k,**kw):
 print(json.dumps(dict(event=k,now=datetime.datetime.now(datetime.timezone.utc).isoformat(),**kw)),flush=True)
def verdict(o,c):
 v=o.get('overall',{}).get('PPL')
 if not isinstance(v,(int,float)) or not math.isfinite(v) or v<1: return 'invalid'
 if v>limit[c]:return 'high'
 d=o.get('details',{})
 if d.get('block_count')!=128 or d.get('token_count')!=16384:return 'bad_count'
 return 'passed'
def matches(child,c):
 path=Path('/proc')/str(child)
 try:
  a=(path/'cmdline').read_bytes().split(b'\0')
  expected=[str(root/'.venvs/default/bin/python'),'-u',str(root/'srcs/www488_fix_01/launch.py'),c,'revs_edit','run']
  return [x.decode() for x in a[:6]]==expected and int((path/'stat').read_text().split()[3])==pid and (path/'cwd').resolve()==root and os.path.samefile(path/'fd/1',D/(c+'.log'))
 except (ProcessLookupError,FileNotFoundError):return False
def stop_if_owned(child,c):
 try:
  fd=os.pidfd_open(child)
  try:
   if not matches(child,c):return 'not_owned_or_exited'
   signal.pidfd_send_signal(fd,signal.SIGTERM)
   return 'halted_after_saved_metrics'
  finally:os.close(fd)
 except ProcessLookupError:return 'already_exited'
def test():
 for c in cases:
  for x,res in [(1.15*limit[c]/2,'passed'),(limit[c]*1.01,'high'),(None,'invalid'),(float('nan'),'invalid')]:
   assert verdict({'overall':{'PPL':x},'details':{'block_count':128,'token_count':16384}},c)==res
  assert verdict({'overall':{'PPL':5.0}},c)=='bad_count'
def main():
 lock=(D/'guard.lock').open('a')
 fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 log('armed',limits=limit,parent=pid)
 seen=set();done=set()
 while True:
  queue=[json.loads(l) for l in (D/'queue.log').read_text().splitlines() if l.endswith('}')]
  for rec in queue:
   if rec.get('event')!='started':continue
   c=rec['case'];child=rec['pid']
   if c not in cases or c in done:continue
   if c not in seen:
    log('watching',case=c,child=child,verified=matches(child,c))
    seen.add(c)
   path=O/c/'revs_edit/metrics/ppl.json'
   if not path.is_file():continue
   try:o=json.loads(path.read_bytes())
   except (ValueError,OSError): continue
   v=verdict(o,c)
   value=o.get('overall',{}).get('PPL')
   d=dict(case=c,worker=child,actual=str(value),limit=limit[c],status=v)
   p=D/(c+'.ppl_check.json')
   p.write_text(json.dumps(d,indent=2))
   if v!='passed':d['action']=stop_if_owned(child,c)
   log('checked',**d)
   done.add(c)
  if len(done)==2 or any(r.get('event')=='queue_end' for r in queue) or not (Path('/proc')/str(pid)).exists():break
  time.sleep(.5 if len(seen)>len(done) else 3)
 log('exit',checked=sorted(done))
if __name__=='__main__':
 test()
 if '--test' in sys.argv:
  print('guards passed',limit)
  for l in (D/'queue.log').read_text().splitlines():
   j=json.loads(l)
   if j['event']=='started':print('verified matching process:',j['case'],matches(j['pid'],j['case']))
 else:main()
