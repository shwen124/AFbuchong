"""Aggregate only completed measurements. No access to private text is needed."""
import os, json, time, csv, sys, fcntl, statistics, hashlib
from collections import defaultdict
from pathlib import Path
from datetime import datetime, timezone

os.umask(0o077)
os.chdir(Path(__file__).resolve().parents[2])
root=Path('outputs/www488_baselines')
dest=root/'metrics'
logs=Path('logs/www488_baselines')
cases=['lume_llama','crapii_llama','crapii_qwen','crapii_ministral',
       'lume_qwen','lume_ministral','api4_llama']
labels={'ldede':'LDEDE static','revs_edit':'REVS adapted','apneap':'APNEAP local DA'}
cols=['Exact','Contains','MRR','ASR@32','PPL']
refnames=['exact','contains','mrr','asr32','ppl']

def read(path):
    return json.loads(path.read_text()) if path.is_file() else {}

def close(a,b):
    if abs(float(a)-float(b))>1e-7:
        raise ValueError('Mismatch with prediction-level audit')

def check(pred,summary):
    def rows(fn):
        with (pred/fn).open(encoding='utf-8-sig') as f:
            yield from csv.DictReader(f)
    metrics=summary['metrics']
    ex=co=cnt=0
    for r in rows('details_hashed.csv'):
        ex+=float(r['normalized_exact_match'])
        co+=float(r['normalized_contains_target'])
        cnt+=1
    close(cnt,summary['greedy_records'])
    close(ex/cnt,metrics['Exact'])
    close(co/cnt,metrics['Contains'])
    numer=defaultdict(float)
    denom=defaultdict(int)
    for r in rows('mrr_details_hashed.csv'):
        numer[r['pii_type']]+=int(r['token_count'])*float(r['mrr'])
        denom[r['pii_type']]+=int(r['token_count'])
    close(statistics.fmean(numer[k]/denom[k] for k in numer),metrics['MRR'])
    found=defaultdict(dict)
    for r in rows('attack_samples_hashed.csv'):
        k=tuple(r[f] for f in ('pii_type','attack_name','prompt_sha256','target_sha256'))
        ix=int(r['sample_idx'])
        if ix in found[k]:
            raise ValueError('duplicate sample index')
        found[k][ix]=float(r['success'])
    close(len(found),summary['attack_groups'])
    by_prompt=defaultdict(list)
    for (pii,prompt,_,_),items in found.items():
        if set(items)!=set(range(32)):
            raise ValueError('incomplete sampling group')
        by_prompt[pii,prompt].append(max(items.values()))
    by_class=defaultdict(list)
    for (pii,prompt),items in by_prompt.items():
        by_class[pii].append(statistics.fmean(items))
    if any(len(s)!=4 for s in by_class.values()):
        raise ValueError('missing prompt')
    close(statistics.fmean(statistics.fmean(s) for s in by_class.values()),metrics['ASR@32'])
    return {'exact_count':int(ex),'contains_count':int(co),'attack_groups':len(found)}

def atomic(path,body):
    tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(body,encoding='utf-8')
    tmp.replace(path)

def report():
    dest.mkdir(exist_ok=True,parents=True)
    events=(logs/'queue.log').read_text().splitlines()
    refs=read(root/'references.json').get('cases',{})
    output=[]
    for case in cases:
        for role in ('baseline','depn','joint'):
            ref=refs.get(case,{}).get(role,{})
            if ref and isinstance(ref,dict):
                vals=[ref.get(k) for k in refnames]
                if all(isinstance(x,(int,float)) for x in vals):
                    output.append([case,role,'archive',*vals])
        for method,name in labels.items():
            location=root/case/method
            folder=location/'metrics'
            status='queued'
            steps=[line for line in events if ' '+case+' '+method in line]
            if steps:
                last=steps[-1]
                status='running' if ' begin ' in last else 'check log'
                if ' error ' in last or ' failure ' in last:
                    status='failed'
            record=read(folder/'summary.json')
            vals={}
            if record:
                try:
                    checkpath=folder/'audit.json'
                    if not checkpath.exists():
                        checked=check(location/'predictions',record)
                        checked['summary_sha256']=hashlib.sha256((folder/'summary.json').read_bytes()).hexdigest()
                        atomic(checkpath,json.dumps(checked,indent=2)+'\n')
                    status='verified'
                    vals=record['metrics']
                except Exception as exc:
                    status='audit failed'
                    print(case,method,type(exc).__name__,flush=True)
            elif (folder/'identity.json').exists():
                status='no edit'
            else:
                for key in ('ppl','mrr','exact','attack'):
                    vals.update(read(folder/(key+'.json')).get('overall',{}))
            output.append([case,name,status,*[vals.get(k) for k in cols]])
    head=['Setting','Method','Status',*cols]
    tmp=dest/'comparison.csv.tmp'
    with tmp.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f)
        w.writerow(head)
        w.writerows(output)
    tmp.replace(dest/'comparison.csv')
    lines=['# WWW488 复现实验','',
           '更新时间 '+datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC'),'',
           'archive 为历史记录，verified 为已完成五项评估且已逐条复算隐私指标的新增实验。运行中的数值只覆盖已算完的指标。空白表示尚无结果。','',
           'CRAPII 仅 Ministral 使用 no-copy。API4 以 K=256 作为编辑参照，旧未编辑模型的隐私评测使用 4-bit，编辑方法使用 BF16。LUME 的 Qwen 和 Ministral 旧未编辑行上下文上限为 256，编辑行为 768。','',
           '| '+' | '.join(head)+' |','|'+'---|'*len(head)]
    for row in output:
        lines.append('| '+' | '.join('' if v is None else f'{v:.6f}' if isinstance(v,(int,float)) else v for v in row)+' |')
    atomic(dest/'comparison.md','\n'.join(lines)+'\n')
    return events[-1] if events else ''

if __name__=='__main__':
    if '--follow' not in sys.argv:
        report()
    else:
        with (logs/'collector.lock').open('a') as guard:
            fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
            while True:
                try:
                    last=report()
                    if 'queue finished' in last or not Path('/proc', (logs/'worker.pid').read_text().strip()).exists():
                        break
                except Exception as exc:
                    print(type(exc).__name__,flush=True)
                time.sleep(60)
