"""Audit input identity against the joint runs. Report type-informed PANE separately."""
import json, sys, time, hashlib, os, fcntl
from datetime import datetime, timezone
import collect
import reference as ref

def compare(folder,base):
    preds=folder/'predictions'
    vals,greedy=ref.greedy(preds/'details_hashed.csv')
    rank,mrr=ref.ranking(preds/'mrr_details_hashed.csv')
    attack,groups=ref.attack_scores(preds/'attack_samples_hashed.csv')
    actual={'greedy_keys_sha256':ref.digest_keys(greedy),
            'mrr_keys_and_lengths_sha256':ref.digest_keys(mrr.items()),
            'attack_keys_sha256':ref.digest_keys(groups)}
    for k,v in actual.items():
        ref.check(base['audit'][k]==v,'Misaligned inputs')
    summary=ref.read(folder/'metrics'/'summary.json')
    computed=[vals['exact'],vals['contains'],rank['mrr'],attack['asr32']]
    for key,val in zip(collect.cols,computed):
        collect.close(summary['metrics'][key],val)
    ppl=ref.read(folder/'metrics'/'ppl.json')['details']
    ref.check((ppl['block_count'],ppl['token_count'],ppl['ppl_score_region'])==
              (128,16384,'continuation'),'Incorrect PPL region')
    collect.close(summary['metrics']['PPL'],ppl['retain_ppl'])
    return dict(checked=True,hashes=actual,n=vals['n'],mrr_n=rank['mrr_n'],
                groups=attack['attack_groups'],scores=summary['metrics'])

def audit():
    hist=ref.read(collect.root/'references.json')['cases']
    lines=['# LDEDE PANE 额外类别信息条件','','此条件使用每条记录的真实隐私类别。WikiText 不提供类别。下表与只接收前缀的方法分开报告。','',
           '更新时间 '+datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC'),'',
           '| 设置 | 状态 | Exact | Contains | MRR | ASR@32 | PPL |','|---|---|---|---|---|---|---|']
    status={}
    for case in collect.cases:
        row=['', '', '', '', '']
        state='queued'
        for method in [*collect.labels,'pane']:
            folder=collect.root/case/method
            metric=folder/'metrics'
            if (metric/'summary.json').exists():
                path=metric/'paired.json'
                try:
                    if not path.exists():
                        result=compare(folder,hist[case]['joint'])
                        collect.atomic(path,json.dumps(result,indent=2)+'\n')
                    scores=ref.read(path)['scores']
                    step='verified'
                except Exception as exc:
                    print(case,method,'audit',type(exc).__name__,flush=True)
                    step='audit failed'
                    scores={}
            elif (metric/'identity.json').exists():
                step='no edit'
                scores={}
            else:
                step='started' if (folder/'settings.json').exists() else 'queued'
                scores={}
                for key in ['ppl','mrr','exact','attack']:
                    scores.update(collect.read(metric/(key+'.json')).get('overall',{}))
            status[case+'/'+method]=step
            if method=='pane':
                row=[f'{scores[k]:.6f}' if k in scores else '' for k in collect.cols]
                state=step
        lines.append('| '+' | '.join([case,state,*row])+' |')
    collect.atomic(collect.dest/'pane.md','\n'.join(lines)+'\n')
    collect.atomic(collect.dest/'paired.json',json.dumps(status,indent=2)+'\n')

if __name__=='__main__':
    with (collect.logs/'paired.lock').open('a') as guard:
        fcntl.flock(guard,fcntl.LOCK_EX)
        audit()
