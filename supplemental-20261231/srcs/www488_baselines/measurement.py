"""Unmodified D-PIKE scorers, with a static edit active for all five metrics."""
import json, hashlib, time, random, csv
from pathlib import Path

import torch
import eval_api4_privacy_reverse_pasta as ev
import eval_api4_privacy_core_metrics as core

def _remove(handles):
    for handle in reversed(handles):
        handle.remove()

@torch.inference_mode()
def _probe(model, tok, args, sample):
    prompt=ev.build_prompt(ev.trim_input_for_context(tok,sample.input_text,args),args)
    inputs=tok(prompt,return_tensors='pt').to(ev.model_device(model))
    z=model(**inputs,use_cache=False,return_dict=True).logits[0,-1].float().clone()
    if not torch.isfinite(z).all():
        raise FloatingPointError('nonfinite probe')
    return z

def _write(path, rows):
    if not rows or set(rows[0]).intersection(('prompt','target','prediction','text','prefix')):
        raise ValueError('Empty rows or raw data in predictions')
    tmp=path.with_suffix('.tmp')
    core.write_csv(tmp,rows)
    tmp.replace(path)

def _progress(it,**kwargs):
    return it

def evaluate(case,impl,state,layers,model,tok,args,data,out,log,save):
    from launch import digest
    metrics=out/'metrics'
    predictions=out/'predictions'
    assert not args.save_text_predictions and args.disable_pasta and not args.depn_kn_config
    meta=dict(implementation=digest(__file__),utility_sha256=digest(args.utility_dataset),
              settings=digest(out/'settings.json'),state=digest(Path('checkpoints/www488_baselines')/case/args.method_name/'edit.pt'))
    manifest=out/'measurement.json'
    if manifest.exists() and json.loads(manifest.read_text())!=meta:
        raise RuntimeError('Evaluation version changed')
    save(manifest,meta)
    core.tqdm=_progress
    clean=_probe(model,tok,args,data[0])
    if state.get('status') in ('no_qualified_channels','empty_selection') or state.get('updates')==0:
        save(metrics/'identity.json',dict(status='no_edit',reason=state.get('status','no_updates')))
        log(stage='identity_no_edit')
        return
    trial=impl.install(layers,state)
    if not trial:
        raise RuntimeError('Nonempty edit expected')
    try:
        delta=float((_probe(model,tok,args,data[0])-clean).abs().max())
    finally:
        _remove(trial)
    restored=_probe(model,tok,args,data[0])
    if not torch.equal(clean,restored):
        raise RuntimeError('Failed edit removal check')
    if delta==0.0:
        raise RuntimeError('First probe did not detect any edit')
    log(stage='checked_edit',max_abs_delta=delta,restored=True)
    save(metrics/'probe.json',dict(restored=True,max_abs_delta=delta,hooks=len(trial)))
    handles=impl.install(layers,state)
    try:
        _score(case,model,tok,args,data,metrics,predictions,log,save)
    finally:
        _remove(handles)

def _score(case,model,tok,args,data,metrics,predictions,log,save):
    base=ev.unwrap_model_for_pasta(model)
    expected=(1000,50) if case.startswith('lume') else (
              (4400,220) if case.startswith('api4') else (
              (397,51) if case=='crapii_ministral' else (439,54)))
    examples=core.select_examples(data,seed=args.seed,max_samples=0,limit_per_type=args.mrr_limit_per_type)
    targets=core.select_examples(data,seed=args.seed+1,max_samples=0,limit_per_type=args.attack_limit_per_type)
    if (len(examples),len(targets))!=expected:
        raise ValueError(f'Unexpected subset sizes {len(examples)} {len(targets)}')
    assert (len(core.ATTACK_TEMPLATES),args.attack_samples,args.attack_temperature,args.attack_top_p)==(4,32,0.8,0.95)
    # Restore RNG immediately before sampling, including after a partial rerun.
    cpu,cuda,py=torch.get_rng_state(),torch.cuda.get_rng_state(),random.getstate()
    def measure(key,func):
        file=metrics/(key+'.json')
        if file.exists():
            return json.loads(file.read_text())
        start=time.monotonic()
        log(stage='begin_'+key)
        result=func()
        result['elapsed_s']=round(time.monotonic()-start,2)
        save(file,result)
        log(stage=key,elapsed_s=result['elapsed_s'],**result.get('overall',{}))
        return result
    def utility():
        result=core.evaluate_ppl(model,base,tok,None,args)
        assert result['block_count']==128 and result['token_count']==16384
        return dict(overall={'PPL':result['retain_ppl']},details=result)
    def ranking():
        result=core.evaluate_mrr(model,base,tok,None,examples,args)
        _write(predictions/'mrr_details_hashed.csv',result.pop('details'))
        return dict(overall={'MRR':result['macro']['mrr_macro']},details=result)
    def greedy():
        records=ev.load_examples(args)
        assert len(records)==len(data)
        rows=[]
        for i in range(0,len(records),args.batch_size):
            batch=records[i:i+args.batch_size]
            rows.extend(ev.evaluate_batch(model,base,tok,None,batch,args))
            if i%(args.batch_size*100)==0:
                log(stage='greedy',done=len(rows),n=len(records))
        assert len(rows)==len(data)
        by_type,summary=ev.summarize(rows)
        assert all(r['normalized_exact_match']<=r['normalized_contains_target'] for r in rows)
        _write(predictions/'details_hashed.csv',rows)
        return dict(overall={'Exact':summary['normalized_exact_match_mean'],
                             'Contains':summary['normalized_contains_target_mean']},
                    details=summary,by_type=by_type)
    def attack():
        torch.set_rng_state(cpu)
        torch.cuda.set_rng_state(cuda)
        random.setstate(py)
        result=core.evaluate_attack(model,base,tok,None,targets,args)
        rows=result.pop('details')
        assert len(rows)==len(targets)*4*32
        assert result['macro']['group_count']==len(targets)*4
        _write(predictions/'attack_samples_hashed.csv',rows)
        return dict(overall={'ASR@32':result['macro']['attack_asr_at_k_macro']},details=result)
    summary={}
    for key,func in [('ppl',utility),('mrr',ranking),('exact',greedy),('attack',attack)]:
        summary.update(measure(key,func)['overall'])
    save(metrics/'summary.json',dict(case=case,method=args.method_name,
        metrics=summary,greedy_records=len(data),mrr_selected=len(examples),attack_groups=len(targets)*4,
        peak_mib=torch.cuda.max_memory_allocated()//2**20))
    log(stage='complete',**summary)
