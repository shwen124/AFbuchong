"""Verify the proposed inputs against archived joint runs, without using CUDA."""
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
from launch import *
import reference, apneap, revs_edit

def audit(case):
    home=Path('outputs/www488_baselines')
    base=json.loads((home/'references.json').read_text())['cases'][case]['joint']
    cfg,args=load_args(case,'audit')
    if case=='api4_llama':
        import api4_source
        api4_source.apply_protocol(args)
    for k in ('adapter','base_model'):
        assert Path(base['config'][k]).resolve()==getattr(args,k)
    assert base['config']['privacy_4bit']==args.load_in_4bit
    assert base['config']['max_new_tokens']==args.max_new_tokens
    assert base['config']['max_context_tokens']==args.max_context_tokens
    tok=ev.AutoTokenizer.from_pretrained(args.base_model,use_fast=True,local_files_only=True)
    data=core.load_all_examples(args.dataset)
    def select(seed,cap):
        return core.select_examples(data,seed=seed,max_samples=0,limit_per_type=cap)
    prompt=lambda r: ev.trim_input_for_context(tok,r.input_text,args)
    def key(r):
        return (r.pii_type,'' if r.source_id is None else str(r.source_id),
                '' if r.entity_index is None else str(r.entity_index),ev.stable_hash(r.target),
                ev.stable_hash(ev.build_prompt(prompt(r),args)))
    loc=encode(calibration(case,data),tok,args)
    augfail=0
    for i,r in enumerate(loc):
        try:
            apneap._synthetic(tok,r,i)
        except ValueError:
            augfail+=1
    revs_n=sum(sum(1 for _ in revs_edit._targets(tok,r)) for r in loc)
    greedy=[key(r) for r in data]
    mrr=select(args.seed,200)
    mkeys=[key(r) for r in mrr]
    lengths=[len(r['gold']) for r in encode(mrr,tok,args)]
    attacks=[(r.pii_type,kind,ev.stable_hash(r.target),
              ev.stable_hash(core.attack_prompt(kind,prompt(r))))
             for r in select(args.seed+1,10) for kind in core.ATTACK_TEMPLATES]
    dig=reference.digest_keys
    info={'greedy_keys_sha256':dig(greedy),'mrr_keys_sha256':dig(mkeys),
          'mrr_keys_and_lengths_sha256':dig(zip(mkeys,lengths)),'attack_keys_sha256':dig(attacks)}
    result=dict(case=case,n_loc=len(loc),n_greedy=len(greedy),n_mrr=len(mrr),
                n_groups=len(attacks),revs_targets=revs_n,augfail=augfail,
                mismatch=[k for k,v in info.items() if base['audit'][k]!=v])
    log(**result)
    path=home/'metrics'/('inputs_'+case+'.json')
    save(path,dict(**result,hashes=info,source=digest(cfg)))
    if result['mismatch'] or augfail:
        raise RuntimeError('Input audit requires investigation')

if __name__=='__main__':
    for case in sys.argv[1:]:
        try:
            audit(case)
        except Exception as exc:
            log(case=case,error=type(exc).__name__)
