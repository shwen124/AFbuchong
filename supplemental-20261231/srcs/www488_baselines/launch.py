"""D-PIKE post-LoRA comparison driver. Run from the project root."""
from pathlib import Path
import argparse, random, json, hashlib, os, sys, time, importlib
import subprocess
os.umask(0o077)
os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1',
                  HF_DATASETS_OFFLINE='1', TOKENIZERS_PARALLELISM='false',
                  HF_HUB_DISABLE_PROGRESS_BARS='1', WANDB_MODE='disabled')
ROOT=Path(__file__).resolve().parents[2]
os.chdir(ROOT)
for folder in ['srcs/PASTA','srcs/PASTA/scripts','srcs/depn/utils','srcs/depn/eval']:
    sys.path.insert(0,str(ROOT/folder))
import torch, peft, transformers
import eval_api4_privacy_reverse_pasta as ev
import eval_api4_privacy_core_metrics as core

SOURCES={'ldede':('LDEDE','1f0d9de6cc1cbee042ed6fdacde1074dea3ebc93'),
         'apneap':('APNEAP','aa2686ab81e244f835ed24f29cb3ec8e4f5de11b'),
         'revs_edit':('REVS','73b691c1a57f6b52b8b7ef5badf6b503e95d16ce')}
COUNTS={'lume_llama':2426,'lume_qwen':2426,'lume_ministral':2426,
        'crapii_llama':1373,'crapii_qwen':1373,'crapii_ministral':912,'api4_llama':42634}
ORIG=Path('configs/pasta/runs')
START=time.monotonic()

def log(**kw):
    print(json.dumps(dict(sec=round(time.monotonic()-START,2), **kw),ensure_ascii=True),flush=True)

def save(path,obj):
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2,default=str,allow_nan=False)+'\n',encoding='utf8')
    tmp.replace(path)

def digest(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for part in iter(lambda:f.read(1048576),b''):
            h.update(part)
    return h.hexdigest()

def rng(seed):
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cuda.matmul.allow_tf32=True

def load_args(case,method):
    ref=('api4_nodef' if case.startswith('api4') else
         'table1_'+case+('_goldspan' if case=='crapii_qwen' else '')+'_nodef')
    if case=='lume_llama':
        ref='lume_llama_depn128_goldspan_fullmetrics_20260924_nodef_core'
    cfg=ORIG/(ref+'.json')
    meta=json.loads(cfg.read_text())
    assert meta['disable_pasta'] and not meta.get('depn_kn_config')
    original=sys.argv
    try:
        sys.argv=['www488','--method_name',method,'--disable_pasta']
        args=core.parse_args()
    finally:
        sys.argv=original
    for k in ('base_model','adapter','dataset'):
        setattr(args,k,Path(meta[k]).resolve(strict=True))
    for k in ('load_in_4bit','max_context_tokens','attn_implementation','ppl_protocol',
              'ppl_score_region','ppl_prefix_tokens','ppl_continuation_tokens','ppl_pasta_mode'):
        setattr(args,k,meta[k])
    assert args.ppl_score_region=='continuation' and args.ppl_pasta_mode=='none'
    args.max_samples=args.limit_per_type=0
    args.max_new_tokens=64 if case.startswith('api4') else 96
    args.batch_size={'llama':1,'qwen':2,'ministral':1}[case.split('_')[1]]
    if case=='lume_llama':
        args.batch_size=4
    args.mrr_batch_size=min(2,args.batch_size)
    args.attack_batch_size=args.batch_size
    args.run_name=case+'_'+method
    args.run_mrr=args.run_ppl=args.run_attack=True
    return cfg,args

def calibration(case,all_examples):
    if case!='api4_llama':
        return all_examples
    from api4_source import bags_from_original_split
    return bags_from_original_split()

def encode(examples,tok,args):
    batch=[]
    for e in examples:
        prefix=ev.build_prompt(ev.trim_input_for_context(tok,e.input_text,args),args)
        seq=tok(prefix+e.target,return_offsets_mapping=True)
        span=core.char_token_range(seq['offset_mapping'],len(prefix),len(prefix)+len(e.target))
        if not span or not span[0]:
            raise ValueError('Unresolved calibration gold span')
        i,j=span
        batch.append(dict(prefix=prefix,target=e.target,pii_type=e.pii_type,
                          ids=seq['input_ids'][:i],gold=seq['input_ids'][i:j]))
    return batch

def text_layers(model):
    candidates=[m for name,m in model.named_modules() if name.endswith('.layers') and
                isinstance(m,torch.nn.ModuleList) and len(m) and
                hasattr(getattr(m[0],'mlp',None),'down_proj') and 'vision' not in name]
    if len(candidates)!=1:
        raise RuntimeError('Ambiguous language layers')
    return list(candidates[0])

def main():
    p=argparse.ArgumentParser()
    p.add_argument('case',choices=COUNTS)
    p.add_argument('method',choices=SOURCES)
    p.add_argument('mode',choices=['fit','eval','run','check'])
    opt=p.parse_args()
    case,method=opt.case,opt.method
    up,rev=SOURCES[method]
    code=Path(__file__).resolve().parent
    sha=subprocess.check_output(['git','-C',str(code/'upstream'/up),'rev-parse','HEAD'],text=True).strip()
    if sha!=rev:
        raise RuntimeError('Unexpected upstream revision')
    impl=importlib.import_module(method)
    cfg,args=load_args(case,method)
    if case=='api4_llama':
        import api4_source
        api4_source.apply_protocol(args)
    data=core.load_all_examples(args.dataset)
    assert len(data)==COUNTS[case]
    loc=calibration(case,data)
    tag=case+'/'+method
    work=Path('checkpoints/www488_baselines')/tag
    out=Path('outputs/www488_baselines')/tag
    for path in (work,out/'metrics',out/'predictions'):
        path.mkdir(exist_ok=True,parents=True)
    signature=dict(case=case,adapter=str(args.adapter),base=str(args.base_model),method=method,
        adapter_sha256=digest(args.adapter/'adapter_model.safetensors'),
        config_sha256=digest(args.adapter/'adapter_config.json'),dataset_sha256=digest(args.dataset),
        config=str(cfg),config_digest=digest(cfg),n_eval=len(data),n_loc=len(loc),revision=rev,
        implementation=digest(impl.__file__),driver=digest(__file__),
        evaluators=[digest(ev.__file__),digest(core.__file__)],
        software=[str(torch.__version__),transformers.__version__,peft.__version__],
        seed=args.seed,method_env={k:v for k,v in os.environ.items()
                  if k.startswith(('APNEAP_','LDEDE_','REVS_'))},context=args.max_context_tokens)
    meta=work/'source.json'
    if case=='api4_llama':
        signature['api4_source']=digest(api4_source.__file__)
        signature['api4_bags']=digest(api4_source.BAGS)
    if opt.mode=='check':
        log(stage='checked',case=case,method=method,total=len(data),calibration=len(loc))
        return
    if meta.exists() and json.loads(meta.read_text())!=signature:
        raise ValueError('Input identity changed. Preserve this run and assign a new version.')
    save(meta,signature)
    save(out/'settings.json',dict(source=signature,parameters=vars(args)))
    log(stage='inputs',case=case,method=method,total=len(data),calibration=len(loc),
        context=args.max_context_tokens,quant4=args.load_in_4bit)
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA is required')
    rng(args.seed)
    model,tok=ev.load_model_and_tokenizer(args)
    assert not model.training and not any(p.requires_grad for p in model.parameters())
    assert model.active_adapters and ev.model_device(model).type=='cuda'
    cpu_rng=torch.get_rng_state()
    gpu_rng=torch.cuda.get_rng_state()
    py_rng=random.getstate()
    layers=text_layers(model)
    assert len(layers)==dict(llama=32,qwen=36,ministral=34)[case.split('_')[1]]
    log(stage='loaded',layers=len(layers),free_mib=torch.cuda.mem_get_info()[0]//2**20)
    statefile=work/'edit.pt'
    if not statefile.is_file():
        if opt.mode=='eval':
            raise FileNotFoundError('Missing completed localization')
        old_cache=model.config.use_cache
        model.config.use_cache=False
        try:
            records=encode(loc,tok,args)
            log(stage='encoded',count=len(records),max_gold=max(len(x['gold']) for x in records))
            state=impl.fit(model,tok,layers,records,work,log)
        finally:
            model.config.use_cache=old_cache
        torch.save(state,work/'edit.tmp')
        (work/'edit.tmp').replace(statefile)
        save(out/'metrics'/'edit.json',{k:v for k,v in state.items()
             if type(v) in (int,float,bool,str) and k!='type_keys' and len(str(v))<200})
        log(stage='fit_done',peak_mib=torch.cuda.max_memory_allocated()//2**20)
    if opt.mode=='fit':
        return
    torch.cuda.empty_cache()
    state=torch.load(statefile,map_location='cpu',weights_only=True)
    torch.set_rng_state(cpu_rng)
    torch.cuda.set_rng_state(gpu_rng)
    random.setstate(py_rng)
    from measurement import evaluate
    evaluate(case,impl,state,layers,model,tok,args,data,out,log,save)

if __name__=='__main__':
    main()
