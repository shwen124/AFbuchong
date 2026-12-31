"""One real NF4/LoRA check for each new computational path. No metric files."""
import tempfile,traceback,gc
from launch import *
import apneap, revs_edit
from measurement import _probe, _remove
case='lume_llama'
_,args=load_args(case,'preflight')
rng(args.seed)
model,tok=ev.load_model_and_tokenizer(args)
model.config.use_cache=False
layers=text_layers(model)
examples=core.load_all_examples(args.dataset)
rec=encode(examples[:1],tok,args)
initial=_probe(model,tok,args,examples[0])
for impl in (revs_edit,apneap):
    name=impl.__name__
    log(stage='check_begin',name=name)
    try:
        with tempfile.TemporaryDirectory(dir='checkpoints/www488_baselines') as folder:
            def observe(**kw):
                log(**kw)
                if kw['stage']=='apneap_full_reference':
                    raise RuntimeError('Check KV validation before an expensive fallback')
            state=impl.fit(model,tok,layers,rec,Path(folder),observe)
        if state.get('status','ok')=='ok':
            handles=impl.install(layers,state)
            try:
                changed=_probe(model,tok,args,examples[0])
                log(stage='check_edit',name=name,hooks=len(handles),
                    delta=float((changed-initial).abs().max()))
            finally:
                _remove(handles)
        del state
        assert torch.equal(initial,_probe(model,tok,args,examples[0]))
        log(stage='check_pass',name=name,peak_mib=torch.cuda.max_memory_allocated()//2**20)
    except Exception:
        traceback.print_exc()
        log(stage='check_error',name=name)
    gc.collect()
    torch.cuda.empty_cache()
