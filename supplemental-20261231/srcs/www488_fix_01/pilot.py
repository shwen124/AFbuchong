from launch import *
import revs_edit as impl
from unittest.mock import patch
from pathlib import Path
case=sys.argv[1]
name="www488_fix_01"
folder=ROOT/'outputs'/name/'pilot'/case
folder.mkdir(parents=True,exist_ok=True)
cfg,args=load_args(case,'revs_edit')
rng(args.seed)
log(stage='pilot_loading',case=case)
model,tok=ev.load_model_and_tokenizer(args)
assert not model.training and ev.model_device(model).type=='cuda'
base=ev.unwrap_model_for_pasta(model)
layers=text_layers(model)
assert len(layers)==36
data=core.load_all_examples(args.dataset)
selection=core.select_examples(data,seed=42,max_samples=0,limit_per_type=5)
records=encode(selection,tok,args)
blocks=core.load_wikitext_token_blocks(tok,args.utility_dataset,512,144)[128:144]
assert len(blocks)==16 and args.ppl_max_blocks==128
core.tqdm=lambda it,**kw:it
def ppl():
    with patch.object(core,'load_wikitext_token_blocks',return_value=blocks):
        result=core.evaluate_ppl(model,base,tok,None,args)
        assert result['block_count']==16
        return result['retain_ppl']
basep=ppl()
log(stage='calib',ppl=basep,n=len(records))
cache=model.config.use_cache
model.config.use_cache=False
state=impl.fit(model,tok,layers,records,folder,log)
model.config.use_cache=cache
hooks=impl.install(layers,state)
try:
    newp=ppl()
    m=core.evaluate_mrr(model,base,tok,None,selection,args)['macro']['mrr_macro']
finally:
    for h in hooks:h.remove()
stats={k:v for k,v in state.items() if type(v) in (int,float,str) and k!='fingerprint'}
passed=bool(stats['updates']>0 and stats['unconverged']<.10*max(1,stats['attempted']) and 0<newp<basep*2)
result=dict(case=case,baseline=basep,edited=newp,ratio=newp/basep,stats=stats,calib_token_mrr=m,passed=passed,code=digest(impl.__file__))
save(folder/'pilot.json',result)
log(stage='pilot_done',**result)
