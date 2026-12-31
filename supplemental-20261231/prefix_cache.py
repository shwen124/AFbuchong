"""D-PIKE APNEAP execution-only prefix cache. Called in place of launch.py.
The scientific driver and its files remain unmodified. Only memoize frozen
decoder blocks strictly before the intervention, for identical row/batch.
Run --check CASE for a read-only, synchronized on-card comparison.
"""
import contextlib, os, sys, time
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent
CODE = ROOT / "srcs/www488_baselines"
sys.path.insert(0, str(CODE))
os.chdir(ROOT)
import launch
import apneap as ap
import torch

ORIGINAL = ap._full
SCORES = ap._scores
SHA = "0568c1f1f880ade49b47db2a95d4a26ea32c1ed742e71bc7004f5547463aa28a"
DRIVER = "16084d5cf594633b5765906433297529472caa5b1bbbdaeeca6646078309b4b5"
APPROVED = ("Qwen3DecoderLayer", "Ministral3DecoderLayer", "LlamaDecoderLayer")
def report(action, **kw):
    launch.log(stage="memo_"+action, **kw)

def bits(a,b):
    return (a.shape==b.shape and a.dtype==b.dtype and
            torch.equal(a.detach().contiguous().view(torch.uint8),
                        b.detach().contiguous().view(torch.uint8)))

class Memo:
    """One row, one call to _scores. Each B gets its own unedited states."""
    def __init__(self, model, layers, info):
        self.model, self.layers, self.info = model, layers, info
        self.states = {}
        self.i, self.b, self.hits = -1, 0, 0
        self.calls = 0

    def wrap(self, j, real):
        def block(*a, **kw):
            if j >= self.i:
                return real(*a, **kw)
            # The inputs to this prefix are exactly info["inputs"].expand(B,-1).
            # No later decoder depends on probe values until layer self.i.
            key = (j,self.b)
            if key in self.states:
                y,v = self.states[key]
                if y._version != v:
                    raise RuntimeError("Prefix cache modified")
                self.hits += 1
                return y
            y = real(*a,**kw)
            if not isinstance(y,torch.Tensor) or y.requires_grad or y.shape[:2] != (self.b,self.info["inputs"].shape[1]):
                raise RuntimeError("Unexpected decoder output")
            self.states[key] = (y, y._version)
            return y
        return block

    @contextlib.contextmanager
    def active(self):
        with contextlib.ExitStack() as ctx:
            for j,layer in enumerate(self.layers):
                ctx.enter_context(patch.object(layer, "forward", self.wrap(j,layer.forward)))
            yield self

    def call(self, model,layers,info,i,t,f):
        if model is not self.model or layers is not self.layers or info is not self.info:
            raise RuntimeError("Memo scope changed")
        self.i, self.b = i, t.numel()
        self.calls += 1
        try:
            return ORIGINAL(model,layers,info,i,t,f)
        finally:
            self.i = -1

def eligible(model,layers):
    return (not model.training and not any(p.requires_grad for p in model.parameters())
            and all(type(l).__name__ in APPROVED and not l.training and
                    not l._forward_hooks and not l._forward_pre_hooks for l in layers)
            and not model.config.use_cache and not torch.is_inference_mode_enabled())

def check_row(model,layers,info,steps,budget):
    """Compare full vocabulary at selected positions, probabilities and gradients."""
    inputs = info["inputs"]
    n = info["labels"].numel()
    b = max(1,min(budget,1024//inputs.size(1),8))
    trial = torch.arange(n*steps,device=inputs.device)
    t, f = trial%n, (trial//n+1).float()/steps
    calls = []
    for j in (0,1,len(layers)//2,len(layers)-1):
        for k in sorted(set((0, (len(t)-1)//b*b))):
            calls.append((j,t[k:k+b],f[k:k+b]))
    def sample(func, item):
        i,times,frac = item
        selected = []
        def capture(m,args,y):
            row = torch.arange(times.numel(),device=times.device)
            selected.append(y.detach()[row,times+info["start"]].clone())
        handle=model.get_output_embeddings().register_forward_hook(capture)
        try:
            p,g=func(model,layers,info,i,times,frac)
            if len(selected)!=1 or len(g)!=1 or not torch.isfinite(g[0]).all():
                raise RuntimeError("Invalid probe")
            return selected[0],p,g[0]
        finally:
            handle.remove()
    ref = [sample(ORIGINAL,x) for x in calls]
    with Memo(model,layers,info).active() as cache:
        for _ in range(2):
            for i,x in enumerate(calls):
                if not all(bits(a,b) for a,b in zip(ref[i],sample(cache.call,x))):
                    raise RuntimeError("Bitwise comparison failed")
    if not cache.hits:
        raise RuntimeError("No prefix was reused")
    return len(calls)*2

def fast(model,layers,info,tower,steps,budget):
    with Memo(model,layers,info).active() as cache, patch.object(ap,"_full",cache.call):
        val=SCORES(model,layers,info,tower,steps,budget)
    return val,cache.hits,cache.calls

def sync():
    torch.cuda.synchronize()
    return time.monotonic()

def compare(model,layers,info,steps,budget,whole=True):
    cases = check_row(model,layers,info,steps,budget)
    if not whole:
        return dict(bit_checks=cases)
    args=(model,layers,info,None,steps,budget)
    start=sync()
    ref=SCORES(*args)
    mid=sync()
    got,hits,calls=fast(*args)
    end=sync()
    def vote(x):
        a=x.abs()
        return a>a.max()*0.1
    if not bits(ref,got) or not bits(vote(ref),vote(got)) or not torch.isfinite(ref).all():
        raise RuntimeError("Score mismatch")
    return dict(bit_checks=cases,score_equal=True,votes_equal=True,
                calls=calls,hits=hits,original_s=round(mid-start,3),
                memo_s=round(end-mid,3),speedup=round((mid-start)/(end-mid),3),_checked=(got,hits,calls))

def valid():
    return launch.digest(ap.__file__)==SHA and launch.digest(launch.__file__)==DRIVER

def bench(case):
    if not valid(): raise RuntimeError("Source changed")
    cfg,args=launch.load_args(case,"apneap")
    if case=="api4_llama":
        import api4_source
        api4_source.apply_protocol(args)
    data=launch.core.load_all_examples(args.dataset)
    loc=launch.calibration(case,data)
    launch.rng(args.seed)
    model,tok=launch.ev.load_model_and_tokenizer(args)
    model.config.use_cache=False
    layers=launch.text_layers(model)
    if not eligible(model,layers): raise RuntimeError("Not eligible")
    rows=launch.encode(loc,tok,args)
    control=ap._encode(tok,"0 0 0 0")
    pad=tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    # Modest work for equivalence testing. Includes a row with a partial last batch.
    for length in (1,2):
        def cost(r):
            s=len(r["ids"])+len(r["gold"])-1
            b=max(1,min(8,1024//s))
            return (abs(len(r["gold"])-length),int((len(r["gold"])*20)%b==0),abs(s-120*length))
        r=min(rows,key=cost)
        info=ap._prefill(model,layers,r["ids"],r["gold"],control,pad,False)
        res=compare(model,layers,info,20,256)
        res.pop("_checked")
        report("test",case=case,peak_mib=torch.cuda.max_memory_allocated()//2**20,**res)


def layout(info,steps,budget):
    n=info["labels"].numel()
    b=max(1,min(budget,1024//info["inputs"].size(1),8))
    q=torch.arange(n*steps,device=info["labels"].device)
    return b,q%n,(q//n+1).float()/steps

def choose(model,layers,info,steps,budget):
    # Only combine adjacent independent trials. Compare to unmodified calls.
    b,t,f=layout(info,steps,budget)
    units=min(len(t)//b,4)
    units=4 if units>=4 else 2 if units>=2 else 1
    if units==1: return 1
    def trial(mult):
        torch.cuda.empty_cache()
        mem0=torch.cuda.memory_allocated()
        result=[]
        start=sync()
        for a in (0,len(layers)//2,len(layers)-1):
            ps,gs=[],[]
            for j in range(0,b*units,b*mult):
                p,g=ORIGINAL(model,layers,info,a,t[j:j+b*mult],f[j:j+b*mult])
                ps.append(p)
                gs.append(g[0])
            result.extend([torch.cat(ps),torch.cat(gs)])
        elapsed=sync()-start
        return result,elapsed,torch.cuda.max_memory_allocated()-mem0
    ref,base,peak=trial(1)
    best,chosen=base,1
    for mult in (2,4):
        if mult>units or peak*mult > torch.cuda.mem_get_info()[0]-6*2**30:break
        try:
            got,elapsed,_=trial(mult)
        except torch.cuda.OutOfMemoryError:
            break
        exact=all(bits(a,b) for a,b in zip(ref,got))
        report("batch_probe",factor=mult,identical=exact,speedup=round(base/elapsed,3),
               peak_mib=int(torch.cuda.max_memory_allocated()/2**20))
        if exact and elapsed<best*0.96:
            best,chosen=elapsed,mult
    torch.cuda.empty_cache()
    return chosen

def joined(model,layers,info,steps,budget,mult):
    # Score reduction stays in the original order and at the original width.
    b,t,f=layout(info,steps,budget)
    size=mult*b
    scores=torch.zeros_like(info["difference"])
    with Memo(model,layers,info).active() as cache:
        for i in range(len(layers)):
            j=0
            while j<len(t):
                step=size if len(t)-j>=size else b
                _,grads=cache.call(model,layers,info,i,t[j:j+step],f[j:j+step])
                for offset,grad in enumerate(grads[0].split(b)):
                    k=j+offset*b
                    beta=info["beta"][i].index_select(0,t[k:k+b]).float()
                    scores[i]+=(grad*beta).sum(0)
                j+=step
    return scores/steps,cache.hits,cache.calls

def can_join(model,layers,info,steps,budget,mult):
    # A change in batch shape can affect floating-point kernels. Recheck each row.
    b,t,f=layout(info,steps,budget)
    if mult*b>len(t) or info["inputs"].size(1)*mult*b>4096:return False
    for i in (0,len(layers)//2,len(layers)-1):
        p,g=ORIGINAL(model,layers,info,i,t[:mult*b],f[:mult*b])
        for j in (0,(mult-1)*b):
            ref,gr=ORIGINAL(model,layers,info,i,t[j:j+b],f[j:j+b])
            if not bits(ref,p[j:j+b]) or not bits(gr[0],g[0][j:j+b]):return False
    return True

def execute():
    if not valid() or len(sys.argv)!=4 or sys.argv[2:]!=["apneap","run"]:
        return launch.main()
    case=sys.argv[1]
    cp=launch.ROOT/"checkpoints/www488_baselines"/case/"apneap"/"apneap_da.resume.pt"
    report("runtime",case=case,launcher_sha256=DRIVER,apneap_sha256=SHA,
           executor_sha256=launch.digest(__file__),resume_sha256=launch.digest(cp) if cp.exists() else None,
           torch=str(torch.__version__),transformers=launch.transformers.__version__,
           device=torch.cuda.get_device_name(0),cuda=torch.version.cuda,
           scope="frozen unedited prefix, single row and batch shape")
    count=0
    enabled=True
    factor=1
    def gated(model,layers,info,tower,steps,budget):
        nonlocal count,enabled,factor
        args=(model,layers,info,tower,steps,budget)
        if not enabled or tower is not None:
            return SCORES(*args)
        count+=1
        rng=torch.cuda.get_rng_state()
        cpu=torch.get_rng_state()
        try:
            if count==1:
                if not eligible(model,layers):
                    raise RuntimeError("Non-frozen or unsupported block")
                res=compare(model,layers,info,steps,budget)
                result,hits,calls=res.pop("_checked")
                report("accepted_probe",**res)
                if res["speedup"]<=1.02:
                    raise RuntimeError("No material speedup")
                # Preserve the first complete, verified result as a safe fallback.
                try:
                    candidate=choose(model,layers,info,steps,budget)
                    if candidate>1:
                        start=sync()
                        other,_,_=joined(model,layers,info,steps,budget,candidate)
                        elapsed=sync()-start
                        match=bits(other,result)
                        report("batch_full",factor=candidate,identical=match,seconds=round(elapsed,2))
                        if match and elapsed<res["memo_s"]*0.96:
                            factor=candidate
                except Exception as exc:
                    report("batch_skip",error=type(exc).__name__)
                report("physical_batch",factor=factor)
            elif count<=3 or count%32==0:
                res=compare(model,layers,info,steps,budget,whole=False)
                report("sample_check",index=count,**res)
            if count>1:
                take=False
                if factor>1:
                    try:
                        take=can_join(model,layers,info,steps,budget,factor)
                        if take:
                            result,hits,calls=joined(model,layers,info,steps,budget,factor)
                    except Exception as exc:
                        report("batch_skip",error=type(exc).__name__)
                        take=False
                        factor=1
                if not take:
                    result,hits,calls=fast(*args)
                if count<=3 or count%32==0:
                    report("physical_batch",index=count,factor=factor if take else 1)
            if not torch.equal(rng,torch.cuda.get_rng_state()) or not torch.equal(cpu,torch.get_rng_state()):
                raise RuntimeError("Random state changed")
            if not torch.isfinite(result).all():
                raise RuntimeError("Nonfinite output")
            if count<=2 or count%32==0:
                report("active",index=count,hits=hits,calls=calls)
            return result
        except Exception as exc:
            enabled=False
            report("fallback",index=count,error=type(exc).__name__)
        torch.cuda.set_rng_state(rng)
        torch.set_rng_state(cpu)
        torch.cuda.empty_cache()
        return SCORES(*args)
    with patch.object(ap,"_scores",gated):
        launch.main()


if __name__=="__main__":
    if sys.argv[1:2]==["--check"]:
        bench(sys.argv[2])
    else:
        execute()
