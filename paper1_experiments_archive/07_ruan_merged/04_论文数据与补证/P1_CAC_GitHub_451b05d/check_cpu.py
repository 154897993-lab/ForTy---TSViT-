"""CPU consistency check using only small synthetic tensors, no training or remote access."""
import ast, json, sys, hashlib, inspect, importlib.util, contextlib, math
from pathlib import Path
from types import SimpleNamespace
import torch
from torch.nn import functional as F
if not __debug__: raise RuntimeError('Please run without -O')
root=Path(__file__).resolve().parent
sys.path.insert(0,str(root/'github'))
metadata=json.loads((root/'evidence/manifest.json').read_bytes())
torch.set_num_threads(1)
def module(directory):
    p=root/directory/'v72_losses.py'
    s=importlib.util.spec_from_file_location(directory+'_losses',p)
    m=importlib.util.module_from_spec(s)
    sys.modules[s.name]=m
    s.loader.exec_module(m)
    return m.compute_v72_loss
for name,row in metadata['source_checks'].items():
    assert hashlib.sha256((root/'github'/name).read_bytes()).hexdigest()==row['sha256']
latest=module('github')
tree=ast.parse((root/'github/train_v72.py').read_bytes())
functions={f.name:f for f in tree.body if isinstance(f,ast.FunctionDef)}
def loss_call(fn):
    c,=[z for z in ast.walk(functions[fn]) if isinstance(z,ast.Call) and getattr(z.func,'id','')=='compute_v72_loss']
    return c
real=loss_call('run_train')
quick=loss_call('run_cpu_verify_batch')
def missing(call):
    return sorted({item.arg for item in call.keywords}-set(inspect.signature(latest).parameters))
assert not missing(real) and not missing(quick)
def invoke(call,fn,env):
    # Only literals, argument names, attribute lookups and batch indexing from this pinned call site.
    values=[*call.args,*[kw.value for kw in call.keywords]]
    for z in values:
        assert all(isinstance(n,(ast.Constant,ast.Name,ast.Attribute,ast.Subscript,ast.Load)) for n in ast.walk(z))
    def value(n):
        if isinstance(n,ast.Name):return env[n.id]
        if isinstance(n,ast.Attribute):return getattr(value(n.value),n.attr)
        if isinstance(n,ast.Subscript):return value(n.value)[value(n.slice)]
        return n.value
    return fn(*(value(n) for n in call.args),**{kw.arg:value(kw.value) for kw in call.keywords})
def batch(seed):
    torch.manual_seed(seed)
    x=torch.randn(2,8,5,6,requires_grad=True)
    z=torch.randn(2,8,5,6,requires_grad=True)
    v=torch.rand(2,5,6)>.25
    y=torch.randint(0,8,(2,5,6));y[~v]=-1
    mask=torch.rand(2,4,5,6)
    return x,z,y,v,dict(logits_clean=x,logits_cloud=z,target=y,valid_mask=v,soft_mask=mask,tb_cac={'target':y,'valid_mask':v,'soft_mask':mask})
x,z,y,v,env=batch(47)
env.update(args=SimpleNamespace(group='CAC',cloud_ce_weight=.2,kl_weight=1.,kl_warmup_epochs=2.),e_prog=1.)
q=invoke(quick,latest,env)
assert math.isfinite(float(q.total.detach()))
ep_expr,=[i.value for i in ast.walk(functions['run_train']) if isinstance(i,ast.Assign) and any(getattr(t,'id',None)=='e_prog' for t in i.targets)]
assert isinstance(ep_expr,ast.IfExp) and ast.unparse(ep_expr.body)=='float(epoch)' and ast.unparse(ep_expr.test)=="args.kl_warmup_mode == 'epoch'"
rows=[]
for config in metadata['stage1']:
    assert config['kl_warmup_mode']=='epoch' and config['kl_warmup_epochs']==2
    assert config['cloud_ce_weight']==.2 and config['kl_weight']==1.
    seed=config['seed']
    x,z,y,v,env=batch(seed)
    clean=x.movedim(1,-1)[v];cloud=z.movedim(1,-1)[v]
    ce1=F.cross_entropy(clean,y[v]);ce2=F.cross_entropy(cloud,y[v])
    kl=F.kl_div(cloud.log_softmax(1),clean.detach().softmax(1),reduction='batchmean')
    cases=[('CAC',config['cloud_ce_weight'],config['kl_weight'],e) for e in [1,2,25]]
    cases+=[('CAC',.2,0.,2),('DualSup',1.,1.,1)]
    for group,alpha,lam,epoch in cases:
        env.update(args=SimpleNamespace(group=group,cloud_ce_weight=alpha,kl_weight=lam,kl_warmup_epochs=config['kl_warmup_epochs']),e_prog=float(epoch))
        bd=invoke(real,latest,env)
        actual=bd.total
        expected=ce1+alpha*ce2
        if group=='CAC':expected=expected+lam*min(1.,epoch/2.)*kl
        grads=torch.autograd.grad(actual,(x,z),retain_graph=True)
        ref=torch.autograd.grad(expected,(x,z),retain_graph=True)
        diff=abs((actual-expected).item())
        gerr=max(float((a-b).abs().max()) for a,b in zip(grads,ref))
        invalid=max(float(a.movedim(1,-1)[~v].abs().max()) for a in grads)
        assert diff<1e-5 and gerr<1e-6 and invalid==0
        rows.append(dict(random_tensor_seed=seed,group=group,cloud_ce=alpha,kl_weight=lam,epoch=epoch,loss_error=diff,gradient_error=gerr,invalid_gradient=invalid))
assert len(rows)==15
print(json.dumps(dict(commit=metadata['commit'],device='CPU',torch=str(torch.__version__),type='synthetic tensors only',quick_loss_call_line=quick.lineno,quick_loss_call_passed=True,train_call_line=real.lineno,missing_keywords=missing(real),passed=len(rows),checks=rows,max_loss_error=max(r['loss_error'] for r in rows),max_gradient_error=max(r['gradient_error'] for r in rows)),indent=2))
