from pathlib import Path
from burden_architecture import Burden, Policy
import copy,json,math,time,random,sys,argparse,os
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

torch.set_num_threads(2)
torch.set_num_interop_threads(1)
ROOT = Path(__file__).resolve().parents[1]
OUT = Path(os.environ['AF_RERUN_OUTPUT']).expanduser().resolve()
if OUT == ROOT or ROOT in OUT.parents:
    raise ValueError("Choose an output directory outside this checkout")
if OUT.exists() and any(OUT.iterdir()):
    raise ValueError("Use an empty directory to avoid mixing checkpoints from different runs")
OUT.mkdir(parents=True, exist_ok=True)
cfg = json.loads(Path(__file__).with_name('config.json').read_text(encoding='utf-8'))
data = json.loads(Path(os.environ['AF_INPUT_JSON']).read_text(encoding='utf-8'))
n = len(data["ids"])
if len(set(data["ids"])) != n or any(len(data[k]) != n for k in ("x", "y", "hatch", "fold")):
    raise ValueError("Expected one aligned entry per participant")
if np.shape(data["x"]) != (n,72) or not np.isin(data["x"], [0,1]).all():
    raise ValueError("Expected 72 binary observations per participant")
if any(np.shape(data[k]) != (n,) for k in ("y","hatch","fold")):
    raise ValueError("Expected one label, score and fold per participant")
if not np.isin(data["hatch"], range(8)).all() or set(data["fold"]) != set(range(1,6)):
    raise ValueError("Check score and fold ranges")
if not all(0 <= y <= 1 for y in data["y"]):
    raise ValueError("Invalid burden fraction")
X=torch.tensor(data['x'],dtype=torch.long)
Y=torch.tensor(data['y'],dtype=torch.float32)
H=torch.tensor(data['hatch'],dtype=torch.float32)
folds=np.array(data['fold'])
groups=np.where(np.array(data['y'])<.05,0,np.where(np.array(data['y'])<=.20,1,2))

def seed_all(seed):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)

def learning_rate(epoch):
    if epoch<10:return (epoch+1)/10
    return .5*(1+math.cos(math.pi*(epoch-10)/190))

def fit(model,train_idx,val_idx,seed,policy=None,lam=0.,epochs=cfg['epochs'],tag=''):
    seed_all(seed)
    params=list(model.parameters())+(list(policy.parameters()) if policy is not None else [])
    opt=torch.optim.AdamW(params,lr=cfg['learning_rate'],weight_decay=cfg['weight_decay'])
    sch=torch.optim.lr_scheduler.LambdaLR(opt,learning_rate)
    counts=np.bincount(groups[train_idx],minlength=3)
    weights=torch.tensor([len(train_idx)/(3*counts[g]) for g in groups[train_idx]],dtype=torch.float32)
    best=math.inf;wait=0;best_state=None;history=[]
    start=time.time()
    for epoch in range(epochs):
        model.train()
        if policy is not None:policy.train()
        order=torch.randperm(len(train_idx));losses=[];grad=0.
        for sl in order.split(cfg['batch_size']):
            idx=train_idx[sl.numpy()];x,y,h=X[idx],Y[idx],H[idx]
            p=torch.ones_like(x,dtype=torch.float32) if policy is None else policy(x,h)
            pred=model(x,p)
            loss=(weights[sl]*(pred-y).square()).mean()+lam*p.mean()
            opt.zero_grad();loss.backward()
            if policy is not None:grad=max(grad,float(torch.sqrt(sum(q.grad.square().sum() for q in policy.parameters()))))
            nn.utils.clip_grad_norm_(params,cfg['clip_norm']);opt.step();losses.append(float(loss.detach()))
        sch.step();model.eval()
        with torch.no_grad():
            vx,vy,vh=X[val_idx],Y[val_idx],H[val_idx]
            if policy is None:
                mask=torch.ones_like(vx,dtype=torch.float32);soft=mask
            else:mask=policy.hard(vx,vh)[0];soft=policy(vx,vh)
            vp=model(vx,mask);mse=float((vp-vy).square().mean());rate=float(mask.mean())
            score=mse+(cfg['selection_cost_weight']*rate if policy is not None else 0)
            record={'epoch':epoch+1,'train_loss':float(np.mean(losses)),'val_mse_hard':mse,'val_mae_hard':float((vp-vy).abs().mean()),'val_count_hard':rate*72,'val_mean_soft':float(soft.mean()),'score':score,'policy_grad_norm':grad}
            history.append(record)
        if score<best-1e-10:
            best=score;wait=0;best_state={'model':copy.deepcopy(model.state_dict()),'policy':copy.deepcopy(policy.state_dict()) if policy is not None else None,'record':record}
        else:wait+=1
        if (epoch+1)%20==0:print(json.dumps({'tag':tag,**record,'seconds':round(time.time()-start,1)}),flush=True)
        if wait>=cfg['early_stop_patience']:break
    model.load_state_dict(best_state['model'])
    if policy is not None:policy.load_state_dict(best_state['policy'])
    return best_state,history,counts.tolist()

def causality_check(policy,x,h):
    original=policy.hard(x,h)
    changed=x.clone();changed[original[0]==0]=1-changed[original[0]==0]
    flipped=policy.hard(changed,h)
    hidden_invariant=all(torch.equal(a,b) for a,b in zip(original,flipped))
    future=x.clone();future[:,35:]=1-future[:,35:]
    prefix=policy.hard(future,h)
    future_invariant=all(torch.equal(a[:,:35],b[:,:35]) for a,b in zip(original,prefix))
    assert hidden_invariant and future_invariant
    return {'skipped_values_hidden':hidden_invariant,'future_values_hidden':future_invariant}

def run(benchmark=False):
    print(json.dumps({'runtime':sys.version,'torch':torch.__version__,'device':'CPU','threads':torch.get_num_threads()}),flush=True)
    (OUT/'runtime.json').write_text(json.dumps({'python':sys.version,'torch':torch.__version__,'device':'CPU','threads':2},indent=2))
    records=[];selection=[]
    for test in range(1,6):
        val=test%5+1;tr=np.flatnonzero((folds!=test)&(folds!=val));va=np.flatnonzero(folds==val);te=np.flatnonzero(folds==test)
        seed=cfg["fold_seeds"][test-1];fd=OUT/f'fold_{test}';fd.mkdir(exist_ok=True)
        seed_all(seed);model=Burden()
        if benchmark:
            start=time.time();fit(model,tr,va,seed,epochs=3,tag='benchmark_full');policy=Policy(.9);fit(model,tr,va,seed,policy,.01,epochs=3,tag='benchmark_joint');print('BENCHMARK_SECONDS',time.time()-start,flush=True);return
        full,hist,counts=fit(model,tr,va,seed,tag=f'{test}/full')
        torch.save(full,fd/'full.pt')
        (fd/'full_history.json').write_text(json.dumps(hist))
        print('FULL_DONE',test,full['record'],flush=True)
        candidates=[]
        for gamma in cfg['gamma_candidates']:
            for lam in cfg['lambda_candidates']:
                tag=f'g{gamma}_l{lam}';file=fd/f'{tag}.pt'
                seed_all(seed+cfg["joint_seed_offset"]);m=Burden();m.load_state_dict(full['model'])
                with torch.no_grad():m.missing.copy_(m.states.weight.mean(0))
                pol=Policy(gamma)
                st,hist,counts=fit(m,tr,va,seed+cfg["joint_seed_offset"],pol,lam,tag=f'{test}/{tag}')
                st.update({'gamma':gamma,'lambda':lam,'train_stratum_counts':counts})
                torch.save(st,file)
                (fd/f'{tag}_history.json').write_text(json.dumps(hist))
                print('CANDIDATE_DONE',test,tag,st['record'],flush=True)
                candidates.append({'gamma':gamma,'lambda':lam,'file':str(file),'score':st['record']['score'],'best_epoch':st['record']['epoch'],'validation':st['record']})
        choice=min(candidates,key=lambda c:(c['score'],c['lambda'],c['gamma']))
        chosen=torch.load(choice['file'],weights_only=True)
        m=Burden();m.load_state_dict(chosen['model']);m.eval();pol=Policy(choice['gamma']);pol.load_state_dict(chosen['policy']);pol.eval();model.eval()
        checks=causality_check(pol,X[te],H[te])
        with torch.no_grad():
            mask=pol.hard(X[te],H[te])[0]
            full_pred=model(X[te],torch.ones_like(X[te],dtype=torch.float32))
            adaptive=m(X[te],mask)
        weights=F.softplus(pol.raw).detach().tolist()
        selection.append({'test_fold':test,'validation_fold':val,'train_n':len(tr),'val_n':len(va),'test_n':len(te),'selected':choice,'candidates':candidates,'policy_values':{'bias':float(pol.bias.detach()),'w_HATCH':weights[0],'w_history':weights[1],'w_gap':weights[2]},'checks':checks})
        for j,idx in enumerate(te):
            records.append({'id':data['ids'][idx],'fold':test,
                            'full_prediction':float(full_pred[j]),
                            'adaptive_prediction':float(adaptive[j]),
                            'mask':mask[j].int().tolist()})
        (fd/'selection.json').write_text(json.dumps(selection[-1],ensure_ascii=False,indent=2),encoding='utf-8')
        print('FOLD_DONE',test,'n',len(te),'mean_count',float(mask.sum(1).mean()),flush=True)
    records.sort(key=lambda x:x['id'])
    (OUT/'predictions.json').write_text(json.dumps(records,ensure_ascii=False,indent=2),encoding='utf-8')
    (OUT/'selection.json').write_text(json.dumps(selection,ensure_ascii=False,indent=2),encoding='utf-8')
    print('TRAINING_COMPLETE',len(records),flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--benchmark',action='store_true');args=parser.parse_args();run(args.benchmark)
