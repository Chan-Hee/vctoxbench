"""Endpoint supervision of CellGemma. Input is its cached pre-exposure prompt alone.
This representation control never reads measured post-exposure RNA or outer assessment labels.
W is the original benchmark directory. Supply one visible GPU per process.
"""
import os
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
for var in ['MKL_NUM_THREADS','OMP_NUM_THREADS','OPENBLAS_NUM_THREADS']:os.environ[var]='1'
from pathlib import Path
import sys,time,math,json,copy,argparse
import numpy as np,pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from safetensors.torch import load_file
R=Path(__file__).resolve().parent
sys.path.insert(0,str(Path(os.environ['W'])/'src'))
import combine as b
from cell_weight import suffix
from training import Stop,OPT
torch.set_num_threads(1)
torch.use_deterministic_algorithms(True)
torch.backends.cuda.matmul.allow_tf32=False
device='cuda:0'
class States:
    def __init__(self):
        folder=b.W/'profiles/cell'
        with np.load(folder/'collated.npz') as z:
            self.row=np.full((b.N,2),-1,int)
            self.row[z['mol'],z['ctx']]=np.arange(len(z['mol']))
            assert (self.row>=0).sum()==2780
            self.x={k:torch.as_tensor(z[k],device=device) for k in ('act','resid','ple','down','wt','hidden','m1','m2','lookup')}
            self.second=np.full((2780,3),-1,dtype='i8')
            mask=z['lookup']>=0
            self.second[mask]=z['m2'][z['lookup'][mask]]
            assert np.array_equal(z['wt']>0,mask) and mask.sum()==64
        self.suffix={k:v.to(device).float() for k,v in load_file(folder/'frozen_suffix.safetensors').items()}
        self.base=suffix(self.suffix,*[self.x[k] for k in ('down','resid','ple')])
        i=torch.as_tensor(np.maximum(self.second,0),device=device)
        x=self.x
        left=self.base[x['m1']]
        rebuilt=left+x['wt'][:,:,None,None]*(self.base[i]-left)
        assert F.cosine_similarity(rebuilt,x['hidden'],dim=-1).min()>.9999
    def rowset(self,s):
        rows=self.row[:,b.cells.index(s.cohort)]
        assert np.all(rows[s.sel]>=0)
        y=np.full(2780,-1,'f4')
        y[rows[s.tr]]=s.y[s.tr]
        assert np.all(y[rows[s.test]]==-1)
        self.y=torch.as_tensor(y,device=device)
        return rows
class Direct(nn.Module):
    def __init__(self,mode,d,rows):
        super().__init__()
        self.data=d
        self.learn=(mode=='LabelLoRA')
        self.head=nn.Linear(5120,1,device=device)
        nn.init.zeros_(self.head.bias)
        nn.init.zeros_(self.head.weight)
        if self.learn:
            self.drop=nn.Dropout(.05)
            self.A=nn.Linear(10240,8,bias=False,device=device)
            self.B=nn.Linear(8,2560,bias=False,device=device)
            nn.init.zeros_(self.B.weight)
        ti=torch.as_tensor(rows,device=device)
        sd,mu=torch.std_mean(d.x['hidden'][ti].flatten(0,1),dim=0,unbiased=False)
        self.mu=mu
        self.sd=sd.clamp_min(.001)
        assert sum(p.numel() for p in self.parameters())==5121+int(self.learn)*102400
    def forward(self,rr):
        d=self.data
        x=d.x
        ids=torch.as_tensor(rr,device=device)
        z=x['hidden'][ids]
        if self.learn:
            # Apply the update before terminal normalization and gating, per stock prompt.
            s=d.second[rr].ravel()
            k=np.flatnonzero(s>=0)
            q=x['m1'][ids].flatten()
            if len(k):q=torch.cat([q,torch.as_tensor(s[k],device=device)])
            inc=self.B(self.A(self.drop(x['act'][q])))*2.
            alt=suffix(d.suffix,x['down'][q]+inc,x['resid'][q],x['ple'][q])-d.base[q]
            v=alt[:3*len(rr)]
            if len(k):
                kk=torch.as_tensor(k,device=device)
                delta=(alt[3*len(rr):]-v[kk])*x['wt'][ids].reshape(-1)[kk,None,None]
                v=torch.index_copy(v,0,kk,v[kk]+delta)
            z=z+v.reshape_as(z)
        z=((z-self.mu)/self.sd).clamp(-8,8).mean(1).flatten(1)
        return self.head(z).flatten()
def fit(d,mode,tr,va,seed,refit=None,te=None):
    rng=np.random.default_rng(seed)
    torch.manual_seed(seed)
    m=Direct(mode,d,tr)
    params=list(m.parameters())
    opt=torch.optim.AdamW(params,lr=OPT['lr'],weight_decay=OPT['weight_decay'],fused=True)
    def loss(rows):
        return F.binary_cross_entropy_with_logits(m(rows),d.y[torch.as_tensor(rows,device=device)])
    def value():
        m.eval()
        with torch.no_grad():return loss(va).item()
    valid=refit is None
    assert valid==bool(len(va))
    stop=Stop();hist=[];restored=None;ep=0
    if valid:
        v=value()
        stop.update(v,0)
        best=copy.deepcopy(m.state_dict())
        hist.append(v)
    for ep in range(1,1+(1500 if valid else refit)):
        m.train()
        order=rng.permutation(tr)
        for j in range(0,len(order),OPT['batch_compounds']):
            opt.zero_grad(set_to_none=True)
            err=loss(order[j:j+OPT['batch_compounds']])
            err.backward()
            torch.nn.utils.clip_grad_norm_(params,OPT['clip_norm'],error_if_nonfinite=True)
            opt.step()
        if valid:
            v=value();hist.append(v)
            _,done=stop.update(v,ep)
            if stop.epoch==ep:best=copy.deepcopy(m.state_dict())
            if done:break
    if valid:
        assert done and stop.epoch==int(np.argmin(hist))
        m.load_state_dict(best)
        restored=value()
        assert abs(restored-stop.best)<1e-6
    log=dict(mode=mode,seed=seed,n=len(tr),nv=len(va),epochs=ep,selected=stop.epoch if valid else refit,
             status='patience' if valid else 'refit',val=hist,restored=restored)
    if valid:return log
    m.eval()
    with torch.no_grad():p=torch.sigmoid(m(te)).cpu().numpy()
    assert np.isfinite(p).all()
    return log,p
def one(d,job,test=False):
    s=b.Split(*job)
    rows=d.rowset(s)
    t=b.Stacker(s,['chemical','CG','LoRA'])
    t.choose()
    assert (s.y[s.test]<0).all()
    y=s.y[s.tr]
    out=pd.DataFrame(dict(setting=s.cohort,assay=s.ep,outer=s.i,idx=s.test))
    audit=[]
    seeds=b.seeds if not test else b.seeds[:1]
    for mode in ['Head','LabelLoRA']:
        score=np.full((b.N,len(seeds)),np.nan)
        for j in [0,1,2,3,4]:
            train,te=s.parts([j] if j else [])
            assert (s.fold[te]==j).all() and not np.intersect1d(b.groups[train],b.groups[te]).size
            assert (s.y[train]>=0).all()
            if j>0 and test:break
            for col,seed in enumerate(seeds):
                epochs=[]
                for k,val in s.blocks.items():
                    if j==k:continue
                    tr=train[s.fold[train]!=k]
                    assert not np.intersect1d(b.groups[tr],b.groups[np.r_[te,val,s.test]]).size
                    assert not np.intersect1d(b.groups[val],b.groups[te]).size
                    log=fit(d,mode,rows[tr],rows[val],seed)
                    audit.append(dict(log,held=j,val_fold=k))
                    epochs.append(log['selected'])
                steps=int(math.ceil(np.median(epochs)))
                log,p=fit(d,mode,rows[train],[],seed,steps,rows[te])
                score[te,col]=p
                audit.append(dict(log,held=j,val_fold=None))
        if test:
            print(mode,[(l['selected'],l['epochs']) for l in audit if l['mode']==mode],flush=True)
        else:
            assert np.isfinite(score[t.order]).all()
            t.pred[mode]=score[t.order].mean(1)
            for i,seed in enumerate(seeds):out[mode+'_'+str(seed)]=score[s.test,i]
    if test:return
    assert len(audit)==126
    h=b.contexts(s.cohort)
    for m in ['Head','LabelLoRA',h+'CG',h+'LoRA']:
        for ref in ['','Q','QS']:
            inputs=[ref,m] if ref else [m]
            t.add(*inputs)
            out['_'.join([m[len(h):] if m.startswith(h) and m[1:] in ('CG','LoRA') else m] if not ref else
                         [ref,m[1:] if m[1:] in ('CG','LoRA') else m])]=t.scores['+'.join(inputs)]
    for ref in ('Q','QS'):
        t.add(ref);out[ref]=t.scores[ref]
    target=R/'runs'/s.key
    b.save_json(target.with_suffix('.json'),audit)
    out.to_csv(str(target)+'.tmp',sep='\t',index=False)
    Path(str(target)+'.tmp').replace(target.with_suffix('.tsv'))
def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--worker',default=0,type=int)
    parser.add_argument('--workers',default=1,type=int)
    parser.add_argument('--test',action='store_true')
    args=parser.parse_args()
    (R/'runs').mkdir(exist_ok=True)
    d=States()
    jobs=b.tasklist(b.cells)
    todo=[('HepaRG','ARE',1)] if args.test else jobs[args.worker::args.workers]
    for j,job in enumerate(todo):
        if not args.test and (R/'runs'/('_'.join(map(str,job))+'.tsv')).exists():continue
        tm=time.time();one(d,job,args.test)
        print(j+1,len(todo),job,round(time.time()-tm,2),flush=True)
if __name__=='__main__':main()
