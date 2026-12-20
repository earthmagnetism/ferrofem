"""Per-state FP64 acceptance for coupled (N,B) and isolated (P,N,B) sweeps."""
from __future__ import annotations
import csv
import hashlib
import json
from pathlib import Path
import uuid
import numpy as np
import torch


def fingerprint(config, *arrays):
    h=hashlib.sha256(json.dumps(config,sort_keys=True,default=str).encode())
    for a in arrays:
        v=np.ascontiguousarray(a)
        h.update(str((v.shape,v.dtype)).encode())
        h.update(v.tobytes())
    return h.hexdigest()[:20]


class CheckedSweep:
    def __init__(self, primary, verifier, folder, retry=4000):
        if verifier.precision!='fp64' or retry<1:
            raise ValueError('FP64 verifier and positive retry budget required')
        self.primary=primary
        self.verifier=verifier
        self.retry=retry
        self.folder=Path(folder)
        self.folder.mkdir(parents=True,exist_ok=True)
        self.session=uuid.uuid4().hex[:12]
        self.log=self.folder/f'residuals_{self.session}.csv'
        self.calls=self.states=self.retries=0

    def stats(self):
        return dict(session=self.session,log=self.log.name,calls=self.calls,states=self.states,
                    retried=self.retries,extra_budget=self.retry,verifier=type(self.verifier).__name__)

    def residual(self,m,b):
        e,*g=self.verifier.eg_batch(*m,b)
        dot=sum(x*y for x,y in zip(m,g))
        norm=sum(x*x for x in m)
        r=sum((y-dot*x)**2 for x,y in zip(m,g)).mean(dim=-2).sqrt()
        valid=torch.isfinite(e)&torch.isfinite(r)&((norm-1).abs().amax(dim=-2)<1e-9)
        return torch.where(valid,r,torch.full_like(r,float('inf')))

    @torch.no_grad()
    def __call__(self,x,y,z,b,*,context,ids=None,**kw):
        tol=kw['tol']
        if not 0<tol<float('inf') or kw['maxit']<1:
            raise ValueError('Invalid relaxation budget or tolerance')
        if x.ndim==2 and kw.get('tol_mode')!='rms':
            raise ValueError('Expected RMS stopping rule')
        if b.shape!=(3,x.shape[-1]):
            raise ValueError('Expected one field per column')
        labels=list(range(x.shape[-1])) if ids is None else list(ids)
        if len(labels)!=x.shape[-1]:
            raise ValueError('Column count mismatch')
        counts=torch.zeros(x.shape[:-2]+(x.shape[-1],),device=x.device,dtype=torch.long)
        *m,total=self.primary.relax_batch(x,y,z,b,iteration_counts=counts,**kw)
        first=self.residual(m,b)
        bad=first>=tol
        cols=bad.reshape(-1,bad.shape[-1]).any(dim=0)
        extra=torch.zeros_like(counts)
        if bool(cols.any()) and bool(torch.isfinite(first).all()):
            retry_counts=torch.zeros_like(counts[...,cols])
            opts=dict(kw,tol=tol*.5,maxit=self.retry,iteration_counts=retry_counts)
            *new,_=self.verifier.relax_batch(*(v[...,cols].contiguous() for v in m),b[:,cols].contiguous(),**opts)
            # In block mode a failed column can contain already accepted plates.
            take=bad[...,cols]
            extra[...,cols]=torch.where(take,retry_counts,0)
            for v,fixed in zip(m,new):
                v[...,cols]=torch.where(take.unsqueeze(-2),fixed,v[...,cols])
            final=self.residual(m,b)
        else:
            final=first
        self.calls+=1
        self.states+=first.numel()
        self.retries+=int(bad.sum().item())
        table=torch.stack([counts.double(),first,extra.double(),final]).cpu().numpy().reshape(4,-1,len(labels))
        fields=b.cpu().numpy().T
        with self.log.open('a',newline='') as f:
            w=csv.writer(f)
            if f.tell()==0:
                w.writerow(['call','stage','column_id','plate','Bx_T','By_T','Bz_T','iterations','first_rms','extra_iterations','final_rms','tol','accepted'])
            for p in range(table.shape[1]):
                for j,label in enumerate(labels):
                    n,r,a,q=table[:,p,j]
                    w.writerow([self.calls,context,label,p if x.ndim==3 else -1,*fields[j],int(n),r,int(a),q,tol,int(q<tol)])
        if not bool((final<tol).all()):
            path=self.folder/f'unresolved_{self.session}_{self.calls}.npz'
            np.savez_compressed(path,field_T=fields,first_rms=table[1],final_rms=table[3],
                                states=torch.stack(m,-1).cpu().numpy(),ids=labels,stage=context)
            raise RuntimeError(f'Unresolved state, stopping before field advance. See {path}')
        return (*m,total+int(extra.sum().item()))
