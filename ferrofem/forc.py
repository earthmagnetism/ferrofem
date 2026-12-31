"""FORC tools: per-state FP64 acceptance for batched sweeps, bracketed resampling, FORC fit.

Resampling and density estimation work with the base NumPy/SciPy installation.
Only the batched relaxation checks require the optional PyTorch dependency.
"""
from __future__ import annotations

import csv
import hashlib
import json
import uuid
from pathlib import Path

import numpy as np


def fingerprint(config, *arrays):
    h=hashlib.sha256(json.dumps(config,sort_keys=True,default=str).encode())
    for a in arrays:
        v=np.ascontiguousarray(a)
        h.update(str((v.shape,v.dtype)).encode())
        h.update(v.tobytes())
    return h.hexdigest()[:20]


class CheckedSweep:
    """Relax a batch, test every state in double precision and continue those that fail.

    With a mixed-precision and a double-precision `MatrixFreeHybridGPUSolver`, single precision acts on
    the change from a reference state whose potential the verifier supplies. The reference is renewed
    every `refresh` iterations, together with the residual test. `refresh=None` turns this off. Other
    solver pairs do not use a reference. `maxit` limits the iterations before double-precision continuation.
    """

    def __init__(self, primary, verifier, folder, retry=4000, refresh=50):
        if verifier.precision!='fp64' or retry<1:
            raise ValueError('FP64 verifier and positive retry budget required')
        if refresh is not None and refresh<1:
            raise ValueError('refresh must be a positive number of iterations or None')
        paired=all(hasattr(s,'_demag_potential_sym_batch') for s in (primary,verifier))
        self.refresh=refresh if paired and primary.precision=='mixed' else None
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
                    retried=self.retries,extra_budget=self.retry,refresh=self.refresh,verifier=type(self.verifier).__name__)

    def residual(self,m,b,return_demag=False):
        import torch
        demag=None
        if return_demag:
            e,*g,demag=self.verifier.eg_batch(*m,b,return_demag=True)
        else:
            e,*g=self.verifier.eg_batch(*m,b)
        dot=sum(x*y for x,y in zip(m,g))
        norm=sum(x*x for x in m)
        r=sum((y-dot*x)**2 for x,y in zip(m,g)).mean(dim=-2).sqrt()
        valid=torch.isfinite(e)&torch.isfinite(r)&((norm-1).abs().amax(dim=-2)<1e-9)
        r=torch.where(valid,r,torch.full_like(r,float('inf')))
        return (r,demag) if return_demag else r

    def _relax_with_reference(self,m,b,counts,*,tol,maxit,**kw):
        """Mixed-precision descent in cycles. Returns the states and their double-precision residuals."""
        import torch
        scale=torch.rsqrt(sum(v*v for v in m).clamp_min(1e-30))
        out=[v*scale for v in m]
        first,reference=self.residual(out,b,return_demag=True)
        active=torch.arange(b.shape[1],device=b.device)
        used=0
        while used<maxit:
            left=(first[active]>=tol)&torch.isfinite(first[active])
            active=active[left]
            if not len(active):
                break
            state=[v[:,active].contiguous() for v in out]
            field=b[:,active].contiguous()
            reference=tuple(v[:,left].contiguous() for v in reference)
            steps=min(self.refresh,maxit-used)
            n=torch.zeros_like(counts[active])
            *state,_=self.primary.relax_batch(*state,field,tol=.8*tol,maxit=steps,iteration_counts=n,
                                              reference=reference,**kw)
            counts[active]+=n
            used+=steps
            first[active],reference=self.residual(state,field,return_demag=True)
            for v,new in zip(out,state):
                v[:,active]=new
        return out,first

    def __call__(self,x,y,z,b,*,context,ids=None,**kw):
        import torch
        with torch.no_grad():
            return self._checked_step(x, y, z, b, context=context, ids=ids, **kw)

    def _checked_step(self,x,y,z,b,*,context,ids=None,**kw):
        import torch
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
        if self.refresh is None or not self.primary.use_demag:
            *m,total=self.primary.relax_batch(x,y,z,b,iteration_counts=counts,**kw)
            first=self.residual(m,b)
        else:
            m,first=self._relax_with_reference((x,y,z),b,counts,**kw)
            total=int(counts.sum().item())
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


def bracketed_grid(B_irreg: np.ndarray, M_irreg: np.ndarray, B_grid: np.ndarray) -> np.ndarray:
    """Resample FORC data onto a square (Br, B) grid without extrapolation.

    Field axes must be finite, one-dimensional and strictly increasing.
    M_irreg[i, j] is M(Br_i, B_j), with NaN for unmeasured values. Only
    B >= Br contributes. Off the diagonal, interpolate along each return
    curve and then along the reversal axis, requiring at least two curves
    at a given return field. M(Br, Br) is the measured descending branch
    and is interpolated separately. Unsupported cells stay NaN.
    """
    h = np.asarray(B_irreg, float)
    x = np.asarray(B_grid, float)
    raw = np.asarray(M_irreg, float)
    for name, axis in (("B_irreg", h), ("B_grid", x)):
        if axis.ndim != 1 or not axis.size or not np.isfinite(axis).all() or np.any(np.diff(axis) <= 0):
            raise ValueError(f"{name} must be a nonempty, finite, strictly increasing 1-D array")
    if raw.shape != (h.size, h.size):
        raise ValueError("M_irreg must be square with one row and column per input field")

    def interpolate(values, start=0):
        valid = np.isfinite(values)
        if not valid.any():
            return np.full(x.size, np.nan)
        return np.interp(x, h[start:][valid], values[valid], left=np.nan, right=np.nan)

    rows = np.empty((h.size, x.size))
    for i, row in enumerate(raw):
        rows[i] = interpolate(row[i:], i)
    out = np.full((x.size, x.size), np.nan)
    for j, column in enumerate(rows.T):
        if np.count_nonzero(np.isfinite(column)) >= 2:
            out[:j, j] = interpolate(column)[:j]

    # A rectangular interpolation loses most of the diagonal when h and x
    # differ. Interpolate only the observed diagonal, within its own span.
    np.fill_diagonal(out, interpolate(raw.diagonal()))
    return out


def forc_distribution(B_grid: np.ndarray, M_grid: np.ndarray, sf: int) -> np.ndarray:
    """FORC density rho[i, j] (Br = B_grid[i], B = B_grid[j]) by local quadratic least squares.

    Uses only finite points of the (2 sf + 1)^2 window and requires a full-rank 6-term fit;
    elsewhere rho is NaN. Units: M per (field unit)^2.
    """
    x = np.asarray(B_grid, float)
    m = np.asarray(M_grid, float)
    rho = np.full_like(m, np.nan)
    for i, j in zip(*np.where(np.isfinite(m))):
        a, b = max(0, i - sf), max(0, j - sf)
        w = m[a:i + sf + 1, b:j + sf + 1]
        p, q = np.where(np.isfinite(w))
        if len(p) < 6:
            continue
        u, v = x[p + a] - x[i], x[q + b] - x[j]
        X = np.column_stack([np.ones(len(p)), u, v, u * u, v * v, u * v])
        coef, _, rank, _ = np.linalg.lstsq(X, w[p, q], rcond=None)
        if rank == 6:
            rho[i, j] = -0.5 * coef[-1]
    return rho


def to_coercivity_interaction(B_grid: np.ndarray, i: int, j: int) -> tuple[float, float]:
    """(Bc, Bu) of grid point (Br = B_grid[i], B = B_grid[j])."""
    br, b = float(B_grid[i]), float(B_grid[j])
    return (b - br) / 2.0, (b + br) / 2.0
