"""Field acquisition and supported interpolation for FORC workflows."""
import numpy as np

def build_adaptive_field_grid(
    B_desc_mT: np.ndarray,
    M_desc: np.ndarray,
    B_asc_mT: np.ndarray,
    M_asc: np.ndarray,
    B_min_mT: float = -150.0,
    B_max_mT: float = 180.0,
    n_target: int = 60,
    min_step_mT: float = 2.0,
    max_step_mT: float = 12.0,
    eps_floor: float = 0.15,
) -> np.ndarray:
    """Build Zhao et al. (2014) equal-dM irregular field grid on [B_min_mT, B_max_mT]."""
    if not (0 < min_step_mT <= max_step_mT and B_min_mT < B_max_mT and n_target >= 2):
        raise ValueError("Invalid field range or step limits")
    if not all(np.isfinite(a).all() for a in (B_desc_mT,M_desc,B_asc_mT,M_asc)):
        raise ValueError("Nonfinite pilot data")
    n_fine = max(201, int(round(B_max_mT - B_min_mT)) + 1)
    B_fine = np.linspace(float(B_min_mT), float(B_max_mT), n_fine, dtype=np.float64)

    bd_ord = np.argsort(B_desc_mT)
    ba_ord = np.argsort(B_asc_mT)
    m_d = np.interp(B_fine, B_desc_mT[bd_ord], M_desc[bd_ord])
    m_a = np.interp(B_fine, B_asc_mT[ba_ord], M_asc[ba_ord])

    dmdB = 0.5 * (np.abs(np.gradient(m_d, B_fine)) + np.abs(np.gradient(m_a, B_fine)))
    ker = np.array([1.0, 2.0, 3.0, 4.0, 3.0, 2.0, 1.0], dtype=np.float64)
    ker /= ker.sum()
    dmdB_s = np.convolve(dmdB, ker, mode="same")
    mean_s = float(np.mean(dmdB_s))
    w = dmdB_s + (eps_floor * mean_s if mean_s > 0.0 else 1.0)

    S = np.zeros_like(B_fine)
    S[1:] = np.cumsum(0.5 * (w[:-1] + w[1:]) * np.diff(B_fine))
    S /= max(float(S[-1]), 1e-30)

    # Project proposed widths onto the feasible interval with a fixed sum.
    span=B_max_mT-B_min_mT
    low=int(np.ceil(span/max_step_mT-1e-12))
    high=int(np.floor(span/min_step_mT+1e-12))
    if high<low:
        raise ValueError("Field span cannot satisfy both step limits")
    count=int(np.clip(n_target-1,low,high))
    widths=np.diff(np.interp(np.linspace(0,1,count+1),S,B_fine))
    left,right=0.,span/max(widths.min(),1e-15)
    for _ in range(64):
        mid=(left+right)/2
        if np.clip(widths*mid,min_step_mT,max_step_mT).sum()<span:
            left=mid
        else:
            right=mid
    grid=B_min_mT+np.r_[0.,np.cumsum(np.clip(widths*right,min_step_mT,max_step_mT))]
    grid[-1]=B_max_mT
    if np.any(np.diff(grid)<min_step_mT-1e-8) or np.any(np.diff(grid)>max_step_mT+1e-8):
        raise ArithmeticError("Field step limit violated")
    return grid


def resample_irregular_forc_to_uniform(
    B_irreg: np.ndarray,
    M_irreg: np.ndarray,
    B_unif: np.ndarray,
) -> np.ndarray:
    """Use the public interpolator, retaining the original benchmark keyword names."""
    from ferrofem.forc import bracketed_grid
    return bracketed_grid(B_irreg, M_irreg, B_unif)


def acquisition(model,axis,saturation,lo,hi,step,mode,tol,maxit):
    """Run a short bidirectional pilot sweep along the reference axis."""
    if step<=0 or hi<=lo or mode not in ('adaptive','irregular','uniform'):
        raise ValueError('Invalid field specification')
    display=lo+np.arange(int(round((hi-lo)/step))+1)*step
    if mode=='uniform':
        return display,display
    u=np.array(axis,dtype=float)
    u/=np.linalg.norm(u)
    kick=np.cross(u,np.eye(3)[np.argmin(abs(u))])
    m=np.tile(u,(model.mesh.n_nodes,1))
    w=model.mesh.node_vols/model.mesh.total_volume
    h=np.linspace(lo,hi, min(101,max(21,len(display))))
    def sweep(points):
        nonlocal m
        values=[]
        for b in points:
            model.set_field(b*u*1e-3)
            m,_,_,_=model.relax(m+1e-4*kick,tol=tol,maxit=maxit,in_kT=True)
            values.append(w@m@u)
        return np.array(values)
    try:
        sweep([max(saturation,hi)])
        down=sweep(h[::-1])
        up=sweep(h)
    finally:
        model.set_field(None)
    grid=build_adaptive_field_grid(h[::-1],down,h,up,lo,hi,max(3,len(display)),step*.4,step*2.5)
    return grid,display
