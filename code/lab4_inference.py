"""Коэффициенты, абляции, описательный KS и последовательное удаление каналов."""
from dataclasses import replace
import numpy as np
from scipy.optimize import lsq_linear
from scipy.stats import ks_2samp
from lab4_models import Design, ParameterFit, Prediction, TERM_IDS
from lab4_data import make_design
from lab4_spd import build_spd, predict_probabilities

def nmse(y,pred):
    return float(np.mean((y-pred)**2)/max(np.mean(y*y),1e-12))

def fit_parameters(design,mask,config):
    mask=np.array(mask,dtype=bool,copy=True)
    theta=np.zeros(8)
    if not mask.any():
        return ParameterFit(theta,mask,True,0,1.,"empty")
    X=design.X[:,mask]
    scale=np.sqrt(np.mean(X*X,axis=0))
    Xn=X/np.maximum(scale,1e-12)
    sv=np.linalg.svd(Xn,compute_uv=False)
    rank=int(np.sum(sv>max(sv[0],1e-12)*1e-8))
    cond=float(sv[0]/max(sv[-1],1e-15))
    identifiable=bool(rank==mask.sum() and cond<1e8 and np.all(scale>1e-10))
    A=np.vstack((Xn/np.sqrt(len(X)),np.sqrt(config.ridge)*np.eye(X.shape[1])))
    b=np.r_[design.y/np.sqrt(len(X)),np.zeros(X.shape[1])]
    coef=np.linalg.lstsq(A,b,rcond=None)[0]
    # Знаки диффузии/насыщения ограничены одинаково для всех model_id.
    nonnegative=np.isin(np.flatnonzero(mask),[0,1,6])
    if np.any(coef[nonnegative]<0):
        lower=np.where(nonnegative,0.,-np.inf)
        coef=lsq_linear(A,b,bounds=(lower,np.full(len(coef),np.inf)),tol=1e-10).x
    theta[mask]=coef/np.maximum(scale,1e-12)
    return ParameterFit(theta,mask,identifiable,rank,cond,"ok" if identifiable else "undetermined")

def zero_operator(design,term_id):
    k=TERM_IDS.index(term_id) if isinstance(term_id,str) else int(term_id)
    X=design.X.copy(); X[:,k]=0.
    return Design(X,design.y.copy(),design.blocks.copy(),design.points.copy())

def zero_component(observation,component):
    U=observation.U.copy(); U[...,component]=0.
    return replace(observation,U=U)

def bootstrap_parameters(design,mask,config,seed=0):
    """Одинаковый seed даёт парные пространственно-временные блоки."""
    rng=np.random.default_rng(seed)
    ids=np.unique(design.blocks)
    groups=[np.flatnonzero(design.blocks==b) for b in ids]
    samples=[]
    for _ in range(config.bootstrap_repeats):
        indices=np.concatenate([groups[i] for i in rng.integers(len(groups),size=len(groups))])
        d=Design(design.X[indices],design.y[indices],design.blocks[indices],design.points[indices])
        fit=fit_parameters(d,mask,config)
        if not fit.identifiable:
            return None
        samples.append(fit.theta)
    return np.asarray(samples)

def compare_common_parameters(original,ablated,valid_ids):
    import pandas as pd
    if original is None or ablated is None:
        return pd.DataFrame(columns=['term','ks','median_original','median_ablated'])
    return pd.DataFrame([{'term':TERM_IDS[k],
        # Нужна только эмпирическая статистика D; точный p-value не используется.
        'ks':float(ks_2samp(original[:,k],ablated[:,k],method='asymp').statistic),
        'median_original':float(np.median(original[:,k])),
        'median_ablated':float(np.median(ablated[:,k]))} for k in valid_ids])

def assess_deletion(fit_design,cal_design,current_mask,k,config,seed=0):
    base=fit_parameters(fit_design,current_mask,config)
    candidate=np.array(current_mask,copy=True); candidate[k]=False
    ablated=zero_operator(fit_design,k)
    new=fit_parameters(ablated,candidate,config)
    E0=nmse(cal_design.y,cal_design.X@base.theta)
    E1=nmse(cal_design.y,cal_design.X@new.theta)
    common=np.flatnonzero(candidate)
    result={'term':TERM_IDS[k], 'index':int(k), 'error_before':E0, 'error_after':E1,
            'delta_error':E1-E0, 'ks':None, 'status':'undetermined'}
    if base.identifiable and new.identifiable and len(common):
        b0=bootstrap_parameters(fit_design,current_mask,config,seed)
        b1=bootstrap_parameters(ablated,candidate,config,seed)
        table=compare_common_parameters(b0,b1,common)
        if len(table):
            result.update(ks=float(table.ks.max()),status='ok')
    return result

def graph_objective(error,mask,reference_mask,fixed_D,rule):
    known=np.isfinite(fixed_D)&reference_mask
    denom=float(np.sum(fixed_D[known]))
    penalty=float(np.sum(fixed_D[known&~mask]))/denom if denom>0 else 0.
    return float(error+rule.complexity_weight*np.sum(mask)/8+rule.intervention_weight*penalty)

def refine_graph(fit_design,cal_design,probabilities,rule,config,seed=0):
    pi=np.asarray(probabilities); initial=pi>=rule.threshold
    current=initial.copy()
    fit=fit_parameters(fit_design,current,config)
    E=nmse(cal_design.y,cal_design.X@fit.theta)
    history=[{'step':0,'mask':current.astype(int).tolist(),'theta':fit.theta.tolist(),
              'error':E,'reason':'network threshold'}]
    diagnostics={k:assess_deletion(fit_design,cal_design,initial,k,config,seed)
                 for k in np.flatnonzero(initial)}
    fixed_D=np.array([diagnostics[k]['ks'] if k in diagnostics and diagnostics[k]['ks'] is not None
                      else np.nan for k in range(8)])
    J=graph_objective(E,current,initial,fixed_D,rule)
    records=[]
    for k in sorted(diagnostics,key=lambda k:pi[k]):
        d=diagnostics[k].copy() if np.array_equal(current,initial) else assess_deletion(
            fit_design,cal_design,current,k,config,seed)
        candidate=current.copy(); candidate[k]=False
        Jnew=graph_objective(d['error_after'],candidate,initial,fixed_D,rule)
        accepted=(d['status']=='ok' and np.isfinite(fixed_D[k])
                  and d['delta_error']<=rule.max_delta_error and d['ks']<=rule.max_ks
                  and Jnew<J-1e-12)
        d.update(accepted=bool(accepted),J_before=J,J_after=Jnew,
                 reason='accepted' if accepted else ('unidentifiable' if d['status']!='ok' else 'guard or objective'))
        records.append(d)
        if accepted:
            current=candidate; J=Jnew
            fit=fit_parameters(fit_design,current,config)
            history.append({'step':len(history),'mask':current.astype(int).tolist(),
                            'theta':fit.theta.tolist(),'error':d['error_after'],
                            'reason':f"remove {TERM_IDS[k]}"})
    fit=fit_parameters(fit_design,current,config)
    return Prediction(pi,initial,current,fit.theta,fit.identifiable,history,records)

def forecast_structure(model,context,calibration,scaler,rule,config,refine=True,seed=0):
    d=make_design(context,max_rows=config.max_rows)
    cal=make_design(calibration,max_rows=config.max_rows)
    pi=predict_probabilities(model,build_spd(d,scaler,config.epsilon)[None])[0]
    if refine:
        result=refine_graph(d,cal,pi,rule,config,seed)
    else:
        mask=pi>=rule.threshold; fit=fit_parameters(d,mask,config)
        result=Prediction(pi,mask.copy(),mask,fit.theta,fit.identifiable,
             [{'step':0,'mask':mask.astype(int).tolist(),'theta':fit.theta.tolist(),
               'error':nmse(cal.y,cal.X@fit.theta),'reason':'network threshold'}],[])
    # После фиксации структуры одинаковая финальная оценка по всем доступным данным.
    merged=Design(np.vstack((d.X,cal.X)),np.r_[d.y,cal.y],
                  np.r_[d.blocks,cal.blocks+d.blocks.max()+1],np.vstack((d.points,cal.points)))
    fit=fit_parameters(merged,result.mask,config)
    result.theta=fit.theta; result.identifiable=fit.identifiable
    return result
