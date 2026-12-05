"""Обучение на outer-train; калибровка только на outer-validation."""
import copy
import time
from dataclasses import dataclass
import numpy as np
import pandas as pd
import torch
from lab4_models import DecisionRule
from lab4_data import split_time, make_design
from lab4_spd import (DescriptorScaler, build_spd, SPDGraphNet, EuclideanGraphNet,
                      predict_probabilities, stiefel_step_)
from lab4_inference import fit_parameters, nmse, graph_objective, assess_deletion

@dataclass
class TrainingResult:
    model: object
    scaler: object
    history: pd.DataFrame
    seed: int
    elapsed: float
    parameter_count: int

def prepare_learning_data(cases,scaler=None,fit_scaler=False,config=None):
    designs=[make_design(split_time(c.observation)['context'],max_rows=config.max_rows) for c in cases]
    if fit_scaler:
        scaler=DescriptorScaler().fit(designs)
    S=np.stack([build_spd(d,scaler,config.epsilon) for d in designs])
    labels=np.stack([c.truth.mask for c in cases]).astype(float)
    return S,labels,scaler

def bit_f1(pred,truth):
    tp=np.sum(pred&truth); fp=np.sum(pred&~truth); fn=np.sum(~pred&truth)
    return float(2*tp/max(2*tp+fp+fn,1))

def train_model(model,train_data,val_data,config,seed=42):
    torch.manual_seed(seed); np.random.seed(seed); torch.set_num_threads(config.threads)
    S,y=[torch.as_tensor(a,dtype=torch.float64) for a in train_data]
    Sv,yv=[torch.as_tensor(a,dtype=torch.float64) for a in val_data]
    pos=y.sum(0)
    weights=((len(y)-pos)/pos.clamp_min(1)).clamp(.5,8)
    loss_fn=torch.nn.BCEWithLogitsLoss(pos_weight=weights)
    manifold=getattr(getattr(model,'bimap',None),'W',None)
    params=[p for p in model.parameters() if p is not manifold]
    optimizer=torch.optim.Adam(params,lr=config.learning_rate,weight_decay=1e-5)
    best=float('inf'); state=None; stale=0; rows=[]; start=time.perf_counter()
    generator=torch.Generator().manual_seed(seed)
    for epoch in range(config.epochs):
        model.train(); losses=[]
        permutation=torch.randperm(len(S),generator=generator)
        for indices in permutation.split(config.batch_size):
            model.zero_grad(set_to_none=True)
            loss=loss_fn(model(S[indices]),y[indices])
            if not torch.isfinite(loss):
                raise FloatingPointError('Non-finite training loss')
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),5.,error_if_nonfinite=True)
            optimizer.step()
            if manifold is not None:
                stiefel_step_(manifold,manifold.grad,config.stiefel_lr)
            losses.append(float(loss.detach()))
        model.eval()
        with torch.no_grad():
            logits=model(Sv); val=float(loss_fn(logits,yv))
            f1=bit_f1((logits>=0).numpy(),yv.numpy().astype(bool))
        rows.append({'epoch':epoch+1,'train_bce':float(np.mean(losses)),'val_bce':val,'val_f1':f1})
        if val<best-1e-5:
            best=val; state=copy.deepcopy(model.state_dict()); stale=0
        else:
            stale+=1
        if stale>=config.patience:
            break
    model.load_state_dict(state)
    return pd.DataFrame(rows),time.perf_counter()-start

def train_comparison(train_cases,val_cases,config,seed=42):
    S,y,scaler=prepare_learning_data(train_cases,fit_scaler=True,config=config)
    Sv,yv,_=prepare_learning_data(val_cases,scaler,config=config)
    results={}
    for name,cls in [('SPDNet',SPDGraphNet),('MLP',EuclideanGraphNet)]:
        torch.manual_seed(seed)
        model=cls()
        history,elapsed=train_model(model,(S,y),(Sv,yv),config,seed)
        results[name]=TrainingResult(model,scaler,history,seed,elapsed,sum(p.numel() for p in model.parameters()))
    return results

def calibrate_decision_rule(model,val_cases,scaler,config):
    """Три порога; J включает наблюдаемую чувствительность исключённых каналов.

    Эталон J — объединение кандидатов threshold>=0.3. KS вычисляется по данным
    validation, без использования истинной маски при оценке кандидатов.
    Остальные допуски заранее фиксированы (не подбираются по outer-test).
    """
    rules=[DecisionRule(threshold=t) for t in (.3,.5,.7)]
    records=[]
    for case in val_cases:
        windows=split_time(case.observation)
        d=make_design(windows['context'],max_rows=config.max_rows)
        cal=make_design(windows['calibration'],max_rows=config.max_rows)
        pi=predict_probabilities(model,build_spd(d,scaler,config.epsilon)[None])[0]
        ref=pi>=.3
        fixed=np.full(8,np.nan)
        # Отдельные признаки, которые ни один кандидат не исключает, не требуют KS.
        for k in np.flatnonzero(ref & (pi<.7)):
            diagnostic=assess_deletion(d,cal,ref,k,config,seed=123)
            if diagnostic['ks'] is not None:
                fixed[k]=diagnostic['ks']
        for rule in rules:
            mask=pi>=rule.threshold
            fit=fit_parameters(d,mask,config)
            E=nmse(cal.y,cal.X@fit.theta)
            unknown_removed=np.any(ref&~mask&~np.isfinite(fixed))
            J=graph_objective(E,mask,ref,fixed,rule)
            # Неопределённость сравнения не трактуется как нулевая чувствительность.
            if unknown_removed or not fit.identifiable:
                J+=1.
            records.append({'case_id':case.case_id,'threshold':rule.threshold,'J':J,'nmse':E,
                            'f1':bit_f1(mask,case.truth.mask)})
    table=pd.DataFrame(records)
    chosen=float(table.groupby('threshold').J.mean().idxmin())
    return next(r for r in rules if r.threshold==chosen),table
