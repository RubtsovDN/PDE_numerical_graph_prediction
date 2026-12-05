"""Отдельно оцениваем структуру, правую часть и свободный прогноз полей."""
import json
import time
from dataclasses import asdict
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from lab4_models import TERM_IDS, VERSION, mask_code
from lab4_data import split_time, make_design, solve_pde
from lab4_inference import forecast_structure, nmse
from lab4_graphs import equation_string, save_graph_history

def structural_metrics(prediction,truth):
    a,b=prediction.mask,truth.mask
    tp=int(np.sum(a&b)); fp=int(np.sum(a&~b)); fn=int(np.sum(~a&b))
    return {'precision':tp/max(tp+fp,1),'recall':tp/max(tp+fn,1),
            'f1':2*tp/max(2*tp+fp+fn,1),'exact':int(np.array_equal(a,b)),
            'terms':int(a.sum()),'mask_errors':int(np.sum(a!=b)),
            'coefficient_rel_l2':float(np.linalg.norm(prediction.theta-truth.theta)/max(np.linalg.norm(truth.theta),1e-12))}

def rollout_prediction(start_field,prediction,x1,x2,t_eval,config):
    return solve_pde(start_field,prediction.theta,x1,x2,t_eval,config)

def field_metrics(predicted,reference):
    squared=np.sum((predicted-reference)**2,axis=(1,2,3))
    energy=np.sum(reference**2,axis=(1,2,3))
    return {'field_rel_l2':float(np.sqrt(squared.sum()/max(energy.sum(),1e-12))),
            'l2_over_time':np.sqrt(squared/np.maximum(energy,1e-12))}

def evaluate_cases(training,test_cases,rules,config,seed=42,progress=True):
    records=[]; saved={}; last=None
    for ci,case in enumerate(test_cases):
        windows=split_time(case.observation)
        future=windows['forecast']; cal=windows['calibration']
        future_design=make_design(future,max_rows=config.max_rows)
        for name,result in training.items():
            variants=[False,True] if name=='SPDNet' else [False]
            for refine in variants:
                variant=name+('_refined' if refine else '_raw')
                start=time.perf_counter()
                pred=forecast_structure(result.model,windows['context'],cal,result.scaler,
                                         rules[name],config,refine=refine,seed=seed)
                row={'case_id':case.case_id,'model_id':case.truth.model_id,'method':variant,'seed':seed,
                     'true_mask':mask_code(case.truth.mask),'pred_mask':mask_code(pred.mask),
                     'rhs_nmse':nmse(future_design.y,future_design.X@pred.theta),
                     'identifiable':pred.identifiable,**structural_metrics(pred,case.truth)}
                try:
                    times=np.r_[cal.t[-1],future.t]
                    rollout=rollout_prediction(cal.U[-1],pred,cal.x1,cal.x2,times,config)
                    fm=field_metrics(rollout.U[1:],future.U)
                    row.update(field_rel_l2=fm['field_rel_l2'],rollout_failed=False)
                except (FloatingPointError,ValueError,np.linalg.LinAlgError):
                    row.update(field_rel_l2=np.nan,rollout_failed=True)
                row['inference_seconds']=time.perf_counter()-start
                records.append(row)
                # Сохраняем небольшие предсказания, без дублирования всей коллекции полей.
                saved[(case.case_id,variant)]=pred
        if progress and (case.truth.model_id!=last or ci==len(test_cases)-1):
            print(f"evaluation {ci+1}/{len(test_cases)} ({case.truth.model_id})",flush=True)
            last=case.truth.model_id
    return pd.DataFrame(records),saved

def export_results(results,predictions,training,rules,config,output_dir,seed):
    out=Path(output_dir); out.mkdir(parents=True,exist_ok=True)
    results.to_csv(out/f'metrics_seed_{seed}.csv',index=False)
    (out/'config.json').write_text(json.dumps(config.to_dict(),indent=2))
    equations=[]; diagnostics=[]
    for (case_id,method),p in predictions.items():
        equations.append({'case_id':case_id,'method':method,'mask':mask_code(p.mask),
                          'equation':equation_string(p.mask,p.theta),
                          **{k:float(v) for k,v in zip(TERM_IDS,p.theta)}})
        for record in p.interventions:
            diagnostics.append({'case_id':case_id,'method':method,**record})
    pd.DataFrame(equations).to_csv(out/f'equations_seed_{seed}.csv',index=False)
    pd.DataFrame(diagnostics).to_csv(out/f'interventions_seed_{seed}.csv',index=False)
    for name,r in training.items():
        r.history.to_csv(out/f'training_{name}_{seed}.csv',index=False)
        torch.save({'state_dict':r.model.state_dict(),'scaler':r.scaler.scale.tolist(),
                    'config':config.to_dict(),'rule':asdict(rules[name]),'term_ids':TERM_IDS,
                    'version':VERSION,'model_type':name},out/f'{name}_{seed}.pt')
    histories={f'{c}/{m}':p.history for (c,m),p in predictions.items()}
    (out/f'graph_history_seed_{seed}.json').write_text(json.dumps(histories,ensure_ascii=False,indent=2))
