"""Значимые численные проверки. Запуск: python -m pytest -q."""
from dataclasses import replace
import numpy as np
import torch
import networkx as nx
from lab4_models import Config,get_catalog,validate_catalog,Design
from lab4_operators import PeriodicOperators,operator_fields
from lab4_data import grid,solve_pde,generate_case,split_cases,split_time,make_design,sample_initial_field
from lab4_spd import DescriptorScaler,build_spd,SPDGraphNet,LogEig,stiefel_step_
from lab4_inference import fit_parameters,zero_operator,zero_component,bootstrap_parameters
from lab4_graphs import build_computation_graph

def field():
    x,y=grid(32); X,Y=np.meshgrid(x,y,indexing='ij')
    U=np.stack((np.sin(X)+.3*np.cos(2*Y)+.2*np.sin(X+Y),
                .4*np.cos(Y)+.2*np.sin(2*X)+.1*np.cos(X-Y)),axis=-1)
    return x,y,U,PeriodicOperators(x,y)

def test_operators_and_identities():
    x,y,U,o=field(); X,Y=np.meshgrid(x,y,indexing='ij')
    assert np.max(np.abs(o.dx(np.sin(2*X),0)-2*np.cos(2*X)))<1e-12
    B=operator_fields(U,o)
    assert np.max(np.abs(B[...,0]+B[...,1]-o.laplacian(U)))<1e-11
    assert np.max(np.abs(B[...,1]+o.rot(o.curl(U))))<1e-11
    conv=-np.stack([U[...,0]*o.dx(U[...,j],0)+U[...,1]*o.dx(U[...,j],1) for j in range(2)],-1)
    assert np.max(np.abs(B[...,3]+B[...,4]-o.project(conv)))<1e-11
    assert np.linalg.matrix_rank(B.reshape(-1,8))==8

def test_heat_solution_and_step_refinement():
    x,y=grid(16); X,Y=np.meshgrid(x,y,indexing='ij')
    U=np.stack((np.sin(X+Y),np.cos(X+Y)),-1)
    theta=np.array([.05,.05,0,0,0,0,0,0]); times=np.linspace(0,.3,7)
    c=Config(n=16,max_dt=.01)
    a=solve_pde(U,theta,x,y,times,c)
    b=solve_pde(U,theta,x,y,times,replace(c,max_dt=.005))
    expected=U*np.exp(-.1*.3)
    assert np.max(np.abs(a.U[-1]-expected))<1e-8
    assert np.max(np.abs(a.U[-1]-b.U[-1]))<1e-8

def test_catalog():
    validate_catalog(get_catalog())

def test_parameter_recovery_and_unidentifiable():
    x,y,U,o=field(); X=operator_fields(U,o).reshape(-1,8)
    theta=np.array([.03,.04,.2,.1,.12,-.2,.3,.4])
    d=Design(X,X@theta,np.arange(len(X))//64,np.zeros((len(X),3),int))
    fit=fit_parameters(d,np.ones(8,bool),replace(Config(),ridge=0.))
    assert fit.identifiable and np.max(np.abs(fit.theta-theta))<1e-10
    zero=zero_operator(d,0)
    assert np.any(d.X[:,0]) and np.all(zero.X[:,0]==0)
    assert not fit_parameters(zero,np.ones(8,bool),Config()).identifiable

def test_observed_derivative_windows_and_component_zero():
    case=generate_case(get_catalog()[5],1,Config(n=16,n_frames=21,t_end=.2))
    windows=split_time(case.observation)
    d=make_design(windows['context'],max_rows=512)
    assert d.points[:,0].min()>=1
    assert d.points[:,0].max()<len(windows['context'].t)-1
    z=zero_component(windows['context'],0)
    dz=make_design(z,max_rows=512)
    assert np.any(windows['context'].U[...,0]) and np.all(z.U[...,0]==0)
    assert not np.allclose(d.X,dz.X)
    for first,second in [('context','calibration'),('calibration','forecast')]:
        assert windows[first].t[-1]<windows[second].t[0]

def test_splits_group_copies():
    case=generate_case(get_catalog()[0],2,Config(n=16,n_frames=11,t_end=.1))
    cases=[replace(case,case_id=f'case{i}') for i in range(10)]
    split=split_cases(cases+cases,17)
    sets=[{c.case_id for c in value} for value in split.values()]
    assert not sets[0]&sets[1] and not sets[0]&sets[2] and not sets[1]&sets[2]

def test_spd_repeated_eigenvalue_gradient_and_retraction():
    torch.manual_seed(1)
    S=(torch.eye(3,dtype=torch.float64)*2).requires_grad_()
    assert torch.autograd.gradcheck(LogEig(),(S,),eps=1e-6,atol=1e-5)
    net=SPDGraphNet()
    batch=torch.eye(9,dtype=torch.float64).repeat(4,1,1)
    net(batch).square().mean().backward()
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in net.parameters())
    W=net.bimap.W; stiefel_step_(W,W.grad,.01)
    assert torch.max(torch.abs(W.T@W-torch.eye(6,dtype=W.dtype)))<1e-12

def test_descriptor_and_graph():
    x,y,U,o=field(); X=operator_fields(U,o).reshape(-1,8)
    d=Design(X,X[:,0]+X[:,1],np.arange(len(X))//64,np.zeros((len(X),3),int))
    scaler=DescriptorScaler().fit([d]); S=build_spd(d,scaler)
    assert S.shape==(9,9) and np.linalg.eigvalsh(S).min()>0
    for s in get_catalog():
        g=build_computation_graph(s.mask)
        assert nx.is_directed_acyclic_graph(g)
        assert sum(str(k).startswith('product_') for k in g)==s.mask.sum()

def test_bootstrap_paired_reproducibility():
    _,_,U,o=field(); X=operator_fields(U,o).reshape(-1,8)
    d=Design(X,.03*X[:,0]+.03*X[:,1],np.arange(len(X))//64,np.zeros((len(X),3),int))
    mask=get_catalog()[0].mask; cfg=replace(Config(),bootstrap_repeats=3)
    a=bootstrap_parameters(d,mask,cfg,7); b=bootstrap_parameters(d,mask,cfg,7)
    assert a is not None and np.array_equal(a,b)
