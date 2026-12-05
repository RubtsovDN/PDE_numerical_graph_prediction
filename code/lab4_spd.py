"""Маленькая SPDNet со стабильной производной матричных спектральных функций."""
import numpy as np
import torch
from torch import nn

class DescriptorScaler:
    def __init__(self):
        self.scale = None
    def fit(self, train_designs):
        moments = [np.mean(np.column_stack((d.X,d.y))**2,axis=0) for d in train_designs]
        self.scale = np.maximum(np.sqrt(np.mean(moments,axis=0)),1e-8)
        return self
    def transform(self, design):
        if self.scale is None:
            raise RuntimeError("Fit scaler on outer-train first")
        return np.column_stack((design.X,design.y))/self.scale

def build_spd(design, scaler, epsilon=1e-4):
    H = scaler.transform(design)
    S = H.T@H/len(H)
    return (S+S.T)/2+epsilon*np.eye(S.shape[0])

def svec(S):
    n = S.shape[-1]
    i,j = torch.triu_indices(n,n,device=S.device)
    weight = torch.where(i==j,1.,2.**.5).to(S.dtype)
    return S[...,i,j]*weight

class _SpectralFunction(torch.autograd.Function):
    """Fréchet-производная f(S); конечна при кратных eigenvalues.

    В отличие от дифференцирования собственных векторов, здесь используются
    разделённые разности f. Поддерживается первый порядок, нужный для обучения.
    """
    @staticmethod
    def forward(ctx, S, kind, floor):
        values, vectors = torch.linalg.eigh((S+S.transpose(-1,-2))/2)
        if kind == "clamp":
            f = values.clamp_min(floor)
            derivative = (values>floor).to(values.dtype)
        else:
            f = values.clamp_min(floor).log()
            derivative = torch.where(values>floor,1/values.clamp_min(floor),0.)
        ctx.save_for_backward(values,vectors,f,derivative)
        return (vectors*f.unsqueeze(-2))@vectors.transpose(-1,-2)

    @staticmethod
    def backward(ctx, grad_output):
        values,Q,f,df = ctx.saved_tensors
        delta = values.unsqueeze(-1)-values.unsqueeze(-2)
        delta_f = f.unsqueeze(-1)-f.unsqueeze(-2)
        close = delta.abs() < 1e-8*values.abs().amax(-1)[...,None,None].clamp_min(1.)
        divided = delta_f/torch.where(close,torch.ones_like(delta),delta)
        divided = torch.where(close,(df.unsqueeze(-1)+df.unsqueeze(-2))/2,divided)
        grad = (grad_output+grad_output.transpose(-1,-2))/2
        inner = Q.transpose(-1,-2)@grad@Q
        return Q@(divided*inner)@Q.transpose(-1,-2), None, None

class BiMap(nn.Module):
    def __init__(self, input_dim=9, output_dim=6):
        super().__init__()
        W,_ = torch.linalg.qr(torch.randn(input_dim,output_dim,dtype=torch.float64))
        self.W = nn.Parameter(W)
    def forward(self,S):
        return self.W.T@S@self.W

class ReEig(nn.Module):
    def __init__(self,floor=1e-4):
        super().__init__(); self.floor=floor
    def forward(self,S):
        return _SpectralFunction.apply(S,"clamp",self.floor)

class LogEig(nn.Module):
    def forward(self,S):
        return _SpectralFunction.apply(S,"log",1e-12)

class SPDGraphNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.bimap=BiMap()
        self.reeig=ReEig()
        self.logeig=LogEig()
        self.head=nn.Sequential(nn.Linear(21,32),nn.ReLU(),nn.Linear(32,8))
        self.double()
    def forward(self,S):
        return self.head(svec(self.logeig(self.reeig(self.bimap(S)))))

class EuclideanGraphNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.head=nn.Sequential(nn.Linear(45,19),nn.ReLU(),nn.Linear(19,8))
        self.double()
    def forward(self,S):
        return self.head(svec(S))

@torch.no_grad()
def stiefel_step_(W,grad,lr):
    if grad is None:
        return
    symmetric=(W.T@grad+grad.T@W)/2
    tangent=grad-W@symmetric
    Q,R=torch.linalg.qr(W-lr*tangent)
    sign=torch.where(torch.diag(R)>=0,1.,-1.)
    W.copy_(Q*sign)

@torch.no_grad()
def predict_probabilities(model,S):
    model.eval()
    return torch.sigmoid(model(torch.as_tensor(S,dtype=torch.float64))).cpu().numpy()
