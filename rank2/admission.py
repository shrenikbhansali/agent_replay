"""Disentangle generator exposure and item-level association, conditional on fixed actions."""
from dataclasses import dataclass
import numpy as np

from rank2.expansion import random_control,winners
from rank2.menu import offsets
from rank2.mt_eval import Calibrator


def calibrate(x, y, w):
    f = Calibrator(x,y)
    a,b = f.optimize(w[None,:])
    eps = float(b[0])
    i,j = np.triu_indices(y.shape[1],1)
    dx,dy = x[:,i]-x[:,j], y[:,i]-y[:,j]
    pred = np.where(np.abs(dx)<=eps,0,np.sign(dx))
    assert abs(float(a[0])-w@(pred==np.sign(dy)).mean(1)) < 2.e-9
    comparable = dy != 0
    count = w@comparable.sum(1)
    credit = ((np.sign(dx)==np.sign(dy))+.5*(dx==0))*comparable
    return dict(threshold=eps, pair=100*float(a[0]),
                grade_ties=100*float(w@(dy==0).mean(1)),
                forecast_ties=100*float(w@(pred==0).mean(1)),
                exact_ties=100*float(w@(dx==0).mean(1)),
                strict=100*float(w@credit.sum(1)/count) if count else None)


def reduce(view, values):
    """First row = estimate, then paired replicates. Weights follow the primary study."""
    values = np.asarray(values, dtype=np.float64)
    g = np.zeros((len(view.mass), values.shape[1]))
    np.add.at(g,view.ix,view.w[:,None]*values)
    estimates = np.vstack((g.sum(0),view.bootstrap @ (g/view.mass[:,None])))
    assert np.allclose(estimates[0],view.w@values,atol=1e-11,rtol=0)
    return estimates


def summarize(values):
    keys = list(values)
    x = 100*np.column_stack(list(values.values()))
    ci = np.quantile(x[1:],[.025,.975],axis=0)
    return {k:dict(estimate=float(x[0,i]),ci=ci[:,i].tolist()) for i,k in enumerate(keys)}


def lottery(p,y):
    assert p.shape == y.shape and (p>=0).all() and np.max(abs(p.sum(1)-1)) < 2.e-12
    return (p*y).sum(1)


def coefficient(p,mu,center):
    """Within a draw p is the marginal choice vector and mu the generator means."""
    mix = np.einsum('ij,ij->i',p,mu)
    return mix, mix-center


@dataclass
class Panel:
    order: np.ndarray
    y: np.ndarray
    view: object

    def __post_init__(self):
        self.order = np.asarray(self.order)
        self.n, self.width = self.y.shape
        assert self.width >= 5 and np.array_equal(np.sort(self.order),np.arange(self.width))
        assert np.isfinite(self.y).all() and np.isin(self.y,[0.,1.]).all()
        self.mu = reduce(self.view,self.y)
        self.h = self.order[0]
        self.base = dict(H=self.mu[:,self.h], uniform_S=self.mu[:,self.order[:4]].mean(1),
                         uniform_A=self.mu.mean(1))
        self.base["uniform_R"] = self.base["uniform_A"]
        self.base["uniform_D"] = self.base["uniform_A"]-self.base["uniform_S"]
        self.base["uniform_G"] = self.base["uniform_A"]-self.base["uniform_R"]
        self.base["uniform_change_H"] = 1-np.ones(len(self.mu))/self.width

    def decompose(self,p,base):
        value = lottery(p,self.y)
        z = reduce(self.view,np.column_stack((p,value)))
        share = z[:,:-1]
        grade = z[:,-1]
        mix,preference = coefficient(share,self.mu,self.base[base])
        # A reshuffle with replacement at the target weights preserves exposure alone.
        signal = grade-mix
        # Purge question difficulty as well as generator means. Rowwise probabilities sum to one.
        residual = self.y-self.mu[0]
        residual -= residual.mean(axis=1)[:,None]
        assert abs(signal[0]-self.view.w@lottery(p,residual)) < 1.e-11
        value_H = grade-self.base["H"]
        changed = 1-share[:,self.h]
        return share[0],dict(value=grade,identity=mix,tilt=preference,signal=signal,
                             vs_uniform=grade-self.base[base],vs_H=value_H,change_H=changed)

    def analyze(self,x):
        """S = historical four, A = all, R = four random. Use stable historical ties."""
        assert x.shape == self.y.shape and np.isfinite(x).all()
        winners_all = winners(self.order,x)
        s,a = winners_all[:,3],winners_all[:,-1]
        r,_ = random_control(self.order,x)
        # Distributions are for a shared score realization across the three menus.
        eye = np.eye(self.width)
        values = {}
        shares = {}
        for k,p in (("S",eye[s]), ("A",eye[a]), ("R",r)):
            share,stats = self.decompose(p,"uniform_"+k)
            shares[k] = share.tolist()
            values.update({k+"/"+key:v for key,v in stats.items()})
        for k,start in (("D","S"),("G","R")):
            for key in stats:
                values[k+"/"+key] = values["A/"+key]-values[start+"/"+key]
            assert np.allclose(values[k+"/value"],self.base["uniform_"+k]+values[k+"/tilt"]+
                               values[k+"/signal"],atol=1.e-11,rtol=0)
        row = np.arange(self.n)
        old,new = self.y[row,s],self.y[row,a]
        assert np.array_equal(s!=a,~np.isin(a,self.order[:4]))
        move = {"entrant":s!=a,"repair":new>old,"damage":new<old,
                "same_grade":(s!=a)&(old==new),"H_beaten":new>self.y[:,self.h],
                "H_lost":new<self.y[:,self.h]}
        out = reduce(self.view,np.column_stack(list(move.values())))
        values.update(dict(zip(move,out.T)))
        assert np.max(abs(values["repair"]-values["damage"]-values["D/value"])) < 1.e-11
        assert np.max(abs(values["H_beaten"]-values["H_lost"]-values["A/vs_H"])) < 1.e-11
        return values,shares


def info(a,b,j):
    z = calibrate(a.scores[:,:,j],a.y,a.w)
    score,beta = offsets(a.scores[:,:,j],b.scores[:,:,j],a.y,a.w)
    z.update(beta=beta, judge=a.judges[j])
    return z,score


def mean(parts):
    assert parts and all(set(v)==set(parts[0]) for v in parts)
    return {k:np.mean([v[k] for v in parts],axis=0) for k in parts[0]}
