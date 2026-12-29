"""Binned WHAM for harmonic umbrella windows and 2-D or 3-D WT-MetaD estimates."""
import numpy as np
from .slow_growth import KB


def wham(samples, centers, spring, temperature, bins=160):
    """Inputs are grouped by thermodynamic state, not walker. Keep empty bins NaN."""
    samples, centers = np.asarray(samples), np.asarray(centers)
    stiffness = np.broadcast_to(np.asarray(spring, dtype=float), centers.shape)
    if (samples.ndim != 2 or samples.shape[0] < 2 or not samples.shape[1]
            or centers.shape != (len(samples),) or not np.isfinite(samples).all()
            or not np.isfinite(centers).all() or np.any(np.diff(centers)<0)
            or not np.isfinite(temperature) or temperature<=0
            or not np.isfinite(stiffness).all() or np.any(stiffness<=0)
            or type(bins) is not int or bins < 2 or not np.ptp(samples)):
        raise ValueError("Invalid umbrella data")
    edges = np.linspace(samples.min(), samples.max(), bins+1)
    grid = (edges[1:]+edges[:-1])*.5
    hist = np.stack([np.histogram(row, edges)[0] for row in samples])
    overlap = np.minimum(hist[1:], hist[:-1]).sum(1)/samples.shape[1]
    counts = hist.sum(0)
    used = counts>0
    kt = KB*temperature
    u = .5*stiffness[:,None]/kt*(centers[:, None]-grid[None,used])**2

    result = _solve(hist,overlap,u,kt)
    result.pop("window_free_energy")
    return dict(grid=grid, **result)


def joint_wham(samples, centers, springs, temperature, bins=80):
    """Equal-length height/distance windows in exchange order. Samples [state,time,2]."""
    samples, centers, springs = map(np.asarray,(samples,centers,springs))
    if (samples.ndim!=3 or samples.shape[2]!=2 or samples.shape[0]<2 or not samples.shape[1]
            or centers.shape!=(len(samples),2) or springs.shape!=(2,)
            or not np.isfinite(samples).all() or not np.isfinite(centers).all()
            or not np.isfinite(springs).all() or np.any(springs<=0)
            or not np.isfinite(temperature) or temperature<=0 or type(bins)!=int or bins<2):
        raise ValueError("Invalid joint umbrella inputs")
    xy = samples.reshape(-1,2)
    edges = [np.histogram_bin_edges(x,bins=bins) for x in xy.T]
    z,d = [(e[1:]+e[:-1])/2 for e in edges]
    hist = np.stack([np.histogramdd(row,bins=edges)[0] for row in samples])
    overlap = np.minimum(hist[1:],hist[:-1]).sum((1,2))/samples.shape[1]
    i,j = np.nonzero(hist.sum(0))
    kt = KB*temperature
    u = .5/kt*(springs[0]*(z[i]-centers[:,0,None])**2+
               springs[1]*(d[j]-centers[:,1,None])**2)
    return dict(z=z,distance=d,**_solve(hist,overlap,u,kt))


def _solve(hist,overlap,u,kt):
    from scipy.optimize import minimize
    from scipy.special import logsumexp
    counts = hist.sum(0)
    used = counts>0
    weights = counts[used]/counts.sum()
    # Equal numbers of samples in each state. Fix the additive gauge f[0]=0.
    def objective(y):
        f = np.r_[0., y]
        terms = f[:,None]-u
        denom = logsumexp(terms,axis=0)
        grad = np.exp(terms-denom)@weights-1./len(f)
        return denom@weights-f.mean(), grad[1:]

    opt = minimize(objective, np.zeros(len(hist)-1), jac=True, method="L-BFGS-B",
                   options=dict(ftol=1.e-14, gtol=1.e-10, maxiter=5000))
    if not opt.success:
        # In nearly flat directions the default line search may stop near the optimum.
        # Retry from the last iterate without relaxing the residual or overlap checks.
        opt = minimize(objective, opt.x, jac=True, method="L-BFGS-B",
                       options=dict(ftol=1.e-14, gtol=1.e-10, maxiter=5000, maxls=60))
    residual = float(abs(opt.jac).max())
    connected = bool(np.all(overlap>0))
    solved = bool(opt.success and residual < 1.e-6 and connected)
    pmf = np.full(counts.shape, np.nan)
    if solved:
        logp = np.log(weights)-logsumexp(np.r_[0.,opt.x][:,None]-u,axis=0)
        pmf[used] = kt*(logp.max()-logp)
    offsets = kt*np.r_[0.,opt.x] if solved else np.full(len(hist),np.nan)
    return dict(window_free_energy=offsets,pmf=pmf, counts=counts, histogram=hist, overlap=overlap,
                residual=residual, connected=connected, solved=solved)


def metad_surface(history, sigma, factor, bounds, samples, shape=None):
    """Asymptotic WT estimate on visited cells only. Walls excluded from bias."""
    history, sigma, samples = map(np.asarray,(history,sigma,samples))
    dim = len(sigma) if sigma.ndim==1 else 0
    if (dim not in (2,3) or history.ndim != 2 or history.shape[1]!=dim+1 or not len(history)
            or not np.isfinite(sigma).all() or np.any(sigma<=0)
            or not np.isfinite(history).all() or factor<=1 or not np.isfinite(factor)
            or samples.ndim!=2 or samples.shape[1]!=dim or not len(samples)
            or not np.isfinite(samples).all() or bounds[1]<=bounds[0]):
        raise ValueError("Invalid metadynamics data")
    if dim==3:
        ranges = [bounds]+[(0.,max(1.,np.ceil(s.max()))) for s in samples.T[1:]]
        hist, edges = np.histogramdd(samples, bins=(100,80,60) if shape is None else shape,
                                     range=ranges)
        axes = [(e[1:]+e[:-1])/2 for e in edges]
        # Evaluate only occupied voxels, bounding memory for long histories.
        idx = np.nonzero(hist)
        pts = np.column_stack([a[i] for a,i in zip(axes,idx)])
        values = np.zeros(len(pts))
        for i in range(0,len(pts),256):
            for j in range(0,len(history),1024):
                h = history[j:j+1024]
                diff = (pts[i:i+256,None]-h[None,:,:3])/sigma
                values[i:i+256] += np.exp(-.5*(diff**2).sum(-1))@h[:,3]
        bias = np.full_like(hist,np.nan)
        bias[idx] = values
        fe = -factor/(factor-1)*bias
        if len(pts):
            fe -= np.nanmin(fe)
        return dict(z=axes[0],cn=axes[1],asymmetry=axes[2],bias=bias,counts=hist,estimate=fe)
    if shape is None:
        shape = (100,80)
    hist, zedges, cedges = np.histogram2d(*samples.T, bins=shape,
        range=[bounds, (0.,max(1.,np.ceil(samples[:,1].max())))])
    z, cn = (zedges[1:]+zedges[:-1])/2, (cedges[1:]+cedges[:-1])/2
    bias = np.zeros_like(hist)
    for i in range(0,len(history),2048):
        h = history[i:i+2048]
        left = np.exp(-.5*((z[:,None]-h[:,0])/sigma[0])**2)*h[:,2]
        right = np.exp(-.5*((cn[:,None]-h[:,1])/sigma[1])**2)
        bias += left@right.T
    fe = np.where(hist>0, -factor/(factor-1)*bias, np.nan)
    if hist.any():
        fe -= np.nanmin(fe)
    return dict(z=z, cn=cn, bias=bias, counts=hist, estimate=fe)
