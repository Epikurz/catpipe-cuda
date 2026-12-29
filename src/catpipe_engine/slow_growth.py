"""Constrained Langevin dynamics for slab adsorption. Å, fs, eV, amu, K."""
from dataclasses import dataclass
import numpy as np

from .constraints import _indices, selection, height_limit

KB = 8.617333262145e-5
ACC = 0.00964853321566533  # (eV/Å)/amu -> Å/fs²


@dataclass
class GrowthResult:
    target: np.ndarray
    energy: np.ndarray
    gradient: np.ndarray
    error: np.ndarray
    frames: np.ndarray
    frame_steps: np.ndarray
    profile_q: np.ndarray
    profile_gradient: np.ndarray
    profile: np.ndarray
    windows: bool
    fixed: np.ndarray
    coordinate: str
    lateral: np.ndarray

    def summary(self):
        p = self.profile
        kind = "finite_rate_gradient_integral" if self.coordinate == "distance" else "finite_rate_work"
        out = dict(kind="window_TI" if self.windows else kind,
                   coordinate=self.coordinate,
                   max_lateral_shift_A=self.lateral.max(axis=1).tolist(),
                   max_error_A=float(abs(self.error).max()),
                   endpoint_eV=p[:, -1].tolist())
        if self.windows:
            avg = p.mean(axis=0)
            high = np.argmax(self.profile_q)
            low = np.argmin(self.profile_q)
            peak = int(avg.argmax())
            interior = bool(avg[peak] > max(avg[high], avg[low]))
            out.update(peak_q_A=float(self.profile_q[peak]) if interior else None,
                       interior_peak=interior,
                       apparent_adsorption_eV=float(avg[peak]-avg[high]) if interior else None,
                       apparent_desorption_eV=float(avg[peak]-avg[low]) if interior else None)
            if len(p) > 1:
                out["endpoint_sem_eV"] = float(p[:, -1].std(ddof=1)/np.sqrt(len(p)))
        return out


def _schedule(start, end, steps, equil, windows, samples):
    if not windows:
        return np.r_[np.full(equil, start), np.linspace(start, end, steps+1)], None
    path, slices = [], []
    for i, q in enumerate(np.linspace(start, end, windows)):
        if i:
            path.extend(np.linspace(path[-1], q, steps+1)[1:-1])
        path.extend([q]*equil)
        slices.append(slice(len(path), len(path)+samples))
        path.extend([q]*samples)
    return np.array(path), slices


def _geometry(atoms, group, reference, fixed, coordinate, masses):
    from ase.geometry import find_mic
    a = np.zeros(len(atoms))
    x = np.array(atoms.positions, dtype=float)
    cell = np.asarray(atoms.cell)
    normal = np.cross(cell[0], cell[1])
    if not np.isfinite(x).all() or not np.isfinite(cell).all() or abs(np.linalg.det(cell)) < 1e-9:
        raise ValueError("Expected finite coordinates and a full slab cell")
    normal /= np.linalg.norm(normal)
    if normal @ cell[2] < 0:
        normal *= -1
    for ids, sign in ((group, 1), (reference, -1)):
        a[ids] = sign*masses[ids]/masses[ids].sum()
        anchor = x[ids[0]]
        x[ids] = anchor + find_mic(x[ids]-anchor, cell, atoms.pbc)[0]
    delta = a @ x
    mic = find_mic(delta, cell, atoms.pbc)[0]
    x[group] += mic-delta
    inv = (~fixed)/masses
    b = inv*a / (inv @ (a*a))
    start = np.linalg.norm(mic) if coordinate == "distance" else mic @ normal
    return x, a, b, inv, normal, start


def _reference(engine, atoms, x, v, params, normal, target, dt, decay, kt,
               radial, vertical, stride, rng):
    """Independent CPU integration, also accepts analytic test potentials."""
    a, b, inv, sigma = params.T[:, :, None]
    frames, rows = [], []
    frame = atoms.copy()
    for j, q in enumerate(target):
        if j % stride == 0 or j == len(target)-1:
            frames.append(x.copy())
        frame.positions[:] = x
        pred = engine.calculate(frame)
        vec = (a*x).sum(axis=0)
        u = vec/np.linalg.norm(vec) if radial else normal
        value = vec @ u
        force = np.asarray(pred.forces)
        load = (b*force).sum(axis=0) @ u
        rows.append((pred.energy, -load-(2*kt/q if radial else 0), value-q))
        if j == len(target)-1:
            break
        v += (dt if j else dt/2)*ACC*inv*force
        v -= b*((a*v).sum(axis=0) if vertical else ((a*v).sum(axis=0) @ u)*u)
        for half in range(2):
            new = (q+target[j+1])/2 if half == 0 else target[j+1]
            if radial:
                w = (a*v).sum(axis=0)
                speed = np.linalg.norm(w)
                tangent = w/speed if speed else w
                angle = dt/2*speed/new
                c, s = np.cos(angle), np.sin(angle)
                direction = c*u+s*tangent
                x += dt/2*(v-b*w)+b*(new*direction-value*u)
                v += b*(value/new*(c*w-speed*s*u)-w)
                u = direction
            else:
                x += dt/2*v+b*(new-value)*u
            value = new
            if half == 0:
                v = decay*v+np.sqrt(1-decay**2)*sigma*rng.normal(size=x.shape)
                v -= b*((a*v).sum(axis=0) if vertical else ((a*v).sum(axis=0) @ u)*u)
    return np.asarray(rows), np.asarray(frames)


def slow_growth(engine, atoms, *, group, reference, end, steps, coordinate="height",
                equil=200, windows=0, samples=1000, dt=.5, temperature=300.,
                friction=.02, replicas=1, seed=42, stride=50, backend="cuda",
                fixed_indices=(), active_indices=None, fix_below=None, fix_mode=None):
    """Start at the input geometry. steps is per ramp, including between TI windows."""
    if coordinate not in ("distance", "height", "vertical") or backend not in ("cuda", "reference"):
        raise ValueError("Invalid coordinate or backend")
    if (not all(type(i) is int and i > 0 for i in (steps, samples, replicas, stride))
            or type(equil) is not int or equil < 0 or type(windows) is not int
            or windows < 0 or windows == 1 or type(seed) is not int or not 0 <= seed < 2**63
            or not np.isfinite([dt, end, temperature, friction]).all()
            or dt <= 0 or temperature < 0 or friction < 0):
        raise ValueError("Invalid dynamics controls")
    n = len(atoms)
    group = _indices(group, n, "group")
    reference = _indices(reference, n, "reference")
    fixed, _ = selection(atoms, fixed_indices, active_indices, height_limit(fix_below, None, fix_mode))
    if not len(group) or not len(reference) or fixed[group].any() or np.intersect1d(group, reference).size:
        raise ValueError("Require disjoint nonempty groups and a mobile adsorbate")
    masses = atoms.get_masses()
    if not np.isfinite(masses).all() or min(masses) <= 0:
        raise ValueError("Invalid masses")
    x, a, b, inv, normal, start = _geometry(atoms, group, reference, fixed, coordinate, masses)
    radial = coordinate == "distance"
    if min(start, end) <= 0 or np.isclose(start, end):
        raise ValueError("Require distinct positive start and end coordinates")
    if atoms.pbc[2] and max(start, end) >= abs(atoms.cell[2] @ normal)/2:
        raise ValueError("Insufficient vacuum for this coordinate")
    if radial:
        from ase.geometry import minkowski_reduce
        reduced, _ = minkowski_reduce(atoms.cell, atoms.pbc)
        lengths = np.linalg.norm(reduced, axis=1)[atoms.pbc]
        if lengths.size and max(start, end) >= lengths.min()/2:
            raise ValueError("Distance reaches another periodic image")
    target, slices = _schedule(start, end, steps, equil, windows, samples)
    kt = KB*temperature
    decay = np.exp(-dt*friction)
    params = np.column_stack((a, b, inv, np.sqrt(kt*ACC*inv)))
    rng = np.random.default_rng(seed)
    v = rng.normal(size=(replicas,n,3))*params[None,:,3,None]
    args = (params, normal, target, dt, decay, kt, radial, coordinate == "vertical", stride)
    if backend == "reference":
        results = [_reference(engine, atoms, x.copy(), vel, *args, rng) for vel in v]
        rows, frames = map(np.stack, zip(*results))
    else:
        from .native_growth import integrate
        rows, frames = integrate(engine, atoms, x, v, *args, seed)
    if not np.isfinite(rows).all() or not np.isfinite(frames).all() or abs(rows[:,:,2]).max() > 1e-7:
        raise FloatingPointError("Nonfinite dynamics or constraint failure")
    # Restore the caller’s original image convention, including frozen references.
    frames += atoms.positions-x
    if not np.allclose(frames[:, :, fixed], atoms.positions[fixed], atol=1e-10, rtol=0):
        raise FloatingPointError("Frozen atom moved")
    frames[:, :, fixed] = atoms.positions[fixed]
    energy, gradient, error = rows.transpose(2,0,1)
    if slices:
        q = np.array([target[s.start] for s in slices])
        g = np.stack([gradient[:,s].mean(axis=1) for s in slices], axis=1)
    else:
        q, g = target[equil:], gradient[:,equil:]
    increments = np.diff(q)*(g[:,1:]+g[:,:-1])*.5
    profile = np.pad(np.cumsum(increments, axis=1), ((0,0),(1,0)))
    frame_steps = np.unique(np.r_[np.arange(0, len(target), stride), len(target)-1])
    delta = np.einsum("i,btij->btj", a, frames-frames[:, :1])
    lateral = np.linalg.norm(delta-(delta @ normal)[...,None]*normal, axis=-1)
    return GrowthResult(target, energy, gradient, error, frames, frame_steps, q, g,
                        profile, bool(windows), fixed, coordinate, lateral)
