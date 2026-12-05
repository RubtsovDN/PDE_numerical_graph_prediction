"""Генерация PDE, кеш, непересекающиеся разбиения и наблюдаемые производные."""
import hashlib
import json
from pathlib import Path
import numpy as np
from lab4_models import VERSION, Observation, GroundTruth, Case, Design, sample_theta
from lab4_operators import PeriodicOperators, operator_fields

def grid(n):
    x = np.arange(n)*2*np.pi/n
    return x, x.copy()

def sample_initial_field(x1, x2, rng):
    X, Y = np.meshgrid(x1, x2, indexing="ij")
    U = np.zeros((*X.shape, 2))
    # Разные длины волн и направления нужны для идентифицируемости операторов.
    modes = [(1,0), (0,1), (1,1), (2,1), (1,-2), (3,1), (0,3)]
    for kx, ky in modes:
        for component in range(2):
            U[..., component] += rng.normal()*np.sin(kx*X+ky*Y+rng.uniform(0, 2*np.pi))
    U *= rng.uniform(.2, .6)/np.sqrt(np.mean(U**2))
    U += rng.uniform(-.1, .1, size=2)
    return U

def rhs(U, theta, ops):
    return operator_fields(U, ops) @ theta

def solve_pde(U0, theta, x1, x2, t_eval, config):
    """RK4 для спектральной полудискретизации; никакого обращения к model_id."""
    ops = PeriodicOperators(x1, x2)
    U = ops.project(np.array(U0, dtype=float, copy=True))
    output = [U.copy()]
    steps = 0
    for start, end in zip(t_eval[:-1], t_eval[1:]):
        time = float(start)
        while time < end-1e-13:
            amplitude = float(np.max(np.linalg.norm(U, axis=-1)))
            rate = (2*ops.kmax**2*max(abs(theta[0]), abs(theta[1]))
                    + 2*ops.kmax*(abs(theta[2])+(abs(theta[3])+abs(theta[4]))*amplitude)
                    + abs(theta[5])+3*abs(theta[6])*amplitude**2+abs(theta[7]))
            dt = min(config.max_dt, .25/max(rate, 1e-10), end-time)
            k1 = rhs(U, theta, ops)
            k2 = rhs(U+dt*k1/2, theta, ops)
            k3 = rhs(U+dt*k2/2, theta, ops)
            k4 = rhs(U+dt*k3, theta, ops)
            U = ops.project(U+dt*(k1+2*k2+2*k3+k4)/6)
            time += dt
            steps += 1
            if not np.isfinite(U).all() or np.max(np.abs(U)) > 50 or steps > 100000:
                raise FloatingPointError("PDE integration failed; do not silently discard this case")
        output.append(U.copy())
    return Observation(np.asarray(t_eval), np.asarray(x1), np.asarray(x2), np.stack(output))

def generate_case(spec, case_seed, config):
    rng = np.random.default_rng(case_seed)
    x1, x2 = grid(config.n)
    theta = sample_theta(spec, rng)
    U0 = sample_initial_field(x1, x2, rng)
    obs = solve_pde(U0, theta, x1, x2, np.linspace(0, config.t_end, config.n_frames), config)
    return Case(obs, GroundTruth(theta, spec.mask, spec.model_id),
                f"{spec.model_id}_{case_seed}", {"seed":int(case_seed), "finite":True,
                "max_abs":float(np.max(np.abs(obs.U))), "version":VERSION})

def save_case(case, path):
    o = case.observation
    np.savez_compressed(path, U=o.U.astype(np.float32), t=o.t, x1=o.x1, x2=o.x2,
                        theta=case.truth.theta, mask=case.truth.mask,
                        model_id=case.truth.model_id, case_id=case.case_id,
                        diagnostics=json.dumps(case.diagnostics))

def load_case(path):
    with np.load(path, allow_pickle=False) as d:
        return Case(Observation(d['t'], d['x1'], d['x2'], d['U'].astype(float)),
                    GroundTruth(d['theta'], d['mask'], str(d['model_id'])),
                    str(d['case_id']), json.loads(str(d['diagnostics'])))

def generate_collection(catalog, config, cache_dir="data", progress=True):
    generation = {k: getattr(config,k) for k in ('n','n_frames','t_end','max_dt','cases_per_model','data_seed')}
    generation['version'] = VERSION
    digest = hashlib.sha256(json.dumps(generation,sort_keys=True).encode()).hexdigest()[:12]
    directory = Path(cache_dir)/digest
    directory.mkdir(parents=True, exist_ok=True)
    cases = []
    for i, spec in enumerate(catalog):
        for j in range(config.cases_per_model):
            seed = config.data_seed+i*10000+j
            path = directory/f"{spec.model_id}_{seed}.npz"
            if not path.exists():
                save_case(generate_case(spec, seed, config), path)
            cases.append(load_case(path))
        if progress:
            print(f"{spec.model_id}: {config.cases_per_model} trajectories ready", flush=True)
    (directory/'manifest.json').write_text(json.dumps(generation, indent=2))
    return cases

def split_cases(cases, seed=17):
    result = {'train':[], 'validation':[], 'test':[]}
    rng = np.random.default_rng(seed)
    for mid in sorted({c.truth.model_id for c in cases}):
        # Все варианты одного case_id принадлежат одной группе.
        groups = {}
        for c in cases:
            if c.truth.model_id == mid:
                groups.setdefault(c.case_id, []).append(c)
        ids = np.array(sorted(groups))
        rng.shuffle(ids)
        a = int(.6*len(ids)); b = a+int(.2*len(ids))
        if min(a, b-a, len(ids)-b) < 1:
            raise ValueError("Need at least five independent cases per model")
        for part, selected in zip(result, (ids[:a], ids[a:b], ids[b:])):
            result[part].extend(c for key in selected for c in groups[key])
    return result

def split_time(observation):
    n = len(observation.t); a = int(.6*n); b = a+int(.2*n)
    return {name: Observation(observation.t[s], observation.x1, observation.x2, observation.U[s])
            for name, s in [('context',slice(0,a)),('calibration',slice(a,b)),('forecast',slice(b,n))]}

def make_design(observation, ops=None, max_rows=4096, seed=0):
    """Производная только из наблюдений внутри данного временного окна."""
    o = observation
    if len(o.t) < 3:
        raise ValueError("Need at least three frames in each regression window")
    ops = ops or PeriodicOperators(o.x1, o.x2)
    U = ops.project(o.U)
    y = (U[2:]-U[:-2])/(o.t[2:]-o.t[:-2])[:,None,None,None]
    features = operator_fields(U[1:-1], ops)
    nt, nx, ny = y.shape[:3]
    it, ix, iy = np.indices((nt,nx,ny))
    points = np.column_stack((it.ravel()+1, ix.ravel(), iy.ravel()))
    # 3-кадровые × 8×8 блоки; компоненты одной точки выбираются совместно.
    blocks = ((it//3)*((nx+7)//8)*((ny+7)//8)+(ix//8)*((ny+7)//8)+iy//8).ravel()
    chosen = np.arange(len(points))
    if len(chosen)*2 > max_rows:
        chosen = np.sort(np.random.default_rng(seed).choice(chosen, max_rows//2, replace=False))
    X = features.reshape(-1,2,8)[chosen].reshape(-1,8)
    target = y.reshape(-1,2)[chosen].reshape(-1)
    return Design(X, target, np.repeat(blocks[chosen],2), np.repeat(points[chosen],2,axis=0))
