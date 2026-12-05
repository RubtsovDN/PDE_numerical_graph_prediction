"""Контракты данных и компактный каталог PDE; без обучения и побочных эффектов."""
from dataclasses import dataclass, field, asdict
import numpy as np

VERSION = "pde-spd-1.0"
TERM_IDS = ("grad_div", "minus_rot_curl", "advection", "energy_gradient",
            "vorticity_coupling", "linear_reaction", "cubic_saturation", "rotation")
TERM_LABELS = ("L", "T", "A", "G", "V", "R", "C", "Q")

@dataclass(frozen=True)
class Config:
    n: int = 32
    n_frames: int = 41
    t_end: float = 1.0
    max_dt: float = 0.01
    cases_per_model: int = 40
    data_seed: int = 2026
    split_seed: int = 17
    seeds: tuple = (42, 43, 44)
    max_rows: int = 4096
    bootstrap_repeats: int = 30
    epochs: int = 200
    patience: int = 25
    batch_size: int = 32
    learning_rate: float = 0.003
    stiefel_lr: float = 0.003
    epsilon: float = 1e-4
    ridge: float = 1e-7
    threads: int = 1
    def to_dict(self):
        return asdict(self)

@dataclass(frozen=True)
class ModelSpec:
    model_id: str
    name: str
    expression: str
    bits: str
    @property
    def mask(self):
        return np.array([b == "1" for b in self.bits])

@dataclass
class Observation:
    t: np.ndarray
    x1: np.ndarray
    x2: np.ndarray
    U: np.ndarray

@dataclass
class GroundTruth:
    theta: np.ndarray
    mask: np.ndarray
    model_id: str

@dataclass
class Case:
    observation: Observation
    truth: GroundTruth
    case_id: str
    diagnostics: dict = field(default_factory=dict)

@dataclass
class Design:
    X: np.ndarray
    y: np.ndarray
    blocks: np.ndarray
    # Пары компонентов сохраняются вместе; индексы ссылаются только на это окно.
    points: np.ndarray
    term_ids: tuple = TERM_IDS

@dataclass(frozen=True)
class DecisionRule:
    threshold: float = 0.5
    complexity_weight: float = 0.002
    intervention_weight: float = 0.05
    max_delta_error: float = 0.002
    max_ks: float = 0.30

@dataclass
class ParameterFit:
    theta: np.ndarray
    mask: np.ndarray
    identifiable: bool
    rank: int
    condition: float
    status: str

@dataclass
class Prediction:
    probabilities: np.ndarray
    initial_mask: np.ndarray
    mask: np.ndarray
    theta: np.ndarray
    identifiable: bool
    history: list
    interventions: list

def get_catalog():
    rows = [
        ("Векторная диффузия", "ν(L+T)", "11000000"),
        ("Продольная диффузия", "aL", "10000000"),
        ("Поперечная диффузия", "bT", "01000000"),
        ("Диффузия с затуханием", "ν(L+T)−γR", "11000100"),
        ("Перенос и диффузия", "ν(L+T)+cA", "11100000"),
        ("Векторная модель Бюргерса", "ν(L+T)+a(G+V)", "11011000"),
        ("Градиентная нелинейность", "ν(L+T)+aG", "11010000"),
        ("Вихревое взаимодействие", "ν(L+T)+aV", "11001000"),
        ("Реакция и диффузия", "ν(L+T)+αR+βC", "11000110"),
        ("Линейные осцилляторы", "ν(L+T)+ΩQ", "11000001"),
        ("Осцилляторы Стюарта—Ландау", "ν(L+T)+αR+βC+ΩQ", "11000111"),
    ]
    return [ModelSpec(f"M{i:02d}", *row) for i, row in enumerate(rows, 1)]

def validate_catalog(catalog):
    assert len(catalog) == 11 and len({s.bits for s in catalog}) == 11
    assert all(len(s.bits) == len(TERM_IDS) and set(s.bits) <= {"0", "1"} for s in catalog)

def sample_theta(spec, rng):
    nu, adv, nonlin = rng.uniform(.02, .08), rng.uniform(.2, .6), rng.uniform(.05, .2)
    theta = np.array([nu, nu, adv, nonlin, nonlin,
                      rng.uniform(.1, .5), rng.uniform(.2, .8), rng.uniform(.2, 1.)])
    if spec.model_id == "M04":
        theta[5] *= -1
    return theta * spec.mask

def mask_code(mask):
    return "".join(str(int(b)) for b in mask)
