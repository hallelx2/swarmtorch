# SwarmTorch: 120 metaheuristic optimization algorithms for PyTorch
# 60 model-training optimizers + 60 hyperparameter-tuning searchers

# --- Base classes ---
from swarmtorch.base import GenericSwarmSearch, HyperparameterSearch, SwarmOptimizer

# --- Baselines (gradient + Bayesian HPO) ---
from swarmtorch.baselines import (
    AdamBaseline,
    AdamWBaseline,
    GradientBaseline,
    LBFGSBaseline,
    RMSpropBaseline,
    SGDBaseline,
)
from swarmtorch.baselines.hpo import (
    BaselineHPO,
    HPOResult,
    HyperbandSearchBaseline,
    RandomSearchBaseline,
    TPESearchBaseline,
)

# --- Bio-Inspired HPO Searchers (5 searchers) ---
from swarmtorch.bio_inspired.hyperparameter_tuning import (
    ALOSearch,
    BBOSearch,
    MFOSearch,
    MVOSearch,
    SineCosineSearch,
)

# --- Bio-Inspired (5 optimizers) ---
from swarmtorch.bio_inspired.model_training import ALO, BBO, MFO, MVO, SineCosine

# --- Evolutionary HPO Searchers (9 searchers) ---
from swarmtorch.evolutionary.hyperparameter_tuning import (
    ARSSearch,
    CASearch,
    CEMSearch,
    CMAESSearch,
    DESearch,
    FDASearch,
    GASearch,
    PBILSearch,
    PFASearch,
)

# --- Evolutionary (9 optimizers) ---
from swarmtorch.evolutionary.model_training import (
    ARS,
    CA,
    CEM,
    CMAES,
    DE,
    FDA,
    GA,
    PBIL,
    PFA,
)

# --- Human-Based HPO Searchers (2 searchers) ---
from swarmtorch.human_based.hyperparameter_tuning import HarmonySearchHT, TLBOSearch

# --- Human-Based (2 optimizers) ---
from swarmtorch.human_based.model_training import TLBO, HarmonySearch

# --- Hybrid HPO Searchers (10 searchers) ---
from swarmtorch.hybrid.hyperparameter_tuning import (
    CatSwarmSearch,
    ChickenSwarmSearch,
    CoatiSearch,
    CockroachSearch,
    EHOSearch,
    GorillaSearch,
    GorillaTroopsOptimizerSearch,
    JSOSearch,
    KHASearch,
    SMASearch,
)

# --- Hybrid (10 optimizers) ---
from swarmtorch.hybrid.model_training import (
    EHO,
    JSO,
    KHA,
    SMA,
    CatSwarm,
    ChickenSwarm,
    Coati,
    Cockroach,
    Gorilla,
    GorillaTroopsOptimizer,
)

# --- Physics HPO Searchers (3 searchers) ---
from swarmtorch.physics.hyperparameter_tuning import FPASearch, GSASearch, SASearch

# --- Physics-Based (3 optimizers) ---
from swarmtorch.physics.model_training import FPA, GSA, SA

# --- Swarm HPO Searchers (32 searchers) ---
from swarmtorch.swarm.hyperparameter_tuning import (
    ABCOSearch,
    ACGWOSearch,
    AFSASearch,
    AOASearch,
    BatSearch,
    BeeSearch,
    ClonalgSearch,
    CSASearch,
    CuckooSearchHT,
    DFO2Search,
    DFOSearch,
    DragonflySearch,
    DVBASearch,
    FireflySearch,
    FishSearch,
    GOASearch,
    GWOSearch,
    HHOSearch,
    HSASearch,
    HUSSearch,
    IGWOSearch,
    IWOASearch,
    JYSearch,
    MBOSearch,
    MemeticSearch,
    PSOSearch,
    RandomSearchHT,
    SalpSearch,
    SOSSearch,
    SPBOSearch,
    SSASearch,
    WOASearch,
)

# --- Swarm Intelligence (32 optimizers) ---
from swarmtorch.swarm.model_training import (
    ABCO,
    ACGWO,
    AFSA,
    AOA,
    CSA,
    DFO,
    DFO2,
    DVBA,
    GOA,
    GWO,
    HHO,
    HSA,
    HUS,
    IGWO,
    IWOA,
    JY,
    MBO,
    PSO,
    SOS,
    SPBO,
    SSA,
    WOA,
    Bat,
    Bee,
    Clonalg,
    CuckooSearch,
    Dragonfly,
    Firefly,
    Fish,
    Memetic,
    RandomSearch,
    Salp,
)

__all__ = [
    "ABCO",
    "ACGWO",
    "AFSA",
    # Bio-Inspired - Model Training (5)
    "ALO",
    "AOA",
    "ARS",
    "BBO",
    "CA",
    "CEM",
    "CMAES",
    "CSA",
    # Evolutionary - Model Training (9)
    "DE",
    "DFO",
    "DFO2",
    "DVBA",
    # Hybrid - Model Training (10)
    "EHO",
    "FDA",
    "FPA",
    "GA",
    "GOA",
    "GSA",
    "GWO",
    "HHO",
    "HSA",
    "HUS",
    "IGWO",
    "IWOA",
    "JSO",
    "JY",
    "KHA",
    "MBO",
    "MFO",
    "MVO",
    "PBIL",
    "PFA",
    # Swarm - Model Training (32)
    "PSO",
    # Physics - Model Training (3)
    "SA",
    "SMA",
    "SOS",
    "SPBO",
    "SSA",
    # Human-Based - Model Training (2)
    "TLBO",
    "WOA",
    "ABCOSearch",
    "ACGWOSearch",
    "AFSASearch",
    # Bio-Inspired - HPO Searchers (5)
    "ALOSearch",
    "AOASearch",
    "ARSSearch",
    "AdamBaseline",
    "AdamWBaseline",
    "BBOSearch",
    # Baselines - HPO
    "BaselineHPO",
    "Bat",
    "BatSearch",
    "Bee",
    "BeeSearch",
    "CASearch",
    "CEMSearch",
    "CMAESSearch",
    "CSASearch",
    "CatSwarm",
    "CatSwarmSearch",
    "ChickenSwarm",
    "ChickenSwarmSearch",
    "Clonalg",
    "ClonalgSearch",
    "Coati",
    "CoatiSearch",
    "Cockroach",
    "CockroachSearch",
    "CuckooSearch",
    "CuckooSearchHT",
    # Evolutionary - HPO Searchers (9)
    "DESearch",
    "DFO2Search",
    "DFOSearch",
    "DVBASearch",
    "Dragonfly",
    "DragonflySearch",
    # Hybrid - HPO Searchers (10)
    "EHOSearch",
    "FDASearch",
    "FPASearch",
    "Firefly",
    "FireflySearch",
    "Fish",
    "FishSearch",
    "GASearch",
    "GOASearch",
    "GSASearch",
    "GWOSearch",
    "GenericSwarmSearch",
    "Gorilla",
    "GorillaSearch",
    "GorillaTroopsOptimizer",
    "GorillaTroopsOptimizerSearch",
    # Baselines - Gradient training
    "GradientBaseline",
    "HHOSearch",
    "HPOResult",
    "HSASearch",
    "HUSSearch",
    "HarmonySearch",
    "HarmonySearchHT",
    "HyperbandSearchBaseline",
    "HyperparameterSearch",
    "IGWOSearch",
    "IWOASearch",
    "JSOSearch",
    "JYSearch",
    "KHASearch",
    "LBFGSBaseline",
    "MBOSearch",
    "MFOSearch",
    "MVOSearch",
    "Memetic",
    "MemeticSearch",
    "PBILSearch",
    "PFASearch",
    # Swarm - HPO Searchers (32)
    "PSOSearch",
    "RMSpropBaseline",
    "RandomSearch",
    "RandomSearchBaseline",
    "RandomSearchHT",
    # Physics - HPO Searchers (3)
    "SASearch",
    "SGDBaseline",
    "SMASearch",
    "SOSSearch",
    "SPBOSearch",
    "SSASearch",
    "Salp",
    "SalpSearch",
    "SineCosine",
    "SineCosineSearch",
    # Base
    "SwarmOptimizer",
    # Human-Based - HPO Searchers (2)
    "TLBOSearch",
    "TPESearchBaseline",
    "WOASearch",
]
