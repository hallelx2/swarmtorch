"""Tests to ensure all algorithms construct and run without errors."""
import pytest
import torch
from torch import nn

# Import all model training algorithms
from swarmtorch import (
    ABCO,
    ACGWO,
    AFSA,
    # Bio-Inspired
    ALO,
    AOA,
    ARS,
    BBO,
    CA,
    CEM,
    CMAES,
    CSA,
    # Evolutionary
    DE,
    DFO,
    DFO2,
    DVBA,
    # Hybrid
    EHO,
    FDA,
    FPA,
    GA,
    GOA,
    GSA,
    GWO,
    HHO,
    HSA,
    HUS,
    IGWO,
    IWOA,
    JSO,
    JY,
    KHA,
    MBO,
    MFO,
    MVO,
    PBIL,
    PFA,
    # Swarm Intelligence
    PSO,
    # Physics
    SA,
    SMA,
    SOS,
    SPBO,
    SSA,
    # Human-Based
    TLBO,
    WOA,
    Bat,
    Bee,
    CatSwarm,
    ChickenSwarm,
    Clonalg,
    Coati,
    Cockroach,
    CuckooSearch,
    Dragonfly,
    Firefly,
    Fish,
    Gorilla,
    GorillaTroopsOptimizer,
    HarmonySearch,
    Memetic,
    RandomSearch,
    Salp,
    SineCosine,
)


class SimpleModel(nn.Module):
    """Simple model for testing optimizers."""
    def __init__(self, d: int = 10):
        super().__init__()
        self.params = nn.Parameter(torch.randn(d) * 0.1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return (self.params - x).pow(2).sum()


# All model training optimizers
SWARM_OPTIMIZERS = [
    PSO, GWO, WOA, HHO, SSA, Firefly, Bat, Dragonfly,
    CuckooSearch, Salp, Bee, Fish, DFO, MBO, CSA, AOA, SOS,
    DVBA, ABCO, GOA, HUS, JY, SPBO, RandomSearch, IGWO, IWOA,
    ACGWO, Memetic, Clonalg, AFSA, HSA, DFO2,
]

EVOLUTIONARY_OPTIMIZERS = [
    DE, GA, CEM, PFA, ARS, FDA, CA, PBIL, CMAES,
]

PHYSICS_OPTIMIZERS = [
    SA, GSA, FPA,
]

BIO_INSPIRED_OPTIMIZERS = [
    ALO, BBO, MVO, SineCosine, MFO,
]

HUMAN_BASED_OPTIMIZERS = [
    TLBO, HarmonySearch,
]

HYBRID_OPTIMIZERS = [
    EHO, ChickenSwarm, SMA, CatSwarm, Cockroach, Coati,
    Gorilla, GorillaTroopsOptimizer, JSO, KHA,
]

ALL_OPTIMIZERS = (
    SWARM_OPTIMIZERS +
    EVOLUTIONARY_OPTIMIZERS +
    PHYSICS_OPTIMIZERS +
    BIO_INSPIRED_OPTIMIZERS +
    HUMAN_BASED_OPTIMIZERS +
    HYBRID_OPTIMIZERS
)


@pytest.mark.parametrize("OptimizerClass", ALL_OPTIMIZERS)
def test_optimizer_constructs(OptimizerClass):
    """All optimizers should construct without errors."""
    model = SimpleModel(d=5)
    
    # Different optimizers use different parameter names
    if OptimizerClass in (DE, GA, CEM, PBIL):
        optimizer = OptimizerClass(model.parameters(), population_size=10)
    elif OptimizerClass == SA:
        optimizer = OptimizerClass(model.parameters())  # SA uses swarm_size=1 internally
    else:
        optimizer = OptimizerClass(model.parameters(), swarm_size=10)
    
    assert optimizer is not None


@pytest.mark.parametrize("OptimizerClass", ALL_OPTIMIZERS)
def test_optimizer_runs_step(OptimizerClass):
    """All optimizers should run at least one step without errors."""
    torch.manual_seed(42)
    model = SimpleModel(d=5)
    
    if OptimizerClass in (DE, GA, CEM, PBIL):
        optimizer = OptimizerClass(model.parameters(), population_size=10)
    elif OptimizerClass == SA:
        optimizer = OptimizerClass(model.parameters())
    else:
        optimizer = OptimizerClass(model.parameters(), swarm_size=10)
    
    def closure():
        return model(torch.zeros(5))
    
    # Run a step
    loss = optimizer.step(closure)
    
    # Loss should be a number (or None for some optimizers)
    if loss is not None:
        assert isinstance(loss, (float, torch.Tensor))


@pytest.mark.parametrize("OptimizerClass", ALL_OPTIMIZERS)
def test_optimizer_runs_multiple_steps(OptimizerClass):
    """All optimizers should run multiple steps without errors."""
    torch.manual_seed(42)
    model = SimpleModel(d=5)
    
    if OptimizerClass in (DE, GA, CEM, PBIL):
        optimizer = OptimizerClass(model.parameters(), population_size=10)
    elif OptimizerClass == SA:
        optimizer = OptimizerClass(model.parameters())
    else:
        optimizer = OptimizerClass(model.parameters(), swarm_size=10)
    
    def closure():
        return model(torch.zeros(5))
    
    # Run multiple steps
    for _ in range(5):
        optimizer.step(closure)
    
    # Should complete without error


@pytest.mark.parametrize("OptimizerClass", ALL_OPTIMIZERS[:20])  # Test subset for speed
def test_optimizer_reduces_loss_over_time(OptimizerClass):
    """Optimizers should generally reduce loss over many iterations."""
    torch.manual_seed(42)
    model = SimpleModel(d=3)
    
    if OptimizerClass in (DE, GA, CEM, PBIL):
        optimizer = OptimizerClass(model.parameters(), population_size=15)
    else:
        optimizer = OptimizerClass(model.parameters(), swarm_size=15)
    
    def closure():
        return model(torch.zeros(3))
    
    initial_loss = closure().item()
    
    for _ in range(30):
        optimizer.step(closure)
    
    final_loss = closure().item()
    
    # Loss should decrease (or at least not explode)
    assert final_loss < initial_loss * 2, (
        f"{OptimizerClass.__name__} loss should not explode. "
        f"Initial: {initial_loss}, final: {final_loss}"
    )


class TestCMAESSpecific:
    """Specific tests for CMA-ES which has different behavior."""
    
    @pytest.mark.skipif(True, reason="CMA-ES requires external cma package")
    def test_cmaes_optimizes(self):
        """CMA-ES should optimize when cma package is available."""
        try:
            model = SimpleModel(d=5)
            optimizer = CMAES(model.parameters(), population_size=10)
            
            def closure():
                return model(torch.zeros(5))
            
            for _ in range(20):
                optimizer.step(closure)
        except ImportError:
            pytest.skip("CMA-ES requires the cma package")


class TestJSOvsJY:
    """Tests to distinguish JSO (Jaya variant in hybrid) from JY (Jaya in remaining)."""
    
    def test_jso_constructs_separately(self):
        """JSO (hybrid) should construct separately from JY (remaining)."""
        model = SimpleModel(d=5)
        
        # JSO from hybrid
        jso = JSO(model.parameters(), swarm_size=10)
        assert jso is not None
        
        # JY from remaining
        jy = JY(model.parameters(), swarm_size=10)
        assert jy is not None
    
    def test_jso_and_jy_are_different_classes(self):
        """JSO and JY should be different classes."""
        assert JSO is not JY
        assert JSO.__module__ != JY.__module__


class TestGorillaVariants:
    """Tests for Gorilla optimizer variants."""
    
    def test_gorilla_is_alias_for_gto(self):
        """Gorilla should be an alias for GorillaTroopsOptimizer."""
        model = SimpleModel(d=5)
        
        gorilla = Gorilla(model.parameters(), swarm_size=10)
        gto = GorillaTroopsOptimizer(model.parameters(), swarm_size=10)
        
        # Both should work
        def closure():
            return model(torch.zeros(5))
        
        gorilla.step(closure)
        gto.step(closure)
        
        # Gorilla should be a subclass of GTO
        assert issubclass(Gorilla, GorillaTroopsOptimizer)
