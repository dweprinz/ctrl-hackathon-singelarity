from .base import Policy
from .dummy import HoldPolicy, NoopPolicy, WavePolicy
from .slab import SlabSweepPolicy          # its heavy imports (mujoco, torch) only happen in reset()
from .walk_to import WalkToPolicy

REGISTRY = {
    "noop": NoopPolicy,
    "hold": HoldPolicy,
    "wave": WavePolicy,
    "walk_to": WalkToPolicy,
    "slab": SlabSweepPolicy,
}
