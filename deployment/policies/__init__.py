REGISTRY = {}
try:
    from .base import Policy
    from .dummy import HoldPolicy, NoopPolicy, WavePolicy
    from .slab import SlabSweepPolicy          # its heavy imports (mujoco, torch) only happen in reset()

    REGISTRY.update({
        "noop": NoopPolicy,
        "hold": HoldPolicy,
        "wave": WavePolicy,
        "slab": SlabSweepPolicy,
    })
    try:
        from .walk_to import WalkToPolicy
        REGISTRY["walk_to"] = WalkToPolicy
    except ImportError:
        WalkToPolicy = None
except ImportError:
    Policy = HoldPolicy = NoopPolicy = WavePolicy = SlabSweepPolicy = WalkToPolicy = None
