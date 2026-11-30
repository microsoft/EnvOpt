"""EnvOpt's online-RL boundary.

The environment/task format and Slime rollout plugin live here.  Slime itself
is an external training runtime, just as ms-swift is an external SFT runtime;
neither owns EnvOpt's world, scene, task, or verifier semantics.
"""

from .tasks import LoadedTask, TaskSpecError, load_task, validate_spec

__all__ = ["LoadedTask", "TaskSpecError", "load_task", "validate_spec"]
