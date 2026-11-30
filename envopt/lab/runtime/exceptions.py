"""Exceptions for the self-contained SFT + EVAL infra.

Merges the external train/exceptions.py + eval/exceptions.py into one module so
The EnvOpt lab is fully self-contained (no predecessor-framework dependency).
"""


class TrainError(Exception):
    """Base class for training errors."""


class SFTFailed(TrainError):
    """SFT subprocess crashed, returned nonzero, or produced no checkpoint."""


class EvalError(Exception):
    """Base class for all eval-phase errors."""


class EvaluationProtocolError(EvalError):
    """A demonstrated input/adapter defect that resampling cannot safely repair."""


class VLLMStartupTimeout(EvalError):
    """vLLM did not become healthy within healthcheck_total_timeout_sec."""


class VLLMTeardownFailed(EvalError):
    """GPU memory was still allocated after SIGKILL + grace period."""


class BFCLFailed(EvalError):
    """BFCL generate or evaluate subprocess returned non-zero / malformed output."""
