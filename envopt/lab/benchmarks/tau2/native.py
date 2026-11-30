"""Run tau2 with the saved replay protocol and public agent setup recording."""
from pathlib import Path
import importlib.util
import json
import os
import runpy
import sys

from recording import install


def install_hosted_settings():
    settings = {}
    for purpose in ("NL_ASSERTIONS", "ENV_INTERFACE"):
        prefix = "TAU2_DEFAULT_LLM_" + purpose
        model = os.environ.get(prefix + "_MODEL")
        if model:
            args = json.loads(os.environ[prefix + "_ARGS_JSON"])
            if not isinstance(args, dict):
                raise ValueError("Tau2 hosted LLM settings must be an object")
            settings[purpose] = (model, args)
    if not settings:
        return
    if "tau2" in sys.modules or "tau2.config" in sys.modules:
        raise RuntimeError("Tau2 hosted settings must precede package imports")
    source = Path(os.environ["TAU2_UPSTREAM_ROOT"]) / "src/tau2/config.py"
    spec = importlib.util.spec_from_file_location("tau2.config", source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    for purpose, (model, args) in settings.items():
        setattr(module, "DEFAULT_LLM_" + purpose, model)
        setattr(module, "DEFAULT_LLM_" + purpose + "_ARGS", args)
    sys.modules["tau2.config"] = module
    public = {purpose: {"model": model, "args": {k: v for k, v in args.items()
              if k in ("temperature", "reasoning_effort", "api_base", "max_completion_tokens")}}
              for purpose, (model, args) in settings.items()}
    Path("hosted_settings.json").write_text(json.dumps(public, indent=2))


if __name__ == "__main__":
    install_hosted_settings()
    protocol = os.environ.get("ENVOPT_TAU2_REPLAY_PROTOCOL", "legacy")
    if protocol != "legacy":
        from replay import PROTOCOL, install_replay_fix
        if protocol != PROTOCOL:
            raise ValueError(f"Unsupported tau2 replay protocol: {protocol}")
        install_replay_fix()
    message_protocol = os.environ.get('ENVOPT_TAU2_MESSAGE_PROTOCOL', 'legacy')
    if message_protocol != 'legacy':
        from message_transport import PROTOCOL as MESSAGE_PROTOCOL, install_empty_policy_fix
        if message_protocol != MESSAGE_PROTOCOL:
            raise ValueError(f'Unsupported tau2 message protocol: {message_protocol}')
        install_empty_policy_fix()
    install(Path.cwd())
    runpy.run_module("tau2.cli", run_name="__main__")
