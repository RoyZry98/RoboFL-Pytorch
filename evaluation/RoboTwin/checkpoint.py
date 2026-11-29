from pathlib import Path

from safetensors.torch import load_file, load_model


def _missing_adapter_weights(keys):
    # Adapter checkpoints store the action projection weights, not their biases.
    return [
        key
        for key in keys
        if "lora_" in key
        or "state_proj_router" in key
        or (
            key.endswith(".weight")
            and any(part in key for part in ("action_in_proj", "action_out_proj", "action_time_mlp"))
        )
    ]


def load_checkpoint_weights(policy, path: Path) -> None:
    """Load an adapter checkpoint without accepting missing trained weights."""
    if not path.is_file():
        raise FileNotFoundError(f"Checkpoint weights not found: {path}")

    device = str(next(policy.parameters()).device)
    missing, _ = load_model(policy, str(path), device=device, strict=False)
    if not _missing_adapter_weights(missing):
        return

    # Some checkpoints target the inner model, with or without the model prefix.
    weights = load_file(str(path), device=device)
    state = {key.removeprefix("model."): value for key, value in weights.items()}
    if len(state) != len(weights):
        raise ValueError("Checkpoint has duplicate weights after removing the model prefix")
    missing = policy.model.load_state_dict(state, strict=False).missing_keys
    required = _missing_adapter_weights(missing)
    if required:
        raise RuntimeError(f"Checkpoint is missing {len(required)} required adapter weights: {required[:8]}")
