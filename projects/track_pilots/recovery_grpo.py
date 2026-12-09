"""Continue the existing EffectLedger LoRA with Halo's single-device offline GRPO trainer."""

import argparse
import importlib.util
import sys
from pathlib import Path


def train(halo, config, adapter, *, supervised=False):
    import torch
    import yaml
    from peft import get_peft_model_state_dict, set_peft_model_state_dict
    from safetensors.torch import load_file

    settings = yaml.safe_load(config.read_text())
    if (not supervised and settings["kl_beta"] != 0) or settings.get(
        "resume_from_checkpoint"
    ):
        raise ValueError(
            "this warm start supports a fresh optimizer and no reference KL"
        )
    path = halo / (
        "scripts/training/sft.py" if supervised else "scripts/training/grpo/offline.py"
    )
    sys.path.insert(0, str(halo))
    spec = importlib.util.spec_from_file_location(
        "effectledger_halo_offline_grpo", path
    )
    entry = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(entry)
    run_trainer = entry.run_trainer

    def start_from_sft(trainer, context, **kwargs):
        weights = load_file(str(adapter / "adapter_model.safetensors"))
        current = get_peft_model_state_dict(trainer.model)
        if set(current) != set(weights) or any(
            current[k].shape != weights[k].shape for k in weights
        ):
            raise ValueError(
                "SFT adapter architecture differs from the training adapter"
            )
        set_peft_model_state_dict(trainer.model, weights)
        for key, value in get_peft_model_state_dict(trainer.model).items():
            if not torch.equal(value.detach().cpu(), weights[key].to(value.dtype)):
                raise ValueError("SFT weights differ at warm-start initialization")
        return run_trainer(trainer, context, **kwargs)

    entry.run_trainer = start_from_sft
    saved_argv = sys.argv
    try:
        sys.argv = [str(path), str(config.resolve())]
        entry.main()
    finally:
        sys.argv = saved_argv


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("halo", type=Path)
    cli.add_argument("config", type=Path)
    cli.add_argument("adapter", type=Path)
    args = cli.parse_args()
    train(args.halo.resolve(), args.config, args.adapter)
