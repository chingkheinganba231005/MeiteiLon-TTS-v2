"""Fine-tune OmniVoice with its own builder and trainer, plus what v2 needs on top:

  --freeze_text_embeddings   keep the 155M-parameter text embedding table fixed (Meetei Mayek is
                             byte-level in its tokenizer, so those rows are already trained);
                             saves about 2 GB of optimizer memory on a CPU
  --freeze_layers N          also keep the first N transformer layers fixed
  --grad_checkpointing       recompute activations in the backward pass: about 30 % more compute,
                             activations under 1 GB instead of about 5 GB for 2000 tokens (needed
                             to fine-tune the 0.6B model in 15 GB of memory)
  --model_only               save the model without the optimizer (2.4 GB a checkpoint instead of 6);
                             such a run cannot be resumed

  python -m meiteilon2.omni.train --train_config configs/omni/train_cpu_trial.json \
      --data_config DATA/data_config.json --output_dir RUN [--freeze_text_embeddings]

The train config is OmniVoice's TrainingConfig (JSON); set "init_from_checkpoint" to the base model.
"""
from __future__ import annotations

import argparse
import logging


def main() -> None:
    from omnivoice.training.builder import build_dataloaders, build_model_and_tokenizer
    from omnivoice.training.config import TrainingConfig
    from omnivoice.training.trainer import OmniTrainer

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--train_config", required=True)
    ap.add_argument("--data_config", required=True)
    ap.add_argument("--output_dir", required=True)
    ap.add_argument("--freeze_text_embeddings", action="store_true")
    ap.add_argument("--freeze_layers", type=int, default=0)
    ap.add_argument("--grad_checkpointing", action="store_true")
    ap.add_argument("--model_only", action="store_true")
    ap.add_argument("--threads", type=int, default=0, help="CPU threads (0: torch default)")
    a = ap.parse_args()

    import torch
    if a.threads:
        torch.set_num_threads(a.threads)
    config = TrainingConfig.from_json(a.train_config)
    config.output_dir, config.data_config = a.output_dir, a.data_config
    model, tokenizer = build_model_and_tokenizer(config)
    if a.freeze_text_embeddings:
        model.get_input_embeddings().weight.requires_grad_(False)
    for layer in list(model.llm.layers)[: a.freeze_layers]:
        for p in layer.parameters():
            p.requires_grad_(False)
    if a.grad_checkpointing:
        model.llm.config.use_cache = False
        model.llm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    n_all = sum(p.numel() for p in model.parameters())
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logging.getLogger(__name__).warning("trainable parameters: %.1fM of %.1fM", n_train / 1e6, n_all / 1e6)
    train_loader, eval_loader = build_dataloaders(config, tokenizer)
    trainer = OmniTrainer(model=model, config=config, train_dataloader=train_loader, eval_dataloader=eval_loader,
                          tokenizer=tokenizer)
    if a.model_only:  # the model and tokenizer are written separately, right after this call
        trainer.accelerator.save_state = lambda *args, **kwargs: None
    trainer.train()


if __name__ == "__main__":
    main()
