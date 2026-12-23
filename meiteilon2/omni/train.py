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
  --fill_ratio R             turn this share of the samples into the rebuild task (omni/rebuild.py): after the
                             prompt the first codebook stays visible and only the other seven are hidden

  python -m meiteilon2.omni.train --train_config configs/omni/train_cpu_trial.json \
      --data_config DATA/data_config.json --output_dir RUN [--freeze_text_embeddings]

The train config is OmniVoice's TrainingConfig (JSON); set "init_from_checkpoint" to the base model.
"""
from __future__ import annotations

import argparse
import logging
import random


def fill_practice(ratio: float) -> None:
    """With probability `ratio` a training sample becomes the rebuild task: after the prompt, codebook 0 is all visible
    and a share (drawn from 0 to 1, as in OmniVoice's own masking) of codebooks 1-7 is hidden and learned."""
    import torch
    from omnivoice.data.processor import OmniVoiceSampleProcessor
    call = OmniVoiceSampleProcessor.__call__

    def with_fill(self, sample):
        out = call(self, sample)
        audio = out["audio_mask"]
        if random.random() >= ratio or bool(audio.all()):  # a sample without its text stays as it is
            return out
        a = int(audio.nonzero()[0])
        ids, lab = out["input_ids"][:, a:], out["labels"][:, a:]
        true = torch.where(ids == self.audio_mask_id, lab, ids)
        p = int(true.shape[1] * random.uniform(*self.prompt_ratio_range))
        hide = torch.rand(true[1:, p:].shape) < random.uniform(*self.mask_ratio_range)
        new_ids, new_lab = true.clone(), torch.full_like(true, -100)
        new_ids[1:, p:][hide] = self.audio_mask_id
        new_lab[1:, p:][hide] = true[1:, p:][hide]
        out["input_ids"][:, a:], out["labels"][:, a:] = new_ids, new_lab
        return out
    OmniVoiceSampleProcessor.__call__ = with_fill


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
    ap.add_argument("--fill_ratio", type=float, default=0.0)
    a = ap.parse_args()
    if a.fill_ratio:
        fill_practice(a.fill_ratio)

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
