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
  --voiced_fill R            in this share of those, the first codebook is hidden too where the clip is unvoiced
                             (rebuild.py --voiced_dir); --spot_fill R: in this share, at a few short random spots
                             (rebuild.py --fix_spots); --voiced_fill_grow N: the hidden unvoiced stretches reach 0 to N
                             frames (drawn per sample) into the voiced ones, so where codebook 0 is hidden does not tell
                             where the voicing starts and stops (the pitch input does); --blank_fill R: in this share,
                             codebook 0 is hidden after the prompt all through, and codebooks 1-7 at a share drawn from
                             --blank_min to 1 (rebuild.py --keep 0: the first codebook made anew, from the text and the
                             pitch input)
  --pitch                    give the model each frame's pitch (omni/pitch.py; the data from omni/pitch_data.py), a new
                             table that starts at zero and learns at --pitch_lr; --pitch_drop R: share of the samples
                             given no pitch; --pitch_kind mlp: a small network shared by all pitches instead of the
                             table (pitch.py)

  python -m meiteilon2.omni.train --train_config configs/omni/train_cpu_trial.json \
      --data_config DATA/data_config.json --output_dir RUN [--freeze_text_embeddings]

The train config is OmniVoice's TrainingConfig (JSON); set "init_from_checkpoint" to the base model.
"""
from __future__ import annotations

import argparse
import logging
import random


def fill_practice(ratio: float, voiced_share: float = 0.0, spot_share: float = 0.0, voiced_grow: int = 0,
                  blank_share: float = 0.0, blank_min: float = 0.5) -> None:
    """With probability `ratio` a training sample becomes the rebuild task: after the prompt, codebook 0 is all visible
    and a share (drawn from 0 to 1, as in OmniVoice's own masking) of codebooks 1-7 is hidden and learned. In
    `voiced_share` of those samples codebook 0 is hidden (and learned) where the clip is unvoiced, and in `spot_share` at
    one to three random spots of 2 to 8 frames. In `blank_share` codebook 0 is hidden all through and codebooks 1-7 at a
    share drawn from `blank_min` to 1, so the melody has to come from the pitch input."""
    import numpy as np
    import torch
    from omnivoice.data.processor import OmniVoiceSampleProcessor
    from .pitch import STEPS, voiced_from_pitch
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
        n = true.shape[1] - p
        hide0 = torch.zeros(n, dtype=torch.bool)
        r = random.random()
        if r >= 1 - blank_share:  # the last share of the draw, so smaller shares leave the others where they were
            hide0[:] = True
            again = torch.rand(true[1:, p:].shape) < random.uniform(blank_min, 1.0)
            new_ids[1:, p:], new_lab[1:, p:] = true[1:, p:], -100
            new_ids[1:, p:][again] = self.audio_mask_id
            new_lab[1:, p:][again] = true[1:, p:][again]
        elif r < voiced_share and "pitch" in sample["label"]:
            pitch = np.asarray(sample["label"]["pitch"], np.float32).reshape(-1, STEPS)
            unv = ~voiced_from_pitch(pitch)
            g = random.randint(0, voiced_grow) if voiced_grow > 0 else 0
            for _ in range(g):  # widen the unvoiced stretches by one frame on each side
                unv = unv | np.r_[unv[1:], False] | np.r_[False, unv[:-1]]
            hide0 = torch.from_numpy(unv)[p:p + n]
        elif r < voiced_share + spot_share and n > 2:
            for _ in range(random.randint(1, 3)):
                w = random.randint(2, min(8, n))
                s0 = random.randint(0, n - w)
                hide0[s0:s0 + w] = True
        new_ids[0, p:][hide0] = self.audio_mask_id
        new_lab[0, p:][hide0] = true[0, p:][hide0]
        out["input_ids"][:, a:], out["labels"][:, a:] = new_ids, new_lab
        return out
    OmniVoiceSampleProcessor.__call__ = with_fill


def pitch_practice(drop: float) -> None:
    """Each processed sample gets "pitch" (positions x 4: the clip's pitch at its audio positions, NaN elsewhere; NaN
    everywhere for a `drop` share of the samples), and the padding collator stacks it."""
    import numpy as np
    import torch
    from omnivoice.data.collator import PaddingDataCollator
    from omnivoice.data.processor import OmniVoiceSampleProcessor
    from .pitch import STEPS
    call = OmniVoiceSampleProcessor.__call__

    def with_pitch(self, sample):
        out = call(self, sample)
        audio = out["audio_mask"]
        pitch = torch.full((audio.shape[0], STEPS), float("nan"))
        if "pitch" in sample["label"] and random.random() >= drop:
            p = torch.from_numpy(np.asarray(sample["label"]["pitch"], np.float32).reshape(-1, STEPS))
            if len(p) == int(audio.sum()):
                pitch[audio] = p
        out["pitch"] = pitch
        return out
    OmniVoiceSampleProcessor.__call__ = with_pitch
    collate = PaddingDataCollator.__call__

    def with_pitch_batch(self, samples):
        out = collate(self, samples)
        if all("pitch" in s for s in samples):
            n = out["input_ids"].shape[-1]
            out["pitch"] = torch.stack([torch.nn.functional.pad(s["pitch"], (0, 0, 0, n - s["pitch"].shape[0]),
                                                                value=float("nan")) for s in samples])
        return out
    PaddingDataCollator.__call__ = with_pitch_batch


def pitch_optimizer(pitch_lr: float) -> None:
    """OmniVoice's AdamW and schedule, with the new pitch table in its own group at `pitch_lr`."""
    import math
    import torch
    from omnivoice.training.trainer import OmniTrainer
    from transformers import get_constant_schedule_with_warmup, get_cosine_schedule_with_warmup

    def create(self):
        c = self.config
        new = [p for n, p in self.model.named_parameters() if n.startswith("pitch_embed.") and p.requires_grad]
        old = [p for n, p in self.model.named_parameters() if not n.startswith("pitch_embed.") and p.requires_grad]
        opt = torch.optim.AdamW([{"params": old, "lr": c.learning_rate}, {"params": new, "lr": pitch_lr}],
                                lr=c.learning_rate, weight_decay=c.weight_decay)
        warm = math.ceil(c.steps * c.warmup_ratio) if c.warmup_type == "ratio" else c.warmup_steps
        if c.lr_scheduler_type == "constant":
            return opt, get_constant_schedule_with_warmup(optimizer=opt, num_warmup_steps=warm)
        return opt, get_cosine_schedule_with_warmup(optimizer=opt, num_warmup_steps=warm, num_training_steps=c.steps)
    OmniTrainer.create_optimizer_and_scheduler = create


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
    ap.add_argument("--voiced_fill", type=float, default=0.0)
    ap.add_argument("--spot_fill", type=float, default=0.0)
    ap.add_argument("--voiced_fill_grow", type=int, default=0)
    ap.add_argument("--blank_fill", type=float, default=0.0)
    ap.add_argument("--blank_min", type=float, default=0.5)
    ap.add_argument("--pitch", action="store_true")
    ap.add_argument("--pitch_lr", type=float, default=1e-3)
    ap.add_argument("--pitch_drop", type=float, default=0.1)
    ap.add_argument("--pitch_kind", choices=("table", "mlp"), default="table")
    a = ap.parse_args()
    if a.fill_ratio:
        fill_practice(a.fill_ratio, a.voiced_fill, a.spot_fill, a.voiced_fill_grow, a.blank_fill, a.blank_min)
    if a.pitch:
        pitch_practice(a.pitch_drop)
        pitch_optimizer(a.pitch_lr)

    import torch
    if a.threads:
        torch.set_num_threads(a.threads)
    config = TrainingConfig.from_json(a.train_config)
    config.output_dir, config.data_config = a.output_dir, a.data_config
    model, tokenizer = build_model_and_tokenizer(config)
    if a.pitch:
        from .pitch import has_pitch, install, load_pitch
        if has_pitch(config.init_from_checkpoint):
            load_pitch(model, config.init_from_checkpoint)
        else:
            install(model, a.pitch_kind)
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
