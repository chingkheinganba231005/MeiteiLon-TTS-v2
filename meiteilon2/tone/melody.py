"""A better melody for v1: a small network that corrects v1's pitch plan.

v1 plans four pitch points per syllable. The plan is too flat and often misses where the voice goes. This
learns the difference from real recordings v1 was not trained on (Rasa's test split without our test
sentences). It sees v1's plan, v1's own reading of the text, the tone word list and each syllable's
place, and says how far each point should move.

  python -m meiteilon2.tone.melody measure items.json AUDIO_DIR FEAT_DIR [--jobs 4]   # real pitch and v1's plan
  python -m meiteilon2.tone.melody cv      items.json FEAT_DIR                        # 5-fold check
  python -m meiteilon2.tone.melody train   items.json FEAT_DIR assets/melody.pt [--test NAME=items.json=FEAT_DIR ...]

items.json: [{"id", "text", "speaker": "F"|"M", "style"}]. To speak with it:

  tts = V1TTS(FOLDER_FROM_baselines.v1_graph); tts.melody_source = MelodyCorrector("assets/melody.pt")
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .features import _design

N_POINTS = 4
ST_PER_UNIT = 3.4     # how far v1's voice moves, in semitones, when its plan moves by 1 (measured)
PLAN_DRAWS = 8        # v1 plans with noise; the network sees the plan without noise and the mean of 8
PROSODY_NOISE = 0.8   # v1's own setting
POSITIONS = ("word-initial", "word-medial", "word-final", "before full stop", "before comma",
             "before question mark", "before exclamation")


# ---- v1's side ---------------------------------------------------------------------------------------

def v1_view(tts, ts, text: dict, feeds: dict) -> dict:
    """What the network sees of v1 for one sentence. feeds: the inputs of v1's prosody graph."""
    S, P = max(ts.n_syllables, 1), tts.meta["n_points"]
    plans, tones = [], None
    for seed in range(PLAN_DRAWS + 1):
        noise = np.zeros((1, S, P)) if seed == 0 else \
            np.random.default_rng(seed).standard_normal((1, S, P)) * PROSODY_NOISE
        f = {**feeds, "noise": noise.astype(np.float32)}
        if any(i.name == "contours_add" for i in tts.sess["prosody"].get_inputs()):
            f["contours_add"] = np.zeros((1, S, P), np.float32)
        p = tts._run("prosody", f)
        plans.append(p["contours"].reshape(S, P))
        tones = p["tones"].reshape(-1)
    n = len(ts)
    hp, syl, role = text["hp"][0], ts.syl_idx[:n], ts.role[:n]
    dur = np.rint(text["durations"].reshape(-1)[:n])
    nucleus = tts.meta["roles"].index("nucleus")
    state = np.zeros((S, 2 * hp.shape[1]), np.float32)
    for i in range(ts.n_syllables):
        m = np.flatnonzero(syl == i)
        k = [j for j in m if role[j] == nucleus]
        state[i] = np.concatenate([hp[k[0] if k else m[0]], hp[m].mean(0)])
    return {"plan": plans[0].astype(np.float32), "mean_plan": np.mean(plans[1:], 0).astype(np.float32), "state": state,
            "dur": np.array([dur[syl == i].sum() for i in range(S)], np.float32), "tones": tones}


# ---- features ----------------------------------------------------------------------------------------

def _one_hot(i, n: int) -> np.ndarray:
    return np.eye(n, dtype=np.float32)[np.clip(i, 0, n - 1)]


def features(x: dict, prep: dict) -> np.ndarray:
    S = len(x["plan"])
    i, unit = np.arange(S), prep["scale"][x["spk"]]
    styles = prep["styles"]
    sty = styles.index(x["style"]) if x["style"] in styles else styles.index("NEWS")
    place = np.stack([i / max(1, S - 1), np.minimum(i, 10) / 10, np.minimum(S - 1 - i, 10) / 10], 1)
    pos = np.array([POSITIONS.index(p) for p in x["pos"]])
    return np.concatenate([
        x["plan"] * unit / 3, x["mean_plan"] * unit / 3, (x["state"] - prep["mean"]) @ prep["axes"].T / prep["spread"],
        _one_hot(x["lab"] + 1, 3), _one_hot(x["tones"] + 1, 4), _one_hot(pos, len(POSITIONS)),
        np.log(x["dur"] + 1)[:, None] - 2, place, np.repeat(_one_hot(np.array([x["spk"]]), 2), S, 0),
        np.repeat(_one_hot(np.array([sty]), len(styles)), S, 0)], 1).astype(np.float32)


def prepare(data: list[dict], n_axes: int = 64) -> dict:
    """Settings taken from the training sentences: principal axes of v1's states, semitones per plan unit."""
    H = np.concatenate([x["state"] for x in data])
    mean = H.mean(0)
    _, s, W = np.linalg.svd(H[::3] - mean, full_matrices=False)
    scale = []
    for spk in (0, 1):
        d = [x for x in data if x["spk"] == spk]
        p = np.concatenate([x["plan"][x["valid"]].ravel() for x in d])
        y = np.concatenate([x["real"][x["valid"]].ravel() for x in d])
        scale.append(float((p * y).sum() / (p * p).sum()))
    return {"mean": mean, "axes": W[:n_axes], "spread": s[:n_axes] / np.sqrt(len(H[::3])), "scale": scale,
            "styles": sorted({x["style"] for x in data} | {"NEWS"})}


# ---- the network -------------------------------------------------------------------------------------

def make_net(n_in: int, hidden: int = 96, drop: float = 0.4):
    import torch.nn as nn

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.inp = nn.Sequential(nn.Linear(n_in, hidden), nn.GELU(), nn.Dropout(drop))
            self.rnn = nn.GRU(hidden, hidden // 2, 2, batch_first=True, bidirectional=True, dropout=drop)
            self.out = nn.Sequential(nn.Dropout(drop), nn.Linear(hidden, N_POINTS))
            nn.init.zeros_(self.out[1].weight)
            nn.init.zeros_(self.out[1].bias)

        def forward(self, x, lengths):
            h = self.inp(x)
            packed = nn.utils.rnn.pack_padded_sequence(h, lengths, batch_first=True, enforce_sorted=False)
            r, _ = nn.utils.rnn.pad_packed_sequence(self.rnn(packed)[0], batch_first=True)
            return self.out(h + r)

    return Net()


def _batch(data: list[dict], prep: dict, real: bool = True):
    import torch
    pad = torch.nn.utils.rnn.pad_sequence
    x = [torch.from_numpy(features(d, prep)) for d in data]
    plan = [torch.from_numpy(d["plan"] * prep["scale"][d["spk"]]) for d in data]
    out = [pad(x, True), torch.tensor([len(v) for v in x]), pad(plan, True)]
    if real:
        out += [pad([torch.from_numpy(d["real"]) for d in data], True), pad([torch.from_numpy(d["valid"]) for d in data], True)]
    return out


def _centre(p, valid):
    m = (p * valid[..., None]).sum((1, 2), keepdim=True) / (N_POINTS * valid.sum(1).clamp(min=1))[:, None, None]
    return p - m


def fit(data: list[dict], prep: dict, epochs: int = 10, seed: int = 0):
    import torch
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    order = np.argsort([len(d["plan"]) for d in data])
    batches = [_batch([data[i] for i in ix], prep) for ix in np.array_split(order, len(data) // 32 + 1)]
    net = make_net(batches[0][0].shape[2])
    opt = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=0.05)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=epochs * len(batches) + 1)
    net.train()
    for _ in range(epochs):
        for k in rng.permutation(len(batches)):
            x, n, plan, real, valid = batches[k]
            loss = torch.nn.functional.huber_loss(_centre(plan + net(x, n), valid)[valid], real[valid], delta=3.0)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            sched.step()
    return net.eval()


def move(nets: list, prep: dict, data: list[dict]) -> list[np.ndarray]:
    """Mean of the networks: how many semitones each point should move."""
    import torch
    out = []
    with torch.no_grad():
        for d in data:
            x, n, _ = _batch([d], prep, real=False)
            out.append(np.mean([net(x, n)[0].numpy() for net in nets], 0))
    return out


def tilt(pos: list[str], fall: dict, n_points: int) -> np.ndarray:
    """[S, n_points] semitones: a straight fall of fall[position] from each syllable's first point to its last, centred
    on the syllable (0 at positions not named)."""
    ramp = np.linspace(0.5, -0.5, n_points, dtype=np.float32)
    return np.array([fall.get(q, 0.0) for q in pos], np.float32)[:, None] * ramp[None, :]


def bend(pos: list[str], amount: dict, n_points: int) -> np.ndarray:
    """[S, n_points] semitones: amount[position] times the centred square of each point's place in the syllable (the
    curvature term of `tone.features`), so a negative amount takes a hollow out of the syllables at that position and a
    positive one puts it in (0 at positions not named)."""
    q = (np.arange(n_points) + 0.5) / n_points - 0.5
    q2 = (q ** 2 - (q ** 2).mean()).astype(np.float32)
    return np.array([amount.get(p, 0.0) for p in pos], np.float32)[:, None] * q2[None, :]


class MelodyCorrector:
    """`V1TTS.melody_source`: what to add to v1's plan, in the plan's units."""

    def __init__(self, path: str | Path, strength: float = 1.0, tone_shift: float = 0.0, height: float = 1.0,
                 shape_pos: dict | None = None, tilt_pos: dict | None = None, bend_pos: dict | None = None):
        """tone_shift 1 takes out the network's average push per tone class (v1's voice already makes that
        contrast, so adding it again overdoes the tones); 0 keeps it. strength scales the rest of the change, and
        height scales the part of it that moves whole syllables up or down (v1's voice already places those well).
        shape_pos scales the change inside each syllable by the syllable's position (`eval.tone.positions` names, such
        as {"word-initial": 0.0}); positions not named keep 1. tilt_pos adds a fall of that many semitones across each
        syllable at the named positions, first point to last (such as {"before full stop": 1.0}): the rebuild lifts the
        end of the male voice's phrase-final syllables, and a source that falls more there makes up for it. bend_pos adds
        that much curvature (`bend`) to the syllables at the named positions: v1's female last syllable before a full stop
        is more hollow than the speaker's."""
        import torch

        from ..eval.tone import LEXICON
        from .lexicon import ToneLexicon
        d = torch.load(path, map_location="cpu", weights_only=True)
        self.prep = {k: v.numpy() if hasattr(v, "numpy") else v for k, v in d["prep"].items()}
        self.nets = []
        for s in d["nets"]:
            net = make_net(d["n_in"])
            net.load_state_dict(s)
            self.nets.append(net.eval())
        self.lexicon = ToneLexicon.load(LEXICON)
        self.strength = strength
        self.tone_shift = tone_shift
        self.height = height
        self.shape_pos = dict(shape_pos or {})
        self.tilt_pos = dict(tilt_pos or {})
        self.bend_pos = dict(bend_pos or {})
        self.class_mean = {int(k): float(v) for k, v in zip(d.get("class_ids", []), d.get("class_mean", []))}
        if tone_shift and not self.class_mean:
            raise ValueError(f"{path} has no class means: run `python -m meiteilon2.tone.melody classes`")

    def parts(self, tts, ts, text: dict, feeds: dict, speaker: str, style: str) -> dict:
        """The networks' change in semitones [S, 4], in three parts that add up to it: `push`, the average change of
        the syllable's tone class; `level`, the rest of the move of the whole syllable; `shape`, the change inside it."""
        from ..eval.tone import positions
        x = v1_view(tts, ts, text, feeds)
        x.update(lab=np.asarray(self.lexicon.labels_for(ts)), pos=positions(ts), spk="FM".index(speaker), style=style)
        x["plan"] = x["plan"] - x["plan"].mean()
        x["mean_plan"] = x["mean_plan"] - x["mean_plan"].mean()
        d = move(self.nets, self.prep, [x])[0]
        push = np.array([self.class_mean.get(int(c), 0.0) for c in x["lab"]], np.float32)[:, None] * np.ones((1, d.shape[1]), np.float32)
        rest = d - push
        level = rest.mean(1, keepdims=True) * np.ones((1, d.shape[1]), np.float32)
        return {"shape": rest - level, "level": level, "push": push, "pos": x["pos"]}

    def __call__(self, tts, ts, text: dict, feeds: dict, speaker: str, style: str) -> np.ndarray:
        p = self.parts(tts, ts, text, feeds, speaker, style)
        shape = p["shape"]
        if self.shape_pos:
            shape = shape * np.array([self.shape_pos.get(q, 1.0) for q in p["pos"]], np.float32)[:, None]
        d = self.strength * (shape + self.height * p["level"]) + (1 - self.tone_shift) * p["push"]
        if self.tilt_pos:
            d = d + tilt(p["pos"], self.tilt_pos, d.shape[1])
        if self.bend_pos:
            d = d + bend(p["pos"], self.bend_pos, d.shape[1])
        return (d - d.mean()) / ST_PER_UNIT


# ---- data --------------------------------------------------------------------------------------------

def load(items: list[dict], feat_dir: Path, min_align: float = -1.5, max_st: float = 24.0) -> list[dict]:
    """One entry per sentence. Pitch is in semitones around the sentence's mean."""
    out = []
    for it in items:
        f = feat_dir / f"{it['id']}.npz"
        if not f.exists():
            continue
        z = {k: v for k, v in np.load(f).items()}
        if z["align"] < min_align:
            continue
        for s in np.unique(z["sent"]):
            m = z["sent"] == s
            valid = z["valid"][m] & (np.abs(z["real"][m]).max(1) < max_st)
            if valid.sum() < 3:
                continue
            c = lambda a: (a - a[valid].mean()).astype(np.float32)  # noqa: E731
            out.append({"id": it["id"], "spk": "FM".index(it["speaker"]), "style": it["style"], "valid": valid,
                        "real": c(z["real"][m]), "plan": c(z["plan"][m]), "mean_plan": c(z["mean_plan"][m]),
                        "draw": c(z["draw"][m]), "state": z["state"][m].astype(np.float32), "lab": z["lab"][m],
                        "tones": z["tones"][m], "dur": z["dur"][m], "pos": [POSITIONS[i] for i in z["pos"][m]]})
    return out


_WORKER: dict = {}


def _measure_init(threads: int = 1) -> None:
    from ..baselines.v1_onnx import V1TTS
    from ..eval.stt import MeiteiLonSTT
    from ..eval.tone import ToneMeter
    tts = V1TTS(threads=threads)
    for g in ("flow", "vocoder"):
        tts.sess.pop(g)
    _WORKER.update(meter=ToneMeter(MeiteiLonSTT(threads=threads)), tts=tts)


def _measure_one(job: tuple[dict, str, str]) -> str:
    from ..baselines.v1_onnx import split_sentences
    from ..eval.scorecard import asr_input, find_audio, read16
    from ..eval.tone import positions
    from ..frontend.normalize import normalize_text
    it, audio, feat = job
    out = Path(feat) / f"{it['id']}.npz"
    if out.exists():
        return "ok"
    path = find_audio(Path(audio), it["id"])
    if path is None:
        return "no audio"
    tts = _WORKER["tts"]
    m = _WORKER["meter"].measure(it["text"], asr_input(read16(path)), it["speaker"])
    if not m.get("aligned"):
        return "not aligned"
    styles = [s.upper() for s in tts.meta["styles"]]
    parts = []
    for k, (sent, _) in enumerate(split_sentences(normalize_text(it["text"]))):
        ts = tts.tok(sent)
        if not ts.n_syllables:
            continue
        text, feeds = tts.read(ts, tts._index(tts.meta["speakers"], it["speaker"]),
                               styles.index(it["style"].upper() if it["style"].upper() in styles else "NEWS"))
        v = v1_view(tts, ts, text, feeds)
        draw = tts._run("prosody", {**feeds, "noise": (np.random.default_rng(99).standard_normal(
            (1, ts.n_syllables, N_POINTS)) * PROSODY_NOISE).astype(np.float32)})["contours"].reshape(-1, N_POINTS)
        parts.append({**v, "draw": draw, "state": v["state"].astype(np.float16), "sent": np.full(ts.n_syllables, k),
                      "pos": np.array([POSITIONS.index(p) for p in positions(ts)])})
    if sum(len(p["sent"]) for p in parts) != m["n_syl"]:
        return "syllables differ"
    tmp = out.with_name(out.stem + ".part.npz")
    np.savez_compressed(tmp, real=np.array(m["contour"], np.float32), valid=np.array(m["valid"], bool), lab=np.array(m["lab"]),
                        align=m["align_score"], **{k: np.concatenate([p[k] for p in parts]) for k in parts[0]})
    tmp.replace(out)
    return "ok"


# ---- how good ----------------------------------------------------------------------------------------

_SHAPE = np.linalg.pinv(_design(N_POINTS))


def score(data: list[dict], pitch: list[np.ndarray]) -> dict:
    """Planned against real pitch over the measured syllables."""
    y = [d["real"][d["valid"]] for d in data]
    p = [q[d["valid"]] - q[d["valid"]].mean() for d, q in zip(data, pitch)]
    Y, P = np.concatenate(y), np.concatenate(p)
    fy, fp = Y @ _SHAPE.T, P @ _SHAPE.T
    r = lambda a, b: float(np.corrcoef(a, b)[0, 1])  # noqa: E731
    return {"error st": float(np.sqrt(((Y - P) ** 2).mean())), "height r": r(fy[:, 0], fp[:, 0]),
            "slope r": r(fy[:, 1], fp[:, 1]), "curve r": r(fy[:, 2], fp[:, 2]),
            "clip r": float(np.nanmean([r(a.ravel(), b.ravel()) for a, b in zip(y, p) if len(a) > 3]))}


def class_means(nets: list, prep: dict, data: list[dict]) -> dict:
    """The network's average change per tone class (syllable mean of the 4 points, sentence-centred)."""
    ch = move(nets, prep, data)
    lab = np.concatenate([x["lab"][x["valid"]] for x in data])
    c = np.concatenate([(q - q.mean())[x["valid"]].mean(1) for x, q in zip(data, ch)])
    ids = [int(k) for k in np.unique(lab)]
    return {"class_ids": ids, "class_mean": [float(c[lab == k].mean()) for k in ids]}


def report(name: str, data: list[dict], change: list[np.ndarray]) -> None:
    """The plan v1 speaks from (with its noise, in the semitones its voice makes of it), without and with the change."""
    print(f"\n{name}\n| voice | plan | " + " | ".join(score(data[:9], [d['plan'] for d in data[:9]])) + " |\n|---|---|" + "---|" * 5)
    for label, spk in (("both", (0, 1)), ("F", (0,)), ("M", (1,))):
        ix = [i for i, d in enumerate(data) if d["spk"] in spk]
        d = [data[i] for i in ix]
        for k, q in (("v1", [x["draw"] * ST_PER_UNIT for x in d]),
                     ("corrected", [x["draw"] * ST_PER_UNIT + change[i] for x, i in zip(d, ix)])):
            print(f"| {label} | {k} | " + " | ".join(f"{v:.3f}" for v in score(d, q).values()) + " |", flush=True)


def main() -> None:
    import torch
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("measure")
    m.add_argument("items", type=Path)
    m.add_argument("audio")
    m.add_argument("feat", type=Path)
    m.add_argument("--jobs", type=int, default=4)
    c = sub.add_parser("classes", help="store the network's average change per tone class in the model file")
    c.add_argument("items", type=Path)
    c.add_argument("feat", type=Path)
    c.add_argument("model", type=Path)
    c.add_argument("--threads", type=int, default=4)
    for name in ("cv", "train"):
        p = sub.add_parser(name)
        p.add_argument("items", type=Path)
        p.add_argument("feat", type=Path)
        p.add_argument("--epochs", type=int, default=10)
        p.add_argument("--threads", type=int, default=4)
        if name == "train":
            p.add_argument("out", type=Path)
            p.add_argument("--nets", type=int, default=5)
            p.add_argument("--test", nargs="*", default=[], help="NAME=items.json=FEAT_DIR")
    a = ap.parse_args()
    items = json.loads(a.items.read_text(encoding="utf-8"))
    if a.cmd == "measure":
        import collections
        from concurrent.futures import ProcessPoolExecutor
        a.feat.mkdir(parents=True, exist_ok=True)
        n = collections.Counter()
        with ProcessPoolExecutor(a.jobs, initializer=_measure_init) as ex:
            for r in ex.map(_measure_one, [(it, a.audio, str(a.feat)) for it in items], chunksize=4):
                n[r] += 1
                if sum(n.values()) % 100 == 0:
                    print(dict(n), flush=True)
        print("done", dict(n))
        return
    torch.set_num_threads(a.threads)
    data = load(items, a.feat)
    print(f"{len(data)} sentences, {sum(int(d['valid'].sum()) for d in data)} measured syllables", flush=True)
    if a.cmd == "classes":
        d = torch.load(a.model, map_location="cpu", weights_only=True)
        prep = {k: v.numpy() if hasattr(v, "numpy") else v for k, v in d["prep"].items()}
        nets = []
        for s in d["nets"]:
            net = make_net(d["n_in"])
            net.load_state_dict(s)
            nets.append(net.eval())
        d.update(class_means(nets, prep, data))
        torch.save(d, a.model)
        print(dict(zip(d["class_ids"], [round(v, 3) for v in d["class_mean"]])))
        return
    if a.cmd == "cv":
        ids = sorted({d["id"] for d in data})
        fold = dict(zip(ids, np.random.default_rng(0).permutation(len(ids)) % 5))
        change: list = [None] * len(data)
        for f in range(5):
            train = [d for d in data if fold[d["id"]] != f]
            ix = [i for i, d in enumerate(data) if fold[d["id"]] == f]
            prep = prepare(train)
            for i, c in zip(ix, move([fit(train, prep, a.epochs, f)], prep, [data[i] for i in ix])):
                change[i] = c
        report("5-fold, on sentences the network did not see", data, change)
        return
    prep = prepare(data)
    nets = [fit(data, prep, a.epochs, s) for s in range(a.nets)]
    a.out.parent.mkdir(parents=True, exist_ok=True)
    keep = {k: torch.from_numpy(np.asarray(v, np.float32)) if isinstance(v, np.ndarray) else v for k, v in prep.items()}
    torch.save({"prep": keep, "nets": [n.state_dict() for n in nets], "n_in": features(data[0], prep).shape[1],
                **class_means(nets, prep, data)}, a.out)
    for t in a.test:
        name, ti, tf = t.split("=")
        d = load(json.loads(Path(ti).read_text(encoding="utf-8")), Path(tf))
        report(f"{name}: {len(d)} sentences", d, move(nets, prep, d))


if __name__ == "__main__":
    main()
