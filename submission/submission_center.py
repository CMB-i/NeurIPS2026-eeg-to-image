"""Track 1 (EEG -> image) Solver: fine-tuned REVE + linear head into DINOv2-giant space.

Trained with NeuralBench (SHO-H: reve_harness + in-model resample/z-score/clamp, subject-held-out
Xu2025 split). Ships as a ZIP of three files at the root:
    submission.py         this file
    weights.pt            made by tools/export_submission.py:
                            reve (braindecode REVE state_dict, 32 ch, n_times 200),
                            head.weight (1536, 512), head.bias, bank_positions (32, 3),
                            ch_names (training channel order), preprocess (n_times, clamp, eps)
    reve_positions.json   REVE position bank, used only if the worker has no cached copy

Only braindecode + torch are imported (both in the worker stack); no neuraltrain/neuralbench.
Channels are selected BY NAME from meta["ch_names"], after stripping decorations the way the
organisers' REVE solver does ("EEG Cz-REF" -> "Cz"); extra input channels are ignored, a missing
training channel or two inputs normalising to the same name is an error (no mapping is invented).

CENTERING VARIANT (not shipped; ANALYSIS-CENTER-2). CENTER_MODE picks a test-time step applied to
the (B, 1536) embeddings inside predict():
    "none"        embeddings unchanged (identical to submission.py)
    "batch"       subtract the batch mean, then L2-normalise each row
    "running0.9"  causal: subtract an exponential moving average (decay 0.9) of the means of the
                  PREVIOUS predict() batches, then L2-normalise; the first batch is only normalised.
                  The EMA starts at the first batch's mean. State lives on the model returned by
                  load_model and is reset there.
Both centering modes assume each batch holds consecutive trials of one subject/recording; on
batches that mix subjects they lose most of the gain (results/center1, results/center2).
"""

import os
import warnings

import torch
import torch.nn.functional as F

try:
    from benchmark_utils.base_solver import CompetSolver
except ImportError:  # local testing outside benchopt
    CompetSolver = object

CENTER_MODE = "none"  # one of CENTER_MODES; constant on purpose (no environment lookup)
CENTER_MODES = ("none", "batch", "running0.9")
_EMA_DECAY = 0.9
_NORM_EPS = 1e-12


def _normalise_name(name):
    """Strip decorations the way the organisers' REVE solver does (reve_probe.py:65):
    "EEG Cz-REF" -> "Cz". Matching is exact (case-sensitive) after this."""
    return str(name).removeprefix("EEG ").split("-", 1)[0]


def _match_channels(meta_names, train_names):
    """Index into the input channels for each training channel, by normalised name."""
    if not meta_names:
        raise ValueError(
            "meta['ch_names'] is empty: this model selects its 32 training channels by name"
        )
    raw = [str(n) for n in meta_names]
    names = [_normalise_name(n) for n in raw]
    index = {}
    for i, n in enumerate(names):
        if n in index:
            raise ValueError(
                f"input channels {raw[index[n]]!r} and {raw[i]!r} both normalise to {n!r}; "
                "cannot select channels unambiguously"
            )
        index[n] = i
    missing = [c for c in train_names if c not in index]
    if missing:
        raise ValueError(
            f"input lacks {len(missing)} training channel(s) {missing}; "
            f"input has {raw} (normalised {names})"
        )
    return [index[c] for c in train_names]


class HarnessReve(torch.nn.Module):
    def __init__(self, weights, meta):
        super().__init__()
        from braindecode.models import REVE

        pre = weights["preprocess"]
        self.train_names = list(weights["ch_names"])
        self.n_times = int(pre["n_times"])
        self.clamp = float(pre["clamp"])
        self.eps = float(pre["eps"])

        kw = dict(n_chans=len(self.train_names), n_times=self.n_times, n_outputs=2)
        try:
            self.reve = REVE(**kw)
        except RuntimeError:
            # REVE() loads its position bank (cached by the worker image). If absent and
            # offline, fall back to the copy shipped in the submission folder.
            os.environ["REVE_POSITIONS_PATH"] = str(meta["submission_dir"])
            self.reve = REVE(**kw)
        self.reve.load_state_dict(weights["reve"], strict=True)
        self.register_buffer("bank_positions", weights["bank_positions"].float())
        self.head = torch.nn.Linear(weights["head.weight"].shape[1], weights["head.weight"].shape[0])
        self.head.load_state_dict({"weight": weights["head.weight"], "bias": weights["head.bias"]})

        idx = _match_channels(meta.get("ch_names"), self.train_names)
        self.register_buffer("channel_index", torch.tensor(idx, dtype=torch.long))

        sfreq, n_times = float(meta["sfreq"]), int(meta["n_times"])
        if abs(n_times / sfreq - 1.0) > 0.05:
            msg = (f"[REVE-SHO-H] WARNING: input window is {n_times / sfreq:.3f} s "
                   f"({n_times} samples @ {sfreq} Hz); trained on 1.0 s windows")
            print(msg, flush=True)
            warnings.warn(msg)

        if CENTER_MODE not in CENTER_MODES:
            raise ValueError(f"CENTER_MODE {CENTER_MODE!r} not in {CENTER_MODES}")
        self.center_mode = CENTER_MODE
        self.reset_center_state()

    def preprocess(self, X):
        X = X.to(torch.float32)[:, self.channel_index]
        if X.shape[-1] != self.n_times:
            X = F.interpolate(X, size=self.n_times, mode="linear", align_corners=False)
        mean = X.mean(-1, keepdim=True)
        std = X.std(-1, keepdim=True, unbiased=False).clamp_min(self.eps)
        return ((X - mean) / std).clamp(-self.clamp, self.clamp)

    def reset_center_state(self):
        self._running_mean = None  # float64 (1536,) EMA of previous batch means

    def _embed(self, X):
        X = self.preprocess(X)
        pos = self.bank_positions.to(X).expand(X.shape[0], -1, -1)
        tokens = self.reve(X, pos=pos, return_output=True)[-1]  # (B, 32 tokens, 512)
        return self.head(tokens.mean(dim=1))                    # (B, 1536)

    @staticmethod
    def _l2n(x):
        return x / (x.norm(dim=1, keepdim=True) + _NORM_EPS)

    def _center(self, emb):
        emb = emb.to(torch.float32)
        if self.center_mode == "none":
            return emb
        if self.center_mode == "batch":
            if emb.shape[0] < 2:  # a lone row would centre to zero
                return emb
            return self._l2n(emb - emb.double().mean(dim=0).float())
        # running0.9
        batch_mean = emb.double().mean(dim=0)
        if self._running_mean is None:
            out = emb
            self._running_mean = batch_mean
        else:
            out = (emb.double() - self._running_mean).float()
            self._running_mean = _EMA_DECAY * self._running_mean + (1 - _EMA_DECAY) * batch_mean
        return self._l2n(out)

    @torch.inference_mode()
    def predict(self, X):
        self.eval()
        return self._center(self._embed(X)).to(torch.float32)


class Solver(CompetSolver):
    name = "REVE-SHO-H"
    requirements = []

    def load_model(self, meta):
        weights = torch.load(
            meta["submission_dir"] / "weights.pt", map_location="cpu", weights_only=True
        )
        n_out = weights["head.weight"].shape[0]
        if "n_outputs" in meta and int(meta["n_outputs"]) != n_out:
            raise ValueError(f"meta n_outputs {meta['n_outputs']} != head width {n_out}")
        model = HarnessReve(weights, meta)
        model.reset_center_state()  # fresh running state for every load_model call
        return model.to(meta["device"]).eval()
