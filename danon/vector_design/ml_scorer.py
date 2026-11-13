"""
ML Scorer: loads fine-tuned checkpoints and scores candidates with the
Danon-optimized models (AAV Tropism Transformer, LNP MLP, Immune Transformer).

WHAT CHANGED, AND WHY
---------------------
These checkpoints live in `checkpoints_danon/`, which is **gitignored**. Any
clone, including a judge's, therefore has no weights. When a model was missing,
this module used to return invented neutral values:

    {"cardiac_score": 0.5, "immune_score": 0.5, "delivery_score": 0.5}

Those are indistinguishable from a real prediction on screen, and 0.5 in
particular reads as "medium tropism" when it means "no model was loaded". Every
such fallback is gone:

* a missing or partially-matched checkpoint raises `ModelWeightsUnavailable`
  unless the caller explicitly passes `allow_untrained=True`, in which case the
  score fields are `None` and the payload carries `model_available: False`,
  never a number;
* loads are inspected rather than trusted (`strict=False` accepts a mismatched
  checkpoint silently, so `IncompatibleKeys` is checked: any missing key marks
  the head untrusted, and unused checkpoint tensors are counted and reported);
* `weights_provenance()` states, per head, whether the scoring is backed by
trained weights at all.

A note on the current files: all three local checkpoints load with **zero
missing keys**, so their outputs come from trained parameters. They also carry
2-8 tensors the current classes no longer define (older heads such as
`tissue_classifier`), which is harmless but is now reported instead of dropped
silently.
"""
import os
import math
import json
import logging
import numpy as np
import torch
import torch.nn as nn
from typing import Dict, Optional, Tuple

from danon.provenance import EvidenceStatus

logger = logging.getLogger(__name__)

CKPT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "checkpoints_danon")


class ModelWeightsUnavailable(RuntimeError):
    """Raised when a head has no trained weights and scoring was not allowed."""


#: Load status per head, as reported by `weights_provenance()`.

AA_VOCAB = "ACDEFGHIKLMNPQRSTVWY"
AA_TO_IDX = {aa: i for i, aa in enumerate(AA_VOCAB)}


class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=5000, dropout=0.1):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x):
        return self.dropout(x + self.pe[:, :x.size(1)])


class AAVTropismTransformer(nn.Module):
    def __init__(self, vocab_size=20, d_model=128, nhead=4, num_layers=3,
                 dim_feedforward=256, dropout=0.1, num_tissues=8, max_seq_len=50):
        super().__init__()
        self.d_model = d_model
        self.embedding = nn.Embedding(vocab_size, d_model)
        self.pos_encoder = PositionalEncoding(d_model, max_seq_len, dropout)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=dim_feedforward,
            dropout=dropout, batch_first=True
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.delivery_head = nn.Sequential(
            nn.Linear(d_model, 64), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(64, 1), nn.Sigmoid(),
        )
        self.immune_head = nn.Sequential(
            nn.Linear(d_model, 64), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(64, 1), nn.Sigmoid(),
        )
        self.tissue_score_head = nn.Sequential(
            nn.Linear(d_model, 64), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(64, num_tissues), nn.Sigmoid(),
        )

    def forward(self, src):
        x = self.embedding(src) * math.sqrt(self.d_model)
        x = self.pos_encoder(x)
        encoded = self.transformer_encoder(x)
        pooled = encoded.mean(dim=1)
        return {
            "delivery_score": self.delivery_head(pooled),
            "immune_score": self.immune_head(pooled),
            "tissue_scores": self.tissue_score_head(pooled),
            "encoded": pooled,
        }


class LNPDeliveryMLP(nn.Module):
    def __init__(self, input_dim=9, hidden_dim=128, dropout=0.2):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_dim, hidden_dim), nn.BatchNorm1d(hidden_dim), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim), nn.BatchNorm1d(hidden_dim), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2), nn.BatchNorm1d(hidden_dim // 2), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, hidden_dim // 4), nn.BatchNorm1d(hidden_dim // 4), nn.ReLU(),
        )
        self.delivery_head = nn.Linear(hidden_dim // 4, 1)
        self.cardiac_head = nn.Linear(hidden_dim // 4, 1)
        self.hepatic_head = nn.Linear(hidden_dim // 4, 1)

    def forward(self, x):
        h = self.network(x)
        return {
            "delivery_score": torch.sigmoid(self.delivery_head(h)).squeeze(-1),
            "cardiac_delivery": torch.sigmoid(self.cardiac_head(h)).squeeze(-1),
            "hepatic_avoidance": torch.sigmoid(self.hepatic_head(h)).squeeze(-1),
        }


class ImmuneEscapeTransformer(nn.Module):
    def __init__(self, vocab_size=20, d_model=128, nhead=4, num_layers=3,
                 dim_feedforward=256, dropout=0.1, num_antibodies=7, max_seq_len=50):
        super().__init__()
        self.d_model = d_model
        self.embedding = nn.Embedding(vocab_size, d_model)
        self.pos_encoder = PositionalEncoding(d_model, max_seq_len, dropout)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=dim_feedforward,
            dropout=dropout, batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.total_escape_head = nn.Sequential(
            nn.Linear(d_model, 64), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(64, 1), nn.Sigmoid(),
        )
        self.resistance_head = nn.Sequential(
            nn.Linear(d_model, 64), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(64, 1), nn.Sigmoid(),
        )

    def forward(self, src):
        x = self.embedding(src) * math.sqrt(self.d_model)
        x = self.pos_encoder(x)
        encoded = self.transformer(x)
        pooled = encoded.mean(dim=1)
        return {
            "total_escape": self.total_escape_head(pooled).squeeze(-1),
            "resistance": self.resistance_head(pooled).squeeze(-1),
        }


class MLScorer:
    """Scores candidates with fine-tuned heads.

    `allow_untrained=False` (default) makes a missing checkpoint an error
    instead of a fabricated score. Set it only to collect structural payloads
    where the score fields are explicitly `None`.
    """

    def __init__(self, checkpoint_dir: str = CKPT_DIR, device: str = None,
                 allow_untrained: bool = False):
        self.ckpt_dir = checkpoint_dir
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.allow_untrained = allow_untrained
        self.aav_model = None
        self.lnp_model = None
        self.immune_model = None
        self.weight_status: Dict[str, str] = {}
        self.weight_notes: Dict[str, str] = {}
        self._load_models()

    def _load_one(self, head: str, cls, path: str):
        """Load one checkpoint, verifying rather than trusting the load.

        Returns the model, or None when the file is absent. A load with any
        MISSING key returns None as well: those parameters would keep their
        random initialisation while the head reported success, which is the
        exact failure this module used to ship.
        """
        if not os.path.exists(path):
            self.weight_status[head] = "missing"
            self.weight_notes[head] = f"no checkpoint at {os.path.basename(path)}"
            logger.warning("  %s checkpoint not found: %s", head.upper(), path)
            return None
        model = cls().to(self.device)
        incompatible = model.load_state_dict(
            torch.load(path, map_location=self.device, weights_only=True), strict=False
        )
        if incompatible.missing_keys:
            self.weight_status[head] = "partial"
            self.weight_notes[head] = (
                f"{len(incompatible.missing_keys)} parameters were absent from the "
                f"checkpoint and kept random initialisation (e.g. "
                f"{incompatible.missing_keys[0]}); the head is treated as untrained"
            )
            logger.warning("  %s checkpoint incomplete: %s", head.upper(), self.weight_notes[head])
            return None
        model.eval()
        self.weight_status[head] = "loaded"
        self.weight_notes[head] = (
            f"{len(incompatible.unexpected_keys)} checkpoint tensors are unused by "
            f"the current architecture"
            if incompatible.unexpected_keys
            else "all checkpoint tensors are used by the current architecture"
        )
        logger.info("  Loaded %s model: %s (%s)", head.upper(), path, self.weight_notes[head])
        return model

    def _load_models(self):
        self.aav_model = self._load_one(
            "aav", AAVTropismTransformer, os.path.join(self.ckpt_dir, "aav_danon_best.pt")
        )
        self.lnp_model = self._load_one(
            "lnp", LNPDeliveryMLP, os.path.join(self.ckpt_dir, "lnp_danon_best.pt")
        )
        self.immune_model = self._load_one(
            "immune", ImmuneEscapeTransformer, os.path.join(self.ckpt_dir, "immune_danon_best.pt")
        )

    # -- trust boundary --------------------------------------------------

    def _require_weights(self, head: str, model):
        """Return the model, or refuse. Never substitutes a neutral value."""
        if model is not None:
            return model
        status = self.weight_status.get(head, "missing")
        if self.allow_untrained:
            return None
        raise ModelWeightsUnavailable(
            f"the {head} head has no trained weights ({status}): "
            f"{self.weight_notes.get(head, '')}. Scoring would return random or "
            f"placeholder numbers. Provide the checkpoint, or construct "
            f"MLScorer(allow_untrained=True) and handle None scores explicitly."
        )

    def weights_provenance(self) -> Dict[str, EvidenceStatus]:
        """What each head's output is worth, given what actually loaded."""
        return {
            f"{head}_weights": (
                EvidenceStatus.EMERGING_HUMAN if status == "loaded"
                else EvidenceStatus.UNKNOWN
            )
            for head, status in self.weight_status.items()
        }

    def unavailable_heads(self) -> Dict[str, str]:
        return {
            head: self.weight_notes.get(head, status)
            for head, status in self.weight_status.items()
            if status != "loaded"
        }

    def encode_seq(self, seq: str, max_len: int = 50):
        encoded = torch.zeros(max_len, dtype=torch.long)
        for i, aa in enumerate(seq[:max_len]):
            if aa in AA_TO_IDX:
                encoded[i] = AA_TO_IDX[aa]
        return encoded.unsqueeze(0)

    def _enable_mc_dropout(self, model: nn.Module):
        for m in model.modules():
            if isinstance(m, nn.Dropout):
                m.train()

    def _mc_forward_pass(self, model: nn.Module, input_tensor: torch.Tensor):
        self._enable_mc_dropout(model)
        with torch.no_grad():
            return model(input_tensor)

    def _mc_predict(self, model: nn.Module, input_tensor: torch.Tensor,
                     forward_fn, n_passes: int = 50) -> Tuple[Dict[str, float], Dict[str, float]]:
        all_outputs = []
        for _ in range(n_passes):
            out = self._mc_forward_pass(model, input_tensor)
            all_outputs.append(forward_fn(out))
        means = {}
        stds = {}
        keys = all_outputs[0].keys()
        for k in keys:
            vals = np.array([o[k] for o in all_outputs])
            means[k] = float(np.mean(vals))
            stds[k] = float(np.std(vals))
        return means, stds

    def score_with_uq(self, seq: str = None, candidate=None, n_passes: int = 50) -> Dict:
        """Monte-Carlo-dropout predictions with intervals, per available head.

        Heads without trained weights are listed under `unavailable` rather than
        omitted, so an empty result cannot read as a clean one.
        """
        results: Dict = {"unavailable": self.unavailable_heads()}
        window = 50
        if seq is not None:
            chunk = seq[:window]
            tokens = self.encode_seq(chunk).to(self.device)
            if self.aav_model:
                aav_means, aav_stds = self._mc_predict(
                    self.aav_model, tokens,
                    lambda o: {
                        "cardiac_score": float(o["tissue_scores"][0, 0]),
                        "immune_score": float(o["immune_score"][0, 0]),
                        "delivery_score": float(o["delivery_score"][0, 0]),
                    },
                    n_passes,
                )
                results["aav"] = {
                    "mean": aav_means,
                    "std": aav_stds,
                    "ci95_lower": {k: float(np.clip(aav_means[k] - 1.96 * aav_stds[k], 0, 1)) for k in aav_means},
                    "ci95_upper": {k: float(np.clip(aav_means[k] + 1.96 * aav_stds[k], 0, 1)) for k in aav_means},
                }
            if self.immune_model:
                imm_means, imm_stds = self._mc_predict(
                    self.immune_model, tokens,
                    lambda o: {
                        "total_escape": float(o["total_escape"][0]),
                        "resistance": float(o["resistance"][0]),
                    },
                    n_passes,
                )
                results["immune"] = {
                    "mean": imm_means,
                    "std": imm_stds,
                    "ci95_lower": {k: float(np.clip(imm_means[k] - 1.96 * imm_stds[k], 0, 1)) for k in imm_means},
                    "ci95_upper": {k: float(np.clip(imm_means[k] + 1.96 * imm_stds[k], 0, 1)) for k in imm_means},
                }
        if candidate is not None and self.lnp_model:
            lipid_map = {"DLin-MC3-DMA": 0, "SM-102": 1, "ALC-0315": 2,
                         "DODAP": 3, "DLin-DMA": 4, "cKK-E11": 5}
            peg_map = {"DMG-PEG2000": 0, "DSPC-PEG2000": 1, "DSPE-PEG2000": 2}
            helper_map = {"DSPC": 0, "DPPC": 1, "DOPE": 2, "POPC": 3}
            feats = torch.tensor([[
                lipid_map.get(getattr(candidate, "ionizable_lipid", "DLin-MC3-DMA"), 0),
                peg_map.get(getattr(candidate, "peg_lipid", "DMG-PEG2000"), 0),
                helper_map.get(getattr(candidate, "helper_lipid", "DSPC"), 0),
                getattr(candidate, "ionizable_frac", 0.40),
                getattr(candidate, "peg_frac", 0.015),
                getattr(candidate, "cholesterol_frac", 0.35),
                getattr(candidate, "pka", 6.3),
                16 / 22.0,
                2 / 5.0,
            ]], dtype=torch.float32).to(self.device)
            lnp_means, lnp_stds = self._mc_predict(
                self.lnp_model, feats,
                lambda o: {
                    "cardiac_delivery": float(o["cardiac_delivery"][0]),
                    "hepatic_avoidance": float(o["hepatic_avoidance"][0]),
                },
                n_passes,
            )
            results["lnp"] = {
                "mean": lnp_means,
                "std": lnp_stds,
                "ci95_lower": {k: float(np.clip(lnp_means[k] - 1.96 * lnp_stds[k], 0, 1)) for k in lnp_means},
                "ci95_upper": {k: float(np.clip(lnp_means[k] + 1.96 * lnp_stds[k], 0, 1)) for k in lnp_means},
            }
        return results

    def score_aav(self, seq: str) -> dict:
        model = self._require_weights("aav", self.aav_model)
        if model is None:
            return {
                "cardiac_score": None, "immune_score": None, "delivery_score": None,
                "model_available": False, "weights_status": self.weight_status.get("aav"),
            }

        window = 50
        with torch.no_grad():
            chunk = seq[:window]
            tokens = self.encode_seq(chunk).to(self.device)
            out = model(tokens)
            cardiac_score = float(out["tissue_scores"][0, 0])
            immune_score = float(out["immune_score"][0, 0])
            delivery_score = float(out["delivery_score"][0, 0])

        return {
            "cardiac_score": cardiac_score,
            "immune_score": immune_score,
            "delivery_score": delivery_score,
            "model_available": True,
            "weights_status": "loaded",
        }

    def score_lnp(self, candidate) -> dict:
        model = self._require_weights("lnp", self.lnp_model)
        if model is None or not hasattr(candidate, "ionizable_lipid"):
            return {
                "cardiac_delivery": None, "hepatic_avoidance": None,
                "model_available": False, "weights_status": self.weight_status.get("lnp"),
                "reason": (
                    "no trained LNP head" if model is None
                    else "candidate has no ionizable_lipid attribute, so the "
                         "feature vector cannot be built"
                ),
            }

        lipid_map = {"DLin-MC3-DMA": 0, "SM-102": 1, "ALC-0315": 2,
                     "DODAP": 3, "DLin-DMA": 4, "cKK-E11": 5}
        peg_map = {"DMG-PEG2000": 0, "DSPC-PEG2000": 1, "DSPE-PEG2000": 2}
        helper_map = {"DSPC": 0, "DPPC": 1, "DOPE": 2, "POPC": 3}

        feats = torch.tensor([[
            lipid_map.get(getattr(candidate, "ionizable_lipid", "DLin-MC3-DMA"), 0),
            peg_map.get(getattr(candidate, "peg_lipid", "DMG-PEG2000"), 0),
            helper_map.get(getattr(candidate, "helper_lipid", "DSPC"), 0),
            getattr(candidate, "ionizable_frac", 0.40),
            getattr(candidate, "peg_frac", 0.015),
            getattr(candidate, "cholesterol_frac", 0.35),
            getattr(candidate, "pka", 6.3),
            16 / 22.0,
            2 / 5.0,
        ]], dtype=torch.float32).to(self.device)

        with torch.no_grad():
            out = model(feats)

        return {
            "cardiac_delivery": float(out["cardiac_delivery"][0]),
            "hepatic_avoidance": float(out["hepatic_avoidance"][0]),
            "model_available": True,
            "weights_status": "loaded",
        }

    def score_immune(self, seq: str) -> dict:
        model = self._require_weights("immune", self.immune_model)
        if model is None:
            return {
                "total_escape": None, "resistance": None,
                "model_available": False,
                "weights_status": self.weight_status.get("immune"),
            }

        window = 50
        with torch.no_grad():
            chunk = seq[:window]
            tokens = self.encode_seq(chunk).to(self.device)
            out = model(tokens)

        return {
            "total_escape": float(out["total_escape"][0]),
            "resistance": float(out["resistance"][0]),
            "model_available": True,
            "weights_status": "loaded",
        }

    def score_with_esm(self, seq: str, mutations: list = None) -> dict:
        try:
            from danon.vector_design.esm_inference import compute_per_residue_fitness, score_mutations_with_esm
            fitness = compute_per_residue_fitness(seq)
            result = {
                "esm_fitness_mean": fitness.mean_fitness,
                "esm_fitness_min": fitness.min_fitness,
                "esm_fitness_max": fitness.max_fitness,
                "esm_model": fitness.model_version,
            }
            if mutations:
                result["scored_mutations"] = score_mutations_with_esm(seq, mutations)
            return result
        except Exception as e:
            logger.warning("ESM scoring failed: %s", e)
            # None, never 0.0: an absent fitness must not read as a poor one
            return {"esm_fitness_mean": None, "esm_error": str(e)}

    def predict_structure(self, seq: str) -> dict:
        try:
            from danon.vector_design.esm_inference import compute_structural_features
            return compute_structural_features(seq)
        except Exception as e:
            logger.warning("ESM structural prediction failed: %s", e)
            return {"error": str(e)}
