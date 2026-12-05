"""Input validation + model loading + prediction for the Streamlit app (CPU-friendly, no project data)."""
from __future__ import annotations

import json
import logging
import math
from pathlib import Path

import numpy as np
import pandas as pd
import torch

log = logging.getLogger(__name__)
BIN_MINUTES = 5
TEXT_ALIASES = ["transcript", "human_transcript"]


def validate_csv(raw: pd.DataFrame) -> tuple[pd.DataFrame, dict, str | None]:
    """Return (clean frame, {'errors': [...], 'warnings': [...]}, text column used)."""
    errors, warnings = [], []
    raw = raw.rename(columns=lambda c: str(c).strip())
    if raw.empty:
        return raw, {"errors": ["The CSV has no rows."], "warnings": []}, None
    text_col = next((c for c in TEXT_ALIASES if c in raw.columns), None)
    missing = [c for c, ok in [("start_s", "start_s" in raw.columns), ("transcript", text_col is not None)] if not ok]
    if missing:
        return raw, {"errors": [f"Missing required column(s): {', '.join(missing)}. "
                                f"Found columns: {', '.join(map(str, raw.columns)) or '(none)'}."], "warnings": []}, None
    if text_col != "transcript":
        warnings.append(f"No `transcript` column; using `{text_col}` as the clip text.")
    df = raw.copy()
    df["start_s"] = pd.to_numeric(df.start_s.astype(str).str.strip(), errors="coerce")
    df["transcript"] = df[text_col].astype(str).str.strip()
    bad_time = df.start_s.isna() | (df.start_s < 0)
    empty_txt = df.transcript.str.len() == 0
    if bad_time.any():
        warnings.append(f"{int(bad_time.sum())} row(s) have a missing, non-numeric or negative `start_s` and were skipped.")
    if empty_txt.any():
        warnings.append(f"{int(empty_txt.sum())} row(s) have an empty transcript and were skipped.")
    df = df[~bad_time & ~empty_txt].copy()
    if df.empty:
        errors.append("No valid rows remain after removing rows with invalid `start_s` or empty `transcript`.")
        return df, {"errors": errors, "warnings": warnings}, text_col
    if "segment_id" in df.columns:
        df["segment_id"] = pd.to_numeric(df.segment_id, errors="coerce")
    if "segment_id" not in df.columns or df.segment_id.isna().any() or df.segment_id.duplicated().any():
        df = df.sort_values("start_s", kind="stable")
        df["segment_id"] = np.arange(1, len(df) + 1)               # order clips by time
    df = df.sort_values("segment_id").reset_index(drop=True)
    if "speaker" not in df.columns:
        df["speaker"] = ""
    if len(df) > 2000:
        warnings.append(f"{len(df)} clips: this will take a while on CPU.")
    return df, {"errors": errors, "warnings": warnings}, text_col


class EmotionPredictor:
    def __init__(self, model_dir: Path):
        from transformers import AutoModel, AutoTokenizer
        from models import MLP, ContextAttentionClassifier          # generated copy of src/models (export script)
        self.cfg = json.loads((Path(model_dir) / "config.json").read_text(encoding="utf-8"))
        torch.set_num_threads(max(1, torch.get_num_threads()))
        self.tok = AutoTokenizer.from_pretrained(self.cfg["encoder_hf_id"])
        self.enc = self._load_encoder(self.cfg["encoder_hf_id"])
        c = self.cfg
        if c["model_type"] == "mlp":
            self.clf = MLP(c["d_in"], len(c["classes"]))
        else:
            self.clf = ContextAttentionClassifier(c["d_in"], len(c["classes"]), k=c["k"], use_pos=c["use_pos"],
                                                  use_speaker=c["use_speaker"])
        self.clf.load_state_dict(torch.load(Path(model_dir) / "classifier.pt", map_location="cpu"))
        self.clf.eval()
        log.info("loaded %s + %s", c["encoder_hf_id"], c["model_type"])

    @staticmethod
    def _load_encoder(hf_id: str):
        """Load the encoder with its 250k-token word table kept in float16 (about 385 MB less memory, so the app
        fits the free hosting limit). Everything else runs in float32. Checked on a 150-clip test episode:
        identical predictions and confidences, minimum embedding cosine 1.000000 against the float32 model."""
        from transformers import AutoModel
        enc = AutoModel.from_pretrained(hf_id, dtype=torch.float16).eval()   # load small: never a float32 copy
        we = enc.embeddings.word_embeddings
        table = we.weight.data
        we.weight.data = torch.empty(0, dtype=torch.float16)                # set aside while casting the rest
        enc.float()
        we.weight.data = table
        we.register_forward_hook(lambda module, inputs, output: output.float())
        return enc

    @torch.inference_mode()
    def embed(self, texts: list[str], progress=None, batch: int = 16) -> np.ndarray:
        c = self.cfg; order = np.argsort([len(t) for t in texts]); out = np.zeros((len(texts), c["d_in"]), np.float32)
        nb = math.ceil(len(texts) / batch)
        for b in range(nb):
            idx = order[b * batch:(b + 1) * batch]
            enc = self.tok([c.get("prefix", "") + texts[i] for i in idx], padding=True, truncation=True,
                           max_length=c["max_len"], return_tensors="pt")
            h = self.enc(**enc).last_hidden_state
            if c["pooling"] == "cls":
                v = h[:, 0]
            else:
                m = enc["attention_mask"].unsqueeze(-1).float()
                v = (h * m).sum(1) / m.sum(1).clamp(min=1)
            out[idx] = v.numpy()
            if progress:
                progress((b + 1) / nb * 0.95)
        return out

    @torch.inference_mode()
    def predict(self, df: pd.DataFrame, progress=None) -> pd.DataFrame:
        X = torch.from_numpy(self.embed(df.transcript.tolist(), progress))
        if self.cfg["model_type"] == "mlp":
            logits = self.clf(X)
        else:
            from models import gather_windows, neighbour_index
            keys = pd.DataFrame({"episode_id": "upload", "segment_id": df.segment_id.astype(int)})
            nbr = neighbour_index(keys, self.cfg["k"])
            logits = self.clf(*gather_windows(X, nbr, np.arange(len(df)), df.speaker.astype(str).to_numpy()))
        p = torch.softmax(logits, 1).numpy()
        classes = np.array(self.cfg["classes"])
        out = pd.DataFrame({"segment_id": df.segment_id, "start_s": df.start_s,
                            "start_min": (df.start_s / 60).round(2), "pred_emotion": classes[p.argmax(1)],
                            "confidence": p.max(1).round(3), "transcript": df.transcript})
        if progress:
            progress(1.0)
        return out
