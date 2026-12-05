"""Urdu podcast emotion analyser (Task 5).

Upload a CSV of one transcribed episode with at least `start_s` and `transcript` columns
(`human_transcript` is accepted as an alias, as in the project CSVs). The app embeds each clip with the
text encoder the model was trained on, predicts an emotion per clip, and shows:
  * a table of predictions (downloadable as CSV),
  * the share of each emotion in every 5-minute bin,
  * a per-clip emotion timeline,
  * summary statistics.
The encoder and classifier are loaded once per server process (st.cache_resource).
No project data is stored in this repository: only code and trained weights.
"""
from __future__ import annotations

import io
import json
import logging
import time
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from inference import BIN_MINUTES, EmotionPredictor, validate_csv

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("app")
MODEL_DIR = Path(__file__).parent / "model"
# one fixed colour per emotion (the default palette repeats after 10 categories)
EMO_COLORS = {"neutral": "#bdbdbd", "anger": "#d62728", "happy": "#ffbf00", "sad": "#1f77b4", "fear": "#9467bd",
              "surprise": "#17becf", "disgust": "#8c564b", "contempt": "#e377c2", "sarcastic": "#555555",
              "excited": "#ff7f0e", "sympathetic": "#2ca02c", "hopeful": "#bcbd22", "happiness": "#ffbf00",
              "sadness": "#1f77b4"}

st.set_page_config(page_title="Urdu Podcast Emotion Analyser", layout="wide")


@st.cache_resource(show_spinner="Loading encoder and emotion model (first run only)...")
def get_predictor() -> EmotionPredictor:
    return EmotionPredictor(MODEL_DIR)


def main():
    st.title("Urdu Podcast Emotion Analyser")
    cfg = json.loads((MODEL_DIR / "config.json").read_text(encoding="utf-8"))
    st.caption(f"Model: {cfg['model_name']} on {cfg['encoder_hf_id']} embeddings "
               f"({len(cfg['classes'])} emotions). Test macro-F1 {cfg.get('test_macro_f1', float('nan')):.3f}, "
               f"UAR {cfg.get('test_uar', float('nan')):.3f} on held-out episodes.")
    predictor = get_predictor()                                      # load once, before the first upload
    up = st.file_uploader("Upload an episode CSV (columns: start_s, transcript)", type=["csv"])
    if up is None:
        st.info("Waiting for a CSV. Required columns: `start_s` (seconds from episode start) and `transcript` "
                "(Urdu text). Optional: `segment_id`, `speaker`, `end_s`.")
        return
    try:
        raw = pd.read_csv(io.BytesIO(up.getvalue()), encoding="utf-8-sig", dtype=str, keep_default_na=False)
    except UnicodeDecodeError:                                       # binary file or a non-UTF-8 export
        st.error("Could not read the file: it is not UTF-8 text. Save it as 'CSV UTF-8 (comma delimited)' "
                 "and upload it again.")
        return
    except Exception as e:                                           # empty or malformed CSV
        st.error(f"Could not read the file as CSV ({type(e).__name__}): {e}")
        return
    df, problems, text_col = validate_csv(raw)
    for p in problems["errors"]:
        st.error(p)
    if problems["errors"]:
        return
    for w in problems["warnings"]:
        st.warning(w)

    bar = st.progress(0.0, text="Embedding clips...")
    t0 = time.time()
    out = predictor.predict(df, progress=lambda f: bar.progress(min(f, 1.0), text=f"Processing clips... {f:.0%}"))
    secs = time.time() - t0
    bar.progress(1.0, text=f"Done: {len(out)} clips in {secs:.1f} s")
    log.info("predicted %d clips in %.1fs", len(out), secs)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Clips", len(out))
    c2.metric("Duration (min)", f"{out.start_s.max() / 60:.1f}")
    nonneutral = (out.pred_emotion != "neutral").mean()
    c3.metric("Non-neutral clips", f"{nonneutral:.0%}")
    c4.metric("Most frequent non-neutral", out.loc[out.pred_emotion != "neutral", "pred_emotion"].mode().iat[0]
              if nonneutral > 0 else "-")

    st.subheader("Predicted emotion per clip")
    st.dataframe(out, width="stretch", height=320)
    st.download_button("Download predictions (CSV)", out.to_csv(index=False).encode("utf-8-sig"),
                       file_name="emotion_predictions.csv", mime="text/csv")

    st.subheader(f"Emotion trend: share of each emotion per {BIN_MINUTES}-minute bin")
    out["bin_start_min"] = (out.start_s // (60 * BIN_MINUTES) * BIN_MINUTES).astype(int)
    shares = pd.crosstab(out.bin_start_min, out.pred_emotion, normalize="index").reindex(columns=cfg["classes"],
                                                                                         fill_value=0.0)
    show_neutral = st.checkbox("Include neutral in the trend chart", value=False)
    import altair as alt
    emos = [c for c in cfg["classes"] if show_neutral or c != "neutral"]
    long = shares[emos].reset_index().melt("bin_start_min", var_name="emotion", value_name="share")
    long["bin"] = long.bin_start_min.map(lambda m: f"{m}-{m + BIN_MINUTES} min")
    scale = alt.Scale(domain=emos, range=[EMO_COLORS.get(e, "#999999") for e in emos])
    st.altair_chart(alt.Chart(long).mark_bar().encode(
        x=alt.X("bin:N", sort=sorted(long.bin.unique(), key=lambda b: int(b.split("-")[0])), title="episode time"),
        y=alt.Y("share:Q", axis=alt.Axis(format="%"), title="share of clips in bin"),
        color=alt.Color("emotion:N", scale=scale, sort=emos),
        order=alt.Order("emotion_idx:Q"),
        tooltip=["bin", "emotion", alt.Tooltip("share:Q", format=".0%")]).transform_calculate(
        emotion_idx=f"indexof({emos}, datum.emotion)").properties(height=320), width="stretch")
    st.dataframe(shares.style.format("{:.0%}"), width="stretch")

    st.subheader("Per-clip emotion timeline")
    st.caption("One dot per clip; more opaque = higher model confidence. Hover a dot to read the clip.")
    tl = out.assign(minute=out.start_s / 60)
    try:
        import altair as alt
        chart = alt.Chart(tl).mark_circle(size=60).encode(
            x=alt.X("minute:Q", title="minutes from start"),
            y=alt.Y("pred_emotion:N", sort=cfg["classes"], title="predicted emotion"),
            color=alt.Color("pred_emotion:N", legend=None,
                            scale=alt.Scale(domain=cfg["classes"], range=[EMO_COLORS[c] for c in cfg["classes"]])),
            opacity=alt.Opacity("confidence:Q", scale=alt.Scale(domain=[0, 1]), legend=None),
            tooltip=["minute", "pred_emotion", "confidence", alt.Tooltip("transcript:N")]).properties(height=320)
        st.altair_chart(chart, width="stretch")
    except Exception:                                                # altair ships with streamlit; fallback anyway
        st.scatter_chart(tl, x="minute", y="pred_emotion")

    st.subheader("Summary")
    st.dataframe(out.pred_emotion.value_counts().rename("clips").to_frame()
                 .assign(share=lambda d: (d.clips / d.clips.sum()).map("{:.1%}".format)), width="stretch")


if __name__ == "__main__":
    main()
