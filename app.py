"""Streamlit moderation demo.  Run:  streamlit run app.py"""
import streamlit as st

from src.config import DECISION_THRESHOLD, DISTILBERT_DIR
from src.inference import DistilBertClassifier, ModelNotFoundError

st.set_page_config(page_title="Toxic Comment Moderation", page_icon="🛡️")


@st.cache_resource(show_spinner="Loading DistilBERT model...")
def load_classifier():
    return DistilBertClassifier(DISTILBERT_DIR)


def main() -> None:
    st.title("🛡️ Toxic Comment Moderation Demo")
    st.caption("DistilBERT fine-tuned on the Jigsaw Toxic Comment Classification dataset (English only).")

    try:
        classifier = load_classifier()
    except ModelNotFoundError as exc:
        st.error(f"Model not available. {exc}")
        st.info("Steps: `python -m src.download_data` → `python -m src.preprocess` → "
                "`python -m src.train_distilbert`, then restart this app.")
        return
    except Exception as exc:  # e.g. missing torch/transformers or a corrupted checkpoint
        st.error(f"Could not load the model: {exc}")
        return

    text = st.text_area("Comment to analyze", height=150, placeholder="Type or paste an English comment...")
    if st.button("Analyze", type="primary"):
        if not text.strip():
            st.warning("Please enter some text first.")
            return
        p_toxic = float(classifier.predict_proba([text])[0])
        is_toxic = p_toxic >= DECISION_THRESHOLD
        confidence = p_toxic if is_toxic else 1.0 - p_toxic
        if is_toxic:
            st.error(f"🚫 **Toxic** — confidence {confidence:.1%}")
        else:
            st.success(f"✅ **Non-toxic** — confidence {confidence:.1%}")
        st.progress(min(max(p_toxic, 0.0), 1.0), text=f"P(toxic) = {p_toxic:.3f}")
        st.caption("Automated predictions can be wrong; use them as decision support, not as a final verdict.")


main()
