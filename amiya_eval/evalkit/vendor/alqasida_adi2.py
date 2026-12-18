"""ADI2 scoring logic vendored from AL-QASIDA.

Source: https://github.com/JHU-CLSP/al-qasida  (Robinson et al., 2025)
Files: eval/evaluator.py (BaseEvaluator.adi2_eval, run_aldi, run_nadi, run_lid,
       get_macro_prob, process_lid_label, clean_text) and humevals/adi2.py.

What changed compared with the original:
  * The original class also loads an LLM inside __init__ and downloads files at
    import time, so it cannot be imported for scoring only. This version keeps
    only the scoring part and loads the three scoring models lazily.
  * Hugging Face models are put in eval mode and run under torch.no_grad()
    (this does not change the numbers).
  * No HF token is needed (the ALDi, NADI and fastText models are public).
The formulas themselves are unchanged:
  ADI2 = NADI probability of the target country * ALDi dialectness,
  and the score is 0 when fastText does not identify the text as Arabic.
"""

from typing import Dict, Optional

from evalkit.vendor.alqasida_maps import (
    COUNTRY2DIALECT,
    COUNTRY2MACRO_DIALECT,
    DIALECT2COUNTRY,
    DIALECTS,
    MICROLANGUAGE_MAP,
)

ALDI_MODEL_ID = "AMR-KELEG/Sentence-ALDi"
NADI_MODEL_ID = "AMR-KELEG/NADI2024-baseline"
LID_REPO_ID = "facebook/fasttext-language-identification"
LID_FILENAME = "model.bin"


def clean_text(text: str) -> str:
    """Same cleaning as AL-QASIDA: newlines become spaces (fastText needs one line)."""
    return text.replace("\n", " ")


class ADI2Scorer:
    """Computes ADI2 for one text at a time, for one target country code (e.g. "egy")."""

    def __init__(self, target_country: str = "egy", target_lang: str = "ara") -> None:
        self.target_country = target_country
        self.target_lang = target_lang
        self._aldi_model = None
        self._aldi_tokenizer = None
        self._nadi_model = None
        self._nadi_tokenizer = None
        self._lid_model = None

    # ------------------------------------------------------------------ loading
    def _load_models(self) -> None:
        """Load ALDi, NADI and fastText once, on first use."""
        if self._lid_model is not None:
            return
        import fasttext
        from huggingface_hub import hf_hub_download
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        print("Loading ALDi, NADI and fastText scoring models...", flush=True)
        self._aldi_tokenizer = AutoTokenizer.from_pretrained(ALDI_MODEL_ID)
        self._aldi_model = AutoModelForSequenceClassification.from_pretrained(ALDI_MODEL_ID).eval()
        self._nadi_tokenizer = AutoTokenizer.from_pretrained(NADI_MODEL_ID)
        self._nadi_model = AutoModelForSequenceClassification.from_pretrained(NADI_MODEL_ID).eval()
        lid_path = hf_hub_download(repo_id=LID_REPO_ID, filename=LID_FILENAME)
        self._lid_model = fasttext.load_model(lid_path)

    # ---------------------------------------------------------- component scores
    def run_lid(self, text: str) -> int:
        """1 if fastText labels the text as an Arabic variety (or English for target_lang="eng")."""
        self._load_models()
        label = self._process_lid_label(self._lid_model.predict(text))
        if label in MICROLANGUAGE_MAP[self.target_lang]:
            return 1
        return 0

    def run_aldi(self, text: str) -> float:
        """ALDi dialectness in [0, 1] (regression output, clipped)."""
        import torch

        self._load_models()
        inputs = self._aldi_tokenizer(text, return_tensors="pt")
        with torch.no_grad():
            logits = self._aldi_model(**inputs).logits
        return min(max(0, logits[0][0].item()), 1)

    def run_nadi(self, text: str) -> Dict[str, float]:
        """NADI probability of the target country, and of its macro-dialect group."""
        import torch

        self._load_models()
        inputs = self._nadi_tokenizer(text, return_tensors="pt")
        with torch.no_grad():
            logits = self._nadi_model(**inputs).logits
        probabilities = torch.softmax(logits, dim=1).flatten().tolist()
        country_index = DIALECTS.index(COUNTRY2DIALECT[self.target_country])
        return {
            "prob": probabilities[country_index],
            "macro_prob": self._get_macro_prob(probabilities, self.target_country),
        }

    # -------------------------------------------------------------------- ADI2
    def score_text(self, text: str) -> Dict[str, float]:
        """Return prob, dialectness, score (= ADI2), macro_score and lid for one output.

        Mirrors BaseEvaluator.adi2_eval: empty text or text not identified as
        Arabic gets all zeros.
        """
        zero_scores = {"prob": 0.0, "dialectness": 0.0, "score": 0.0, "macro_score": 0.0, "lid": 0}
        clean_output = clean_text(text)
        if not clean_output.strip():
            return zero_scores
        if not self.run_lid(clean_output):
            return zero_scores
        nadi_result = self.run_nadi(clean_output)
        dialectness = self.run_aldi(clean_output)
        return {
            "prob": nadi_result["prob"],
            "dialectness": dialectness,
            "score": nadi_result["prob"] * dialectness,
            "macro_score": nadi_result["macro_prob"] * dialectness,
            "lid": 1,
        }

    # --------------------------------------------------------------- internals
    @staticmethod
    def _get_macro_prob(probabilities, country: str) -> float:
        """Sum of NADI probabilities of all countries in the same macro-dialect group."""
        return sum(
            probabilities[index]
            for index in range(len(DIALECTS))
            if COUNTRY2MACRO_DIALECT[DIALECT2COUNTRY[DIALECTS[index]]] == COUNTRY2MACRO_DIALECT[country]
        )

    @staticmethod
    def _process_lid_label(model_output) -> str:
        """Turn fastText's '__label__arz_Arab' into 'arz' (same assertions as the original)."""
        label = model_output[0][0]
        assert len(label) == 9 + 3 + 5
        assert label[0] == label[1] == label[7] == label[8] == label[-5] == "_"
        return label[9:-5]


def adi2_applies(task_target: str) -> Optional[str]:
    """Return the country code ADI2 is computed for, or None when it does not apply.

    AL-QASIDA gives 0 for outputs whose target is English or MSA; we report
    those as "not applicable" instead of a misleading zero.
    """
    if task_target in ("eng", "msa"):
        return None
    return task_target
