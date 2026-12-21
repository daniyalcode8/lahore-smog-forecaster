
"""Secure model loading for local development and Streamlit Cloud."""

from pathlib import Path

import streamlit as st
from huggingface_hub import hf_hub_download

ROOT = Path(__file__).resolve().parent.parent
LOCAL_MODELS = ROOT / "models"

REPOSITORY_ID = "Daniyalxo/lahore-smog-forecaster-models"


def get_model_path(filename: str) -> Path:
    """
    Use the original local model when available.
    Otherwise download it from the private Hugging Face repository.
    """

    local_path = LOCAL_MODELS / filename

    # Local development: preserve and use original model files.
    if local_path.is_file():
        return local_path

    # Cloud deployment: retrieve credentials from Streamlit Secrets.
    try:
        token = st.secrets["HF_TOKEN"]
    except Exception as exc:
        raise RuntimeError(
            "Model file is not available locally and HF_TOKEN "
            "is missing from Streamlit Secrets."
        ) from exc

    try:
        downloaded_path = hf_hub_download(
            repo_id=REPOSITORY_ID,
            filename=filename,
            repo_type="model",
            token=token,
        )
        return Path(downloaded_path)

    except Exception as exc:
        raise RuntimeError(
            f"Could not download {filename} from the private "
            f"Hugging Face repository. Check repository permissions, "
            f"filename and Streamlit Secrets. Details: {exc}"
        ) from exc
