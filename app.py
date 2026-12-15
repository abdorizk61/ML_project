"""Standalone Streamlit app and inference module for the ML Project."""
from __future__ import annotations

from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
import re
from typing import Any, Union

import cv2
import joblib
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, ImageOps, UnidentifiedImageError
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.stem.isri import ISRIStemmer
from skimage.feature import hog

# =============================================================================
# Paths & Configuration
# =============================================================================

ROOT = Path(__file__).resolve().parent
MODELS = ROOT / "models"

PROJECT_ROOT: Path = ROOT
DATASET_DIR: Path = PROJECT_ROOT / "data" / "archive (1)" / "flowers"
PART_B_MODELS_DIR: Path = MODELS
PROCESSED_SPLITS_PATH: Path = PART_B_MODELS_DIR / "flowers_pca_splits.npz"

FLOWER_CLASSES: list[str] = ["daisy", "dandelion", "rose", "sunflower", "tulip"]
IMAGE_EXTENSIONS: set[str] = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

IMG_SIZE = 128
PIXEL_SIZE = 32

FEATURE_CONFIG: dict[str, Any] = {
    "img_size": IMG_SIZE,
    "hsv_bins": [8, 8, 8],
    "hsv_ranges": [0, 180, 0, 256, 0, 256],
    "hog_orientations": 9,
    "hog_pixels_per_cell": (16, 16),
    "hog_cells_per_block": (2, 2),
    "hog_block_norm": "L2-Hys",
    "pixel_size": (PIXEL_SIZE, PIXEL_SIZE),
    "color_dim": 512,
    "hog_dim": 1764,
    "pixel_dim": 3072,
    "total_features": 5348,
    "pca_components": 150,
    "color_order": "BGR",
}

SUPERVISED_MODELS = ("Logistic Regression", "KNN Classifier")
CLUSTERING_MODEL = "K-Means Clustering"


# =============================================================================
# Part A: NumPy Linear Regression inference
# =============================================================================


# =============================================================================
# Part A: Numerical Model Loading & Prediction
# =============================================================================


@st.cache_resource(show_spinner=False)
def load_part_a():
    available = {}
    artifact_names = {
        # The current validation-selected model is a self-contained Pipeline:
        # it owns the fitted preprocessor as well as the KNN estimator.
        "Best Validation Pipeline": "car_price_best_pipeline.joblib",
        "Linear Regression": "linear_regression_model.joblib",
        "KNN Regression": "knn_regression_model.joblib",
        "Stacking Ensemble": "numerical_ensemble_model.joblib",
        "NumPy Linear Regression": "numpy_linear_regression_inference.joblib",
    }
    for name, filename in artifact_names.items():
        path = MODELS / filename
        if path.is_file():
            available[name] = joblib.load(path)
    pre_path = MODELS / "numerical_preprocessor.joblib"
    preprocessor = joblib.load(pre_path) if pre_path.is_file() else None
    return available, preprocessor


def car_prediction(model_name, brand, age, km, fuel, seller, transmission, owner):
    models, preprocessor = load_part_a()
    model = models[model_name]
    row = pd.DataFrame([{
        "name": f"{brand} vehicle", "year": 2020 - int(age), "car_age": int(age),
        "km_driven": int(km), "fuel": fuel, "seller_type": seller,
        "transmission": transmission, "owner": owner, "brand": brand,
    }])
    if model_name in {"Best Validation Pipeline", "Stacking Ensemble"}:
        values = model.predict(row)
    elif model_name == "NumPy Linear Regression" and isinstance(model, dict):
        transformed = preprocessor.transform(row)
        values = np.asarray(transformed) @ model["coef"] + model["intercept"]
        values = np.expm1(values)
    else:
        if preprocessor is None:
            raise RuntimeError
        values = model.predict(preprocessor.transform(row))
        if model_name == "NumPy Linear Regression":
            values = np.expm1(values)
    return float(np.asarray(values).reshape(-1)[0])


# =============================================================================
# Part B: Image Preprocessing, Feature Extraction & Prediction
# =============================================================================


def get_project_root() -> Path:
    """Return the repository root resolved from this module's file path."""
    return PROJECT_ROOT


def find_flowers_dataset(project_root: Path | None = None) -> Path:
    """Locate and validate ``data/archive (1)/flowers/`` inside the repository."""
    root = (project_root or PROJECT_ROOT).resolve()
    dataset_path = root / "data" / "archive (1)" / "flowers"
    if not dataset_path.is_dir():
        raise FileNotFoundError(
            f"Flowers dataset directory not found at expected project path: {dataset_path}"
        )

    missing_classes = [
        cls for cls in FLOWER_CLASSES if not (dataset_path / cls).is_dir()
    ]
    if missing_classes:
        raise FileNotFoundError(
            f"Flowers dataset at '{dataset_path}' is missing expected class folders: {missing_classes}"
        )

    for cls in FLOWER_CLASSES:
        has_img = any(
            f.is_file() and f.suffix.lower() in IMAGE_EXTENSIONS
            for f in (dataset_path / cls).iterdir()
        )
        if not has_img:
            raise FileNotFoundError(
                f"Class folder '{dataset_path / cls}' contains no supported image files."
            )

    return dataset_path


def load_image_bgr(source: Union[str, Path, bytes, BytesIO, Image.Image]) -> np.ndarray:
    """Load an image from a path, raw bytes, BytesIO, or PIL Image into BGR uint8."""
    if isinstance(source, (str, Path)):
        img = cv2.imread(str(source), cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError(f"Unable to read image from path: {source}")
        return img

    if isinstance(source, BytesIO):
        raw = source.getvalue()
    elif isinstance(source, (bytes, bytearray)):
        raw = bytes(source)
    elif isinstance(source, Image.Image):
        rgb = ImageOps.exif_transpose(source).convert("RGB")
        return cv2.cvtColor(np.asarray(rgb, dtype=np.uint8), cv2.COLOR_RGB2BGR)
    else:
        raise TypeError(f"Unsupported image source type: {type(source).__name__}")

    if not raw:
        raise ValueError("Uploaded image data is empty.")

    arr = np.frombuffer(raw, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        with Image.open(BytesIO(raw)) as pil_img:
            rgb = ImageOps.exif_transpose(pil_img).convert("RGB")
            img = cv2.cvtColor(np.asarray(rgb, dtype=np.uint8), cv2.COLOR_RGB2BGR)
    return img


def extract_features_bgr(img_bgr: np.ndarray) -> np.ndarray:
    """Extract the 5,348-dim feature vector (HSV histogram + HOG + 32x32 pixels) from a BGR image."""
    if (
        img_bgr is None
        or not isinstance(img_bgr, np.ndarray)
        or img_bgr.ndim != 3
        or img_bgr.shape[2] != 3
    ):
        raise ValueError("Expected a 3-channel BGR image as a numpy.ndarray.")

    resized = cv2.resize(img_bgr, (IMG_SIZE, IMG_SIZE))

    # 1. HSV 8x8x8 normalized color histogram (512 features)
    hsv_img = cv2.cvtColor(resized, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv_img], [0, 1, 2], None, [8, 8, 8], [0, 180, 0, 256, 0, 256])
    cv2.normalize(hist, hist)
    color_feat = hist.flatten()

    # 2. HOG features on normalized grayscale 128x128 (1,764 features)
    gray_img = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
    gray_norm = gray_img.astype("float32") / 255.0
    hog_feat = hog(
        gray_norm,
        orientations=9,
        pixels_per_cell=(16, 16),
        cells_per_block=(2, 2),
        block_norm="L2-Hys",
        visualize=False,
    )

    # 3. Flattened 32x32 normalized BGR pixel features (3,072 features)
    small_img = cv2.resize(resized, (PIXEL_SIZE, PIXEL_SIZE)).astype("float32") / 255.0
    pixel_feat = small_img.flatten()

    return np.hstack([color_feat, hog_feat, pixel_feat]).astype(np.float32)


get_features = extract_features_bgr


def transform_features(
    features: np.ndarray,
    scaler: Any,
    pca: Any | None = None,
) -> np.ndarray:
    """Apply fitted StandardScaler and optional PCA to extracted feature vector(s)."""
    arr = np.asarray(features, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    scaled = scaler.transform(arr)
    if pca is not None:
        return pca.transform(scaled)
    return scaled


@dataclass
class PartBArtifacts:
    """Container for loaded Part B preprocessing objects, models, and metrics."""

    scaler: Any | None
    pca: Any | None
    lr_model: Any | None
    knn_model: Any | None
    kmeans_model: Any | None
    kmeans_mapping: dict[str, Any] | None
    eval_summary: dict[str, Any] | None
    classes: list[str]
    models_dir: Path


def get_part_b_models_dir() -> Path:
    """Return the Part B models directory resolved relative to this file."""
    return PART_B_MODELS_DIR


def load_part_b_artifacts(models_dir: Path | None = None) -> PartBArtifacts:
    """Load available Part B preprocessing objects, models, and evaluation summary."""
    mdir = (models_dir or PART_B_MODELS_DIR).resolve()

    def _safe_load(filename: str) -> Any | None:
        p = mdir / filename
        return joblib.load(p) if p.is_file() else None

    scaler = _safe_load("image_scaler.joblib")
    pca = _safe_load("image_pca.joblib")
    lr_model = _safe_load("image_lr_sklearn.joblib")
    # LogisticRegression artifacts saved with scikit-learn 1.8 may not carry
    # the legacy ``multi_class`` field expected by 1.7's predict_proba method.
    if lr_model is not None and not hasattr(lr_model, "multi_class"):
        lr_model.multi_class = "auto"
    knn_model = _safe_load("image_knn_model.joblib")
    kmeans_model = _safe_load("image_kmeans_model.joblib")
    kmeans_mapping = _safe_load("image_kmeans_mapping.joblib")
    eval_summary = _safe_load("part_b_evaluation_summary.joblib")

    classes = list(FLOWER_CLASSES)
    if eval_summary and "classes" in eval_summary:
        classes = list(eval_summary["classes"])
    elif kmeans_mapping and "classes" in kmeans_mapping:
        classes = list(kmeans_mapping["classes"])

    return PartBArtifacts(
        scaler=scaler,
        pca=pca,
        lr_model=lr_model,
        knn_model=knn_model,
        kmeans_model=kmeans_model,
        kmeans_mapping=kmeans_mapping,
        eval_summary=eval_summary,
        classes=classes,
        models_dir=mdir,
    )


def get_available_models(artifacts: PartBArtifacts) -> dict[str, bool]:
    """Return availability flags for each Part B model."""
    has_prep = artifacts.scaler is not None and artifacts.pca is not None
    return {
        "Logistic Regression": has_prep and artifacts.lr_model is not None,
        "KNN Classifier": has_prep and artifacts.knn_model is not None,
        "K-Means Clustering": has_prep and artifacts.kmeans_model is not None,
    }


def _predict_supervised_image(
    model: Any,
    model_name: str,
    pca_features: np.ndarray,
    raw_features: np.ndarray,
    classes: list[str],
) -> dict[str, Any]:
    """Run supervised classification on PCA-transformed image features."""
    pred_idx = int(model.predict(pca_features)[0])
    probs = model.predict_proba(pca_features)[0] if hasattr(model, "predict_proba") else None
    return {
        "model_name": model_name,
        "is_clustering": False,
        "predicted_index": pred_idx,
        "predicted_class": classes[pred_idx],
        "probabilities": (
            {cls: float(p) for cls, p in zip(classes, probs)}
            if probs is not None
            else None
        ),
        "feature_dim": int(raw_features.shape[0]),
        "pca_dim": int(pca_features.shape[1]),
    }


def predict_image(
    source: Any,
    model_name: str,
    artifacts: PartBArtifacts,
) -> dict[str, Any]:
    """Run end-to-end Part B inference on an image path, bytes, BytesIO, or PIL Image."""
    if artifacts.scaler is None or artifacts.pca is None:
        raise RuntimeError(
            "Required preprocessing artifacts (image_scaler.joblib / image_pca.joblib) are missing."
        )

    img_bgr = load_image_bgr(source)
    raw_features = extract_features_bgr(img_bgr)
    if raw_features.shape != (FEATURE_CONFIG["total_features"],):
        raise ValueError(
            f"Unexpected feature shape {raw_features.shape}; expected ({FEATURE_CONFIG['total_features']},)."
        )

    pca_features = transform_features(raw_features, artifacts.scaler, artifacts.pca)

    if model_name == "Logistic Regression":
        if artifacts.lr_model is None:
            raise RuntimeError("Logistic Regression model artifact is missing.")
        return _predict_supervised_image(
            artifacts.lr_model, model_name, pca_features, raw_features, artifacts.classes
        )

    if model_name == "KNN Classifier":
        if artifacts.knn_model is None:
            raise RuntimeError("KNN Classifier model artifact is missing.")
        return _predict_supervised_image(
            artifacts.knn_model, model_name, pca_features, raw_features, artifacts.classes
        )

    if model_name == "K-Means Clustering":
        if artifacts.kmeans_model is None:
            raise RuntimeError("K-Means Clustering model artifact is missing.")
        cluster_id = int(artifacts.kmeans_model.predict(pca_features)[0])
        distances = artifacts.kmeans_model.transform(pca_features)[0]
        mapped_name = None
        if artifacts.kmeans_mapping and "cluster_to_class_name" in artifacts.kmeans_mapping:
            mapped_name = artifacts.kmeans_mapping["cluster_to_class_name"].get(cluster_id)
        return {
            "model_name": model_name,
            "is_clustering": True,
            "cluster_id": cluster_id,
            "cluster_distances": {f"Cluster {i}": float(d) for i, d in enumerate(distances)},
            "mapped_class": mapped_name,
            "probabilities": None,
            "feature_dim": int(raw_features.shape[0]),
            "pca_dim": int(pca_features.shape[1]),
        }

    raise ValueError(f"Unsupported Part B model: {model_name}")


@st.cache_resource(show_spinner=False)
def load_part_b():
    return load_part_b_artifacts(MODELS)


# =============================================================================
# Part C: Text Preprocessing & Model Loading
# =============================================================================


@st.cache_resource(show_spinner=False)
def load_text(language, model_name):
    if language == "English":
        model_files = {
            "Logistic Regression": "text_logistic_model.joblib",
            "Linear SVM": "text_svm_model.joblib",
        }
        vectorizer_name = "tfidf_vectorizer.joblib"
    else:
        model_files = {
            "Logistic Regression": "arabic_logistic_model.joblib",
            "Linear SVM": "arabic_svm_model.joblib",
        }
        vectorizer_name = "arabic_tfidf_vectorizer.joblib"
    model_file = model_files.get(model_name)
    if model_file is None:
        return None
    paths = [MODELS / vectorizer_name, MODELS / model_file]
    if not all(p.is_file() for p in paths):
        return None
    vectorizer = joblib.load(paths[0])
    model = joblib.load(paths[1])
    if not hasattr(model, "multi_class") and model.__class__.__name__ == "LogisticRegression":
        model.multi_class = "auto"
    return vectorizer, model


@st.cache_resource(show_spinner=False)
def text_resources(language):
    if language == "English":
        return set(stopwords.words("english")), WordNetLemmatizer()
    return {normalize_arabic(w) for w in stopwords.words("arabic")}, ISRIStemmer()


def normalize_arabic(text):
    text = re.sub(r"[\u064B-\u0652]", "", text).replace("ـ", "")
    return re.sub("[أإآ]", "ا", text).replace("ى", "ي").replace("ة", "ه")


def clean_text(text, language):
    stop, processor = text_resources(language)
    if language == "English":
        text = re.sub(r"<.*?>|http\S+|www\S+", " ", text.lower())
        words = re.sub(r"[^a-z\s]", " ", text).split()
        words = [processor.lemmatize(w) for w in words if w not in stop and len(w) > 2]
    else:
        text = normalize_arabic(re.sub(r"http\S+|www\S+", " ", text))
        words = re.sub(r"[^\u0621-\u064A\s]", " ", text).split()
        words = [processor.stem(w) for w in words if w not in stop and len(w) > 2]
    return " ".join(words)


# =============================================================================
# Streamlit UI
# =============================================================================


def main() -> None:
    st.set_page_config(page_title="ML Project", page_icon="▪", layout="wide")
    st.markdown(
        """
<style>
@import url('https://fonts.googleapis.com/css2?family=Instrument+Serif&family=Plus+Jakarta+Sans:wght@400;500;600;700&display=swap');
:root { --paper:#F2EBDD; --surface:#FAF6EE; --ink:#242321; --muted:#666058; --rust:#C76B43; --line:rgba(36,35,33,.16); }
html,body,[data-testid="stAppViewContainer"],[data-testid="stMain"] {background:var(--paper);color:var(--ink);font-family:'Plus Jakarta Sans',sans-serif}
[data-testid="stHeader"],footer,#MainMenu {visibility:hidden}
.block-container {max-width:1080px;padding-top:2rem;padding-bottom:4rem}
h1,h2,h3 {font-family:'Instrument Serif',Georgia,serif!important;color:var(--ink)!important;font-weight:400!important}
/* Main canvas and content sit on the light beige page. */
[data-testid="stMain"] .block-container {color:var(--ink)}
[data-testid="stMain"] [data-testid="stMarkdownContainer"],
[data-testid="stMain"] [data-testid="stMarkdownContainer"] p,
[data-testid="stMain"] [data-testid="stMarkdownContainer"] li,
[data-testid="stMain"] [data-testid="stCaptionContainer"],
[data-testid="stMain"] [data-testid="stWidgetLabel"],
[data-testid="stMain"] [data-testid="stWidgetLabel"] *,
[data-testid="stMain"] .stRadio label,
[data-testid="stMain"] .stCheckbox label {color:var(--ink)}
.eyebrow {font-size:.72rem;letter-spacing:.16em;text-transform:uppercase;color:var(--rust);margin-bottom:.4rem}
.subtle, [data-testid="stCaptionContainer"] {color:var(--muted)}

/* Light input surfaces use dark, readable text and muted placeholders. */
[data-testid="stTextInput"] input, [data-testid="stNumberInput"] input,
[data-testid="stTextArea"] textarea, [data-baseweb="input"] input,
[data-baseweb="textarea"] textarea {
    background:#fff;color:var(--ink);-webkit-text-fill-color:var(--ink)
}
[data-testid="stTextInput"] input::placeholder,
[data-testid="stNumberInput"] input::placeholder,
[data-testid="stTextArea"] textarea::placeholder,
[data-baseweb="input"] input::placeholder,
[data-baseweb="textarea"] textarea::placeholder {color:var(--muted);-webkit-text-fill-color:var(--muted);opacity:1}
[data-testid="stSelectbox"] [data-baseweb="select"] > div,
[data-testid="stMultiSelect"] [data-baseweb="select"] > div {background:var(--surface);color:var(--ink)}
[data-testid="stSelectbox"] [data-baseweb="select"] *,
[data-testid="stMultiSelect"] [data-baseweb="select"] * {color:var(--ink)}
[role="listbox"], [role="option"], [data-baseweb="popover"] {background:var(--surface);color:var(--ink)}
[role="option"] * {color:var(--ink)}

/* Light tabs, expanders, tables, and result panels use dark text. */
[data-testid="stTabs"] [role="tab"] {background:var(--surface);color:var(--ink)}
[data-testid="stExpander"] details, [data-testid="stExpander"] summary {background:var(--surface);color:var(--ink)}
[data-testid="stDataFrame"], [data-testid="stTable"],
[data-testid="stDataFrame"] *, [data-testid="stTable"] *, table, th, td {color:var(--ink)}
.result {background:var(--surface);color:var(--ink);border-left:4px solid var(--rust);padding:1.1rem 1.3rem;margin-top:1rem;font-size:1.15rem}

/* Dark surfaces explicitly switch to light text. */
.dark-card {background:var(--ink);color:var(--surface);padding:1rem;border-radius:.25rem}
.dark-card * {color:var(--surface)}
div.stButton>button[kind="primary"],button[kind="primary"] {
    background:var(--ink);border-color:var(--ink);color:var(--surface);-webkit-text-fill-color:var(--surface)
}
div.stButton>button[kind="primary"] *,button[kind="primary"] * {color:var(--surface);-webkit-text-fill-color:var(--surface)}
</style>
""",
        unsafe_allow_html=True,
    )

    st.markdown('<div class="eyebrow">ML PROJECT</div>', unsafe_allow_html=True)
    st.title("ML Project")
    section = st.radio("Section", ["Numerical", "Images", "Text"], horizontal=True, label_visibility="collapsed")
    st.divider()

    if section == "Numerical":
        st.header("Numerical prediction")
        models, preprocessor = load_part_a()
        pipeline_choices = {"Best Validation Pipeline", "Stacking Ensemble"}
        if not models or (preprocessor is None and not pipeline_choices.intersection(models)):
            st.info("Numerical prediction is unavailable right now.")
        else:
            choices = list(models)
            if preprocessor is None:
                choices = [m for m in choices if m in pipeline_choices]
            onehot = preprocessor.named_transformers_.get("cat") if preprocessor is not None else None
            cats = dict(zip(["fuel", "seller_type", "transmission", "owner", "brand"], onehot.categories_)) if onehot else {}
            with st.form("car_form"):
                model_name = st.selectbox("Model", choices)
                c1, c2 = st.columns(2)
                brand = c1.selectbox("Brand", list(cats.get("brand", ["Maruti"])))
                age = c1.number_input("Car age (years)", 0, 80, 5)
                km = c1.number_input("Kilometers driven", 0, 2_000_000, 50_000, step=1_000)
                fuel = c2.selectbox("Fuel", list(cats.get("fuel", ["Petrol"])))
                seller = c2.selectbox("Seller type", list(cats.get("seller_type", ["Individual"])))
                transmission = c2.selectbox("Transmission", list(cats.get("transmission", ["Manual"])))
                owner = c2.selectbox("Owner", list(cats.get("owner", ["First Owner"])))
                predict = st.form_submit_button("Predict", type="primary")
            if predict:
                try:
                    value = car_prediction(model_name, brand, age, km, fuel, seller, transmission, owner)
                    st.markdown(f'<div class="result">Estimated price: ₹{max(0,value):,.0f}</div>', unsafe_allow_html=True)
                except Exception:
                    st.error("We couldn't estimate a price. Please check the details and try again.")

    elif section == "Images":
        st.header("Flower image classification")
        artifacts = load_part_b()
        availability = get_available_models(artifacts)
        choices = [m for m in (*SUPERVISED_MODELS, CLUSTERING_MODEL) if availability.get(m)]
        if not choices:
            st.info("Image prediction is unavailable right now.")
        else:
            model_name = st.selectbox("Model", choices)
            uploaded = st.file_uploader("Choose a flower image", type=["jpg", "jpeg", "png", "bmp", "webp"])
            raw = uploaded.getvalue() if uploaded else None
            if raw:
                try:
                    with Image.open(BytesIO(raw)) as im:
                        im.verify()
                    with Image.open(BytesIO(raw)) as im:
                        st.image(im.convert("RGB"), use_container_width=True)
                except (UnidentifiedImageError, OSError, ValueError):
                    st.error("That image could not be opened. Try a different image.")
                    raw = None
            if st.button("Predict", type="primary", disabled=raw is None):
                try:
                    result = predict_image(raw, model_name, artifacts)
                    if result.get("is_clustering"):
                        mapped = result.get("mapped_class")
                        text = f"Flower group: {mapped.capitalize()}" if mapped else "A flower group was assigned."
                    else:
                        text = f"Predicted flower: {result['predicted_class'].capitalize()}"
                        probs = result.get("probabilities")
                        if probs:
                            text += f" · confidence {max(probs.values()):.0%}"
                    st.markdown(f'<div class="result">{text}</div>', unsafe_allow_html=True)
                except Exception:
                    st.error("We couldn't classify that image. Try another image.")

    else:
        st.header("Text classification")
        language = st.selectbox("Language", ["English", "Arabic"])
        text_models = ["Logistic Regression", "Linear SVM"]
        text_model = st.selectbox("Model", text_models)
        bundle = load_text(language, text_model)
        if bundle is None:
            st.info("Text classification is unavailable for this language right now.")
        else:
            with st.form("text_form"):
                text = st.text_area("Text", height=180, placeholder="Enter text to classify")
                predict = st.form_submit_button("Predict", type="primary")
            if predict:
                try:
                    cleaned = clean_text(text, language)
                    if not cleaned:
                        raise ValueError
                    vectorizer, model = bundle
                    category = model.predict(vectorizer.transform([cleaned]))[0]
                    st.markdown(f'<div class="result">Predicted category: {category}</div>', unsafe_allow_html=True)
                except ValueError:
                    st.warning("Please enter some text first.")
                except Exception:
                    st.error("We couldn't classify that text. Please try again.")


if __name__ == "__main__":
    main()
