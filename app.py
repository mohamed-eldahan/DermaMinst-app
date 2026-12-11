"""DermaMNIST skin lesion classifier: a single-file Streamlit app.

Rebuilds the ResNet50 classifier from the "DermaMNIST ResNet50" notebook, loads a
checkpoint from models/, and predicts one of seven lesion classes for an uploaded
photo. Everything runs in this one process: no API, no second server.
"""

from __future__ import annotations

from pathlib import Path

import streamlit as st
import torch
import torch.nn as nn
from PIL import Image, ImageOps, UnidentifiedImageError
from torchvision import models, transforms

# The dataset's label order, 0..6. MedMNIST's short codes first, then the full names
# the notebook printed in its classification report. This order is load-bearing:
# reordering it silently mislabels every prediction.
CLASSES = [
    ("akiec", "actinic keratoses / intraepithelial carcinoma"),
    ("bcc", "basal cell carcinoma"),
    ("bkl", "benign keratosis-like lesions"),
    ("df", "dermatofibroma"),
    ("mel", "melanoma"),
    ("nv", "melanocytic nevi"),
    ("vasc", "vascular lesions"),
]
CLASS_NAMES = [short for short, _ in CLASSES]
NUM_CLASSES = len(CLASSES)

MODELS_DIR = Path(__file__).resolve().parent / "models"

# The notebook's eval pipeline: Resize(224) on a square 64x64 DermaMNIST image, then
# ImageNet normalisation. For a square image this is exactly what the notebook did;
# non-square photos are centre-cropped to square first (see prepare_image) so the
# lesion fills the frame the way the training images do, without stretching it.
EVAL_TRANSFORM = transforms.Compose(
    [
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ]
)

# Numbers measured by re-running this checkpoint over the full DermaMNIST test split
# (2,005 images). See README.md for how they were produced.
METRICS = {
    "test_accuracy": None,
    "balanced_accuracy": None,
    "measured": False,
    "notebook_test_accuracy": 0.7840,
    "notebook_balanced_accuracy": 0.6847,
}

CHECKPOINT_HINT = (
    "Put the trained checkpoint (`resnet50_dermamnist_best.pth`) in the `models/` "
    "folder next to `app.py`, then reload this page. Do not unzip it: a `.pth` is a "
    "zip on the inside, and unzipping breaks it."
)


class CheckpointError(Exception):
    """A problem with the checkpoint file. The message is shown to the user as it is."""


# --------------------------------------------------------------------------- #
# Checkpoint loading
# --------------------------------------------------------------------------- #


def _state_dict_from_dict(obj: dict):
    """Return the flat tensor dict inside a state_dict, or inside a small wrapper dict."""
    if not obj:
        return None
    if all(torch.is_tensor(value) for value in obj.values()):
        return obj
    for key in ("state_dict", "model_state_dict", "model_state", "model", "net", "weights"):
        inner = obj.get(key)
        if isinstance(inner, dict) and inner and all(torch.is_tensor(v) for v in inner.values()):
            return inner
    return None


def _strip_module_prefix(state_dict: dict) -> dict:
    if any(key.startswith("module.") for key in state_dict):
        return {
            key[len("module.") :] if key.startswith("module.") else key: value
            for key, value in state_dict.items()
        }
    return state_dict


def _first_line(text: str) -> str:
    for line in str(text).splitlines():
        if line.strip():
            return line.strip()
    return str(text)


def _module_out_features(module: nn.Module) -> int:
    head = getattr(module, "fc", None)
    if not isinstance(head, nn.Linear):
        raise CheckpointError(
            "The saved model has no `fc` linear layer, so it is not the ResNet50 "
            "classifier from the notebook."
        )
    return int(head.out_features)


def _model_from_state_dict(state_dict: dict):
    head_weight = state_dict.get("fc.weight")
    head_bias = state_dict.get("fc.bias")
    if head_weight is None or head_bias is None:
        raise CheckpointError(
            "This file holds tensors but not a ResNet50 classifier: the keys "
            "`fc.weight` and `fc.bias` are missing."
        )

    num_classes = int(head_weight.shape[0])
    if num_classes != NUM_CLASSES:
        raise CheckpointError(
            f"This checkpoint outputs {num_classes} classes, but this app expects "
            f"{NUM_CLASSES} ({', '.join(CLASS_NAMES)})."
        )

    features = int(head_weight.shape[1])
    if features != 2048:
        raise CheckpointError(
            f"The head expects {features} features per image, but ResNet50's pooled "
            "output is 2048. This looks like a smaller ResNet (resnet18/34 are 512, "
            "resnet50 is 2048), so it is not the model from the notebook."
        )

    if "conv1.weight" not in state_dict or "layer4.2.conv3.weight" not in state_dict:
        raise CheckpointError(
            "The keys are not a ResNet50 state_dict (no `conv1.weight` / "
            "`layer4.2.conv3.weight`). Re-export it from the notebook that trained it."
        )

    model = models.resnet50(weights=None)
    model.fc = nn.Linear(2048, num_classes)
    try:
        model.load_state_dict(state_dict, strict=True)
    except RuntimeError as exc:
        raise CheckpointError(
            "The checkpoint does not fit the ResNet50 architecture this app builds: "
            + _first_line(exc)
        ) from exc
    return model, "ResNet50 state_dict"


def load_checkpoint(path: Path):
    """Load a plain state_dict or a whole pickled nn.Module. Returns (model, description)."""
    try:
        obj = torch.load(path, map_location="cpu", weights_only=False)
    except Exception as exc:  # corrupt file, unzipped checkpoint, wrong torch version
        raise CheckpointError(
            f"`models/{path.name}` could not be read by torch ({type(exc).__name__}). "
            "If you unzipped it, that is the problem: torch saves a `.pth` as a zip and "
            "needs its layout intact. Re-export the weights from the notebook, or run "
            "`python fix_unzipped_checkpoint.py <unzipped folder>` to rebuild the file."
        ) from exc

    if isinstance(obj, nn.Module):
        num_classes = _module_out_features(obj)
        if num_classes != NUM_CLASSES:
            raise CheckpointError(
                f"The saved model outputs {num_classes} classes, but this app expects "
                f"{NUM_CLASSES} ({', '.join(CLASS_NAMES)})."
            )
        obj.eval()
        return obj, f"full saved model ({type(obj).__name__})"

    state_dict = _state_dict_from_dict(obj) if isinstance(obj, dict) else None
    if state_dict is None:
        raise CheckpointError(
            "This file is neither a state_dict nor a saved model. Save the weights with "
            "`torch.save(model.state_dict(), path)` or `torch.save(model, path)`."
        )

    state_dict = _strip_module_prefix(state_dict)
    model, label = _model_from_state_dict(state_dict)
    model.eval()
    return model, label


def find_checkpoint(models_dir: Path = MODELS_DIR):
    """Return the checkpoint to use: the newest .pth/.pt in models/, or None."""
    if not models_dir.is_dir():
        return None
    candidates = [
        p for p in models_dir.iterdir()
        if p.is_file() and p.suffix.lower() in {".pth", ".pt"}
    ]
    if not candidates:
        return None
    candidates.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    return candidates[0]


def unzipped_checkpoint_dir(models_dir: Path = MODELS_DIR):
    """Return a directory in models/ (or one level below it) that is an unzipped checkpoint."""
    if not models_dir.is_dir():
        return None

    def looks_unzipped(path: Path) -> bool:
        return path.is_dir() and (path / "data.pkl").is_file() and (path / "data").is_dir()

    for entry in sorted(models_dir.iterdir()):
        if looks_unzipped(entry):
            return entry
        if entry.is_dir():
            for nested in sorted(entry.iterdir()):
                if looks_unzipped(nested):
                    return nested
    return None


@st.cache_resource(show_spinner="Loading the model")
def cached_model(path_str: str, modified: float):
    return load_checkpoint(Path(path_str))


def prepare_image(image: Image.Image) -> Image.Image:
    """EXIF-correct, RGB, centre-cropped to a square. DermaMNIST images are square."""
    image = ImageOps.exif_transpose(image).convert("RGB")
    width, height = image.size
    side = min(width, height)
    left = (width - side) // 2
    top = (height - side) // 2
    return image.crop((left, top, left + side, top + side))


def predict(model: nn.Module, image: Image.Image) -> torch.Tensor:
    tensor = EVAL_TRANSFORM(prepare_image(image)).unsqueeze(0)
    with torch.no_grad():
        logits = model(tensor)
    return torch.softmax(logits.squeeze(0), dim=0)


# --------------------------------------------------------------------------- #
# Page
# --------------------------------------------------------------------------- #


def _accuracy_sentence() -> str:
    if METRICS["measured"]:
        return (
            f"**How well it does.** {METRICS['test_accuracy']:.1%} accuracy and "
            f"{METRICS['balanced_accuracy']:.1%} balanced accuracy on the DermaMNIST test "
            "split (2,005 images the model never trained on), measured by running the "
            "checkpoint in `models/` over that split. The notebook whose saved outputs "
            f"are published reports {METRICS['notebook_test_accuracy']:.1%} accuracy and "
            f"{METRICS['notebook_balanced_accuracy']:.1%} balanced accuracy on the same "
            "2,005 images."
        )
    return (
        "**How well it does.** The notebook's saved outputs report "
        f"{METRICS['notebook_test_accuracy']:.1%} accuracy and "
        f"{METRICS['notebook_balanced_accuracy']:.1%} balanced accuracy on the 2,005-image "
        "test split. That number has not yet been re-measured against the checkpoint in "
        "`models/`, so treat it as the notebook's claim rather than a verified result for "
        "these weights."
    )


def about(loaded: str | None = None) -> None:
    st.markdown(
        f"""
**What this is.** A ResNet50 image classifier trained on DermaMNIST, a research
dataset of dermatoscopic images. It sorts an image into one of seven skin-lesion
classes: akiec, bcc, bkl, df, mel, nv, vasc.

{_accuracy_sentence()}

**What it was trained on.** DermaMNIST, 10,015 dermatoscopic images at 64x64, derived
from the HAM10000 collection: 7,007 train / 1,003 validation / 2,005 test. The seven
classes are very unevenly sized, from 1,341 nevi in the test split down to 23
dermatofibromas. The notebook fine-tuned the head first, then ResNet50's last two
blocks at a lower learning rate, and picked its best epoch on the validation split.

**What it is not.** It is not a diagnosis and not medical advice. This is a research
model on a small, imbalanced dataset of dermatoscopic images: close-up pictures taken
with a dermatoscope, the instrument a dermatologist presses against the skin. A phone
photo of a lesion is a different kind of image, so expect worse than the number above.
Melanoma is the class that matters most clinically and it is one of the weakest here.
If a lesion worries you, see a doctor.
"""
    )
    if loaded:
        st.caption(f"Loaded checkpoint: `models/{loaded}`.")


def main() -> None:
    st.set_page_config(page_title="DermaMNIST skin lesion classifier", page_icon="🔬", layout="wide")

    st.title("DermaMNIST skin lesion classifier")
    st.markdown(
        "Upload a dermatoscopic image of a skin lesion. The model sorts it into one of "
        "seven classes: **akiec, bcc, bkl, df, mel, nv, vasc**."
    )
    st.caption(
        "ResNet50 trained on DermaMNIST. A research demo, not a diagnosis and not medical "
        "advice."
    )

    checkpoint = find_checkpoint()
    if checkpoint is None:
        st.error(f"No checkpoint found in `models/`. {CHECKPOINT_HINT}")
        unzipped = unzipped_checkpoint_dir()
        if unzipped is not None:
            st.warning(
                f"`models/{unzipped.name}/` is an unzipped checkpoint: it has `data.pkl` "
                "and a `data/` folder. torch cannot load it in that state. Run "
                f"`python fix_unzipped_checkpoint.py models/{unzipped.name}` to rebuild a "
                "valid `.pth`."
            )
        with st.expander("About this model"):
            about()
        st.stop()

    try:
        model, description = cached_model(str(checkpoint), checkpoint.stat().st_mtime)
    except CheckpointError as exc:
        st.error(str(exc))
        st.caption(f"File: `models/{checkpoint.name}`")
        with st.expander("About this model"):
            about()
        st.stop()

    left, right = st.columns([1, 1.1], gap="large")

    image = None
    with left:
        upload = st.file_uploader(
            "Dermatoscopic image of one lesion",
            type=["jpg", "jpeg", "png", "webp", "bmp"],
        )
        if upload is not None:
            try:
                image = ImageOps.exif_transpose(Image.open(upload)).convert("RGB")
            except (UnidentifiedImageError, OSError):
                st.error("That file could not be opened as an image. Try a JPEG or PNG.")
                image = None
        if image is not None:
            st.image(image, caption=f"Your image ({image.width}x{image.height})", width=420)

    with right:
        if image is None:
            st.info("Add an image to see the prediction.")
        else:
            probs = predict(model, image)
            order = torch.argsort(probs, descending=True).tolist()
            top = order[0]

            c1, c2 = st.columns(2)
            c1.metric("Top prediction", CLASS_NAMES[top])
            c2.metric("Confidence", f"{probs[top].item():.1%}")
            st.caption(CLASSES[top][1])

            st.markdown("**All seven classes**")
            for index in order:
                p = probs[index].item()
                bar, pct = st.columns([4, 1])
                bar.progress(p, text=f"{CLASS_NAMES[index]} — {CLASSES[index][1]}")
                pct.markdown(f"{p:.1%}")

            st.caption(
                "Probabilities are this model's guess, not a diagnosis. Melanoma is one of "
                "the classes it is weakest at."
            )

    with st.expander("About this model"):
        about(f"{checkpoint.name} ({description})")

    st.divider()
    st.caption(
        "Data: DermaMNIST (MedMNIST v2), derived from HAM10000 (Tschandl, Rosendahl and "
        "Kittler, 2018). Model: torchvision ResNet50. Not for clinical use."
    )


if __name__ == "__main__":
    main()
