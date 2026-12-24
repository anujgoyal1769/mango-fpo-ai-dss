"""Optional Streamlit page for the existing Mango FPO application."""
from datetime import datetime, timezone
from io import BytesIO
from pathlib import Path
import csv
import hashlib
import json
import io
import math
import os
import subprocess
import sys

from PIL import Image, ImageOps

RUN = "mobilenet_20261224_220424_388635"
LABELS = ["Unripe", "Semi Ripe", "Fully Ripe", "Over Ripe", "Rotten"]
MODEL_REL = Path("models/v2/vision") / RUN / "best.pt"


def project_root():
    for parent in Path(__file__).resolve().parents:
        if (parent / MODEL_REL).is_file():
            return parent
    return None


def decode_photo(data):
    with Image.open(BytesIO(data)) as im:
        if im.width * im.height > 25_000_000:
            raise ValueError("Please resize the photo to 25 megapixels or less.")
        im.load()
        return ImageOps.exif_transpose(im).convert("RGB")


def worker_predict(data, path):
    # Executed only in a fresh interpreter. No Streamlit or forecasting imports.
    import torch
    from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small

    torch.set_num_threads(2)
    photo = decode_photo(data)
    ck = torch.load(str(path), map_location="cpu", weights_only=True)
    if ck["labels"] != LABELS or ck["epoch"] != 4:
        raise ValueError("Expected the verified epoch 4 mango checkpoint.")
    model = mobilenet_v3_small(weights=None, num_classes=len(LABELS))
    model.load_state_dict(ck["state_dict"])
    model.eval()
    transform = MobileNet_V3_Small_Weights[ck["weights"]].transforms()
    with torch.inference_mode():
        scores = model(transform(photo).unsqueeze(0)).softmax(dim=1)[0].tolist()
    return {
        "scores": dict(zip(LABELS, scores)),
        "checkpoint_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }


def predict(data, path, *, script=None, timeout=90):
    # Isolate Torch from the market dashboard's XGBoost and numerical libraries.
    env = os.environ.copy()
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                 "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
        env[name] = "2"
    command = [
        sys.executable, "-X", "faulthandler",
        str(Path(script or __file__).resolve()), "--predict-worker",
        str(Path(path).resolve()),
    ]
    try:
        result = subprocess.run(command, input=data, capture_output=True,
                                timeout=timeout, env=env, check=False)
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError("Image analysis timed out. Try again with a smaller photo.") from exc
    if result.returncode:
        diagnostic = result.stderr.decode("utf-8", errors="replace")[-3000:]
        print(f"Mango worker exit {result.returncode}: {diagnostic}",
              file=sys.stderr, flush=True)
        raise RuntimeError(
            f"Image analysis stopped (worker exit {result.returncode}). "
            "You can return to the market dashboard or retry."
        )
    try:
        payload = json.loads(result.stdout.decode("utf-8"))
        scores = payload["scores"]
        digest = payload["checkpoint_sha256"]
        if (set(scores) != set(LABELS)
                or not all(isinstance(v, (int, float)) and math.isfinite(v)
                           and 0 <= v <= 1 for v in scores.values())
                or abs(sum(scores.values()) - 1) > .001
                or not isinstance(digest, str)
                or len(digest) != 64):
            raise ValueError("Invalid result")
    except (ValueError, KeyError, TypeError) as exc:
        raise RuntimeError("Image analysis returned an invalid result.") from exc
    return scores, digest


def evidence(root):
    import pandas as pd
    import streamlit as st

    directory = root / "reports/v2/vision" / RUN
    metrics = directory / "test/metrics.json"
    if not metrics.exists():
        st.info("Run the saved test evaluation to display the full research results.")
        return
    report = json.loads(metrics.read_text(encoding="utf-8"))
    a, b, c = st.columns(3)
    a.metric("Held-out accuracy", f"{report['accuracy']:.2%}")
    b.metric("Macro F1", f"{report['macro avg']['f1-score']:.2%}")
    c.metric("Test images", int(report["macro avg"]["support"]))
    rows = [
        {"Class": name, "Precision": report[name]["precision"],
         "Recall": report[name]["recall"], "F1": report[name]["f1-score"],
         "Images": int(report[name]["support"])}
        for name in LABELS
    ]
    st.dataframe(pd.DataFrame(rows).round(4), hide_index=True, width="stretch")
    cm = directory / "test/confusion.csv"
    if cm.exists():
        st.write("Confusion matrix")
        st.dataframe(pd.read_csv(cm), hide_index=True, width="stretch")
        st.download_button("Download confusion matrix", cm.read_bytes(),
                           "mango_confusion_matrix.csv", "text/csv")
    st.caption(
        "MobileNetV3 Small with a frozen pretrained feature extractor and a "
        "trained classification head. Dataset split: 1,712 train, 369 "
        "validation, 367 test. Best checkpoint selected by validation macro F1. "
        "The 206 flagged similar pairs were grouped within the training partition. "
        "Unidentified images of the same fruit may remain. Field generalization "
        "and calibrated confidence have not been established."
    )
    st.download_button("Download test metrics", metrics.read_bytes(),
                       "mango_test_metrics.json", "application/json")


def record_csv(data, source, scores, model_hash, reference):
    record = {
        "recorded_at_utc": datetime.now(timezone.utc).isoformat(),
        "photo_sha256": hashlib.sha256(data).hexdigest(),
        "source": source,
        "checkpoint": RUN,
        "checkpoint_sha256": model_hash,
        "predicted_label": max(scores, key=scores.get),
        "reference_label": reference or "",
        **{f"score_{name.lower().replace(' ', '_')}": scores[name] for name in LABELS},
    }
    stream = io.StringIO()
    writer = csv.DictWriter(stream, fieldnames=list(record))
    writer.writeheader()
    writer.writerow(record)
    return stream.getvalue().encode("utf-8-sig")


def main():
    import streamlit as st

    st.set_page_config(page_title="Mango Quality | Mango FPO", page_icon="🥭", layout="wide")
    st.title("🥭 Mango Quality Assessment")
    st.caption("Mango FPO AI Decision Support System")
    root = project_root()
    if root is None:
        st.error("The verified vision model was not found. Keep this page inside the original project.")
        st.stop()

    source = st.radio("Image source", ["Upload photo", "Take photo"], horizontal=True)
    if source == "Upload photo":
        photo_file = st.file_uploader("Upload a mango photo", type=["jpg", "jpeg", "png", "webp"])
    else:
        photo_file = st.camera_input("Capture a mango photo")
        st.caption("Allow camera access when prompted by your browser.")

    if photo_file is None:
        st.info("Use one mango, even lighting and a clear background.")
    else:
        data = photo_file.getvalue()
        try:
            photo = decode_photo(data)
        except (OSError, ValueError, Image.DecompressionBombError):
            st.error("Unable to read the image. Try a smaller JPG or PNG.")
        else:
            left, right = st.columns([1, 1], gap="large")
            left.image(photo, caption="Selected image", width="stretch")
            with right:
                model_path = root / MODEL_REL
                photo_key = (
                    hashlib.sha256(data).hexdigest(),
                    model_path.stat().st_mtime_ns,
                    model_path.stat().st_size,
                )
                cached = st.session_state.get("mango_quality_worker_result")
                if not cached or cached["key"] != photo_key:
                    cached = None
                if st.button("Analyze photo", type="primary"):
                    try:
                        with st.spinner("Analyzing mango..."):
                            scores, model_hash = predict(data, model_path)
                        cached = {"key": photo_key, "scores": scores, "hash": model_hash}
                    except (OSError, RuntimeError, ValueError) as exc:
                        cached = {"key": photo_key, "error": str(exc)}
                    st.session_state["mango_quality_worker_result"] = cached
                if cached and "error" in cached:
                    st.error(cached["error"])
                    st.caption("Details are available in the VS Code terminal.")
                elif cached:
                    scores, model_hash = cached["scores"], cached["hash"]
                    label = max(scores, key=scores.get)
                    st.subheader(label)
                    st.metric("Model score", f"{scores[label]:.1%}")
                    if scores[label] < 0.60:
                        st.warning("Uncertain prediction. Retake the photo or verify manually.")
                    with st.expander("Class scores"):
                        for name in sorted(scores, key=scores.get, reverse=True):
                            st.progress(scores[name], text=f"{name} · {scores[name]:.1%}")
                    st.caption(
                        "Visual estimate only. This classifier assumes a mango is present "
                        "and cannot certify internal quality or food safety. "
                        "The 60% warning threshold is provisional."
                    )
                    with st.expander("Export a research observation"):
                        st.write("Optionally enter a reference label from an independent "
                                 "inspection. Images are not stored by this page.")
                        reference = st.selectbox("Reference label", ["Not recorded", *LABELS],
                                                 key="reference_" + photo_key[0])
                        st.download_button(
                            "Download observation CSV",
                            record_csv(data, source, scores, model_hash,
                                       "" if reference == "Not recorded" else reference),
                            "mango_observation.csv", "text/csv",
                        )
                else:
                    st.caption("Click Analyze photo to classify this image.")

    with st.expander("Research model results"):
        evidence(root)


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--predict-worker":
        result = worker_predict(sys.stdin.buffer.read(), Path(sys.argv[2]))
        print(json.dumps(result), flush=True)
    else:
        main()
