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
PRESENCE_RUN = "presence_20261225_141616_829437"
PRESENCE_REL = Path("models/v2/vision") / PRESENCE_RUN / "presence.pt"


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


def worker_predict(data, path, presence_path):
    # Both Torch models run only inside an isolated process.
    import torch
    from torch import nn
    from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small

    torch.set_num_threads(2)
    photo = decode_photo(data)
    gate = torch.load(str(presence_path), map_location="cpu", weights_only=True)
    if (gate["version"] != 1
            or gate["architecture"] != "mobilenet_v3_small_frozen_logistic"
            or gate["labels"] != ["Non-mango", "Mango"]):
        raise ValueError("Unexpected presence checkpoint.")
    threshold = float(gate["threshold"])
    if not math.isfinite(threshold) or not 0 < threshold < 1:
        raise ValueError("Invalid presence threshold.")
    backbone = mobilenet_v3_small(weights=None)
    backbone.classifier[-1] = nn.Identity()
    backbone.load_state_dict(gate["feature_state"])
    backbone.eval()
    transform = MobileNet_V3_Small_Weights[gate["weights"]].transforms()
    with torch.inference_mode():
        features = backbone(transform(photo).unsqueeze(0))[0].to(torch.float64)
        normalized = (features - gate["mean"]) / gate["scale"]
        score = float(torch.sigmoid(torch.dot(normalized, gate["coefficient"]) + gate["intercept"]))
    if not math.isfinite(score):
        raise ValueError("Invalid presence score.")
    result = {
        "presence_score": score,
        "presence_threshold": threshold,
        "accepted": score >= threshold,
        "presence_sha256": hashlib.sha256(presence_path.read_bytes()).hexdigest(),
        "scores": None,
        "checkpoint_sha256": None,
    }
    if not result["accepted"]:
        return result  # Never run ripeness on a rejected image.

    ck = torch.load(str(path), map_location="cpu", weights_only=True)
    if ck["labels"] != LABELS or ck["epoch"] != 4:
        raise ValueError("Expected the verified epoch 4 mango checkpoint.")
    model = mobilenet_v3_small(weights=None, num_classes=len(LABELS))
    model.load_state_dict(ck["state_dict"])
    model.eval()
    transform = MobileNet_V3_Small_Weights[ck["weights"]].transforms()
    with torch.inference_mode():
        scores = model(transform(photo).unsqueeze(0)).softmax(dim=1)[0].tolist()
    result["scores"] = dict(zip(LABELS, scores))
    result["checkpoint_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    return result


def validate_payload(payload):
    score = payload["presence_score"]
    threshold = payload["presence_threshold"]
    accepted = payload["accepted"]
    if (not isinstance(score, (float,int)) or not math.isfinite(score)
            or not 0 <= score <= 1 or not 0 < threshold < 1
            or type(accepted) is not bool or accepted != (score >= threshold)
            or not isinstance(payload["presence_sha256"], str)
            or len(payload["presence_sha256"]) != 64):
        raise ValueError("Invalid presence result")
    scores = payload["scores"]
    if accepted:
        if (not isinstance(scores, dict) or set(scores) != set(LABELS)
                or not all(isinstance(v,(float,int)) and math.isfinite(v)
                           and 0 <= v <= 1 for v in scores.values())
                or abs(sum(scores.values()) - 1) > .001
                or not isinstance(payload["checkpoint_sha256"], str)
                or len(payload["checkpoint_sha256"]) != 64):
            raise ValueError("Invalid ripeness result")
    elif scores is not None or payload["checkpoint_sha256"] is not None:
        raise ValueError("Rejected image must not have ripeness results")
    return payload


def predict(data, path, presence_path, timeout=120):
    env = os.environ.copy()
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                 "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
        env[name] = "2"
    command = [sys.executable, "-X", "faulthandler", str(Path(__file__).resolve()),
               "--predict-worker", str(Path(path).resolve()), str(Path(presence_path).resolve())]
    try:
        result = subprocess.run(command, input=data, capture_output=True,
                                timeout=timeout, env=env, check=False)
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError("Image analysis timed out. Try a smaller photo.") from exc
    if result.returncode:
        diagnostic = result.stderr.decode("utf-8", errors="replace")[-3000:]
        print(f"Mango worker exit {result.returncode}: {diagnostic}",
              file=sys.stderr, flush=True)
        raise RuntimeError(f"Image analysis stopped (worker exit {result.returncode}). "
                           "You can return to the market dashboard or retry.")
    try:
        return validate_payload(json.loads(result.stdout.decode("utf-8")))
    except (ValueError, KeyError, TypeError) as exc:
        raise RuntimeError("Image analysis returned an invalid result.") from exc


def evidence(root):
    import pandas as pd
    import streamlit as st

    gate_metrics = root / "reports/v2/vision" / PRESENCE_RUN / "test_metrics.json"
    st.subheader("Stage 1 — Mango presence screening")
    if gate_metrics.exists():
        gate = json.loads(gate_metrics.read_text(encoding="utf-8"))
        a,b,c = st.columns(3)
        a.metric("Held-out balanced accuracy", f"{gate['balanced_accuracy']:.2%}")
        b.metric("Macro F1", f"{gate['macro_f1']:.2%}")
        c.metric("Test images", sum(sum(row) for row in gate["confusion_matrix"]))
        st.caption("Test set: 367 mango images and only 28 non-mango images. "
                   "Different source datasets may introduce shortcut learning. "
                   "Independent camera testing is essential; scores are not calibrated probabilities.")
        st.download_button("Download presence metrics", gate_metrics.read_bytes(),
                           "mango_presence_metrics.json", "application/json")
    else:
        st.info("Presence evaluation report not found.")
    st.subheader("Stage 2 — Ripeness classification")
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
        "The 206 flagged similar pairs were kept within individual splits. "
        "Unidentified images of the same fruit may remain. Field generalization "
        "and calibrated confidence have not been established."
    )
    st.download_button("Download test metrics", metrics.read_bytes(),
                       "mango_test_metrics.json", "application/json")


def record_csv(data, source, result, reference_presence, reference_ripeness):
    scores = result["scores"]
    label = max(scores, key=scores.get) if scores else ""
    record = {
        "recorded_at_utc": datetime.now(timezone.utc).isoformat(),
        "photo_sha256": hashlib.sha256(data).hexdigest(),
        "source": source,
        "presence_checkpoint": PRESENCE_RUN,
        "presence_checkpoint_sha256": result["presence_sha256"],
        "presence_score": result["presence_score"],
        "presence_threshold": result["presence_threshold"],
        "presence_decision": "accepted" if result["accepted"] else "rejected",
        "reference_presence": reference_presence,
        "ripeness_checkpoint": RUN if scores else "",
        "ripeness_checkpoint_sha256": result["checkpoint_sha256"] or "",
        "ripeness_decision": ("not_run" if not scores else
                              label if scores[label] >= .60 else "uncertain"),
        "ripeness_top_label": label,
        "reference_ripeness": reference_ripeness,
        **{f"score_{name.lower().replace(' ', '_')}": scores[name] if scores else "" for name in LABELS},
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

    if not (root / PRESENCE_REL).is_file():
        st.error("Presence model missing. Run the mango presence training script or restore its checkpoint. Ripeness analysis is disabled.")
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
                presence_path = root / PRESENCE_REL
                photo_key = (
                    hashlib.sha256(data).hexdigest(),
                    model_path.stat().st_mtime_ns,
                    model_path.stat().st_size,
                    presence_path.stat().st_mtime_ns,
                    presence_path.stat().st_size,
                    PRESENCE_RUN,
                )
                cached = st.session_state.get("mango_quality_presence_v1")
                if not cached or cached["key"] != photo_key:
                    cached = None
                if st.button("Analyze photo", type="primary"):
                    try:
                        with st.spinner("Analyzing mango..."):
                            result = predict(data, model_path, presence_path)
                        cached = {"key": photo_key, "result": result}
                    except (OSError, RuntimeError, ValueError) as exc:
                        cached = {"key": photo_key, "error": str(exc)}
                    st.session_state["mango_quality_presence_v1"] = cached
                if cached and "error" in cached:
                    st.error(cached["error"])
                    st.caption("Details are available in the VS Code terminal.")
                elif cached:
                    result = cached["result"]
                    if not result["accepted"]:
                        st.warning("Mango not verified. Please capture or upload a clear mango photo.")
                        st.caption("Ripeness prediction was not run.")
                    else:
                        st.success("Mango screening passed")
                        scores = result["scores"]
                        label = max(scores, key=scores.get)
                        if scores[label] < .60:
                            st.warning("Ripeness uncertain. Retake the photo or verify manually.")
                        else:
                            st.subheader(label)
                            st.metric("Ripeness model score", f"{scores[label]:.1%}")
                        with st.expander("Class scores"):
                            for name in sorted(scores, key=scores.get, reverse=True):
                                st.progress(scores[name], text=f"{name} · {scores[name]:.1%}")
                    with st.expander("Presence screening details"):
                        st.metric("Mango model score", f"{result['presence_score']:.1%}")
                        st.caption(f"Acceptance threshold: {result['presence_threshold']:.0%}. "
                                   "An unverified photo may contain a real mango. Scores are not calibrated probabilities.")
                    st.caption("Visual assessment only. Cannot certify internal quality or food safety. "
                               "The 60% ripeness warning threshold is provisional.")
                    with st.expander("Export a research observation"):
                        st.write("Record an independent reference label; photos are not saved by this page.")
                        ref = st.selectbox("Actual image content", ["Not recorded", "Mango", "Non-mango"],
                                           key="presence_ref_" + photo_key[0])
                        ref_ripeness = ""
                        if ref == "Mango":
                            choice = st.selectbox("Independently assessed ripeness", ["Not recorded", *LABELS],
                                                  key="ripeness_ref_" + photo_key[0])
                            ref_ripeness = "" if choice == "Not recorded" else choice
                        st.download_button("Download observation CSV",
                                           record_csv(data, source, result,
                                                      "" if ref == "Not recorded" else ref, ref_ripeness),
                                           "mango_observation.csv", "text/csv")
                else:
                    st.caption("Click Analyze photo to classify this image.")

    with st.expander("Research model results"):
        evidence(root)


if __name__ == "__main__":
    if len(sys.argv) == 4 and sys.argv[1] == "--predict-worker":
        result = worker_predict(sys.stdin.buffer.read(), Path(sys.argv[2]), Path(sys.argv[3]))
        print(json.dumps(result), flush=True)
    else:
        main()
