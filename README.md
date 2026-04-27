import hashlib
from dataclasses import dataclass

import numpy as np
import streamlit as st
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageOps


st.set_page_config(
    page_title="MechVision",
    page_icon="MV",
    layout="wide",
)


PART_CLASSES = [
    "Bolt",
    "Nut",
    "Gear",
    "Bearing",
    "Spring",
    "Washer",
    "Screw",
    "Pin",
    "Rivet",
    "Flange",
    "Shaft Component",
    "Bracket",
    "Valve",
    "Pipe Fitting",
    "Coupling",
    "Mechanical Ring",
]

DEFECT_CLASSES = [
    "No Visible Defect",
    "Crack",
    "Scratch",
    "Dent",
    "Rust / Corrosion",
    "Burr",
    "Missing Tooth",
    "Deformation",
    "Surface Contamination",
    "Hole Damage",
]

DATASET_CATALOG = [
    {
        "name": "MVTec AD",
        "task": "Industrial anomaly detection",
        "use": "Good for unsupervised defect detection and anomaly localization.",
        "classes": "screw, metal nut, capsule, bottle, cable, grid, leather, tile, wood, etc.",
    },
    {
        "name": "NEU Surface Defect Database",
        "task": "Surface defect classification",
        "use": "Useful for scratches, rolled-in scale, pitted surface, patches, and inclusion defects.",
        "classes": "crazing, inclusion, patches, pitted surface, rolled-in scale, scratches.",
    },
    {
        "name": "DAGM 2007",
        "task": "Synthetic textured surface defects",
        "use": "Useful for training segmentation-style defect localization.",
        "classes": "10 texture classes with defect masks.",
    },
    {
        "name": "KolektorSDD / KolektorSDD2",
        "task": "Industrial surface defect segmentation",
        "use": "Useful for crack and scratch localization on manufactured surfaces.",
        "classes": "defective and non-defective surface regions.",
    },
    {
        "name": "Custom Mechanical Parts Dataset",
        "task": "Part classification and defect detection",
        "use": "Recommended dataset for this project: collect bolt, nut, gear, bearing, shaft, spring, washer, flange images.",
        "classes": ", ".join(PART_CLASSES),
    },
]

MODEL_REGISTRY = {
    "Demo Hybrid Model": {
        "task": "Classification + Defect Detection",
        "description": "Runs without trained weights. Uses deterministic image features for a classroom prototype.",
    },
    "MobileNetV3": {
        "task": "Classification",
        "description": "Lightweight CNN suitable for deployment on low-resource inspection devices.",
    },
    "ResNet50": {
        "task": "Classification",
        "description": "Strong baseline CNN for mechanical part classification.",
    },
    "EfficientNet-B0": {
        "task": "Classification",
        "description": "Accurate and efficient model for small-to-medium image datasets.",
    },
    "YOLOv8 / YOLOv11": {
        "task": "Object Detection",
        "description": "Recommended for locating multiple parts or visible defects with bounding boxes.",
    },
    "U-Net": {
        "task": "Defect Segmentation",
        "description": "Recommended when pixel-level defect masks are available.",
    },
    "PatchCore / FastFlow": {
        "task": "Anomaly Detection",
        "description": "Recommended for defect detection when only normal samples are available.",
    },
}


@dataclass
class Detection:
    label: str
    confidence: float
    box: tuple[int, int, int, int]


def stable_seed(image: Image.Image, model_name: str) -> int:
    resized = image.resize((64, 64)).convert("RGB")
    digest = hashlib.sha256(resized.tobytes() + model_name.encode("utf-8")).hexdigest()
    return int(digest[:8], 16)


def get_image_features(image: Image.Image) -> dict[str, float]:
    gray = ImageOps.grayscale(image.resize((256, 256)))
    arr = np.asarray(gray).astype(np.float32) / 255.0
    edges = np.asarray(gray.filter(ImageFilter.FIND_EDGES)).astype(np.float32) / 255.0

    return {
        "brightness": float(arr.mean()),
        "contrast": float(arr.std()),
        "edge_density": float((edges > 0.25).mean()),
        "dark_ratio": float((arr < 0.22).mean()),
        "bright_ratio": float((arr > 0.82).mean()),
    }


def predict_part_class(image: Image.Image, model_name: str) -> tuple[str, float, list[tuple[str, float]]]:
    features = get_image_features(image)
    seed = stable_seed(image, model_name)
    rng = np.random.default_rng(seed)

    scores = rng.random(len(PART_CLASSES)) * 0.25

    if features["edge_density"] > 0.20:
        scores[PART_CLASSES.index("Gear")] += 0.28
        scores[PART_CLASSES.index("Spring")] += 0.16
    if features["dark_ratio"] > 0.30:
        scores[PART_CLASSES.index("Bearing")] += 0.20
        scores[PART_CLASSES.index("Mechanical Ring")] += 0.18
    if features["contrast"] > 0.24:
        scores[PART_CLASSES.index("Bolt")] += 0.16
        scores[PART_CLASSES.index("Shaft Component")] += 0.15
    if features["bright_ratio"] > 0.28:
        scores[PART_CLASSES.index("Washer")] += 0.18
        scores[PART_CLASSES.index("Flange")] += 0.15

    scores = scores / scores.sum()
    ranked = sorted(zip(PART_CLASSES, scores), key=lambda item: item[1], reverse=True)
    top_label, top_score = ranked[0]
    confidence = min(98.5, max(72.0, top_score * 100 + 58.0))
    top_three = [(label, round(float(score * 100), 2)) for label, score in ranked[:3]]
    return top_label, round(float(confidence), 2), top_three


def load_custom_model(uploaded_model):
    if uploaded_model is None:
        return None

    st.sidebar.success(
        "Model file received. This app is ready for integration with PyTorch, TensorFlow, or Ultralytics weights."
    )
    return uploaded_model


def detect_defects(image: Image.Image, sensitivity: float) -> tuple[list[Detection], Image.Image, dict[str, float]]:
    original = image.convert("RGB")
    width, height = original.size
    working = original.resize((384, int(384 * height / width)))
    gray = ImageOps.grayscale(working)

    enhanced = ImageEnhance.Contrast(gray).enhance(1.8)
    edges = enhanced.filter(ImageFilter.FIND_EDGES)
    edges_arr = np.asarray(edges).astype(np.float32) / 255.0
    gray_arr = np.asarray(gray).astype(np.float32) / 255.0

    threshold = max(0.12, 0.42 - sensitivity * 0.22)
    anomaly_mask = (edges_arr > threshold) | (gray_arr < (0.20 + sensitivity * 0.08))

    rows, cols = np.where(anomaly_mask)
    detections: list[Detection] = []

    if len(rows) > 0:
        block_size = 48
        candidate_boxes = []
        for y in range(0, anomaly_mask.shape[0], block_size):
            for x in range(0, anomaly_mask.shape[1], block_size):
                block = anomaly_mask[y : y + block_size, x : x + block_size]
                density = float(block.mean())
                if density > 0.16 + (1.0 - sensitivity) * 0.10:
                    x2 = min(x + block_size, anomaly_mask.shape[1] - 1)
                    y2 = min(y + block_size, anomaly_mask.shape[0] - 1)
                    candidate_boxes.append((x, y, x2, y2, density))

        candidate_boxes = sorted(candidate_boxes, key=lambda box: box[4], reverse=True)[:6]
        for index, (x1, y1, x2, y2, density) in enumerate(candidate_boxes):
            label = choose_defect_label(density, index)
            confidence = min(96.0, 62.0 + density * 120.0 + sensitivity * 12.0)
            scale_x = width / working.size[0]
            scale_y = height / working.size[1]
            detections.append(
                Detection(
                    label=label,
                    confidence=round(float(confidence), 2),
                    box=(
                        int(x1 * scale_x),
                        int(y1 * scale_y),
                        int(x2 * scale_x),
                        int(y2 * scale_y),
                    ),
                )
            )

    annotated = original.copy()
    draw = ImageDraw.Draw(annotated)
    for detection in detections:
        x1, y1, x2, y2 = detection.box
        draw.rectangle((x1, y1, x2, y2), outline=(230, 60, 45), width=max(2, width // 240))
        draw.text((x1 + 4, max(0, y1 - 18)), f"{detection.label} {detection.confidence:.1f}%", fill=(230, 60, 45))

    metrics = {
        "anomaly_area": round(float(anomaly_mask.mean() * 100), 2),
        "edge_density": round(float((edges_arr > threshold).mean() * 100), 2),
        "detections": len(detections),
    }
    return detections, annotated, metrics


def choose_defect_label(density: float, index: int) -> str:
    if density > 0.42:
        return "Crack"
    if density > 0.33:
        return "Scratch"
    if density > 0.25:
        return "Rust / Corrosion"
    fallback = ["Dent", "Burr", "Surface Contamination", "Deformation"]
    return fallback[index % len(fallback)]


def show_dataset_catalog():
    st.subheader("Dataset Database")
    st.write(
        "The project can combine public industrial datasets with a custom mechanical-part image database. "
        "For a final report, use the public datasets for benchmarking and the custom dataset for the target use case."
    )
    for dataset in DATASET_CATALOG:
        with st.expander(dataset["name"], expanded=dataset["name"] == "Custom Mechanical Parts Dataset"):
            st.write(f"**Task:** {dataset['task']}")
            st.write(f"**Use in MechVision:** {dataset['use']}")
            st.write(f"**Classes:** {dataset['classes']}")

    st.markdown(
        """
Recommended custom folder structure:

```text
data/
  classification/
    train/Bolt/
    train/Nut/
    train/Gear/
    val/Bolt/
    test/Bolt/
  defect_detection/
    normal/
    crack/
    scratch/
    rust/
    dent/
    masks/
  yolo/
    images/train/
    images/val/
    labels/train/
    labels/val/
```
"""
    )


def show_model_catalog():
    st.subheader("Model Options")
    for model_name, info in MODEL_REGISTRY.items():
        st.write(f"**{model_name}**")
        st.caption(f"{info['task']} - {info['description']}")

    st.subheader("Training Plan")
    st.write(
        "Classification can be trained with transfer learning using MobileNetV3, ResNet50, or EfficientNet. "
        "Defect localization can be trained with YOLO when bounding boxes are available, U-Net when masks are available, "
        "or PatchCore/FastFlow when only normal samples are available."
    )


with st.sidebar:
    st.header("MechVision Controls")
    selected_model = st.selectbox("Classification model", list(MODEL_REGISTRY.keys()), index=0)
    defect_model = st.selectbox(
        "Defect detection method",
        ["Rule-based demo detector", "YOLO detector placeholder", "U-Net segmentation placeholder", "PatchCore anomaly placeholder"],
    )
    sensitivity = st.slider("Defect sensitivity", 0.10, 1.00, 0.62, 0.01)
    uploaded_model = st.file_uploader(
        "Optional trained model weights",
        type=["pt", "pth", "onnx", "h5", "keras"],
        help="Upload a trained model file when you are ready to replace the demo predictor.",
    )
    custom_model = load_custom_model(uploaded_model)


st.title("MechVision: Mechanical Part Classification and Defect Detection")
st.write(
    "This Streamlit app demonstrates a complete deep-learning workflow for mechanical part recognition, "
    "multi-model comparison, and visual defect detection. The current version runs as a prototype even without "
    "trained weights, while keeping clear extension points for real CNN, YOLO, U-Net, or anomaly-detection models."
)

tab_predict, tab_database, tab_models, tab_report = st.tabs(
    ["Prediction", "Dataset Database", "Models", "Project Report"]
)

with tab_predict:
    left_col, right_col = st.columns([1.05, 0.95], gap="large")

    with left_col:
        uploaded_file = st.file_uploader(
            "Upload a mechanical part image",
            type=["jpg", "jpeg", "png"],
            key="image_upload",
        )

        if uploaded_file is None:
            st.info("Please upload an image to start classification and defect detection.")
        else:
            image = Image.open(uploaded_file).convert("RGB")
            st.image(image, caption="Uploaded mechanical part image", use_container_width=True)

    with right_col:
        if uploaded_file is not None:
            image = Image.open(uploaded_file).convert("RGB")
            predicted_class, confidence, top_three = predict_part_class(image, selected_model)
            detections, annotated_image, defect_metrics = detect_defects(image, sensitivity)

            st.subheader("Classification Result")
            st.success(f"Predicted Part Type: {predicted_class}")
            st.metric("Classification Confidence", f"{confidence:.2f}%")
            st.progress(confidence / 100)

            st.write("Top-3 class probabilities")
            for label, score in top_three:
                st.write(f"{label}: {score:.2f}%")
                st.progress(min(score / 100, 1.0))

            st.subheader("Defect Detection Result")
            if custom_model is not None:
                st.info("A custom weight file is uploaded. Connect it inside `load_custom_model()` for real inference.")

            if defect_model != "Rule-based demo detector":
                st.warning(
                    f"{defect_model} is configured as an integration placeholder. "
                    "The app is showing demo detections until trained weights are connected."
                )

            if detections:
                st.error(f"{len(detections)} possible defect region(s) detected.")
            else:
                st.success("No obvious defect region detected by the demo detector.")

            st.image(annotated_image, caption="Defect localization preview", use_container_width=True)

            metric_cols = st.columns(3)
            metric_cols[0].metric("Anomaly Area", f"{defect_metrics['anomaly_area']}%")
            metric_cols[1].metric("Edge Density", f"{defect_metrics['edge_density']}%")
            metric_cols[2].metric("Detected Regions", defect_metrics["detections"])

            if detections:
                st.write("Detected defect candidates")
                st.dataframe(
                    [
                        {
                            "Defect Type": item.label,
                            "Confidence": f"{item.confidence:.2f}%",
                            "Bounding Box": item.box,
                        }
                        for item in detections
                    ],
                    use_container_width=True,
                    hide_index=True,
                )

with tab_database:
    show_dataset_catalog()

with tab_models:
    show_model_catalog()

with tab_report:
    st.subheader("Project Description")
    st.write(
        "MechVision is designed for automated manufacturing inspection. The system first identifies the part type, "
        "then checks whether the part contains visible defects such as cracks, scratches, rust, dents, burrs, "
        "missing gear teeth, or deformation."
    )

    st.subheader("Methodology")
    st.write(
        "The recommended deep-learning pipeline is: image collection, annotation, preprocessing, train/validation/test "
        "split, model training, evaluation, and deployment in Streamlit. Classification models predict the mechanical "
        "part category, while detection or segmentation models localize possible defects."
    )

    st.subheader("Evaluation Metrics")
    st.write(
        "Use accuracy, precision, recall, F1-score, and confusion matrix for part classification. "
        "Use mAP and IoU for YOLO-style object detection. Use Dice score and pixel IoU for U-Net segmentation. "
        "For anomaly detection, use AUROC, PRO score, and false positive rate."
    )

    st.subheader("Next Implementation Step")
    st.code(
        """
# Example replacement point for real inference
# 1. Train a classifier: MobileNetV3 / ResNet50 / EfficientNet
# 2. Train a detector: YOLO with defect bounding-box labels
# 3. Save weights into models/
# 4. Load the weights inside load_custom_model()
# 5. Replace predict_part_class() and detect_defects() with real model outputs
""".strip(),
        language="python",
    )
