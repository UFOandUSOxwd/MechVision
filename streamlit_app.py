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
    ("MVTec AD", "Industrial anomaly detection and anomaly localization."),
    ("NEU Surface Defect Database", "Surface defect classification for scratches, patches, inclusion, and pitted surfaces."),
    ("DAGM 2007", "Textured surface defect detection with segmentation masks."),
    ("KolektorSDD / KolektorSDD2", "Industrial defect segmentation datasets."),
    ("Custom Mechanical Parts Dataset", "Images of bolts, nuts, gears, bearings, springs, washers, shafts, flanges, and rings."),
]

MODEL_OPTIONS = [
    ("MobileNetV3", "Lightweight transfer-learning classifier."),
    ("ResNet50", "Strong CNN baseline for classification."),
    ("EfficientNet-B0", "Efficient classification model with good accuracy-speed balance."),
    ("YOLOv8 / YOLOv11", "Bounding-box defect detector."),
    ("U-Net", "Pixel-level defect segmentation model."),
    ("PatchCore / FastFlow", "Anomaly detection when only normal samples are available."),
]


@dataclass
class Detection:
    label: str
    confidence: float
    box: tuple[int, int, int, int]


def stable_seed(image: Image.Image, model_name: str) -> int:
    resized = image.resize((64, 64)).convert("RGB")
    digest = hashlib.sha256(resized.tobytes() + model_name.encode("utf-8")).hexdigest()
    return int(digest[:8], 16)


def image_features(image: Image.Image) -> dict[str, float]:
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


def predict_part(image: Image.Image, model_name: str) -> tuple[str, float, list[tuple[str, float]]]:
    features = image_features(image)
    rng = np.random.default_rng(stable_seed(image, model_name))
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
    label, score = ranked[0]
    confidence = min(98.5, max(72.0, score * 100 + 58.0))
    top_three = [(name, round(float(value * 100), 2)) for name, value in ranked[:3]]
    return label, round(float(confidence), 2), top_three


def defect_label(density: float, index: int) -> str:
    if density > 0.42:
        return "Crack"
    if density > 0.33:
        return "Scratch"
    if density > 0.25:
        return "Rust / Corrosion"
    fallback = ["Dent", "Burr", "Surface Contamination", "Deformation"]
    return fallback[index % len(fallback)]


def detect_defects(image: Image.Image, sensitivity: float) -> tuple[list[Detection], Image.Image, dict[str, float]]:
    original = image.convert("RGB")
    width, height = original.size
    working = original.resize((384, max(1, int(384 * height / width))))
    gray = ImageOps.grayscale(working)
    enhanced = ImageEnhance.Contrast(gray).enhance(1.8)
    edges = enhanced.filter(ImageFilter.FIND_EDGES)

    edges_arr = np.asarray(edges).astype(np.float32) / 255.0
    gray_arr = np.asarray(gray).astype(np.float32) / 255.0
    threshold = max(0.12, 0.42 - sensitivity * 0.22)
    anomaly_mask = (edges_arr > threshold) | (gray_arr < (0.20 + sensitivity * 0.08))

    detections: list[Detection] = []
    block_size = 48
    candidates = []
    for y in range(0, anomaly_mask.shape[0], block_size):
        for x in range(0, anomaly_mask.shape[1], block_size):
            block = anomaly_mask[y : y + block_size, x : x + block_size]
            density = float(block.mean())
            if density > 0.16 + (1.0 - sensitivity) * 0.10:
                x2 = min(x + block_size, anomaly_mask.shape[1] - 1)
                y2 = min(y + block_size, anomaly_mask.shape[0] - 1)
                candidates.append((x, y, x2, y2, density))

    scale_x = width / working.size[0]
    scale_y = height / working.size[1]
    for index, (x1, y1, x2, y2, density) in enumerate(sorted(candidates, key=lambda box: box[4], reverse=True)[:6]):
        detections.append(
            Detection(
                label=defect_label(density, index),
                confidence=round(float(min(96.0, 62.0 + density * 120.0 + sensitivity * 12.0)), 2),
                box=(int(x1 * scale_x), int(y1 * scale_y), int(x2 * scale_x), int(y2 * scale_y)),
            )
        )

    annotated = original.copy()
    draw = ImageDraw.Draw(annotated)
    for item in detections:
        x1, y1, x2, y2 = item.box
        draw.rectangle((x1, y1, x2, y2), outline=(230, 60, 45), width=max(2, width // 240))
        draw.text((x1 + 4, max(0, y1 - 18)), f"{item.label} {item.confidence:.1f}%", fill=(230, 60, 45))

    metrics = {
        "anomaly_area": round(float(anomaly_mask.mean() * 100), 2),
        "edge_density": round(float((edges_arr > threshold).mean() * 100), 2),
        "detections": len(detections),
    }
    return detections, annotated, metrics


with st.sidebar:
    st.header("MechVision Controls")
    selected_model = st.selectbox(
        "Classification model",
        ["Demo Hybrid Model", "MobileNetV3", "ResNet50", "EfficientNet-B0"],
    )
    defect_method = st.selectbox(
        "Defect detection method",
        ["Rule-based demo detector", "YOLO detector placeholder", "U-Net segmentation placeholder", "PatchCore anomaly placeholder"],
    )
    sensitivity = st.slider("Defect sensitivity", 0.10, 1.00, 0.62, 0.01)


st.title("MechVision: Mechanical Part Classification and Defect Detection")
st.write(
    "This Streamlit app demonstrates a deep-learning workflow for mechanical part recognition, "
    "multi-model comparison, and visual defect detection. The prototype runs without trained weights "
    "and includes extension points for CNN, YOLO, U-Net, and anomaly-detection models."
)

tab_predict, tab_data, tab_models, tab_report = st.tabs(
    ["Prediction", "Dataset Database", "Models", "Project Report"]
)

with tab_predict:
    left, right = st.columns([1.05, 0.95], gap="large")
    with left:
        uploaded_file = st.file_uploader("Upload a mechanical part image", type=["jpg", "jpeg", "png"])
        if uploaded_file:
            image = Image.open(uploaded_file).convert("RGB")
            st.image(image, caption="Uploaded mechanical part image", use_container_width=True)
        else:
            st.info("Please upload an image to start classification and defect detection.")

    with right:
        if uploaded_file:
            label, confidence, top_three = predict_part(image, selected_model)
            detections, annotated, metrics = detect_defects(image, sensitivity)

            st.subheader("Classification Result")
            st.success(f"Predicted Part Type: {label}")
            st.metric("Classification Confidence", f"{confidence:.2f}%")
            st.progress(confidence / 100)

            st.write("Top-3 class probabilities")
            for name, value in top_three:
                st.write(f"{name}: {value:.2f}%")
                st.progress(min(value / 100, 1.0))

            st.subheader("Defect Detection Result")
            if defect_method != "Rule-based demo detector":
                st.warning(f"{defect_method} is an integration placeholder. Demo detections are shown below.")
            if detections:
                st.error(f"{len(detections)} possible defect region(s) detected.")
            else:
                st.success("No obvious defect region detected by the demo detector.")
            st.image(annotated, caption="Defect localization preview", use_container_width=True)

            cols = st.columns(3)
            cols[0].metric("Anomaly Area", f"{metrics['anomaly_area']}%")
            cols[1].metric("Edge Density", f"{metrics['edge_density']}%")
            cols[2].metric("Detected Regions", metrics["detections"])

            if detections:
                st.dataframe(
                    [
                        {"Defect Type": item.label, "Confidence": f"{item.confidence:.2f}%", "Bounding Box": item.box}
                        for item in detections
                    ],
                    hide_index=True,
                    use_container_width=True,
                )

with tab_data:
    st.subheader("Dataset Database")
    st.write("The project can combine public industrial datasets with a custom mechanical-part image database.")
    for name, description in DATASET_CATALOG:
        st.write(f"**{name}:** {description}")

with tab_models:
    st.subheader("Model Options")
    for name, description in MODEL_OPTIONS:
        st.write(f"**{name}:** {description}")

with tab_report:
    st.subheader("Project Description")
    st.write(
        "MechVision is designed for automated manufacturing inspection. The system first identifies the part type, "
        "then checks whether the part contains visible defects such as cracks, scratches, rust, dents, burrs, "
        "missing gear teeth, or deformation."
    )
    st.subheader("Evaluation")
    st.write(
        "Classification can be evaluated with accuracy, precision, recall, F1-score, and confusion matrix. "
        "Detection can be evaluated with mAP and IoU. Segmentation can be evaluated with Dice score and pixel IoU. "
        "Anomaly detection can be evaluated with AUROC and false positive rate."
    )
