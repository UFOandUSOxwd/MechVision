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

DATASET_SOURCES = [
    "MVTec AD: industrial anomaly detection and localization benchmark.",
    "NEU Surface Defect Database: steel surface defect classification.",
    "DAGM 2007: textured surface defect detection with masks.",
    "KolektorSDD / KolektorSDD2: industrial surface defect segmentation.",
    "Custom mechanical part image folders for bolt, nut, gear, bearing, shaft, spring, washer, and flange classes.",
]

MODEL_OPTIONS = [
    "MobileNetV3 for lightweight classification.",
    "ResNet50 for a strong transfer-learning classification baseline.",
    "EfficientNet-B0 for efficient classification accuracy.",
    "YOLOv8 or YOLOv11 for defect bounding-box detection.",
    "U-Net for pixel-level defect segmentation.",
    "PatchCore or FastFlow for anomaly detection using normal samples.",
]
