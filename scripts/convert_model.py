"""Export the Keras classifier to ONNX and compare Keras/ONNX predictions.

Run from the repository root after installing the project conversion dependencies.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import tensorflow as tf
from onnxconverter_common import float16
from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "Models" / "brain_tumor_vgg16.keras"
SAVED_MODEL_DIR = ROOT / "build" / "saved_model"
FP32_ONNX_PATH = ROOT / "build" / "model_fp32.onnx"
FP16_ONNX_PATH = ROOT / "web" / "model" / "model.onnx"
SAMPLES_DIR = ROOT / "samples"
CLASS_NAMES = ("glioma", "meningioma", "notumor", "pituitary")
MEAN_BGR = np.array([103.939, 116.779, 123.68], dtype=np.float32)
IMAGE_EXTENSIONS = {".bmp", ".jpeg", ".jpg", ".png", ".webp"}


def preprocess_image(image_path: Path) -> np.ndarray:
    """Match app.py preprocessing: RGB, 224px resize, BGR, VGG means, no scaling."""
    # app.py uses Pillow's default resize interpolation (bicubic).
    with Image.open(image_path) as image:
        rgb = np.asarray(image.convert("RGB").resize((224, 224)), dtype=np.float32)
    bgr = rgb[..., ::-1]
    return (bgr - MEAN_BGR)[np.newaxis, ...]


def print_prediction(label: str, probabilities: np.ndarray) -> int:
    probabilities = np.asarray(probabilities).squeeze()
    top_index = int(np.argmax(probabilities))
    formatted = ", ".join(
        f"{class_name}={probability:.6f}"
        for class_name, probability in zip(CLASS_NAMES, probabilities)
    )
    print(f"  {label}: {CLASS_NAMES[top_index]} ({formatted})")
    return top_index


def main() -> None:
    SAVED_MODEL_DIR.parent.mkdir(parents=True, exist_ok=True)
    FP16_ONNX_PATH.parent.mkdir(parents=True, exist_ok=True)

    keras_model = tf.keras.models.load_model(MODEL_PATH)
    keras_model.export(str(SAVED_MODEL_DIR))

    subprocess.run(
        [
            sys.executable,
            "-m",
            "tf2onnx.convert",
            "--saved-model",
            str(SAVED_MODEL_DIR),
            "--output",
            str(FP32_ONNX_PATH),
            "--opset",
            "17",
        ],
        check=True,
    )

    fp32_model = onnx.load_model(str(FP32_ONNX_PATH))
    fp16_model = float16.convert_float_to_float16(fp32_model, keep_io_types=True)
    onnx.save_model(fp16_model, str(FP16_ONNX_PATH))

    session = ort.InferenceSession(str(FP16_ONNX_PATH), providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name
    print(f"ONNX input name: {input_name}")

    for image_path in sorted(path for path in SAMPLES_DIR.iterdir() if path.suffix.lower() in IMAGE_EXTENSIONS):
        input_tensor = preprocess_image(image_path)
        keras_probabilities = keras_model.predict(input_tensor, verbose=0)[0]
        onnx_probabilities = session.run(None, {input_name: input_tensor})[0][0]
        print(image_path.name)
        keras_top = print_prediction("Keras", keras_probabilities)
        onnx_top = print_prediction("ONNX fp16", onnx_probabilities)
        if keras_top != onnx_top:
            print("  MISMATCH")

    size_mb = FP16_ONNX_PATH.stat().st_size / (1024 * 1024)
    print(f"Final ONNX file size: {size_mb:.2f} MB")


if __name__ == "__main__":
    main()
