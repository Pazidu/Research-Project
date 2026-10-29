
# EXPERIMENT 1: Aspect-ratio-preserving resize + padding

import os
import tensorflow as tf
import numpy as np
import pandas as pd

SEED = 42
IMG_SIZE = 188
BATCH_SIZE = 16
EPOCHS = 100
LEARNING_RATE = 1e-4
FOLDS = 5
TARGET_SENSITIVITY = 0.85

SOURCE_DIR = "/content/drive/MyDrive/UMCG"

# IMPORTANT: separate folder; do not overwrite baseline results
OUTPUT_DIR = (
    "/content/drive/MyDrive/Models/"
    "clinical_dual_aspect_ratio_pad"
)

os.makedirs(OUTPUT_DIR, exist_ok=True)

tf.keras.utils.set_random_seed(SEED)

print("Experiment: Aspect-ratio-preserving resize + padding")
print("Image size:", IMG_SIZE, "x", IMG_SIZE)
print("Output folder:", OUTPUT_DIR)


def load_image(path, label):
    # Read image
    image_bytes = tf.io.read_file(path)
    image = tf.io.decode_image(
        image_bytes,
        channels=3,
        expand_animations=False
    )
    image.set_shape([None, None, 3])

    # Convert to float32 while keeping pixel values in [0, 255],
    # consistent with the usual EfficientNet preprocessing pipeline
    image = tf.cast(image, tf.float32)

    # Preserve aspect ratio and pad to IMG_SIZE x IMG_SIZE.
    # Unlike direct resizing, this avoids stretching the image.
    image = tf.image.resize_with_pad(
        image,
        target_height=IMG_SIZE,
        target_width=IMG_SIZE,
        method="bilinear",
        antialias=True
    )

    # Generate Sobel edges from the padded RGB image
    gray = tf.image.rgb_to_grayscale(image)
    edges = tf.image.sobel_edges(gray)

    # Sobel output shape: [height, width, 1, 2]
    # Convert to a single-channel edge magnitude image
    gx = edges[..., 0]
    gy = edges[..., 1]
    edge_magnitude = tf.sqrt(
        tf.square(gx) + tf.square(gy) + 1e-8
    )

    # Shape: [188, 188, 1]
    edge_magnitude = tf.squeeze(edge_magnitude, axis=-1)

    # Keep edge input in a stable numeric range
    edge_magnitude = tf.math.divide_no_nan(
        edge_magnitude,
        tf.reduce_max(edge_magnitude)
    )

    edge_magnitude = tf.expand_dims(edge_magnitude, axis=-1)

    image = tf.ensure_shape(
        image, [IMG_SIZE, IMG_SIZE, 3]
    )
    edge_magnitude = tf.ensure_shape(
        edge_magnitude, [IMG_SIZE, IMG_SIZE, 1]
    )

    label = tf.cast(label, tf.float32)

    return (image, edge_magnitude), label


# Find one image from each class
mel_dir = os.path.join(SOURCE_DIR, "melanoma")
nonmel_dir = os.path.join(SOURCE_DIR, "non_melanoma")

mel_files = [
    os.path.join(mel_dir, f)
    for f in os.listdir(mel_dir)
    if f.lower().endswith((".jpg", ".jpeg", ".png"))
]

nonmel_files = [
    os.path.join(nonmel_dir, f)
    for f in os.listdir(nonmel_dir)
    if f.lower().endswith((".jpg", ".jpeg", ".png"))
]

assert mel_files and nonmel_files, "Could not find images in both classes."

for path, label in [(mel_files[0], 0), (nonmel_files[0], 1)]:
    (rgb, edge), y = load_image(
        tf.constant(path), tf.constant(label)
    )

    print("\nFile:", os.path.basename(path))
    print("Label:", y.numpy())
    print("RGB shape:", rgb.shape)
    print("Edge shape:", edge.shape)
    print("RGB range:", float(tf.reduce_min(rgb)),
          "to", float(tf.reduce_max(rgb)))
    print("Edge range:", float(tf.reduce_min(edge)),
          "to", float(tf.reduce_max(edge)))
    print("All RGB values finite:",
          bool(tf.reduce_all(tf.math.is_finite(rgb))))
    print("All edge values finite:",
          bool(tf.reduce_all(tf.math.is_finite(edge))))

