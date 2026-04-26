import numpy as np
import gradio as gr
import cv2
import torch
from PIL import Image
import time
import tempfile
import os

from infer import load_model, postprocess_mask, DEVICE
from preprocess import IMG_SIZE, imagenet_normalize


model = None


def get_model():
    global model
    if model is None:
        t0 = time.perf_counter()
        print("Loading model weights...", flush=True)
        model = load_model()
        dt = time.perf_counter() - t0
        print(f"Model ready in {dt:.2f}s on {DEVICE}.", flush=True)
    return model


def process_image(image: Image.Image | np.ndarray):
    if image is None:
        return None

    if isinstance(image, Image.Image):
        image = np.array(image.convert("RGB"))

    if image.ndim == 3 and image.shape[2] == 4:
        image = image[:, :, :3]
    elif image.ndim == 2:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)

    orig_h, orig_w = image.shape[:2]
    orig_float = image.astype(np.float32) / 255.0

    resized = cv2.resize(orig_float, (IMG_SIZE, IMG_SIZE))
    resized = imagenet_normalize(resized)

    model_inst = get_model()
    tensor = torch.from_numpy(resized).permute(2, 0, 1).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        if DEVICE == "cuda":
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                logits = model_inst(tensor)
        else:
            logits = model_inst(tensor)

    alpha_small = postprocess_mask(logits)
    alpha = cv2.resize(
        alpha_small.astype(np.float32),
        (orig_w, orig_h),
        interpolation=cv2.INTER_LINEAR,
    )

    extracted = orig_float * alpha[:, :, None]
    extracted = np.clip(extracted * 255, 0, 255).astype(np.uint8)
    extracted = np.ascontiguousarray(extracted)

    # ── Write to a real JPEG file; return the path ─────────────────────────
    # Gradio serves the file directly — h11 never has to guess Content-Length
    tmp = tempfile.NamedTemporaryFile(suffix=".jpg", delete=False)
    tmp.close()
    cv2.imwrite(tmp.name, cv2.cvtColor(extracted, cv2.COLOR_RGB2BGR), 
                [cv2.IMWRITE_JPEG_QUALITY, 95])
    return tmp.name


demo = gr.Interface(
    fn=process_image,
    inputs=gr.Image(type="pil", image_mode="RGB", label="Upload image"),
    outputs=gr.Image(type="filepath", label="Subject-isolated output"),  # ← filepath, not pil
    title="Subject Isolation",
    description="Upload an image. The model will keep only the main subject and black out the background.",
)


if __name__ == "__main__":
    print("Starting Gradio UI...", flush=True)
    demo.launch()