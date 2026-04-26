import cv2
import numpy as np

IMG_SIZE = 320


def preprocess_image(image_path):

    image = cv2.imread(image_path)
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    image = cv2.resize(image, (IMG_SIZE, IMG_SIZE))

    image = image.astype(np.float32) / 255.0

    return image


def imagenet_normalize(image: np.ndarray) -> np.ndarray:

    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    return (image - mean) / std


def preprocess_mask(mask_path):

    mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)

    mask = cv2.resize(mask, (IMG_SIZE, IMG_SIZE))

    mask = np.where(mask > 127, 1, 0).astype(np.uint8)

    return mask