import numpy as np
from PIL import Image

IMG_SIZE = (224, 224)

LABELS = ['angry', 'disgust', 'fear', 'happy', 'neutral', 'sad', 'surprise']


def preprocess_image_bytes(image_bytes):
    img = Image.open(image_bytes).convert('RGB')
    img = img.resize(IMG_SIZE)
    arr = np.array(img).astype('float32') / 255.0
    arr = np.expand_dims(arr, axis=0)
    return arr


def decode_prediction(preds):
    idx = int(np.argmax(preds))
    prob = float(np.max(preds))
    return LABELS[idx], prob
