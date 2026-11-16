# RTMDet历史ORT参考：BGR整图预处理与单类别CPU NMS，不依赖TensorRT。
from pathlib import Path
import hashlib
import json
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
MEAN = np.array([103.53, 116.28, 123.675], dtype=np.float64)
STD = np.array([57.375, 57.12, 58.395], dtype=np.float64)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')


def preprocess(image):
    height, width = image.shape[:2]
    ratio = min(320 / height, 320 / width)
    resized = cv2.resize(
        image,
        (int(width * ratio), int(height * ratio)),
        interpolation=cv2.INTER_LINEAR
    )
    padded = np.full((320, 320, 3), 114, dtype=np.uint8)
    padded[:resized.shape[0], :resized.shape[1]] = resized
    tensor = ((padded - MEAN) / STD).transpose(2, 0, 1)[None]
    return np.ascontiguousarray(tensor, dtype=np.float32), ratio


def iou(box, boxes):
    intersection = np.maximum(0, np.minimum(box[2:], boxes[:, 2:]) - np.maximum(box[:2], boxes[:, :2])).prod(axis=1)
    area = np.maximum(0, box[2:] - box[:2]).prod()
    areas = np.maximum(0, boxes[:, 2:] - boxes[:, :2]).prod(axis=1)
    return intersection / np.maximum(area + areas - intersection, 1e-30)


def postprocess(boxes, scores, ratio, threshold=0.3):
    boxes = np.asarray(boxes, dtype=np.float32).reshape(-1, 4)
    scores = np.asarray(scores, dtype=np.float32).reshape(-1)
    if len(boxes) != len(scores) or not np.isfinite(boxes).all() or not np.isfinite(scores).all():
        raise ValueError('Invalid raw detection tensors')
    # 图内TopK=2100覆盖全部anchor；相同分数按anchor索引稳定排序。
    order = np.argsort(-scores, kind='stable')
    order = order[scores[order] > np.float32(0.05)]
    selected = []
    while len(order) and len(selected) < 200:
        index = order[0]
        selected.append(index)
        remaining = order[1:]
        order = remaining[iou(boxes[index], boxes[remaining]) <= np.float32(0.6)]
    selected = np.asarray(selected[:100], dtype=int)
    selected = selected[scores[selected] > np.float32(threshold)]
    result = np.empty((len(selected), 5), dtype=np.float64)
    result[:, :4] = boxes[selected].astype(np.float64) / ratio
    result[:, 4] = scores[selected]
    return result
