"""YOLOv8 ONNX 直连推理引擎

为什么需要它：ultralytics 的 `model(frame)` 会在内部重做 letterbox/归一化，
外部优化好的预处理会被覆盖。要真正用上 frame_prep 的融合预处理，必须绕过
ultralytics 高层 API，直接用 onnxruntime 推理。

与现有 YOLOEngine.detect() 的输出格式完全一致：
    [{'bbox': [x1, y1, x2, y2], 'confidence': float,
      'class_id': int, 'class_name': str}, ...]

准备模型（一次性）：
    yolo export model=yolov8n.pt format=onnx opset=12 simplify=True

用法：
    eng = OnnxYOLOEngine("models/yolo/yolov8n.onnx")
    dets = eng.detect(frame_bgr, conf=0.25)
"""

import logging
import os
from typing import Dict, List, Optional

import cv2
import numpy as np

from .frame_prep import FramePreprocessor

try:
    import onnxruntime as ort
except ImportError:  # 允许在没有 onnxruntime 的环境里 import 本模块
    ort = None


COCO_CLASSES = [
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck",
    "boat", "traffic light", "fire hydrant", "stop sign", "parking meter", "bench",
    "bird", "cat", "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra",
    "giraffe", "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee",
    "skis", "snowboard", "sports ball", "kite", "baseball bat", "baseball glove",
    "skateboard", "surfboard", "tennis racket", "bottle", "wine glass", "cup",
    "fork", "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange",
    "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch",
    "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse",
    "remote", "keyboard", "cell phone", "microwave", "oven", "toaster", "sink",
    "refrigerator", "book", "clock", "vase", "scissors", "teddy bear", "hair drier",
    "toothbrush",
]


def decode_yolov8(output: np.ndarray, conf_threshold: float = 0.25):
    """把 YOLOv8 原始输出解码成 (boxes_xyxy_in_dst, scores, class_ids)

    兼容 (1, 84, N) 与 (1, N, 84) 两种布局：以较小的那一维判定通道数。
    """
    # 只去 batch 维：用 squeeze 会在 anchor 数为 1 时把该维也压掉，变成 1 维
    pred = output[0] if output.ndim == 3 else output
    if pred.ndim != 2:
        raise ValueError(f"unexpected output shape: {output.shape}")
    # 通道数（4 + 类别数）总是 84/85 这类小数字，放前面
    if pred.shape[0] > pred.shape[1]:
        pred = pred.T

    boxes_cxcywh = pred[:, :4]
    scores_all = pred[:, 4:]
    class_ids = scores_all.argmax(axis=1)
    scores = scores_all[np.arange(len(class_ids)), class_ids]

    keep = scores >= conf_threshold
    if not keep.any():
        empty = np.zeros((0, 4), np.float32)
        return empty, np.zeros((0,), np.float32), np.zeros((0,), np.int64)

    b = boxes_cxcywh[keep]
    cx, cy, w, h = b[:, 0], b[:, 1], b[:, 2], b[:, 3]
    boxes_xyxy = np.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], axis=1)
    return boxes_xyxy.astype(np.float32), scores[keep], class_ids[keep]


def nms_boxes(boxes_xyxy: np.ndarray, scores: np.ndarray,
              class_ids: np.ndarray, iou_threshold: float = 0.45):
    """按类别分组做 NMS，返回保留索引（与输入同序）"""
    keep_idx = []
    for cid in np.unique(class_ids):
        mask = class_ids == cid
        idx = np.where(mask)[0]
        b = boxes_xyxy[idx]
        xywh = np.stack(
            [b[:, 0], b[:, 1], b[:, 2] - b[:, 0], b[:, 3] - b[:, 1]], axis=1
        ).tolist()
        picked = cv2.dnn.NMSBoxes(xywh, scores[idx].tolist(),
                                  score_threshold=0.0, nms_threshold=iou_threshold)
        if len(picked) == 0:
            continue
        keep_idx.extend(idx[np.array(picked).reshape(-1)].tolist())
    return np.array(sorted(keep_idx), dtype=np.int64)


class OnnxYOLOEngine:
    """onnxruntime 直连的 YOLOv8 检测器，输出格式与 YOLOEngine 一致。"""

    def __init__(self, model_path: str, imgsz: int = 640,
                 conf_threshold: float = 0.25, iou_threshold: float = 0.45,
                 providers: Optional[List[str]] = None):
        if ort is None:
            raise ImportError("需要 onnxruntime: pip install onnxruntime")
        if not os.path.exists(model_path):
            raise FileNotFoundError(
                f"{model_path} 不存在。先导出: yolo export model=yolov8n.pt format=onnx"
            )
        self.model_path = model_path
        self.imgsz = imgsz
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold
        self.names = {i: n for i, n in enumerate(COCO_CLASSES)}
        self.prep = FramePreprocessor(dst=imgsz)

        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.session = ort.InferenceSession(
            model_path, sess_options=opts, providers=providers or ort.get_available_providers()
        )
        self.input_name = self.session.get_inputs()[0].name
        logging.info(
            f"[OnnxYOLO] 加载 {model_path} providers={self.session.get_providers()}"
        )

    def detect(self, frame: np.ndarray, classes: Optional[List[int]] = None,
               conf: Optional[float] = None) -> List[Dict]:
        conf = self.conf_threshold if conf is None else conf
        r = self.prep(frame)

        out = self.session.run(None, {self.input_name: r.tensor[None, ...]})[0]
        boxes, scores, class_ids = decode_yolov8(out, conf)

        detections: List[Dict] = []
        if len(boxes) == 0:
            return detections

        keep = nms_boxes(boxes, scores, class_ids, self.iou_threshold)
        for i in keep:
            cid = int(class_ids[i])
            if classes is not None and cid not in classes:
                continue
            box = r.to_original(boxes[i].tolist())
            h, w = frame.shape[:2]
            box = [
                max(0, min(box[0], w - 1)), max(0, min(box[1], h - 1)),
                max(0, min(box[2], w - 1)), max(0, min(box[3], h - 1)),
            ]
            detections.append({
                "bbox": box,
                "confidence": float(scores[i]),
                "class_id": cid,
                "class_name": self.names.get(cid, str(cid)),
            })
        return detections

    def get_model_info(self) -> Dict:
        return {
            "backend": "onnxruntime",
            "model_path": self.model_path,
            "imgsz": self.imgsz,
            "providers": self.session.get_providers(),
        }
