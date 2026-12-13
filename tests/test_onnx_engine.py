"""onnx_engine 纯逻辑单测：decode / NMS 不依赖模型文件。"""

import numpy as np
import pytest

from src.algorithms.onnx_engine import decode_yolov8, nms_boxes


def _make_output(boxes_cxcywh, cls_scores, layout="cn"):
    """构造 YOLOv8 原始输出。boxes: [(cx,cy,w,h), ...], cls_scores: [(cid, score), ...]"""
    n = len(boxes_cxcywh)
    nc = 80
    buf = np.zeros((4 + nc, n), np.float32)
    for i, b in enumerate(boxes_cxcywh):
        buf[:4, i] = b
    for i, (cid, s) in enumerate(cls_scores):
        buf[4 + cid, i] = s
    return buf[None, ...] if layout == "cn" else buf.T[None, ...]


def test_decode_basic():
    out = _make_output([(320, 320, 100, 200)], [(0, 0.9)])
    boxes, scores, cids = decode_yolov8(out, 0.25)
    assert len(boxes) == 1
    assert cids[0] == 0
    assert scores[0] == pytest.approx(0.9, abs=1e-5)
    assert boxes[0].tolist() == pytest.approx([270, 220, 370, 420], abs=1e-3)


def test_decode_transposed_layout():
    """(1, N, 84) 布局也要能解"""
    boxes_c = [(320, 320, 100, 200)]
    scores_c = [(0, 0.8)]
    buf = np.zeros((1, 1, 84), np.float32)
    buf[0, 0, :4] = boxes_c[0]
    buf[0, 0, 4] = 0.8
    b, s, c = decode_yolov8(buf, 0.25)
    assert len(b) == 1 and c[0] == 0


def test_decode_filters_low_conf():
    out = _make_output(
        [(100, 100, 20, 20), (300, 300, 20, 20)],
        [(0, 0.9), (2, 0.05)],
    )
    boxes, scores, cids = decode_yolov8(out, 0.25)
    assert len(boxes) == 1 and cids[0] == 0


def test_decode_empty():
    out = _make_output([(100, 100, 10, 10)], [(0, 0.01)])
    boxes, scores, cids = decode_yolov8(out, 0.5)
    assert len(boxes) == 0 and len(scores) == 0


def test_nms_suppresses_overlap():
    boxes = np.array([[0, 0, 100, 100], [5, 5, 105, 105], [500, 500, 600, 600]], np.float32)
    scores = np.array([0.9, 0.8, 0.7], np.float32)
    cids = np.array([0, 0, 0], np.int64)
    keep = nms_boxes(boxes, scores, cids, iou_threshold=0.5)
    assert 0 in keep and 2 in keep and 1 not in keep


def test_nms_keeps_different_classes():
    boxes = np.array([[0, 0, 100, 100], [5, 5, 105, 105]], np.float32)
    scores = np.array([0.9, 0.8], np.float32)
    cids = np.array([0, 1], np.int64)   # 不同类别不互相抑制
    keep = nms_boxes(boxes, scores, cids, iou_threshold=0.5)
    assert len(keep) == 2


def test_nms_empty():
    keep = nms_boxes(np.zeros((0, 4), np.float32), np.zeros(0, np.float32),
                     np.zeros(0, np.int64))
    assert len(keep) == 0
