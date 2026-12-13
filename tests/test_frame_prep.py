"""frame_prep 单测：与参考实现逐元素对拍 + 边界用例 + 多线程隔离。"""

import threading

import numpy as np
import pytest

from src.algorithms.frame_prep import (
    FramePreprocessor,
    letterbox_fast,
    letterbox_reference,
)


def test_output_shape_and_dtype():
    prep = FramePreprocessor(dst=640)
    r = prep(np.zeros((1080, 1920, 3), np.uint8))
    assert r.tensor.shape == (3, 640, 640)
    assert r.tensor.dtype == np.float32
    assert r.tensor.flags["C_CONTIGUOUS"]


@pytest.mark.parametrize("h,w", [(1080, 1920), (720, 1280), (480, 640), (640, 640), (1920, 1080)])
def test_matches_reference(h, w):
    img = np.random.randint(0, 255, (h, w, 3), dtype=np.uint8)
    got = FramePreprocessor(dst=640)(img).tensor
    want = letterbox_reference(img, dst=640)
    assert np.array_equal(got, want), f"mismatch at {h}x{w}"


def test_padding_value():
    img = np.zeros((1080, 1920, 3), np.uint8)
    r = FramePreprocessor(dst=640, pad_value=114)(img)
    # 1080x1920 -> 640x360，上下各 140 行填充
    assert r.pad_top == 140 and r.pad_left == 0
    assert np.allclose(r.tensor[:, 0, 0], 114 / 255.0)
    assert np.allclose(r.tensor[:, 639, 0], 114 / 255.0)


def test_channel_order_is_rgb():
    img = np.zeros((640, 640, 3), np.uint8)
    img[..., 0] = 200   # B
    img[..., 1] = 100   # G
    img[..., 2] = 50    # R
    t = FramePreprocessor(dst=640)(img).tensor
    assert np.isclose(t[0, 320, 320], 50 / 255.0)    # R 通道
    assert np.isclose(t[1, 320, 320], 100 / 255.0)
    assert np.isclose(t[2, 320, 320], 200 / 255.0)


def test_to_original_roundtrip():
    img = np.zeros((1080, 1920, 3), np.uint8)
    r = FramePreprocessor(dst=640)(img)
    # 原图 (100, 200) -> dst 坐标
    x, y = 200, 100
    dx = int(x * r.ratio + r.pad_left)
    dy = int(y * r.ratio + r.pad_top)
    ox1, oy1, _, _ = r.to_original([dx, dy, dx + 10, dy + 10])
    assert abs(ox1 - x) <= 2 and abs(oy1 - y) <= 2


def test_empty_frame_raises():
    with pytest.raises(ValueError):
        FramePreprocessor(dst=640)(np.zeros((0, 0, 3), np.uint8))


def test_wrong_channels_raises():
    with pytest.raises(ValueError):
        FramePreprocessor(dst=640)(np.zeros((100, 100), np.uint8))


def test_thread_isolation():
    """多线程并发不得串数据（模块级共享缓冲的经典坑）"""
    prep = FramePreprocessor(dst=640)
    errors = []

    def worker(v):
        img = np.full((480, 640, 3), v, np.uint8)
        for _ in range(20):
            t = prep(img).tensor
            if not np.allclose(t[0, 320, 320], v / 255.0):
                errors.append((v, float(t[0, 320, 320])))

    threads = [threading.Thread(target=worker, args=(v,)) for v in (10, 60, 120, 200)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors, f"线程串数据: {errors[:3]}"


def test_fast_stateless_matches():
    img = np.random.randint(0, 255, (720, 1280, 3), np.uint8)
    assert np.array_equal(letterbox_fast(img).tensor, letterbox_reference(img))
