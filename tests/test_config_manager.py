#!/usr/bin/env python3
"""
单元测试 - 配置管理器
回调出错时要记日志并吞掉异常，不能把异常抛回给改配置的调用方
"""

import logging
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'src'))

from config_manager import ConfigManager


def test_callback_error_is_logged_not_raised(tmp_path, caplog):
    """回调抛异常只写日志：旧代码缺 import logging，这里会冒出 NameError"""
    manager = ConfigManager(str(tmp_path / 'config.yaml'))

    def boom(_config):
        raise RuntimeError('boom')

    manager.add_callback(boom)

    with caplog.at_level(logging.ERROR):
        manager.set('camera.fps', 15)

    assert manager.get('camera.fps') == 15
    assert 'Error in config callback' in caplog.text
