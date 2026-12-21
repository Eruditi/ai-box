# 贡献指南

欢迎参与 ai-box！修 bug、补文档、加算法，都欢迎。错字和文档修正直接提 PR，不用先开 issue。

## 本地跑起来

- Python 3.10+，先 `pip install -r requirements.txt`
- 标准版按 [部署使用手册](部署使用手册.md) 走，高性能版看 [高性能硬件部署手册](高性能硬件部署手册.md)
- 没有摄像头也能开发：Web 界面起来后可以先看配置页和告警列表

## 改代码的规矩

- 新算法放 `src/algorithms/`，并在 `algorithm_manager.py` 的算法配置里登记，ID 不要和现有 1–69 冲突
- 插件走 `src/plugin_sdk.py` 的接口，`plugins/example_algorithm/` 是可直接照抄的最小例子
- 路径、端口、模型权重位置都从 `config/settings.yaml` 读，不要写死在代码里

## 提 PR 前自检

- PR 描述说清楚改了什么、为什么改
- 改到用法的，README 或对应手册同步更新
- 跑一遍测试：`python -m pytest tests -q`
- 顺手确认 `python -m compileall -q src scripts tests` 没有语法错
- 中文或英文均可

## PR 上的自动评审

PR 打开或更新后会自动跑一次评审，给出改动摘要和可能的 bug 提示。评审意见只作参考，不阻塞合并；不同意的直接回帖说明原因即可，不用为了让提示消失去改代码。

## 报 bug

开 issue 时附上：操作系统、Python 版本、显卡与驱动（GPU 相关问题时）、复现步骤和报错原文。算法类问题最好带一张能复现的截图或视频帧。
