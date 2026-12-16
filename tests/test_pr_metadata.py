"""`.github/scripts/pr_metadata.py` 里标签规则的回归测试。

脚本在 PR-Agent 之前跑，标签打错了后续流程就跟着错，所以这里只锁 `labels_for`
的输入输出，不碰需要 token 的网络部分。
"""

import importlib.util
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parent.parent / ".github" / "scripts" / "pr_metadata.py"


def _load():
    spec = importlib.util.spec_from_file_location("pr_metadata", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


pr_metadata = _load()


@pytest.mark.parametrize(
    ("files", "expected"),
    [
        # Python 改动分布在 src/ scripts/ plugins/ 下，都要能打上 python 标签
        (["src/algorithms/behavior_alert.py"], ["python"]),
        (["src/camera_manager.py"], ["python"]),
        (["scripts/install.sh", "scripts/performance_test.py"], ["python"]),
        (["plugins/example_algorithm/algorithm.py"], ["python"]),
        # .github/ 下的脚本优先算工作流改动
        ([".github/scripts/pr_metadata.py"], ["github_actions"]),
        ([".github/workflows/validate.yml"], ["github_actions"]),
        (["README.md"], ["documentation"]),
        (["README.md", "src/ai_provider.py"], ["documentation", "python"]),
        # 其余文件不该被贴上任何标签
        (["config/settings.yaml", "yolov8n.pt"], []),
        (["requirements.txt"], []),
        ([], []),
    ],
)
def test_labels_for(files, expected):
    assert pr_metadata.labels_for(files) == expected


def test_python_label_does_not_depend_on_mcp_server_prefix():
    """回归：旧规则要求路径以 mcp_server/ 开头，本仓库没有这个目录，
    结果所有 Python 改动都拿不到 python 标签。"""
    assert pr_metadata.labels_for(["src/alert_pusher.py"]) == ["python"]
