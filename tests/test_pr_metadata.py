"""`.github/scripts/pr_metadata.py` 里标签规则的回归测试。

脚本在 PR-Agent 之前跑，标签打错了后续流程就跟着错，所以这里只锁 `labels_for`
的输入输出，不碰需要 token 的网络部分。
"""

import importlib.util
import json
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parent.parent / ".github" / "scripts" / "pr_metadata.py"


def _load():
    spec = importlib.util.spec_from_file_location("pr_metadata", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


pr_metadata = _load()

# labels_for 跟仓库真实标签取交集；这里把类别全集当 allowed 传进去，
# 先单独锁「按文件路径推类别」这一段，交集行为由下面专门那条用例锁。
ALL_CATEGORIES = {"python", "github_actions", "documentation", "c++"}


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
    assert pr_metadata.labels_for(files, ALL_CATEGORIES) == expected


def test_labels_for_drops_labels_the_repo_does_not_have():
    """交集不是并集：仓库没有的标签不打，标签清单变动不会让脚本硬造标签。"""
    assert pr_metadata.labels_for(["src/a.py"], {"github_actions"}) == []


def test_python_label_does_not_depend_on_mcp_server_prefix():
    """回归：旧规则要求路径以 mcp_server/ 开头，本仓库没有这个目录，
    结果所有 Python 改动都拿不到 python 标签。"""
    assert pr_metadata.labels_for(["src/alert_pusher.py"], ALL_CATEGORIES) == ["python"]


def test_pr_gets_labels_when_the_repo_has_them(tmp_path, monkeypatch):
    """只打仓库真实存在的标签：repo_labels 拿不到就空集，宁可少打也不硬造。"""
    path = tmp_path / "event.json"
    path.write_text(
        json.dumps(
            {
                "pull_request": {
                    "number": 9,
                    "node_id": "PR_kwTEST",
                    "user": {"login": "owner"},
                    "_files": [{"filename": "src/alert_pusher.py"}],
                },
                "repository": {"full_name": "owner/repo", "owner": {"login": "owner"}},
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv("GITHUB_EVENT_PATH", str(path))
    monkeypatch.delenv("DRY_RUN", raising=False)

    calls = []
    monkeypatch.setattr(pr_metadata, "gh", lambda m, p, payload=None: calls.append((m, p, payload)) or 204)
    # 仓库真实标签里只有 python：src/a.py 的改动应只打 python，不打别的
    monkeypatch.setattr(pr_metadata, "gh_json", lambda p: [{"name": "python"}] if "labels" in p else None)

    assert pr_metadata.main() == 0
    assert ("POST", "/repos/owner/repo/issues/9/labels", {"labels": ["python"]}) in calls


def test_pr_gets_no_labels_when_none_of_them_match(tmp_path, monkeypatch):
    """仓库有标签但都不匹配本次改动时绝不硬造：交集为空就不发 POST。"""
    path = tmp_path / "event.json"
    path.write_text(
        json.dumps(
            {
                "pull_request": {
                    "number": 9,
                    "node_id": "PR_kwTEST",
                    "user": {"login": "owner"},
                    "_files": [{"filename": "src/alert_pusher.py"}],
                },
                "repository": {"full_name": "owner/repo", "owner": {"login": "owner"}},
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv("GITHUB_EVENT_PATH", str(path))
    monkeypatch.delenv("DRY_RUN", raising=False)

    calls = []
    monkeypatch.setattr(pr_metadata, "gh", lambda m, p, payload=None: calls.append((m, p, payload)) or 204)
    # 仓库有标签但都不匹配本次改动的类别：PR 改 .py，仓库只有 documentation，
    # 交集应为空——这才能真测到「不硬造标签」，而不是桩返回空集让断言同义反复。
    monkeypatch.setattr(pr_metadata, "gh_json", lambda p: [{"name": "documentation"}] if "labels" in p else [])
    assert pr_metadata.main() == 0
    assert not [c for c in calls if c[0] == "POST"]


@pytest.mark.parametrize(
    ("pr", "expected"),
    [
        ({"head": {"ref": "fix/issue-42"}, "title": "随便"}, 42),
        ({"head": {"ref": "issue_7"}, "title": ""}, 7),
        ({"head": {"ref": "feature/login"}, "title": "修一下 #9 的问题"}, 9),
        ({"head": {"ref": "chore/cleanup"}, "title": "整理脚本"}, 0),
    ],
)
def test_referenced_issue(pr, expected):
    assert pr_metadata.referenced_issue(pr) == expected


def test_closing_issues_only_counts_github_keywords():
    assert pr_metadata.closing_issues("Fixes #3\ncloses #4") == {3, 4}
    # 只是提到编号，不构成关联
    assert pr_metadata.closing_issues("see #5 for context") == set()


def test_pr_body_gets_fixes_line(tmp_path, monkeypatch):
    """「开发」栏只能靠正文里的 closing 关键字建立，所以补一行 Fixes #N。"""
    path = tmp_path / "event.json"
    path.write_text(
        json.dumps(
            {
                "pull_request": {
                    "number": 9,
                    "node_id": "PR_kwTEST",
                    "title": "fix/issue-42 收尾",
                    "head": {"ref": "fix/issue-42"},
                    "body": "改了点东西",
                    "user": {"login": "owner"},
                    "_files": [{"filename": "src/a.py"}],
                },
                "repository": {"full_name": "owner/repo", "owner": {"login": "owner"}},
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv("GITHUB_EVENT_PATH", str(path))
    monkeypatch.delenv("DRY_RUN", raising=False)

    calls = []
    monkeypatch.setattr(pr_metadata, "gh", lambda m, p, payload=None: calls.append((m, p, payload)) or 204)
    monkeypatch.setattr(
        pr_metadata,
        "gh_json",
        lambda p: [] if "milestones" in p else ({"number": 42} if "/issues/42" in p else None),
    )

    assert pr_metadata.main() == 0
    body_patch = [c for c in calls if c[1] == "/repos/owner/repo/pulls/9"]
    assert body_patch[0][2]["body"] == "改了点东西\n\nFixes #42"


def test_existing_fixes_line_is_not_duplicated(tmp_path, monkeypatch):
    path = tmp_path / "event.json"
    path.write_text(
        json.dumps(
            {
                "pull_request": {
                    "number": 9,
                    "node_id": "PR_kwTEST",
                    "title": "收尾",
                    "head": {"ref": "fix/issue-42"},
                    "body": "改了点东西\n\nFixes #42",
                    "user": {"login": "owner"},
                    "_files": [{"filename": "src/a.py"}],
                },
                "repository": {"full_name": "owner/repo", "owner": {"login": "owner"}},
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv("GITHUB_EVENT_PATH", str(path))
    monkeypatch.delenv("DRY_RUN", raising=False)

    calls = []
    monkeypatch.setattr(pr_metadata, "gh", lambda m, p, payload=None: calls.append((m, p, payload)) or 204)
    monkeypatch.setattr(
        pr_metadata,
        "gh_json",
        lambda p: [] if "labels" in p or "milestones" in p else {"number": 42},
    )

    assert pr_metadata.main() == 0
    assert not [c for c in calls if c[1] == "/repos/owner/repo/pulls/9"]
