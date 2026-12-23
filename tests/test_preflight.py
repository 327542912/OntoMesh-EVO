"""B 阶段真实运行前置检查：决策未拍板必须 FAIL；决策齐全时全部 PASS。"""
from pathlib import Path

from scripts.preflight_teacher_run import DEFAULT_ADR, DEFAULT_QUESTIONS, run_checks


def _adr_with_route(tmp_path: Path, route: str) -> Path:
    lines = DEFAULT_ADR.read_text(encoding="utf-8").splitlines()
    idx = [i for i, l in enumerate(lines) if l.startswith("- 当前选定路线：") and not l.lstrip().startswith(">")]
    assert len(idx) == 1
    lines[idx[0]] = f"- 当前选定路线：{route}"
    p = tmp_path / "adr.md"
    p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return p


def test_preflight_blocks_when_route_undecided(tmp_path):
    res = run_checks(DEFAULT_QUESTIONS, "undecided", "deepseek-chat", "snap-x", "https://api.deepseek.com/v1", DEFAULT_ADR)
    failed = [r[0] for r in res if not r[1]]
    assert len(failed) == 1 and failed[0].startswith("9.")


def test_preflight_passes_with_route_recorded(tmp_path):
    adr = _adr_with_route(tmp_path, "DEEPSEEK_LOCAL_WEIGHTS")
    res = run_checks(DEFAULT_QUESTIONS, "local", "local-model", "commit-abc", "local", adr)
    assert all(ok for _, ok, _ in res), [r for r in res if not r[1]]
