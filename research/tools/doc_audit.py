# -*- coding: utf-8 -*-
"""文档治理审计：启动集体积、活跃文档相对链接、归档与快照完整性。

运行：
  py -3.14 research/tools/doc_audit.py
退出码 0 表示全部通过；任何检查失败返回非 0。
"""
from __future__ import annotations

import hashlib
import pathlib
import re
import subprocess
import sys
import urllib.parse

ROOT = pathlib.Path(__file__).resolve().parents[2]
SNAPSHOT_TAG = "snapshot-pre-refactor-20261218"

# 新对话默认启动集（根入口 + 研究必读 + 知识索引）。
STARTUP = [
    "README.md",
    "AGENTS.md",
    "research/README.md",
    "research/AGENTS.md",
    "research/PRINCIPLES.md",
    "research/STATE.md",
    "research/DECISIONS.md",
    "research/knowledge/INDEX.md",
]
STARTUP_BUDGET_BYTES = 32 * 1024  # 目标：≤32KB（重构前 160.4KB）
MIN_REDUCTION = 0.80

# 重构前默认要读的文档清单（用于计算真实基线体积）。
BASELINE = [
    "README.md",
    "AGENTS.md",
    "research/README.md",
    "research/AGENTS.md",
    "research/RESEARCH_PROGRAM.md",
    "research/RESEARCH_LOG.md",
    "research/dev-03b5e/REPORT.md",
    "research/dev-03b5e/NEXT.md",
    "research/online-learning-20261218/REPORT.md",
    "research/online-learning-20261218/P1B_REPORT.md",
    "research/online-learning-20261218/NEXT.md",
    "research/AUTONOMOUS_LLM_PROGRAM.md",
    "research/ROUTE_DECISION_2026-12-18.md",
    "research/knowledge/README.md",
    "research/knowledge/00-landscape-matrix.md",
    "research/knowledge/01-algorithms-and-optimizers.md",
    "research/knowledge/02-continual-and-online-learning.md",
    "research/knowledge/03-architecture.md",
    "research/knowledge/04-hardware-computing.md",
    "research/knowledge/05-distributed-compute.md",
    "research/knowledge/06-failure-cases-and-open-problems.md",
]

# 归档前文档的冻结副本（与快照逐字节核对）。
SNAPSHOT_COPIES = {
    "research/RESEARCH_PROGRAM.md": "research/archive/docs/pre-refactor-20261218/RESEARCH_PROGRAM.md",
    "research/RESEARCH_LOG.md": "research/archive/docs/pre-refactor-20261218/RESEARCH_LOG.md",
    "research/DIRECTION.md": "research/archive/docs/pre-refactor-20261218/DIRECTION.md",
    "research/AUTONOMOUS_LLM_PROGRAM.md": "research/archive/docs/pre-refactor-20261218/AUTONOMOUS_LLM_PROGRAM.md",
    "research/ROUTE_DECISION_2026-12-18.md": "research/archive/docs/pre-refactor-20261218/ROUTE_DECISION_2026-12-18.md",
    "research/README.md": "research/archive/docs/pre-refactor-20261218/README.md",
    "research/AGENTS.md": "research/archive/docs/pre-refactor-20261218/AGENTS.md",
    "research/knowledge/README.md": "research/archive/docs/pre-refactor-20261218/knowledge/README.md",
    "README.md": "research/archive/docs/pre-refactor-20261218/root/README.md",
    "AGENTS.md": "research/archive/docs/pre-refactor-20261218/root/AGENTS.md",
    "model-lab/README.md": "research/archive/docs/pre-refactor-20261218/model-lab/README.md",
    "model-lab/AGENTS.md": "research/archive/docs/pre-refactor-20261218/model-lab/AGENTS.md",
}
for i, name in enumerate(
    [
        "00-landscape-matrix.md",
        "01-algorithms-and-optimizers.md",
        "02-continual-and-online-learning.md",
        "03-architecture.md",
        "04-hardware-computing.md",
        "05-distributed-compute.md",
        "06-failure-cases-and-open-problems.md",
    ]
):
    SNAPSHOT_COPIES[f"research/knowledge/{name}"] = (
        f"research/archive/docs/pre-refactor-20261218/knowledge/{name}"
    )

LINK_RE = re.compile(r"!?\[[^\]]*\]\(([^)\s]+)(?:\s+\"[^\"]*\")?\)")
FENCE_RE = re.compile(r"^\s*(```|~~~)")


def iter_active_markdown() -> list[pathlib.Path]:
    files: list[pathlib.Path] = []
    # 根文档
    for name in ("README.md", "AGENTS.md"):
        p = ROOT / name
        if p.exists():
            files.append(p)
    # research 除 archive 外的全部 md（含当前实验报告）
    for p in (ROOT / "research").rglob("*.md"):
        rel = p.relative_to(ROOT).as_posix()
        if rel.startswith("research/archive/"):
            continue
        files.append(p)
    # model-lab 除 .venv 与归档备份外的全部 md
    for p in (ROOT / "model-lab").rglob("*.md"):
        if ".venv" in p.parts or "checkpoints" in p.parts:
            continue
        files.append(p)
    return sorted(set(files))


def check_links() -> list[str]:
    errors: list[str] = []
    files = iter_active_markdown()
    for path in files:
        text = path.read_text(encoding="utf-8")
        in_fence = False
        for lineno, line in enumerate(text.splitlines(), 1):
            if FENCE_RE.match(line):
                in_fence = not in_fence
                continue
            if in_fence:
                continue
            for m in LINK_RE.finditer(line):
                target = m.group(1).strip()
                if not target or target.startswith("#"):
                    continue
                if re.match(r"^[a-zA-Z][a-zA-Z0-9+.-]*:", target):
                    continue  # http(s), mailto 等
                if target.startswith("/"):
                    errors.append(f"{path.relative_to(ROOT)}:{lineno} 绝对路径链接: {target}")
                    continue
                target_path = urllib.parse.unquote(target.split("#", 1)[0])
                if not target_path:
                    continue
                resolved = (path.parent / target_path).resolve()
                try:
                    resolved.relative_to(ROOT.resolve())
                except ValueError:
                    errors.append(
                        f"{path.relative_to(ROOT)}:{lineno} 链接越出仓库: {target}"
                    )
                    continue
                if not resolved.exists():
                    errors.append(
                        f"{path.relative_to(ROOT)}:{lineno} 链接失效: {target} -> {resolved}"
                    )
    return errors


def check_startup() -> tuple[list[str], str]:
    errors: list[str] = []
    total = 0
    lines = []
    for rel in STARTUP:
        p = ROOT / rel
        if not p.exists():
            errors.append(f"启动集缺失: {rel}")
            continue
        size = p.stat().st_size
        total += size
        lines.append(f"  {size:6d} B  {rel}")
    if total > STARTUP_BUDGET_BYTES:
        errors.append(
            f"启动集体积 {total} B 超过预算 {STARTUP_BUDGET_BYTES} B"
        )
    baseline_total = None
    try:
        out = subprocess.run(
            ["git", "ls-tree", "-r", SNAPSHOT_TAG, "--", *BASELINE],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=True,
        ).stdout
        sizes = []
        for line in out.splitlines():
            # 100644 blob <sha>\t<path>
            meta, _, path = line.partition("\t")
            sha = meta.split()[2]
            blob = subprocess.run(
                ["git", "cat-file", "-s", sha],
                cwd=ROOT,
                capture_output=True,
                text=True,
                check=True,
            ).stdout.strip()
            sizes.append(int(blob))
        if len(sizes) == len(BASELINE):
            baseline_total = sum(sizes)
    except Exception as exc:  # git 不可用或 tag 缺失时给出提示，但不伪造基线
        errors.append(f"无法从快照计算基线体积: {exc}")
    summary = "\n".join(lines)
    if baseline_total:
        reduction = 1.0 - total / baseline_total
        summary += (
            f"\n  当前启动集 {total} B ({total/1024:.1f} KB); "
            f"快照基线 {baseline_total} B ({baseline_total/1024:.1f} KB); "
            f"压缩 {reduction*100:.1f}%"
        )
        if reduction < MIN_REDUCTION:
            errors.append(
                f"启动集压缩率 {reduction*100:.1f}% < 要求 {MIN_REDUCTION*100:.0f}%"
            )
    else:
        summary += f"\n  当前启动集 {total} B ({total/1024:.1f} KB)"
    return errors, summary


def check_archive() -> list[str]:
    errors: list[str] = []
    archive = ROOT / "research" / "archive"
    readme = archive / "README.md"
    if not readme.exists():
        return ["缺少 research/archive/README.md"]
    text = readme.read_text(encoding="utf-8")
    exp_dir = archive / "experiments"
    exp_dirs = sorted(p.name for p in exp_dir.iterdir() if p.is_dir())
    if not exp_dirs:
        errors.append("归档实验目录为空")
    for name in exp_dirs:
        if name not in text:
            errors.append(f"归档实验未在 archive/README.md 登记: {name}")
    # 每个历史实验应至少保留一个文件（报告或原始数据/源码）
    for name in exp_dirs:
        if not any((exp_dir / name).rglob("*.*")):
            errors.append(f"归档实验目录为空: {name}")
    # 冻结副本与快照逐字节比较
    for old_path, copy_rel in SNAPSHOT_COPIES.items():
        copy_path = ROOT / copy_rel
        if not copy_path.exists():
            errors.append(f"缺少旧文档冻结副本: {copy_rel}")
            continue
        try:
            blob = subprocess.run(
                ["git", "show", f"{SNAPSHOT_TAG}:{old_path}"],
                cwd=ROOT,
                capture_output=True,
                check=True,
            ).stdout
        except Exception as exc:
            errors.append(f"无法读取快照 {old_path}: {exc}")
            continue
        if (
            hashlib.sha256(blob.replace(b"\r\n", b"\n")).digest()
            != hashlib.sha256(copy_path.read_bytes().replace(b"\r\n", b"\n")).digest()
        ):
            errors.append(f"旧文档副本与快照不一致: {copy_rel}")
    # 快照 tag / 备份分支存在
    for ref in (f"refs/tags/{SNAPSHOT_TAG}", "refs/heads/archive/pre-refactor-20261218"):
        r = subprocess.run(
            ["git", "rev-parse", "--verify", "--quiet", ref],
            cwd=ROOT,
            capture_output=True,
        )
        if r.returncode != 0:
            errors.append(f"缺少可恢复快照引用: {ref}")
    # 校验归档文件总量（防止意外丢档：应明显大于当前研究文档）
    archived = sum(
        p.stat().st_size for p in (ROOT / "research" / "archive").rglob("*") if p.is_file()
    )
    if archived < 20 * 1024 * 1024:
        errors.append(f"归档体积异常偏小: {archived} B")
    return errors


def main() -> int:
    all_errors: list[str] = []
    link_errors = check_links()
    all_errors += link_errors
    startup_errors, startup_summary = check_startup()
    all_errors += startup_errors
    archive_errors = check_archive()
    all_errors += archive_errors

    print("== 启动集体积 ==")
    print(startup_summary)
    print("\n== 活跃文档链接 ==")
    print(f"检查文件数: {len(iter_active_markdown())}; 失效链接数: {len(link_errors)}")
    print("\n== 归档与快照 ==")
    print(f"归档实验目录数: {len(list((ROOT / 'research' / 'archive' / 'experiments').iterdir()))}")
    print(f"归档错误数: {len(archive_errors)}")
    if all_errors:
        print("\n== 失败项 ==")
        for e in all_errors:
            print(f"  - {e}")
        return 1
    print("\n全部检查通过。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
