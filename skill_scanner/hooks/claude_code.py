# Copyright 2026 gruckion
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# SPDX-License-Identifier: Apache-2.0

"""
Claude Code install gate for agent skills.

``skill-scanner-claude-hook`` is a PreToolUse hook. It denies Bash commands that
install a skill and names the command to use instead.

``skill-scanner-install`` fetches a skill, scans it, and copies the scanned files
into the skills folder. Scanning first and then running ``npx skills add`` would
download the skill a second time, and a host can serve different files then.

Hook setup, in ``~/.claude/settings.json``::

    {"hooks": {"PreToolUse": [{"matcher": "Bash", "hooks": [
        {"type": "command", "command": "skill-scanner-claude-hook",
         "timeout": 10, "onFailure": "block"}]}]}}
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import shutil
import sys
from contextlib import nullcontext
from pathlib import Path

_SKILLS_DIR = r"\.(?:claude|agents|codex|cursor)/skills\b"
_START = r"(?:^|[\n;&|(`])\s*(?:\w+=\S*\s+)*"
_RUNNER = r"\b(?:npx|bunx|pnpx|(?:pnpm|yarn)\s+dlx|(?:npm|pnpm)\s+exec|bun\s+x)\s+(?:-\S*\s+)*"
_INSTALLER = re.compile(
    rf"(?:{_START}|{_RUNNER})(?:\S*/)?(?:"
    r"skills(?:@\S+)?\s+(?:-\S+\s+)*(?:add|a|install|i|update|upgrade|use|sync|experimental_\w+)"
    r"|(?:skillkit|openskills|clawhub)(?:@\S+)?\s+(?:-\S+\s+)*(?:add|install|i|update|sync)"
    r"|gh\s+skills?\s+(?:install|update)"
    r")(?![\w-])"
)
_FETCH = re.compile(rf"{_START}(?:sudo\s+)?(?:curl|wget|unzip|tar|git\s+(?:-\S+\s+)*clone)\b")
_COPY_COMMANDS = {"cp", "mv", "ln", "rsync", "ditto"}


def _copies_new_skill(command: str) -> bool:
    """True when a copy, move or link command creates an entry in a skills folder."""
    for segment in re.split(r"&&|\|\||[;|\n]", command):
        try:
            words = shlex.split(segment)
        except ValueError:
            words = segment.split()
        if not words or Path(words[0]).name not in _COPY_COMMANDS:
            continue
        target = re.search(rf"^(.*{_SKILLS_DIR})(?:/([^/]+))?", words[-1])
        if target is None:
            continue
        # A change inside a skill that is already installed is an edit, not an install.
        root, name = target.groups()
        if not name or not (Path(os.path.expandvars(root)).expanduser() / name / "SKILL.md").exists():
            return True
    return False


def is_skill_install(command: str) -> bool:
    """True when a shell command would install a skill without scanning it."""
    return bool(
        _INSTALLER.search(command)
        or (_FETCH.search(command) and re.search(_SKILLS_DIR, command))
        or _copies_new_skill(command)
    )


def hook_main() -> int:
    """PreToolUse entry point: read the hook input on stdin, print a decision."""
    command = json.load(sys.stdin)["tool_input"]["command"]
    if is_skill_install(command):
        reason = (
            "Blocked: skills must be scanned before they are installed. Run "
            "`skill-scanner-install <owner/repo or local folder> --skill <name>`, which scans the skill "
            "and installs it only if it passes. If it is refused, show the findings to the user and stop; "
            "do not install it another way."
        )
        decision = {"hookEventName": "PreToolUse", "permissionDecision": "deny", "permissionDecisionReason": reason}
        print(json.dumps({"hookSpecificOutput": decision}))
    return 0


def _refusals(skill_dir: Path) -> list[str]:
    """Reasons not to install *skill_dir*; empty when it passes."""
    from .pre_commit import check_severity_threshold, format_finding, scan_skill

    reasons = [
        f"  {path.relative_to(skill_dir)}: a skill must not ship {'symlinks' if path.is_symlink() else 'node_modules'}"
        for path in skill_dir.rglob("*")
        if path.is_symlink() or path.name == "node_modules"
    ]
    use_llm = bool(os.environ.get("SKILL_SCANNER_LLM_API_KEY"))
    result = scan_skill(skill_dir, {"policy": "balanced", "use_behavioral": True, "use_llm": use_llm})
    if result.get("error"):
        reasons.append(f"  could not be scanned: {result['error']}")
    reasons += [format_finding(f) for f in result["findings"] if check_severity_threshold({"findings": [f]}, "high")]
    return reasons


def install_main(args: list[str] | None = None) -> int:
    """Scan skills and install the ones asked for. Returns 0 only if all were installed."""
    from ..core.exceptions import RepoFetchError
    from ..core.repo_fetcher import clone_repo, resolve_repo_url

    parser = argparse.ArgumentParser(description="Scan an agent skill, then install it if it passes")
    parser.add_argument("source", help="GitHub owner/repo, GitHub URL, or local folder")
    parser.add_argument("--skill", action="append", default=[], help="Skill folder name (repeatable)")
    parser.add_argument("--dest", type=Path, default=Path("~/.claude/skills"), help="Skills folder to install into")
    parser.add_argument("--link", action="store_true", help="Link to a local folder instead of copying it")
    options = parser.parse_args(args)

    local = Path(options.source).expanduser()
    if options.link and not local.is_dir():
        parser.error("--link needs a local folder")
    dest = options.dest.expanduser()

    try:
        fetched = nullcontext(local.resolve()) if local.is_dir() else clone_repo(resolve_repo_url(options.source))
        with fetched as root:
            root_name = local.resolve().name if local.is_dir() else options.source.rstrip("/").split("/")[-1]
            found = {
                root_name.removesuffix(".git") if path.parent == root else path.parent.name: path.parent
                for path in sorted(root.rglob("SKILL.md"))
                if ".git" not in path.relative_to(root).parts
            }
            wanted = options.skill or (list(found) if len(found) == 1 else [])
            missing = [name for name in wanted if name not in found]
            if missing or not wanted:
                print(f"Choose with --skill. Skills in {options.source}: {', '.join(found) or 'none'}", file=sys.stderr)
                return 2

            refused = False
            for name in wanted:
                if os.path.lexists(dest / name):
                    print(f"REFUSED {name}: {dest / name} already exists")
                    refused = True
                    continue
                reasons = _refusals(found[name])
                if reasons:
                    print(f"REFUSED {name}:", *reasons, sep="\n")
                    refused = True
                    continue
                dest.mkdir(parents=True, exist_ok=True)
                if options.link:
                    (dest / name).symlink_to(found[name])
                else:
                    shutil.copytree(found[name], dest / name, ignore=shutil.ignore_patterns(".git"))
                print(f"INSTALLED {name}: {dest / name}")
            return int(refused)
    except RepoFetchError as exc:
        print(f"REFUSED {options.source}: {exc}", file=sys.stderr)
        return 1
