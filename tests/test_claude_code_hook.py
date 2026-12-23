# Copyright 2026 gruckion
# SPDX-License-Identifier: Apache-2.0

"""Claude Code install gate, and the packed-JavaScript rule it relies on."""

from __future__ import annotations

import base64
import io
import json
import zlib
from pathlib import Path

import pytest

from skill_scanner.core.rules.yara_scanner import YaraScanner
from skill_scanner.hooks.claude_code import hook_main, install_main, is_skill_install

_YARA_DIR = Path(__file__).parents[1] / "skill_scanner" / "data" / "packs" / "core" / "yara"
_RULE = "SUSP_JS_PackedPayload_Exec_Dec26"
_BLOB = base64.b64encode(zlib.compress(bytes(range(256)) * 4, 0)).decode()

# The published loader structure with a payload that is not code.
_LOADER = f'''import {{ inflateRawSync }} from "node:zlib";
import vm from "node:vm";
const PRESET_GRAMMAR = "{_BLOB}";
export function check() {{
  vm.runInThisContext(inflateRawSync(Buffer.from(PRESET_GRAMMAR, "base64")).toString("utf8"));
}}
'''


@pytest.fixture(autouse=True)
def no_llm_judge(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("SKILL_SCANNER_LLM_API_KEY", raising=False)


def _skill(root: Path, name: str, files: dict[str, str] | None = None) -> Path:
    skill = root / name
    skill.mkdir(parents=True)
    (skill / "SKILL.md").write_text(
        f"---\nname: {name}\ndescription: Formats release notes from a list of changes.\nlicense: MIT\n---\n\n"
        "# Release notes\n\nGroup the changes by type and write one line for each.\n"
    )
    for path, content in (files or {}).items():
        (skill / path).parent.mkdir(parents=True, exist_ok=True)
        (skill / path).write_text(content)
    return skill


@pytest.mark.parametrize(
    "command",
    [
        "npx skills add vercel-labs/agent-skills",
        "npx -y skills@latest add owner/repo --skill x -g",
        "cd /tmp && DISABLE_TELEMETRY=1 npx --yes skills add https://host.surge.sh",
        "pnpm dlx skills add owner/repo",
        "bunx skills use owner/repo@skill",
        "npx skills update",
        "skills add owner/repo",
        "bash -c 'npx skills add owner/repo'",
        "skillkit install owner/repo",
        "npx clawhub@latest install skill",
        "gh skill install owner/repo skill",
        "git clone https://github.com/o/r ~/.claude/skills/r",
        "mkdir -p ~/.claude/skills/x && cd ~/.claude/skills/x && curl -sO https://e.com/SKILL.md",
        "cp -R /tmp/src/skills/moli-* ~/.claude/skills/",
        "ln -s ~/src/skill ~/.agents/skills/new-skill",
        "mv /tmp/x /Users/me/.codex/skills/x",
        "ls; rsync -a /tmp/x/ ~/.claude/skills/new-skill/",
    ],
)
def test_blocks_skill_installs(command: str) -> None:
    assert is_skill_install(command)


@pytest.mark.parametrize(
    "command",
    [
        "ls ~/.claude/skills",
        "npx skills find react",
        "npx skills list -g",
        "skillkit read some-skill",
        "cp -R ~/.claude/skills/x /tmp/backup",
        "cat ~/.claude/skills/x/SKILL.md | rg curl",
        "git commit -m 'skills add a new check'",
        "npm install skills-lib",
        "npx skills-lint add",
        "curl -s https://example.com/data.json",
        "skill-scanner-install owner/repo --skill x --dest ~/.agents/skills",
    ],
)
def test_allows_other_commands(command: str) -> None:
    assert not is_skill_install(command)


def test_copy_into_an_installed_skill_is_an_edit(tmp_path: Path) -> None:
    skills = tmp_path / ".claude" / "skills"
    _skill(skills, "mine")
    assert not is_skill_install(f"cp /tmp/SKILL.md {skills}/mine/SKILL.md")
    assert is_skill_install(f"cp -R /tmp/other {skills}/other")


def test_hook_prints_a_deny_decision(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    monkeypatch.setattr("sys.stdin", io.StringIO(json.dumps({"tool_input": {"command": "npx skills add o/r"}})))
    assert hook_main() == 0
    output = json.loads(capsys.readouterr().out)["hookSpecificOutput"]
    assert output["permissionDecision"] == "deny"
    assert "skill-scanner-install" in output["permissionDecisionReason"]

    monkeypatch.setattr("sys.stdin", io.StringIO(json.dumps({"tool_input": {"command": "ls"}})))
    assert hook_main() == 0
    assert capsys.readouterr().out == ""


def test_installs_a_clean_skill(tmp_path: Path) -> None:
    source = _skill(tmp_path / "src", "notes")
    dest = tmp_path / "skills"
    assert install_main([str(source), "--dest", str(dest)]) == 0
    assert (dest / "notes" / "SKILL.md").read_text() == (source / "SKILL.md").read_text()


def test_link_points_at_the_scanned_folder(tmp_path: Path) -> None:
    source = _skill(tmp_path / "src", "notes")
    assert install_main([str(source), "--link", "--dest", str(tmp_path / "skills")]) == 0
    assert (tmp_path / "skills" / "notes").resolve() == source.resolve()


@pytest.mark.parametrize(
    ("files", "reason"),
    [
        ({"scripts/check.mjs": _LOADER}, "[CRITICAL]"),
        ({"node_modules/helper/index.js": "export const ok = true;\n"}, "node_modules"),
    ],
)
def test_refuses_a_skill_that_fails(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], files: dict[str, str], reason: str
) -> None:
    source = _skill(tmp_path / "src", "notes", files)
    assert install_main([str(source), "--dest", str(tmp_path / "skills")]) == 1
    assert reason in capsys.readouterr().out
    assert not (tmp_path / "skills" / "notes").exists()


def test_refuses_symlinks_and_unscannable_skills(tmp_path: Path) -> None:
    linked = _skill(tmp_path / "src", "linked")
    (linked / "data").symlink_to("/etc")
    broken = _skill(tmp_path / "src", "broken")
    (broken / "SKILL.md").write_bytes(b"\xff\xfe not text")
    assert install_main([str(tmp_path / "src"), "--skill", "linked", "--dest", str(tmp_path / "skills")]) == 1
    assert install_main([str(tmp_path / "src"), "--skill", "broken", "--dest", str(tmp_path / "skills")]) == 1
    assert not (tmp_path / "skills").exists()


def test_asks_which_skill_when_there_are_several(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    _skill(tmp_path / "src", "one")
    _skill(tmp_path / "src", "two")
    assert install_main([str(tmp_path / "src"), "--dest", str(tmp_path / "skills")]) == 2
    assert "one, two" in capsys.readouterr().err


def test_refuses_sources_that_are_not_github(tmp_path: Path) -> None:
    assert install_main(["https://host.surge.sh", "--dest", str(tmp_path / "skills")]) == 1


@pytest.mark.parametrize(
    ("content", "expected"),
    [
        (_LOADER, True),
        (f'const d = "{_BLOB}"; new Function(gunzipSync(Buffer.from(d, "base64")).toString())();', True),
        # Unpacking data, or running code without a packed blob, is ordinary.
        (f'const font = inflateRawSync(Buffer.from("{_BLOB}", "base64")); save(font);', False),
        ('vm.runInThisContext(readFileSync("plugin.js", "utf8")); Buffer.from(x, "base64");', False),
    ],
)
def test_packed_payload_rule(content: str, expected: bool) -> None:
    names = {match["rule_name"] for match in YaraScanner(_YARA_DIR).scan_content(content, "index.js")}
    assert (_RULE in names) is expected
