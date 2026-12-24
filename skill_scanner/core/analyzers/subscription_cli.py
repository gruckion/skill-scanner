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

"""LLM judge on a Claude or ChatGPT subscription, through the vendor's CLI.

``claude-code/<model>`` runs ``claude -p`` and ``codex-cli/<model>`` runs
``codex exec``. Both use the login the CLI already has, so no API key is needed.

The prompt holds untrusted skill content, which can try to instruct the judge.
Each CLI therefore runs with its tools switched off, in an empty folder, without
the user's settings, hooks or MCP servers.
"""

from __future__ import annotations

import json
import os
import subprocess
import tempfile
from pathlib import Path
from typing import Any

CLAUDE_CODE = "claude-code"
CODEX_CLI = "codex-cli"
DEFAULT_MODELS = {CLAUDE_CODE: f"{CLAUDE_CODE}/opus", CODEX_CLI: f"{CODEX_CLI}/default"}

# An allowlist: API keys and gateway URLs in the environment would take the
# request off the subscription.
_ENV_NAMES = (
    "HOME",
    "USER",
    "LOGNAME",
    "PATH",
    "TMPDIR",
    "LANG",
    "CLAUDE_CONFIG_DIR",
    "CLAUDE_CODE_OAUTH_TOKEN",
    "CODEX_HOME",
    "HTTPS_PROXY",
    "NO_PROXY",
    "SSL_CERT_FILE",
    "NODE_EXTRA_CA_CERTS",
)

# ``code_mode_host`` runs every Codex tool call, so disabling it stops the tools
# that have no switch of their own.
_CODEX_DISABLED = (
    "code_mode_host",
    "shell_tool",
    "unified_exec",
    "apps",
    "plugins",
    "hooks",
    "browser_use",
    "computer_use",
    "image_generation",
    "multi_agent",
    "tool_suggest",
    "goals",
)


def _run(command: list[str], prompt: str, cwd: Path, timeout: int) -> str:
    completed = subprocess.run(
        command,
        input=prompt,
        capture_output=True,
        encoding="utf-8",
        cwd=cwd,
        env={name: os.environ[name] for name in _ENV_NAMES if name in os.environ},
        timeout=timeout,
        check=False,
    )
    if completed.returncode:
        raise RuntimeError(
            f"{command[0]} exited {completed.returncode}: {(completed.stderr or completed.stdout)[-500:]}"
        )
    return completed.stdout


def subscription_completion(model: str, messages: list[dict[str, str]], schema: dict[str, Any], timeout: int) -> str:
    """Return the judge's JSON answer. *schema* must suit strict structured output."""
    provider, _, name = model.partition("/")
    system = "\n\n".join(m["content"] for m in messages if m["role"] == "system")
    prompt = "\n\n".join(m["content"] for m in messages if m["role"] != "system")

    with tempfile.TemporaryDirectory(prefix="skill-scanner-judge-") as temp:
        work = Path(temp) / "empty"
        work.mkdir()
        if provider == CLAUDE_CODE:
            command = ["claude", "-p", "--model", name, "--safe-mode", "--tools", "", "--strict-mcp-config"]
            command += ["--setting-sources", "", "--disable-slash-commands", "--no-session-persistence"]
            command += ["--system-prompt", system, "--json-schema", json.dumps(schema), "--output-format", "json"]
            result = json.loads(_run(command, prompt, work, timeout))
            if result["is_error"] or "structured_output" not in result:
                raise RuntimeError(f"claude gave no verdict: {result.get('result') or result['subtype']}")
            return json.dumps(result["structured_output"])

        schema_file, answer = Path(temp) / "schema.json", Path(temp) / "answer.json"
        schema_file.write_text(json.dumps(schema), encoding="utf-8")
        command = ["codex", "exec", "--ignore-user-config", "--ignore-rules", "--ephemeral", "--skip-git-repo-check"]
        command += ["--sandbox", "read-only", "--no-subagents", "-c", 'web_search="disabled"']
        command += [part for feature in _CODEX_DISABLED for part in ("--disable", feature)]
        command += [] if name == "default" else ["--model", name]
        command += ["--output-schema", str(schema_file), "--output-last-message", str(answer), "-"]
        _run(command, f"{system}\n\n{prompt}", work, timeout)
        return answer.read_text(encoding="utf-8")
