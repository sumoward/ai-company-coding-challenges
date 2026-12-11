"""
Cognition (Devin) SWE Coding Challenge: "Build Your Own Devin"

A clean, modular autonomous coding agent loop:
- Sandboxed workspace tools (read, write, edit, list_files, run_command with timeout)
- Iterative observe -> plan -> edit -> test loop with trajectory logging
- Pluggable LLM policy backend (OpenAI-compatible API or deterministic local policy)
"""

from __future__ import annotations

import json
import os
import subprocess
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Callable, Optional, Protocol


class WorkspaceSecurityError(PermissionError):
    """Raised when a tool call attempts to escape the sandboxed workspace."""


class WorkspaceTools:
    """Sandboxed file and shell tools for the coding agent."""

    def __init__(self, root_dir: str, command_timeout: float = 15.0) -> None:
        self.root_dir = os.path.realpath(root_dir)
        self.command_timeout = command_timeout

    def _safe_path(self, rel_path: str) -> str:
        full = os.path.realpath(os.path.join(self.root_dir, rel_path))
        if full != self.root_dir and not full.startswith(self.root_dir + os.sep):
            raise WorkspaceSecurityError(f"Path escapes workspace: {rel_path}")
        return full

    def list_files(self) -> list[str]:
        found: list[str] = []
        for dirpath, dirnames, filenames in os.walk(self.root_dir):
            dirnames[:] = [d for d in dirnames if not d.startswith(".") and d != "__pycache__"]
            for fn in sorted(filenames):
                full = os.path.join(dirpath, fn)
                found.append(os.path.relpath(full, self.root_dir))
        return sorted(found)

    def read_file(self, path: str) -> str:
        with open(self._safe_path(path), "r", encoding="utf-8") as fh:
            return fh.read()

    def write_file(self, path: str, content: str) -> str:
        target = self._safe_path(path)
        os.makedirs(os.path.dirname(target), exist_ok=True)
        with open(target, "w", encoding="utf-8") as fh:
            fh.write(content)
        return f"Wrote {len(content)} bytes to {path}"

    def edit_file(self, path: str, old_str: str, new_str: str) -> str:
        current = self.read_file(path)
        count = current.count(old_str)
        if count != 1:
            raise ValueError(f"Expected 1 occurrence of old_str in {path}, found {count}")
        updated = current.replace(old_str, new_str, 1)
        self.write_file(path, updated)
        return f"Edited {path}"

    def run_command(self, cmd: list[str]) -> dict[str, Any]:
        proc = subprocess.run(
            cmd,
            cwd=self.root_dir,
            capture_output=True,
            text=True,
            timeout=self.command_timeout,
        )
        return {
            "returncode": proc.returncode,
            "stdout": proc.stdout,
            "stderr": proc.stderr,
        }


@dataclass
class AgentAction:
    tool: str  # "list_files" | "read_file" | "write_file" | "edit_file" | "run_command" | "finish"
    args: dict[str, Any] = field(default_factory=dict)
    thought: str = ""


@dataclass
class StepRecord:
    step: int
    action: AgentAction
    observation: Any


@dataclass
class AgentResult:
    success: bool
    summary: str
    steps: list[StepRecord]


class PolicyBackend(Protocol):
    def next_action(self, task: str, history: list[StepRecord]) -> AgentAction:
        ...


class OpenAICompatiblePolicy:
    """Calls an OpenAI-compatible Chat Completions endpoint returning JSON AgentActions."""

    def __init__(
        self,
        model: str = "gpt-4o-mini",
        api_key: Optional[str] = None,
        base_url: str = "https://api.openai.com/v1/chat/completions",
    ) -> None:
        self.model = model
        self.api_key = api_key or os.environ.get("OPENAI_API_KEY", "")
        self.base_url = base_url

    def next_action(self, task: str, history: list[StepRecord]) -> AgentAction:
        system_prompt = (
            "You are MiniDevin, an autonomous coding agent. "
            "Respond strictly with JSON: {\"thought\": \"...\", \"tool\": \"...\", \"args\": {...}}. "
            "Available tools: list_files(), read_file(path), write_file(path, content), "
            "edit_file(path, old_str, new_str), run_command(cmd: list[str]), finish(summary)."
        )
        messages = [{"role": "system", "content": system_prompt}, {"role": "user", "content": task}]
        for rec in history:
            messages.append(
                {
                    "role": "assistant",
                    "content": json.dumps(
                        {"thought": rec.action.thought, "tool": rec.action.tool, "args": rec.action.args}
                    ),
                }
            )
            messages.append({"role": "user", "content": f"Observation: {json.dumps(rec.observation)}"})

        req = urllib.request.Request(
            self.base_url,
            data=json.dumps({"model": self.model, "messages": messages, "temperature": 0}).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
        )
        with urllib.request.urlopen(req, timeout=30) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        content = payload["choices"][0]["message"]["content"]
        parsed = json.loads(content)
        return AgentAction(
            tool=parsed["tool"],
            args=parsed.get("args", {}),
            thought=parsed.get("thought", ""),
        )


class MiniDevinAgent:
    """Autonomous coding agent loop with verification gate before finishing."""

    def __init__(
        self,
        tools: WorkspaceTools,
        policy: PolicyBackend,
        verify_cmd: Optional[list[str]] = None,
        max_steps: int = 12,
    ) -> None:
        self.tools = tools
        self.policy = policy
        self.verify_cmd = verify_cmd
        self.max_steps = max_steps

    def _dispatch(self, action: AgentAction) -> Any:
        t = action.tool
        a = action.args
        if t == "list_files":
            return self.tools.list_files()
        if t == "read_file":
            return self.tools.read_file(a["path"])
        if t == "write_file":
            return self.tools.write_file(a["path"], a["content"])
        if t == "edit_file":
            return self.tools.edit_file(a["path"], a["old_str"], a["new_str"])
        if t == "run_command":
            return self.tools.run_command(a["cmd"])
        raise ValueError(f"Unknown tool: {t}")

    def run(self, task: str) -> AgentResult:
        history: list[StepRecord] = []
        for step in range(1, self.max_steps + 1):
            action = self.policy.next_action(task, history)
            if action.tool == "finish":
                if self.verify_cmd is not None:
                    check = self.tools.run_command(self.verify_cmd)
                    if check["returncode"] != 0:
                        history.append(
                            StepRecord(
                                step,
                                action,
                                {"error": "Verification failed; keep iterating", "check": check},
                            )
                        )
                        continue
                summary = action.args.get("summary", "Completed task")
                history.append(StepRecord(step, action, {"status": "finished"}))
                return AgentResult(success=True, summary=summary, steps=history)

            try:
                obs = self._dispatch(action)
            except Exception as exc:
                obs = {"error": f"{type(exc).__name__}: {exc}"}
            history.append(StepRecord(step, action, obs))

        return AgentResult(
            success=False,
            summary=f"Reached max_steps={self.max_steps} without passing verification",
            steps=history,
        )
