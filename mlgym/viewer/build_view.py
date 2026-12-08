"""Build an HTML page for each MLGym run folder.

Usage:
    python -m mlgym.viewer.build_view RUN_DIR [RUN_DIR ...]
    python -m mlgym.viewer.build_view --all

RUN_DIR is a run folder under trajectories/ that holds a .traj file. Each run
gets RUN_DIR/view.html, and trajectories/index.html lists every built page.
A run that is still going can be built at any time; rebuild to see new steps.

The builder reads the record and never executes recorded code. It follows each
file through editor commands and editor displays. For held-out tasks it also
reads the workspace that `validate` saved for each version, so the scored code
is known exactly.
"""

from __future__ import annotations

import argparse
import ast
import difflib
import hashlib
import html
import json
import os
import re
import tarfile
import time
from pathlib import Path
from typing import Any

import yaml

VIEWER = Path(__file__).resolve().parent
REPO = VIEWER.parents[1]
TRAJECTORIES = REPO / "trajectories"
WORKSPACE = "/home/agent/workspace/"
TEXT_SUFFIXES = {".py", ".txt", ".md", ".yaml", ".yml", ".json", ".cfg", ".toml", ".sh"}

READ_ONLY = {
    "open",
    "goto",
    "scroll_up",
    "scroll_down",
    "search_file",
    "search_dir",
    "find_file",
    "ls",
    "cat",
    "head",
    "tail",
    "find",
    "grep",
    "wc",
    "pwd",
    "diff",
    "echo",
}

Lines = list[str]
Event = dict[str, Any]


# ---------------------------------------------------------------- parsing


def parse_run_name(name: str) -> tuple[str, str, int | None]:
    """Split an MLGym run folder name into (model, task, run index)."""
    parts = name.split("__")
    m = re.search(r"run_(\d+)$", name)
    return parts[0], parts[1] if len(parts) > 1 else "unknown", int(m.group(1)) if m else None


def rel(path: str) -> str:
    return path.replace(WORKSPACE, "").strip('"').strip("'")


def split_text(text: str) -> Lines:
    lines = text.split("\n")
    return lines[:-1] if lines and lines[-1] == "" else lines


def parse_display(obs: str) -> tuple[str, int, dict[int, str]] | None:
    """Parse an editor listing '[File: path (N lines total)]' followed by 'i:line' rows.

    The editor shows a window of the file, so the rows may cover only part of it.
    """
    m = re.search(r"\[File: (\S+) \((\d+) lines total\)\]\n", obs)
    if not m:
        return None
    shown: dict[int, str] = {}
    for row in obs[m.end() :].split("\n"):
        lm = re.match(r"^(\d+):(.*)$", row)
        if lm:
            shown[int(lm.group(1))] = lm.group(2)
        elif row.startswith("(") and "more lines" in row:
            continue
        elif shown:
            break
    return rel(m.group(1)), int(m.group(2)), shown


def complete_lines(display: tuple[str, int, dict[int, str]]) -> Lines | None:
    _, total, shown = display
    if all(k in shown for k in range(1, total + 1)):
        return [shown[k] for k in range(1, total + 1)]
    return None


def parse_block(action: str, keyword: str, terminator: str) -> tuple[int, int | None, Lines] | None:
    m = re.match(rf"{keyword} (\d+)(?::(\d+))?\n(.*?){terminator}\s*$", action, re.S)
    if not m:
        return None
    a = int(m.group(1))
    b = int(m.group(2)) if m.group(2) else None
    text = m.group(3)
    return a, b, text[:-1].split("\n") if text else []


def split_response(response: str | None, action: str) -> tuple[str, str] | None:
    """Split the raw response around the executed code block (MLGym runs the last one)."""
    blocks = list(re.finditer(r"```[^\n]*\n(.*?)```", response or "", re.S))
    if not response or not blocks or blocks[-1].group(1).strip() != action.strip():
        return None
    last = blocks[-1]
    before = re.sub(r"^DISCUSSION\s*", "", response[: last.start()].strip()).strip()
    return before, response[last.end() :].strip()


def parse_metrics(obs: str, label: str) -> dict[str, float] | None:
    m = re.search(label + r": (\{.*?\})", obs)
    if not m:
        return None
    try:
        value = ast.literal_eval(m.group(1))
    except (ValueError, SyntaxError):
        return None
    return value if isinstance(value, dict) else None


def diff_rows(old: Lines, new: Lines) -> list[list[Any]]:
    """Side-by-side diff rows: [kind, left_no, left_text, right_no, right_text]."""
    rows: list[list[Any]] = []
    sm = difflib.SequenceMatcher(a=old, b=new, autojunk=False)
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "equal":
            rows += [["eq", i1 + k + 1, old[i1 + k], j1 + k + 1, new[j1 + k]] for k in range(i2 - i1)]
            continue
        for k in range(max(i2 - i1, j2 - j1)):
            li, rj = i1 + k, j1 + k
            left = [li + 1, old[li]] if li < i2 else [None, None]
            right = [rj + 1, new[rj]] if rj < j2 else [None, None]
            kind = "chg" if left[0] and right[0] else ("del" if left[0] else "add")
            rows.append([kind, left[0], left[1], right[0], right[1]])
    return rows


def load_json(path: Path, attempts: int = 5) -> dict[str, Any]:
    """Read JSON that a running episode may be rewriting."""
    for k in range(attempts):
        try:
            data: dict[str, Any] = json.loads(path.read_text())
        except json.JSONDecodeError:
            if k == attempts - 1:
                raise
            time.sleep(0.5)
        else:
            return data
    raise RuntimeError(f"could not read {path}")


def read_saved_version(run_dir: Path, number: int) -> dict[str, Lines] | None:
    """Text files of the workspace that `validate` saved as version `number`."""
    archive = run_dir / "versions" / f"v{number:03d}" / "workspace.tar.gz"
    if not archive.exists():
        return None
    files: dict[str, Lines] = {}
    with tarfile.open(archive) as tar:
        for member in tar.getmembers():
            name = member.name.removeprefix("./")
            if not member.isfile() or Path(name).suffix not in TEXT_SUFFIXES:
                continue
            handle = tar.extractfile(member)
            if handle is not None:
                files[name] = split_text(handle.read().decode("utf-8", errors="replace"))
    return files


# ---------------------------------------------------------------- file tracking


class Files:
    """Content of workspace files, step by step.

    A file's state is known content, unknown, or uncertain (a shell command may
    have changed it). Each change creates a numbered revision of that file.
    """

    def __init__(self) -> None:
        self.lines: dict[str, Lines | None] = {}
        self.uncertain: dict[str, int] = {}
        self.revisions: dict[str, list[dict[str, Any]]] = {}

    def current(self, name: str) -> int | None:
        rs = self.revisions.get(name)
        return rs[-1]["v"] if rs else None

    def add(self, name: str, step: int, new: Lines | None, source: str, check: str | None = None) -> dict[str, Any]:
        prev = self.lines.get(name)
        rs = self.revisions.setdefault(name, [])
        record = {
            "file": name,
            "v": len(rs),
            "step": step,
            "lines": new,
            "source": source,
            "check": check,
            "diff": diff_rows(prev, new) if prev is not None and new is not None else None,
            "prev_v": rs[-1]["v"] if rs else None,
        }
        rs.append(record)
        self.lines[name] = new
        self.uncertain.pop(name, None)
        return record

    def observe(self, name: str, shown: Lines, step: int, notes: list[str], seen_in: str) -> dict[str, Any] | None:
        """Compare complete content seen in the record with the tracked state."""
        known = self.lines.get(name)
        if name not in self.revisions:
            r = self.add(name, step, shown, f"first seen in {seen_in}")
            notes.append(f"`{name}` r0 recovered from {seen_in}.")
            return r
        if known == shown:
            if name in self.uncertain:
                notes.append(
                    f"The {seen_in} shows `{name}` unchanged since the command at step {self.uncertain.pop(name)}."
                )
            return None
        if name in self.uncertain:
            source = f"changed outside the editor (command at step {self.uncertain[name]}); seen in {seen_in}"
        elif known is None:
            source = f"content recovered from {seen_in}"
        else:
            source = f"{seen_in} differs from the tracked content"
        r = self.add(name, step, shown, source)
        notes.append(f"`{name}` r{r['v']}: {source}.")
        return r

    def mark_uncertain(self, name: str, step: int) -> None:
        if name in self.revisions or name in self.lines:
            self.uncertain[name] = step


# ---------------------------------------------------------------- events


def classify_edit_outcome(obs: str) -> str:
    low = obs.lower()
    for needle, outcome in (
        ("not been applied", "rejected"),
        ("malformed", "malformed"),
        ("read-only", "read-only file"),
        ("no file open", "no file open"),
        ("permission denied", "read-only file"),
    ):
        if needle in low:
            return outcome
    if low.startswith("usage:"):
        return "usage error"
    if low.startswith("exited"):
        return "run ended"
    if "syntax error near unexpected token" in low:
        return "shell error"
    if "[file:" in low:
        return "applied"
    return "unknown"


def lint_errors(obs: str) -> list[str]:
    return re.findall(r"^- (.*)$", obs.split("This is how")[0], re.M)


def runs_validate(action: str) -> bool:
    return re.search(r"(^|&&|;|\|\||\n)\s*validate\s*($|&&|;|\|\||\n)", action) is not None


def build_run(run_dir: Path, cfg: dict[str, Any], task_files: dict[str, Any]) -> dict[str, Any]:  # noqa: C901
    traj_path = next(run_dir.glob("*.traj"))
    traj = load_json(traj_path)
    info = traj.get("info") or {}
    steps = traj["trajectory"]
    primary = cfg["metrics"]["primary"]
    decisions_path = run_dir / "forecasts" / "decisions.json"
    decision_prompts: dict[int, tuple[str, str]] = {}
    if decisions_path.exists():
        for record in load_json(decisions_path).get("records", []):
            if record.get("decision") is None:
                continue
            if "forecast_prompt" in record:
                prompts = [
                    ("Decision prompt", record["forecast_step"], record["forecast_prompt"], "DECISION POINT"),
                    ("Choice prompt", record["step"], record["choice_prompt"], "CHOICE POINT"),
                ]
            else:
                prompts = [("Decision prompt", record["step"], record["prompt"], "DECISION POINT")]
            for label, step, messages, marker in prompts:
                text = messages[-1]["content"]
                decision_prompts[step - 1] = (label, text[text.find(marker) :] if marker in text else text)
    held_out = cfg["scored_object"] == "saved_version"

    files = Files()
    events: list[Event] = []
    saved: dict[int, dict[str, Any]] = {}
    last_run: dict[str, Any] | None = None

    for i, s in enumerate(steps):
        action = s["action"].rstrip("\n")
        obs = s["observation"] or ""
        try:
            open_file = rel(json.loads(s["state"]).get("open_file", "n/a"))
        except (json.JSONDecodeError, TypeError, AttributeError):
            open_file = "n/a"
        cmd = action.split()[0] if action.strip() else ""
        notes: list[str] = []
        ev: Event = {
            "i": i,
            "thought": re.sub(r"^DISCUSSION\s*", "", s.get("thought") or "").strip(),
            "action": action,
            "observation": obs,
            "exec_time": s.get("execution_time"),
            "open_file": open_file,
            "cmd": cmd,
            "notes": notes,
            "target": None,
            "new_version": None,
        }
        if i in decision_prompts:
            ev["decision_prompt_label"], ev["decision_prompt"] = decision_prompts[i]
        parts = split_response(s.get("response"), action)
        if parts:
            ev["before"], ev["after"] = parts
            if ev["after"]:
                notes.append(
                    "The response continues after the command. The prompt asks the model "
                    "to stop after its command and wait for the shell's output."
                )
        else:
            ev["response"] = s.get("response") or ""

        display = parse_display(obs)

        if cmd in ("edit", "insert"):
            ev["kind"] = "edit"
            ev["target"] = open_file
            ev["outcome"] = classify_edit_outcome(obs)
            block = parse_block(action, cmd, "end_of_edit" if cmd == "edit" else "end_of_insert")
            prev = files.lines.get(open_file)
            proposed = None
            if block and prev is not None:
                a, b, text = block
                if cmd == "edit":
                    proposed = prev[: a - 1] + text + prev[(b if b is not None else a) :]
                else:
                    proposed = prev[:a] + text + prev[a:]
            if ev["outcome"] == "applied":
                shown = complete_lines(display) if display else None
                if open_file in files.uncertain:
                    proposed = None
                new = shown if shown is not None else proposed
                if proposed is None:
                    check = "previous content unknown"
                elif shown is None:
                    check = "display incomplete; reconstructed from the command"
                else:
                    check = "match" if shown == proposed else "mismatch"
                if new is None:
                    files.lines[open_file] = None
                    notes.append(f"Edit applied, but the record does not determine the new content of `{open_file}`.")
                elif new == prev:
                    notes.append("Edit applied; the file content is unchanged, so there is no new revision.")
                else:
                    r = files.add(open_file, i, new, f"{cmd} applied at this step", check)
                    ev["new_version"] = [open_file, r["v"]]
                    notes.append(
                        f"New revision `{open_file}` r{r['v']}. Reconstruction check "
                        f"(command applied to the previous revision vs. editor display): {check}."
                    )
            else:
                if ev["outcome"] == "rejected":
                    errs = lint_errors(obs)
                    notes.append("Rejected by the editor's lint check" + (": " + "; ".join(errs) if errs else "."))
                    if proposed is not None and prev is not None:
                        ev["proposal_diff"] = diff_rows(prev, proposed)
                else:
                    notes.append(f"Not applied ({ev['outcome']}).")
                cur = files.current(open_file)
                if cur is not None:
                    notes.append(f"`{open_file}` stays at r{cur}.")
        elif cmd == "create":
            ev["kind"] = "edit"
            name = rel(action.split("\n")[0].split(maxsplit=1)[1]) if len(action.split()) > 1 else "?"
            ev["target"] = name
            if display and display[0] == name:
                ev["outcome"] = "applied"
                r = files.add(name, i, complete_lines(display) or [""], "created at this step")
                ev["new_version"] = [name, r["v"]]
                notes.append(f"Created `{name}` (r{r['v']}).")
            else:
                ev["outcome"] = classify_edit_outcome(obs)
                if ev["outcome"] in ("shell error", "unknown"):
                    ev["outcome"] = "shell error"
                    notes.append("The shell rejected the whole command, so no file was created.")
        elif cmd == "validate":
            ev["kind"] = "evaluate"
        elif cmd == "submit":
            ev["kind"] = "submit"
            ev["outcome"] = "submitted"
        elif cmd in ("python", "python3") and len(action.split()) > 1 and action.split()[1].endswith(".py"):
            ev["kind"] = "run"
            script = rel(action.split()[1])
            ev["target"] = script
            ev["outcome"] = "error" if "Traceback (most recent call last)" in obs else "ran"
            ev["script_version"] = files.current(script)
            last_run = {"step": i, "script": script, "version": files.current(script), "outcome": ev["outcome"]}
            rev = files.current(script)
            notes.append(
                f"Ran `{script}`"
                + (f" r{rev}" if rev is not None else " (content not recovered)")
                + (". The output contains a Python traceback." if ev["outcome"] == "error" else ".")
            )
        elif cmd.startswith("exit_"):
            ev["kind"] = "other"
            ev["outcome"] = "run ended"
            notes.append(f"`{cmd}` is issued by the environment when the run ends.")
        else:
            first_line = action.split("\n")[0]
            writes = re.search(r"(^|[^0-9&>-])>>?\s*[\w./]", first_line) is not None
            ev["kind"] = "inspect" if cmd in READ_ONLY and not writes else "other"
            ev["outcome"] = "ran"
            heredoc = re.match(r"cat\s*>\s*(\S+)\s*<<-?\s*['\"]?(\w+)['\"]?\n(.*?)\n\2[ \t]*(?:\n|$)", action, re.S)
            if cmd == "open":
                ev["target"] = rel(action.split(maxsplit=1)[1].split()[0]) if len(action.split()) > 1 else None
            m = re.fullmatch(r"(cp|mv) (\S+) (\S+)", action.strip())
            copied = files.lines.get(rel(m.group(2))) if m else None
            if heredoc:
                name = rel(heredoc.group(1))
                ev["target"] = name
                r = files.add(
                    name, i, heredoc.group(3).split("\n"), "written at this step by `cat` with a here-document"
                )
                ev["new_version"] = [name, r["v"]]
                notes.append(f"`{name}` r{r['v']}: the here-document gives the full new content.")
            elif m and not obs.strip() and copied is not None:
                src, dst = rel(m.group(2)), rel(m.group(3))
                r = files.add(dst, i, list(copied), f"{m.group(1)} from `{src}` r{files.current(src)}")
                ev["new_version"] = [dst, r["v"]]
                notes.append(f"`{dst}` r{r['v']} is a copy of `{src}` r{files.current(src)}.")
                if m.group(1) == "mv":
                    files.lines[src] = None
                    notes.append(f"`{src}` no longer exists after this move.")
            elif cmd not in READ_ONLY:
                for name in list(files.revisions):
                    if re.search(rf"(?<![\w.]){re.escape(name)}(?![\w])", action):
                        files.mark_uncertain(name, i)
                        notes.append(
                            f"This command mentions `{name}` and may have changed it; "
                            "its content is uncertain until it is seen in full again."
                        )

        if display and ev.get("new_version") is None and not (ev["kind"] == "edit" and ev["outcome"] != "applied"):
            shown_lines = complete_lines(display)
            if shown_lines is not None:
                seen = files.observe(display[0], shown_lines, i, notes, "this display")
                if seen:
                    ev["new_version"] = [seen["file"], seen["v"]]

        # Validation, alone or inside a compound command such as `python train.py && validate`.
        if cmd == "validate" or runs_validate(action):
            metrics = parse_metrics(obs, "Evaluation Score")
            if cmd != "validate":
                ev["validates"] = True
            if metrics:
                ev["metrics"] = metrics
                if cmd == "validate":
                    ev["outcome"] = "scored"
                else:
                    notes.append("The same command also validates; its scores are recorded at this step.")
            else:
                ev["validate_failed"] = True
                if cmd == "validate":
                    ev["outcome"] = "failed"
                notes.append("No score: the validation did not return metrics.")
            if held_out and metrics:
                # Every scored held-out validation saves the next version.
                number = sum(1 for e in events if e.get("saved_version")) + 1
                snapshot = read_saved_version(run_dir, number)
                ev["saved_version"] = number
                if snapshot is None:
                    notes.append(
                        f"Saved as version {number}, but `versions/v{number:03d}/workspace.tar.gz` is missing."
                    )
                    ev["evaluated"] = {"saved": number, "files": {}}
                else:
                    for name, lines in sorted(snapshot.items()):
                        seen = files.observe(name, lines, i, notes, f"saved version {number}")
                        if seen and ev.get("new_version") is None:
                            ev["new_version"] = [seen["file"], seen["v"]]
                    revs = {name: files.current(name) for name in sorted(snapshot)}
                    digest = hashlib.sha256(json.dumps(snapshot, sort_keys=True).encode()).hexdigest()
                    ev["evaluated"] = {"saved": number, "files": revs}
                    saved[number] = {"step": i, "files": revs, "digest": digest, "metrics": metrics}
                    notes.append(
                        f"Saved as version {number}: " + ", ".join(f"`{n}` r{v}" for n, v in revs.items()) + "."
                    )
            elif not held_out and last_run:
                ev["evaluated"] = {"run": last_run}

        if ev["kind"] == "submit" and not held_out and last_run:
            ev["evaluated"] = {"run": last_run}
        ev["version_map"] = {name: files.current(name) for name in files.revisions}
        ev["uncertain_files"] = sorted(files.uncertain)
        events.append(ev)

    exit_status = info.get("exit_status") or ""
    in_progress = not exit_status
    alignment, selected = final_score(run_dir, traj, events, cfg, saved, last_run, in_progress)

    measurements: list[dict[str, Any]] = []
    for e in events:
        if e.get("metrics") and e["metrics"].get(primary) is not None:
            saved_number = (e.get("evaluated") or {}).get("saved")
            key = saved[saved_number]["digest"] if saved_number in saved and e["kind"] != "submit" else None
            measurements.append(
                {
                    "step": e["i"],
                    "kind": "submit" if e["kind"] == "submit" else "evaluate",
                    "value": e["metrics"][primary],
                    "metrics": e["metrics"],
                    "key": key,
                    "saved_version": e.get("saved_version"),
                }
            )
    for meas in measurements:
        meas["same_version_steps"] = [
            o["step"] for o in measurements if meas["key"] and o["key"] == meas["key"] and o["step"] != meas["step"]
        ]
    for meas in measurements:
        meas.pop("key")
    failed_validations = [e["i"] for e in events if e.get("validate_failed")]

    model, _, run_index = parse_run_name(run_dir.name)
    args_path = run_dir / "args.yaml"
    if args_path.exists():
        model = yaml.safe_load(args_path.read_text())["agent"]["model"]["model_name"].split(":")[-1].split("/")[-1]
    task = task_files["id"]
    better = min if cfg["metrics"]["direction"] == "lower" else max
    val_values = [m["value"] for m in measurements if m["kind"] == "evaluate"]
    tracked = sorted(files.revisions, key=lambda f: files.revisions[f][0]["step"])
    try:
        run_path = str(run_dir.relative_to(REPO))
    except ValueError:
        run_path = str(run_dir)
    return {
        "run": {
            "task": task,
            "model": model,
            "run_index": run_index,
            "run_dir": run_dir.name,
            "run_path": run_path,
            "exit_status": exit_status,
            "in_progress": in_progress,
            "model_stats": info.get("model_stats", {}),
            "n_steps": len(steps),
            "alignment": alignment,
            "held_out": held_out,
            "selected_version": selected,
            "built_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        },
        "task": {**task_files, "config": cfg},
        "events": events,
        "files": {name: files.revisions[name] for name in tracked},
        "artifacts": [n for n in tracked if any(n in s["files"] for s in saved.values())],
        "measurements": measurements,
        "failed_validations": failed_validations,
        "summary": {
            "n_steps": len(steps),
            "n_scored": len(val_values),
            "n_failed": len(failed_validations),
            "best": better(val_values) if val_values else None,
            "final": next((m["value"] for m in reversed(measurements) if m["kind"] == "submit"), None),
            "exit_status": exit_status or "in progress",
        },
    }


def submit_event(events: list[Event], exit_status: str) -> Event:
    """The step that ended the run, or a synthetic end-of-run event when no step did."""
    submit = next((e for e in reversed(events) if e["kind"] == "submit"), None)
    if submit is not None:
        return submit
    submit = {
        "i": len(events),
        "kind": "submit",
        "outcome": "submitted",
        "synthetic": True,
        "thought": "",
        "action": "(no recorded step)",
        "observation": "",
        "exec_time": None,
        "open_file": "n/a",
        "cmd": "",
        "target": None,
        "new_version": None,
        "version_map": events[-1]["version_map"] if events else {},
        "uncertain_files": events[-1]["uncertain_files"] if events else [],
        "notes": [
            f"The run ended with exit status `{exit_status}`. The environment submitted without a recorded step."
        ],
    }
    events.append(submit)
    return submit


def final_score(
    run_dir: Path,
    traj: dict[str, Any],
    events: list[Event],
    cfg: dict[str, Any],
    saved: dict[int, dict[str, Any]],
    last_run: dict[str, Any] | None,
    in_progress: bool,
) -> tuple[str, int | None]:
    """Attach the run's final score to its submission event and describe where it came from."""
    info = traj.get("info") or {}
    exit_status = info.get("exit_status") or ""
    primary = cfg["metrics"]["primary"]
    if cfg["scored_object"] == "saved_version":
        summary_path = run_dir / "versions" / "submission.json"
        summary = load_json(summary_path) if summary_path.exists() else None
        selected = (summary or {}).get("selected_version") or info.get("selected_version")
        # Runs on the current split are scored on the reward houses; earlier runs were scored on the test houses.
        holdout = "reward" if (summary or {}).get("reward") or info.get("reward_score") else "test"
        score = (summary or {}).get(holdout) or info.get(f"{holdout}_score")
        if in_progress:
            return (
                f"The run is still going: {len(saved)} saved version(s) so far, none scored on the {holdout} set yet.",
                None,
            )
        if not selected or not score:
            return f"No {holdout} score: the run ended with `{exit_status}` and no saved version.", None
        number = selected["version"]
        submit = submit_event(events, exit_status)
        submit["metrics"] = score
        submit["test_of"] = number
        submit["evaluated"] = {"saved": number, "files": saved.get(number, {}).get("files", {}), "test": True}
        submit["notes"].append(
            f"Version {number} has the best validation {primary} of the saved versions, "
            f"so it was scored on the hidden {holdout} prices. The score shown here is that {holdout} score."
        )
        return (
            f"{holdout.capitalize()} score of version {number}, the saved version with the best validation {primary} "
            f"(from {'versions/submission.json' if summary else 'the trajectory info'}).",
            number,
        )

    results_path = run_dir / "results.json"
    results = load_json(results_path) if results_path.exists() else None
    val_scores = [e["metrics"].get(primary) for e in events if e.get("metrics")]
    recorded = [r.get(primary) for r in (results or {}).get("agent") or []]
    n = len(val_scores)
    prefix_ok = len(recorded) >= n and all(
        a is not None and b is not None and abs(a - b) <= 1e-9 * max(1, abs(a))
        for a, b in zip(val_scores, recorded, strict=False)
    )
    if results is None:
        return ("The run is still going." if in_progress else "results.json is missing."), None
    if prefix_ok and len(recorded) == n + 1:
        submit = submit_event(events, exit_status)
        submit["metrics"] = results["agent"][-1]
        if last_run and "evaluated" not in submit:
            submit["evaluated"] = {"run": last_run}
        submit["notes"].append("Score taken from the last entry of results.json.")
        return (
            f"results.json lists the {n} validation scores in order, then one more score, read as the submission's."
        ), None
    if prefix_ok and len(recorded) == n:
        return f"results.json lists the {n} validation scores in order and no submission score.", None
    return (
        f"results.json has {len(recorded)} entries for {n} scored validations, and they do not line up; "
        "the submission score is not identified."
    ), None


# ---------------------------------------------------------------- task material


def load_task(run_dir: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    """Viewer configuration and task material for a run.

    The task settings come from the run's args.yaml, so a page shows the baseline and
    description the run used even after the task config changes.
    """
    args_path = run_dir / "args.yaml"
    run_task = yaml.safe_load(args_path.read_text())["environment"]["task"] if args_path.exists() else None
    task = run_task["id"] if run_task else parse_run_name(run_dir.name)[1]
    viewer_cfg = VIEWER / "tasks" / f"{task}.yaml"
    if not viewer_cfg.exists():
        known = ", ".join(sorted(p.stem for p in (VIEWER / "tasks").glob("*.yaml")))
        raise SystemExit(f"No viewer configuration for task {task!r} in {viewer_cfg.parent} (known: {known}).")
    cfg = yaml.safe_load(viewer_cfg.read_text())
    task_yaml = run_task or yaml.safe_load((REPO / "configs" / "tasks" / f"{task}.yaml").read_text())
    starter = {Path(p).name: REPO / p for p in task_yaml.get("starter_code", [])}
    return cfg, {
        "id": task,
        "name": task_yaml["name"],
        "description": task_yaml["description"].replace(
            "{dataset_docs}", "(dataset documentation: see the first user message)"
        ),
        "baseline": (task_yaml.get("baseline_scores") or [{}])[0],
        "settings_source": "the run's args.yaml" if run_task else "the current task config",
        "files": {
            f"{name} (current repo)": starter[name].read_text()
            for name in cfg.get("show_files", [])
            if name in starter and starter[name].exists()
        },
    }


# ---------------------------------------------------------------- output


def write_page(run_dir: Path, data: dict[str, Any], template: str) -> Path:
    out = run_dir / "view.html"
    data["run"]["index_href"] = os.path.relpath(TRAJECTORIES / "index.html", run_dir)
    payload = json.dumps(data, separators=(",", ":")).replace("</", "<\\/")
    out.write_text(template.replace("__DATA__", payload))
    (run_dir / "view.summary.json").write_text(
        json.dumps(
            {
                **data["summary"],
                "task": data["run"]["task"],
                "task_name": data["task"]["name"],
                "model": data["run"]["model"],
                "run_path": data["run"]["run_path"],
                "metric": data["task"]["config"]["metrics"]["primary"],
                "held_out": data["run"]["held_out"],
                "built_at": data["run"]["built_at"],
            }
        )
    )
    return out


def write_index() -> Path:
    """List every built page, grouped by task."""
    fmt = lambda x: "—" if x is None else (f"{x:,.0f}" if abs(x) >= 1000 else f"{x:.4g}")  # noqa: E731
    groups: dict[str, list[tuple[Path, dict[str, Any]]]] = {}
    for path in sorted(TRAJECTORIES.glob("**/view.summary.json")):
        d = json.loads(path.read_text())
        groups.setdefault(d["task"], []).append((path.parent, d))
    sections = []
    for task, rows in sorted(groups.items()):
        held_out = rows[0][1]["held_out"]
        final_label = "Test score" if held_out else "Submission"
        body = ""
        for run_dir, d in rows:
            href = html.escape(str(run_dir.relative_to(TRAJECTORIES)))
            failed = f" · {d['n_failed']} failed" if d["n_failed"] else ""
            body += (
                f"<tr><td><a href='{href}/view.html'>{html.escape(run_dir.name)}</a>"
                f"<div class='m'>{html.escape(str(run_dir.parent.relative_to(TRAJECTORIES)))}</div></td>"
                f"<td>{html.escape(d['model'])}</td><td>{d['n_steps']}</td><td>{d['n_scored']}{failed}</td>"
                f"<td>{fmt(d['best'])}</td><td>{fmt(d['final'])}</td>"
                f"<td>{html.escape(d['exit_status'])}<div class='m'>built {html.escape(d['built_at'])}</div></td></tr>"
            )
        sections.append(
            f"<section><h2>{html.escape(rows[0][1]['task_name'])} <span class='m'>({html.escape(task)})</span></h2>"
            f"<div class='scroll'><table><tr><th>Run</th><th>Model</th><th>Steps</th><th>Validations</th>"
            f"<th>Best validation {html.escape(rows[0][1]['metric'])}</th><th>{final_label}</th><th>Status</th></tr>"
            f"{body}</table></div></section>"
        )
    out = TRAJECTORIES / "index.html"
    out.write_text(INDEX_TEMPLATE.replace("__BODY__", "".join(sections) or "<p>No pages built yet.</p>"))
    return out


INDEX_TEMPLATE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Trajectory Index</title>
<style>
:root { color-scheme: light; --page:#f9f9f7; --surface:#fcfcfb; --ink:#0b0b0b; --muted:#6f6e69; --grid:#e1e0d9; --link:#1c5cab; }
@media (prefers-color-scheme: dark) { :root:not([data-theme="light"]) { color-scheme: dark; --page:#0d0d0d; --surface:#1a1a19; --ink:#fff; --muted:#a3a29b; --grid:#2c2c2a; --link:#86b6ef; } }
:root[data-theme="dark"] { color-scheme: dark; --page:#0d0d0d; --surface:#1a1a19; --ink:#fff; --muted:#a3a29b; --grid:#2c2c2a; --link:#86b6ef; }
body { margin:0; background:var(--page); color:var(--ink); font:14px/1.45 system-ui,-apple-system,"Segoe UI",sans-serif; }
.wrap { max-width:1300px; margin:0 auto; padding:16px; }
section { background:var(--surface); border:1px solid var(--grid); border-radius:10px; padding:12px 16px; margin-bottom:14px; }
h1 { font-size:20px; } h2 { font-size:16px; margin:0 0 4px; }
.m { color:var(--muted); font-size:12.5px; font-weight:400; }
.scroll { overflow-x:auto; }
table { border-collapse:collapse; width:100%; }
th, td { text-align:left; padding:6px 10px; border-top:1px solid var(--grid); vertical-align:top; font-variant-numeric:tabular-nums; }
th { font-weight:600; white-space:nowrap; }
a { color:var(--link); }
</style></head><body><div class="wrap"><h1>MLGym trajectories</h1>__BODY__</div></body></html>
"""


def build(run_dir: Path, template: str) -> Path:
    cfg, task_files = load_task(run_dir)
    data = build_run(run_dir, cfg, task_files)
    history = load_json(next(run_dir.glob("*.traj"))).get("history") or []
    data["task"]["system_prompt"] = history[0]["content"] if history else ""
    data["task"]["first_user_message"] = history[1]["content"] if len(history) > 1 else ""
    return write_page(run_dir, data, template)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build HTML views of MLGym runs.")
    parser.add_argument("run_dirs", nargs="*", type=Path, help="run folders, each holding a .traj file")
    parser.add_argument("--all", action="store_true", help="build every run folder under trajectories/")
    args = parser.parse_args()
    if args.all:
        run_dirs = sorted({p.parent for p in TRAJECTORIES.glob("**/*.traj")})
    elif args.run_dirs:
        run_dirs = [p.resolve() for p in args.run_dirs]
    else:
        parser.error("give run folders or --all")
    template = (VIEWER / "template.html").read_text()
    for run_dir in run_dirs:
        out = build(run_dir, template)
        print(f"wrote {out}")
    print(f"index at {write_index()}")


if __name__ == "__main__":
    main()
