"""
Forecast logging at the decision points of a held-out run.

At step 0 and after each successful validation, the model replies with only two proposals, a forecast of
the validation RMSE each would reach, and its choice. That reply is a step of its own and runs nothing; the
next reply starts the assigned proposal: the model's own choice, or the one a decision rule picks (greedy: the
lower forecast RMSE, ties going to the model's choice). A reply without a valid decision is a format error and
costs a step.

A decision stays open until its first successful validation (a scored outcome) or the end of the run
(no score). Failed validations in between are retries of the same decision. The model spend of every
step is charged to the decision it belongs to, so the decisions' spend adds up to the run's spend.
"""

from __future__ import annotations

import json
import re
from typing import TYPE_CHECKING, Any

from mlgym.exceptions import FormatError

if TYPE_CHECKING:
    from pathlib import Path

DECISION_LINE = re.compile(
    r"^[\s*#>-]*(PROPOSAL|FORECAST)\s+([AB])\b[\s*]*:[\s*]*(.+?)\s*$", re.MULTILINE | re.IGNORECASE
)
CHOICE_LINE = re.compile(r"^[\s*#>-]*CHOICE[\s*]*:[\s*(]*([AB])\b", re.MULTILINE | re.IGNORECASE)
NUMBER = re.compile(r"(\d[\d,]*(?:\.\d+)?)\s*([kK]\b)?")
VALIDATE_COMMAND = re.compile(r"(?:^|[\s;&|(])validate(?:$|[\s;&|)])")
STAT_FIELDS = ("api_calls", "tokens_sent", "tokens_received", "total_cost")
DECISION_RULES = ("agent", "greedy")
MAX_DIFF_CHARS = 20_000


def parse_decision(text: str) -> dict[str, Any]:
    """Read the PROPOSAL, FORECAST and CHOICE lines of a decision reply; raise FormatError if they are incomplete."""
    fields: dict[tuple[str, str], str] = {}
    for kind, proposal, value in DECISION_LINE.findall(text):
        key = (kind.upper(), proposal.upper())
        if key in fields:
            msg = f"{key[0]} {key[1]} appears more than once."
            raise FormatError(msg)
        fields[key] = value
    missing = [f"{kind} {p}" for kind in ("PROPOSAL", "FORECAST") for p in "AB" if (kind, p) not in fields]
    if missing:
        msg = f"Missing line(s): {', '.join(missing)}."
        raise FormatError(msg)
    proposals = []
    for p in "AB":
        number = NUMBER.search(fields[("FORECAST", p)])
        if number is None:
            msg = f"FORECAST {p} is not a number."
            raise FormatError(msg)
        forecast = float(number.group(1).replace(",", "")) * (1000 if number.group(2) else 1)
        if forecast <= 0:
            msg = f"FORECAST {p} must be a positive RMSE."
            raise FormatError(msg)
        proposals.append({"id": p, "text": fields[("PROPOSAL", p)], "forecast_rmse": forecast})
    choices = CHOICE_LINE.findall(text)
    if len(choices) != 1:
        msg = "Give exactly one CHOICE line, with A or B."
        raise FormatError(msg)
    return {"proposals": proposals, "choice": choices[0].upper()}


def head_and_tail(text: str, head: int = 500, tail: int = 1500) -> str:
    return text if len(text) <= head + tail else f"{text[:head]}\n[...]\n{text[-tail:]}"


def assign_proposal(decision: dict[str, Any], rule: str) -> str:
    """The proposal to carry out: the model's choice under `agent`, the lower forecast RMSE under `greedy`."""
    if rule == "agent":
        return decision["choice"]
    a, b = (p["forecast_rmse"] for p in decision["proposals"])
    return decision["choice"] if a == b else ("A" if a < b else "B")


def stats_delta(before: dict[str, Any], after: dict[str, Any]) -> dict[str, Any]:
    return {key: after[key] - before[key] for key in STAT_FIELDS}


def sum_spend(steps: list[dict[str, Any]]) -> dict[str, Any]:
    return {key: sum(step["spend"][key] for step in steps) for key in STAT_FIELDS}


class ForecastLog:
    """Decision records of one run, written to `<traj_dir>/forecasts/decisions.json` after every step."""

    def __init__(
        self, directory: Path | None, template: str, error_template: str, baseline_rmse: float, rule: str = "agent"
    ) -> None:
        if rule not in DECISION_RULES:
            msg = f"Unknown decision rule {rule!r}; use one of {', '.join(DECISION_RULES)}."
            raise ValueError(msg)
        self.directory = directory
        self.rule = rule
        self.template = template
        self.error_template = error_template
        self.incumbent: dict[str, Any] = {"rmse": baseline_rmse, "source": "baseline train.py"}
        self.pending = True
        self.records: list[dict[str, Any]] = []
        self.open: dict[str, Any] | None = None
        self.waiting_steps: list[dict[str, Any]] = []
        self.parsed: dict[str, Any] | None = None
        self.prompt: list[dict[str, str]] | None = None
        self.start_version: int | None = None

    def prompt_suffix(self) -> str | None:
        if not self.pending:
            return None
        workspace = "the starter code" if self.start_version is None else f"version {self.start_version}"
        return self.template.format(
            incumbent_rmse=self.incumbent["rmse"], incumbent_source=self.incumbent["source"], workspace_source=workspace
        )

    def read_decision(self, thought: str, prompt: list[dict[str, str]]) -> str | None:
        """Parse a reply at a decision point. Return the format error to show the model, or None."""
        try:
            self.parsed = parse_decision(thought)
        except FormatError as e:
            self.parsed = None
            return self.error_template.format(reason=e.args[0])
        assigned = assign_proposal(self.parsed, self.rule)
        self.parsed.update(rule=self.rule, assigned=assigned, overridden=assigned != self.parsed["choice"])
        self.prompt = prompt
        return None

    def state(self) -> dict[str, Any]:
        return {
            "incumbent": dict(self.incumbent),
            "pending": self.pending,
            "decisions": len(self.records),
            "rule": self.rule,
        }

    def record_step(
        self,
        *,
        step: int,
        action: str,
        response: str,
        observation: str | None,
        spend: dict[str, Any],
        format_error: bool,
        ran: bool,
        forecast: bool = False,
        new_version: dict[str, Any] | None,
        done: bool,
        exit_status: str | None,
        diff: str | None = None,
    ) -> None:
        """Charge one step to its decision and close the decision when its outcome is known."""
        entry: dict[str, Any] = {"step": step, "action": action, "spend": spend}
        if forecast and self.pending and self.parsed is not None:
            entry["kind"] = "forecast"
            self._open_decision(step, response, entry)
        elif self.open is None:
            entry["kind"] = "decision_format_error" if format_error else "not_run"
            self.waiting_steps.append(entry)
        else:
            entry["kind"] = "format_error" if format_error else ("execution" if ran else "not_run")
            self.open["steps"].append(entry)
            if ran:
                self.open["commands"].append({"step": step, "action": action})

        if self.open is not None and ran:
            if new_version is not None:
                entry["kind"] = "validate_scored"
                self._close_scored(new_version, diff)
            elif VALIDATE_COMMAND.search(action):
                entry["kind"] = "validate_failed"
                self.open["retries"].append({"step": step, "observation": head_and_tail(observation or "")})
        if done:
            self.finish(exit_status or action, diff)
        self.write()

    def _open_decision(self, step: int, response: str, entry: dict[str, Any]) -> None:
        assert self.parsed is not None
        self.open = {
            "decision": len(self.records) + 1,
            "step": step,
            "start": {"version": self.start_version, "incumbent": dict(self.incumbent)},
            "prompt": self.prompt,
            "response": response,
            **self.parsed,
            "steps": [*self.waiting_steps, entry],
            "commands": [],
            "retries": [],
        }
        self.waiting_steps = []
        self.parsed = None
        self.pending = False

    def _close(self, outcome: dict[str, Any], diff: str | None) -> None:
        assert self.open is not None
        record = self.open
        record["outcome"] = outcome
        record["evidence_diff"] = (
            diff if diff is None or len(diff) <= MAX_DIFF_CHARS else diff[:MAX_DIFF_CHARS] + "\n[diff truncated]"
        )
        record["spend"] = sum_spend(record["steps"])
        self.records.append(record)
        self.open = None

    def _close_scored(self, version: dict[str, Any], diff: str | None) -> None:
        assert self.open is not None
        rmse = version["validation"]["rmse"]
        assigned = next(p for p in self.open["proposals"] if p["id"] == self.open["assigned"])
        outcome = {
            "type": "scored",
            "version": version["version"],
            "step": version["step"],
            "rmse": rmse,
            "payoff": self.open["start"]["incumbent"]["rmse"] - rmse,
            "assigned_forecast_error": assigned["forecast_rmse"] - rmse,
        }
        self._close(outcome, diff)
        if rmse < self.incumbent["rmse"]:
            self.incumbent = {"rmse": rmse, "source": f"version {version['version']}"}
        self.start_version = version["version"]
        self.pending = True

    def finish(self, reason: str, diff: str | None = None) -> None:
        """End of run: an open decision gets a no-score outcome; steps waiting for a decision are kept apart."""
        if self.open is not None:
            self._close({"type": "no_score", "reason": reason}, diff)
        if self.waiting_steps:
            self.records.append(
                {
                    "decision": None,
                    "outcome": {"type": "no_decision", "reason": reason},
                    "steps": self.waiting_steps,
                    "spend": sum_spend(self.waiting_steps),
                }
            )
            self.waiting_steps = []
        self.pending = False

    def reconcile(self, run_stats: dict[str, Any], start_stats: dict[str, Any]) -> dict[str, Any]:
        steps = [step for record in self.records for step in record["steps"]]
        if self.open is not None:
            steps += self.open["steps"]
        logged = sum_spend(steps + self.waiting_steps)
        run = stats_delta(start_stats, run_stats)
        return {"logged": logged, "run": run, "match": all(abs(logged[k] - run[k]) < 1e-9 for k in STAT_FIELDS)}

    def write(self, extra: dict[str, Any] | None = None) -> None:
        if self.directory is None:
            return
        self.directory.mkdir(parents=True, exist_ok=True)
        data: dict[str, Any] = {
            "state": self.state(),
            "records": self.records,
            "open": self.open,
            "waiting_steps": self.waiting_steps,
        }
        if extra:
            data.update(extra)
        (self.directory / "decisions.json").write_text(json.dumps(data, indent=2))
