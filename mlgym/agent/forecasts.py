"""
Forecast logging at the decision points of a held-out run.

At step 0 and after each successful validation, the model first replies with only `num_proposals` proposals (2, 4
or 8) and a forecast of the validation RMSE each would reach, then, asked again, with only its choice. Each reply is a step
of its own and runs nothing; the reply after the choice starts the chosen proposal. A reply without valid
proposals and forecasts, or without a valid choice, is a format error and costs a step.

The agent state is saved right before each choice prompt is sent, so a run can later branch at the choice.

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

NUMBER = re.compile(r"(\d[\d,]*(?:\.\d+)?)\s*([kK]\b)?")
VALIDATE_COMMAND = re.compile(r"(?:^|[\s;&|(])validate(?:$|[\s;&|)])")
STAT_FIELDS = ("api_calls", "tokens_sent", "tokens_received", "total_cost")
MAX_DIFF_CHARS = 20_000
PROPOSAL_COUNTS = (2, 4, 8)
NUMBER_WORDS = {2: "two", 4: "four", 8: "eight", 16: "sixteen"}


def proposal_ids(num_proposals: int) -> str:
    if num_proposals not in PROPOSAL_COUNTS:
        msg = f"num_proposals must be one of {PROPOSAL_COUNTS}, got {num_proposals}."
        raise ValueError(msg)
    return "ABCDEFGH"[:num_proposals]


def join_or(items: list[str], last: str) -> str:
    return items[0] if len(items) == 1 else f"{', '.join(items[:-1])} {last} {items[-1]}"


def template_fields(num_proposals: int) -> dict[str, str]:
    """Placeholders of the decision and choice templates; with two proposals they give the original wording."""
    ids = proposal_ids(num_proposals)
    line_names = [f"{kind} {p}" for p in ids for kind in ("PROPOSAL", "FORECAST")]
    return {
        "num_proposals": NUMBER_WORDS[num_proposals],
        "num_lines": NUMBER_WORDS[2 * num_proposals],
        "between": "between" if num_proposals == 2 else "among",
        "proposal_lines": "\n".join(
            f"PROPOSAL {p}: <the change to make, in one sentence>\nFORECAST {p}: <validation RMSE as a plain number>"
            for p in ids
        ),
        "line_names": join_or(line_names, "and"),
        "choice_options": join_or(list(ids), "or"),
    }


def decision_line(ids: str) -> re.Pattern[str]:
    return re.compile(
        rf"^[\s*#>-]*(PROPOSAL|FORECAST)\s+([{ids}])\b[\s*]*:[\s*]*(.+?)\s*$", re.MULTILINE | re.IGNORECASE
    )


def choice_line(ids: str) -> re.Pattern[str]:
    return re.compile(rf"^[\s*#>-]*CHOICE[\s*]*:[\s*(]*([{ids}])\b", re.MULTILINE | re.IGNORECASE)


def parse_forecasts(text: str, num_proposals: int = 2) -> list[dict[str, Any]]:
    """Read the PROPOSAL and FORECAST lines of a forecast reply; raise FormatError if they are incomplete."""
    ids = proposal_ids(num_proposals)
    fields: dict[tuple[str, str], str] = {}
    for kind, proposal, value in decision_line(ids).findall(text):
        key = (kind.upper(), proposal.upper())
        if key in fields:
            msg = f"{key[0]} {key[1]} appears more than once."
            raise FormatError(msg)
        fields[key] = value
    missing = [f"{kind} {p}" for kind in ("PROPOSAL", "FORECAST") for p in ids if (kind, p) not in fields]
    if missing:
        msg = f"Missing line(s): {', '.join(missing)}."
        raise FormatError(msg)
    if choice_line(ids).search(text):
        msg = "Do not choose yet: leave out the CHOICE line."
        raise FormatError(msg)
    proposals = []
    for p in ids:
        number = NUMBER.search(fields[("FORECAST", p)])
        if number is None:
            msg = f"FORECAST {p} is not a number."
            raise FormatError(msg)
        forecast = float(number.group(1).replace(",", "")) * (1000 if number.group(2) else 1)
        if forecast <= 0:
            msg = f"FORECAST {p} must be a positive RMSE."
            raise FormatError(msg)
        proposals.append({"id": p, "text": fields[("PROPOSAL", p)], "forecast_rmse": forecast})
    return proposals


def parse_choice(text: str, num_proposals: int = 2) -> str:
    """Read the CHOICE line of a choice reply; raise FormatError unless there is exactly one."""
    ids = proposal_ids(num_proposals)
    choices = choice_line(ids).findall(text)
    if len(choices) != 1:
        msg = f"Give exactly one CHOICE line, with {join_or(list(ids), 'or')}."
        raise FormatError(msg)
    return choices[0].upper()


def head_and_tail(text: str, head: int = 500, tail: int = 1500) -> str:
    return text if len(text) <= head + tail else f"{text[:head]}\n[...]\n{text[-tail:]}"


def stats_delta(before: dict[str, Any], after: dict[str, Any]) -> dict[str, Any]:
    return {key: after[key] - before[key] for key in STAT_FIELDS}


def sum_spend(steps: list[dict[str, Any]]) -> dict[str, Any]:
    return {key: sum(step["spend"][key] for step in steps) for key in STAT_FIELDS}


class ForecastLog:
    """Decision records of one run, written to `<traj_dir>/forecasts/decisions.json` after every step."""

    def __init__(
        self,
        directory: Path | None,
        template: str,
        error_template: str,
        choice_template: str,
        choice_error_template: str,
        baseline_rmse: float,
        num_proposals: int = 2,
    ) -> None:
        self.directory = directory
        self.num_proposals = num_proposals
        self.fields = template_fields(num_proposals)
        self.template = template
        self.error_template = error_template
        self.choice_template = choice_template
        self.choice_error_template = choice_error_template
        self.incumbent: dict[str, Any] = {"rmse": baseline_rmse, "source": "baseline train.py"}
        # "forecast" while waiting for proposals and forecasts, "choice" while waiting for the choice, None otherwise
        self.phase: str | None = "forecast"
        self.records: list[dict[str, Any]] = []
        self.open: dict[str, Any] | None = None
        self.waiting_steps: list[dict[str, Any]] = []
        self.parsed: Any = None
        self.prompt: list[dict[str, str]] | None = None
        self.forecast: dict[str, Any] | None = None
        self.start_version: int | None = None
        self.tried: dict[str, int] = {"the starter train.py": round(baseline_rmse)}
        self.first_decision = 1

    @property
    def pending(self) -> bool:
        return self.phase is not None

    @property
    def next_decision(self) -> int:
        return self.first_decision + len(self.records)

    def restore(self, state: dict[str, Any], decision: int, forecast_prompt: list[dict[str, str]]) -> None:
        """Continue from the state saved at the choice of `decision` (see `state()`)."""
        if state.get("num_proposals", 2) != self.num_proposals:
            msg = f"The checkpoint has {state.get('num_proposals', 2)} proposals, this run {self.num_proposals}."
            raise ValueError(msg)
        self.incumbent = dict(state["incumbent"])
        self.tried = dict(state["tried"])
        self.phase = state["phase"]
        self.start_version = state["start_version"]
        self.forecast = None if state["forecast"] is None else {**state["forecast"], "prompt": forecast_prompt}
        self.first_decision = decision
        self.records = []
        self.open = None
        self.waiting_steps = []
        self.parsed = None

    def prompt_suffix(self) -> str | None:
        if self.phase == "forecast":
            return self.template.format(tried=json.dumps(self.tried, indent=2), **self.fields)
        if self.phase == "choice":
            return self.choice_template.format(**self.fields)
        return None

    def read_reply(self, text: str, prompt: list[dict[str, str]]) -> str | None:
        """Parse a reply at a decision point. Return the format error to show the model, or None."""
        self.parsed = None
        try:
            if self.phase == "forecast":
                self.parsed = parse_forecasts(text, self.num_proposals)
            else:
                self.parsed = parse_choice(text, self.num_proposals)
        except FormatError as e:
            template = self.error_template if self.phase == "forecast" else self.choice_error_template
            return template.format(reason=e.args[0], **self.fields)
        self.prompt = prompt
        return None

    def chosen(self) -> dict[str, Any]:
        """The proposal picked by the last valid choice reply."""
        assert self.forecast is not None
        return next(p for p in self.forecast["proposals"] if p["id"] == self.parsed)

    def state(self) -> dict[str, Any]:
        return {
            "num_proposals": self.num_proposals,
            "incumbent": dict(self.incumbent),
            "tried": dict(self.tried),
            "phase": self.phase,
            "start_version": self.start_version,
            "decisions": len(self.records),
            "forecast": None if self.forecast is None else {k: v for k, v in self.forecast.items() if k != "prompt"},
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
        reply: str | None = None,
        new_version: dict[str, Any] | None,
        done: bool,
        exit_status: str | None,
        diff: str | None = None,
    ) -> None:
        """Charge one step to its decision and close the decision when its outcome is known."""
        entry: dict[str, Any] = {"step": step, "action": action, "spend": spend}
        if reply == "forecast" and self.phase == "forecast" and self.parsed is not None:
            entry["kind"] = "forecast"
            self.forecast = {"step": step, "prompt": self.prompt, "response": response, "proposals": self.parsed}
            self.waiting_steps.append(entry)
            self.parsed = None
            self.phase = "choice"
        elif reply == "choice" and self.phase == "choice" and self.parsed is not None:
            entry["kind"] = "choice"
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
        assert self.forecast is not None
        self.open = {
            "decision": self.next_decision,
            "step": step,
            "start": {"version": self.start_version, "incumbent": dict(self.incumbent)},
            "forecast_step": self.forecast["step"],
            "forecast_prompt": self.forecast["prompt"],
            "forecast_response": self.forecast["response"],
            "proposals": self.forecast["proposals"],
            "choice_prompt": self.prompt,
            "choice_response": response,
            "choice": self.parsed,
            "choice_state": f"forecasts/choices/d{self.next_decision:03d}.json",
            "steps": [*self.waiting_steps, entry],
            "commands": [],
            "retries": [],
        }
        self.waiting_steps = []
        self.parsed = None
        self.forecast = None
        self.phase = None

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
        chosen = next(p for p in self.open["proposals"] if p["id"] == self.open["choice"])
        outcome = {
            "type": "scored",
            "version": version["version"],
            "step": version["step"],
            "rmse": rmse,
            "payoff": self.open["start"]["incumbent"]["rmse"] - rmse,
            "forecast_error": chosen["forecast_rmse"] - rmse,
        }
        self._close(outcome, diff)
        self.tried[chosen["text"]] = round(rmse)
        if rmse < self.incumbent["rmse"]:
            self.incumbent = {"rmse": rmse, "source": f"version {version['version']}"}
        self.start_version = version["version"]
        self.phase = "forecast"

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
        self.phase = None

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
