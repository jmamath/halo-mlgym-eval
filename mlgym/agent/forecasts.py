"""
Forecast logging at the decision points of a held-out run.

At step 0 and after each successful validation, the model first replies with only `num_proposals` proposals (2, 4
or 8) and a forecast of the validation RMSE each would reach, then, asked again, with only its choice. Each reply is a step
of its own and runs nothing; the reply after the choice starts the chosen proposal. A reply without valid
proposals and forecasts, or without a valid choice, is a format error and costs a step.

With a forecast template (JM-62), a decision point has three calls instead: the proposals alone ("propose"
phase), then the forecasts alone ("forecast" phase), then the choice. The forecast call is a side call: its prompt
and reply stay out of the history, and the choice message shows the parsed forecasts. Each call costs a step.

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
        "num_reply_lines": NUMBER_WORDS[num_proposals],
        "proposal_only_lines": "\n".join(f"PROPOSAL {p}: <the change to make, in one sentence>" for p in ids),
        "forecast_lines": "\n".join(f"FORECAST {p}: <validation RMSE as a plain number>" for p in ids),
        "proposal_names": join_or([f"PROPOSAL {p}" for p in ids], "and"),
        "forecast_names": join_or([f"FORECAST {p}" for p in ids], "and"),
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


def read_lines(text: str, ids: str, kind: str) -> dict[str, str]:
    """The `kind` (PROPOSAL or FORECAST) lines of a reply by proposal id; raise FormatError if any is missing."""
    fields: dict[str, str] = {}
    for found, proposal, value in decision_line(ids).findall(text):
        if found.upper() != kind:
            continue
        if proposal.upper() in fields:
            msg = f"{kind} {proposal.upper()} appears more than once."
            raise FormatError(msg)
        fields[proposal.upper()] = value
    missing = [f"{kind} {p}" for p in ids if p not in fields]
    if missing:
        msg = f"Missing line(s): {', '.join(missing)}."
        raise FormatError(msg)
    if choice_line(ids).search(text):
        msg = "Do not choose yet: leave out the CHOICE line."
        raise FormatError(msg)
    return fields


def parse_number(value: str, proposal: str) -> float:
    number = NUMBER.search(value)
    if number is None:
        msg = f"FORECAST {proposal} is not a number."
        raise FormatError(msg)
    forecast = float(number.group(1).replace(",", "")) * (1000 if number.group(2) else 1)
    if forecast <= 0:
        msg = f"FORECAST {proposal} must be a positive RMSE."
        raise FormatError(msg)
    return forecast


def parse_proposals(text: str, num_proposals: int) -> list[dict[str, Any]]:
    """Read the PROPOSAL lines of a proposals-only reply; FORECAST lines are not allowed yet."""
    ids = proposal_ids(num_proposals)
    if any(kind.upper() == "FORECAST" for kind, _, _ in decision_line(ids).findall(text)):
        msg = "Do not forecast yet: give only the PROPOSAL lines."
        raise FormatError(msg)
    fields = read_lines(text, ids, "PROPOSAL")
    return [{"id": p, "text": fields[p]} for p in ids]


def parse_forecast_only(text: str, proposals: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Read the FORECAST lines of a forecasts-only reply and attach them to the recorded proposals."""
    ids = "".join(p["id"] for p in proposals)
    fields = read_lines(text, ids, "FORECAST")
    return [{**p, "forecast_rmse": parse_number(fields[p["id"]], p["id"])} for p in proposals]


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
        forecast_template: str | None = None,
        forecast_error_template: str | None = None,
        forecast_call: bool = True,
    ) -> None:
        self.directory = directory
        self.separate_forecast = forecast_template is not None
        # JM-62 no-forecast mode (three-reply mode only): the choice follows the proposals, with no forecast call
        self.forecast_call = forecast_call
        if not forecast_call and not self.separate_forecast:
            msg = "A decision without a forecast call needs the separate forecast mode (a forecast_template)."
            raise ValueError(msg)
        self.forecast_template = forecast_template
        self.forecast_error_template = forecast_error_template or error_template
        self.num_proposals = num_proposals
        self.fields = template_fields(num_proposals)
        self.template = template
        self.error_template = error_template
        self.choice_template = choice_template
        self.choice_error_template = choice_error_template
        self.incumbent: dict[str, Any] = {"rmse": baseline_rmse, "source": "baseline train.py"}
        # "propose" while waiting for proposals (three-reply mode only), "forecast" while waiting for forecasts
        # (with the proposals in two-reply mode), "choice" while waiting for the choice, None otherwise
        self.phase: str | None = self.first_phase
        self.proposals: dict[str, Any] | None = None
        self.records: list[dict[str, Any]] = []
        self.open: dict[str, Any] | None = None
        self.waiting_steps: list[dict[str, Any]] = []
        self.parsed: Any = None
        self.prompt: list[dict[str, str]] | None = None
        self.forecast: dict[str, Any] | None = None
        self.start_version: int | None = None
        self.tried: dict[str, int] = {"the starter train.py": round(baseline_rmse)}
        self.first_decision = 1
        # JM-62 disagreement tree: the shadow forecasts and choice of the open decision, set by the agent
        self.shadow: dict[str, Any] | None = None

    @property
    def side_call(self) -> bool:
        """Whether the next model call is the forecast side call."""
        return self.separate_forecast and self.phase == "forecast"

    def forecast_summary(self) -> str:
        assert self.forecast is not None
        if not self.forecast_call:
            return ""
        return "\n".join(f"  {p['id']}: {p['forecast_rmse']:,.0f}" for p in self.forecast["proposals"])

    @property
    def first_phase(self) -> str:
        return "propose" if self.separate_forecast else "forecast"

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
        # the side call's prompt is not in the checkpoint's messages; the source run's decision record has it
        prompt = None if self.separate_forecast else forecast_prompt
        self.forecast = None if state["forecast"] is None else {**state["forecast"], "prompt": prompt}
        self.first_decision = decision
        self.records = []
        self.open = None
        self.waiting_steps = []
        self.parsed = None
        self.proposals = None

    def prompt_suffix(self) -> str | None:
        if self.phase == "propose" or (self.phase == "forecast" and not self.separate_forecast):
            return self.template.format(tried=json.dumps(self.tried, indent=2), **self.fields)
        if self.phase == "forecast":
            assert self.forecast_template is not None
            return self.forecast_template.format(**self.fields)
        if self.phase == "choice":
            forecasts = self.forecast_summary() if self.forecast is not None else ""
            return self.choice_template.format(forecasts=forecasts, **self.fields)
        return None

    def read_reply(self, text: str, prompt: list[dict[str, str]]) -> str | None:
        """Parse a reply at a decision point. Return the format error to show the model, or None."""
        self.parsed = None
        try:
            if self.phase == "propose":
                self.parsed = parse_proposals(text, self.num_proposals)
            elif self.phase == "forecast" and self.separate_forecast:
                assert self.proposals is not None
                self.parsed = parse_forecast_only(text, self.proposals["proposals"])
            elif self.phase == "forecast":
                self.parsed = parse_forecasts(text, self.num_proposals)
            else:
                self.parsed = parse_choice(text, self.num_proposals)
        except FormatError as e:
            template = {
                "propose": self.error_template,
                "forecast": self.forecast_error_template if self.separate_forecast else self.error_template,
            }.get(str(self.phase), self.choice_error_template)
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
            "forecast": None if self.forecast is None else self._without_prompts(self.forecast),
        }

    @staticmethod
    def _without_prompts(forecast: dict[str, Any]) -> dict[str, Any]:
        """The forecast record without its prompts, which the checkpoint stores once as messages."""
        out = {k: v for k, v in forecast.items() if k != "prompt"}
        if "proposal_reply" in out:
            out["proposal_reply"] = {k: v for k, v in out["proposal_reply"].items() if k != "prompt"}
        return out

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
        if self._record_decision_reply(reply, step, response, entry):
            pass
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

    def _record_decision_reply(self, reply: str | None, step: int, response: str, entry: dict[str, Any]) -> bool:
        """Record a valid proposals, forecast or choice reply and move to the next phase; False for any other step."""
        if self.parsed is None or reply != {"propose": "proposals"}.get(str(self.phase), self.phase):
            return False
        if reply == "choice":
            entry["kind"] = "choice"
            self._open_decision(step, response, entry)
            return True
        entry["kind"] = reply
        record = {"step": step, "prompt": self.prompt, "response": response, "proposals": self.parsed}
        if reply == "proposals" and not self.forecast_call:
            proposals = [{**p, "forecast_rmse": None} for p in self.parsed]
            self.forecast = {"step": step, "prompt": None, "response": None, "proposals": proposals}
            self.forecast["proposal_reply"] = {k: v for k, v in record.items() if k != "proposals"}
            self.phase = "choice"
        elif reply == "proposals":
            self.proposals = record
            self.phase = "forecast"
        else:
            self.forecast = record
            if self.proposals is not None:
                self.forecast["proposal_reply"] = {k: v for k, v in self.proposals.items() if k != "proposals"}
                self.proposals = None
            self.phase = "choice"
        self.waiting_steps.append(entry)
        self.parsed = None
        return True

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
            **({"shadow": self.shadow} if self.shadow is not None else {}),
            **(
                {
                    "proposal_step": self.forecast["proposal_reply"]["step"],
                    "proposal_prompt": self.forecast["proposal_reply"].get("prompt"),
                    "proposal_response": self.forecast["proposal_reply"]["response"],
                }
                if "proposal_reply" in self.forecast
                else {}
            ),
            "steps": [*self.waiting_steps, entry],
            "commands": [],
            "retries": [],
        }
        self.waiting_steps = []
        self.parsed = None
        self.forecast = None
        self.shadow = None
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
            "forecast_error": None if chosen["forecast_rmse"] is None else chosen["forecast_rmse"] - rmse,
        }
        self._close(outcome, diff)
        self.tried[chosen["text"]] = round(rmse)
        if rmse < self.incumbent["rmse"]:
            self.incumbent = {"rmse": rmse, "source": f"version {version['version']}"}
        self.start_version = version["version"]
        self.phase = self.first_phase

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
