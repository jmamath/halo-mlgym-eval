"""
Copyright (c) Meta Platforms, Inc. and affiliates.

Base agent implementation for the MLGym framework.

This module provides the core agent functionality including configuration,
history tracking, model interaction, and environment communication. The agent
is responsible for receiving observations from the environment, querying the
model for actions, and executing those actions.

Adapted from SWE-Agent/sweagent/agent/agents.py
"""

from __future__ import annotations

import json
import time
from collections import deque
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from simple_parsing.helpers.fields import field
from simple_parsing.helpers.flatten import FlattenedAccess
from simple_parsing.helpers.serialization.serializable import FrozenSerializable
from tenacity import RetryError

from mlgym.agent.forecasts import ForecastLog, parse_choice, parse_forecast_only, stats_delta
from mlgym.agent.history_processors import HistoryProcessor
from mlgym.agent.parsing import ParseFunction
from mlgym.backend.debugging import ReplayModel
from mlgym.backend.utils import get_model
from mlgym.exceptions import (
    APIError,
    ContextWindowExceededError,
    CostLimitExceededError,
    FormatError,
)
from mlgym.tools.tools import ToolHandler, ToolsConfig
from mlgym.types import AgentInfo, History, HistoryItem, Trajectory, TrajectoryStep
from mlgym.utils.config import convert_paths_to_abspath
from mlgym.utils.log import get_logger, logging

FORMAT_ERROR_ACTION = "format_error"
# The replies at a decision point: proposals with forecasts and then the choice, or with a forecast template,
# proposals, forecasts and choice; each costs a step and runs nothing.
PROPOSALS_ACTION = "proposals"
FORECAST_ACTION = "forecast"
CHOICE_ACTION = "choice"
DECISION_ACTIONS = (PROPOSALS_ACTION, FORECAST_ACTION, CHOICE_ACTION)
NO_RUN_ACTIONS = (FORMAT_ERROR_ACTION, *DECISION_ACTIONS)
# Replies averaged for the "replies left" estimate; it matches the five observations the model sees.
RECENT_REPLIES = 5
# Shown in place of a malformed reply, so that the model does not copy it in later replies.
BROKEN_REPLY_PLACEHOLDER = "[reply not shown: it could not be run]"

if TYPE_CHECKING:
    from mlgym.backend.base import APIStats, ModelArguments
    from mlgym.environment.env import MLGymEnv
    from mlgym.environment.tasks import TaskConfig


@dataclass(frozen=True)
class AgentConfig(FlattenedAccess, FrozenSerializable):
    system_template: str
    task_template: str
    next_step_template: str | None = None  # defaults to task_template
    next_step_no_output_template: str | None = None  # default to next_step template
    strategy_template: str | None = None
    demonstration_template: str | None = None
    # Paths to demonstrations. If path is not absolute, it is assumed to be
    # relaive to the MLGym repository root.
    # FIXME: Migrate to pydantic under issue #19
    demonstrations: list[str | Path] = field(default_factory=list)  # noqa: RUF009
    # if True, add demonstration to history instead of as a single message
    put_demos_in_history: bool = False
    # defaults to format_error_template in ParseFunction
    format_error_template: str | None = None
    # Held-out tasks: appended to the prompt at decision points (step 0 and after each successful validation)
    decision_template: str | None = None
    # shown instead of the format error when a forecast reply has no valid proposals and forecasts
    decision_error_template: str = "Your reply did not include valid proposals and forecasts: {reason} Nothing was run."
    # shown after a valid forecast reply, before the choice prompt
    forecasts_recorded_template: str = "Proposals and forecasts recorded. Nothing was run."
    # JM-62 decision points: when set, the decision template asks for proposals only, and this template asks for
    # the forecasts in a side call (the history plus this prompt) whose prompt and reply stay out of the history;
    # the choice template gets the parsed forecasts as {forecasts}
    forecast_template: str | None = None
    # shown instead of the format error when a forecasts-only reply has no valid forecasts
    forecast_error_template: str = "Your reply did not include valid forecasts: {reason} Nothing was run."
    # shown after a valid proposals-only reply, before the forecast prompt
    proposals_recorded_template: str = "Proposals recorded. Nothing was run."
    # appended to the prompt after a valid forecast reply: asks for the choice only
    choice_template: str = (
        "Choose the proposal you will carry out. Reply with only this line:\nCHOICE: <{choice_options}>"
    )
    # shown instead of the format error when a choice reply has no valid choice
    choice_error_template: str = "Your reply did not include a valid choice: {reason} Nothing was run."
    # shown after a valid choice reply; the next reply carries out the chosen proposal
    decision_recorded_template: str = (
        "Decision recorded. You chose proposal {choice}: {proposal}\n"
        "Nothing was run. Your next reply should contain the first command of this experiment."
    )
    # Commands configuration with blocklist, env variables and util functions
    # FIXME: Migrate to pydantic under issue #19
    tools: ToolsConfig = field(default_factory=ToolsConfig)  # noqa: RUF009
    output_parser: str | ParseFunction = "ThoughtActionParser"
    history_processor: str = "DefaultHistoryProcessor"
    # FIXME: Migrate to pydantic under issue #19
    history_processor_args: dict[str, Any] = field(default_factory=dict)  # noqa: RUF009

    def __post_init__(self) -> None:
        object.__setattr__(self, "tools_handler", ToolHandler(self.tools))

        object.__setattr__(self, "demonstrations", convert_paths_to_abspath(self.demonstrations))

        if self.next_step_template is None:
            object.__setattr__(self, "next_step_template", self.task_template)
        if self.next_step_no_output_template is None:
            object.__setattr__(self, "next_step_no_output_template", self.next_step_template)

        if isinstance(self.output_parser, str):
            object.__setattr__(self, "output_parser", ParseFunction.get(self.output_parser))
        assert isinstance(self.output_parser, ParseFunction)

        if self.format_error_template is None:
            object.__setattr__(
                self,
                "format_error_template",
                self.output_parser.format_error_template,
            )
        else:
            object.__setattr__(
                self,
                "format_error_template",
                self.format_error_template.format(**self.__dict__),
            )

        object.__setattr__(
            self,
            "history_processor",
            HistoryProcessor.get(self.history_processor, **self.history_processor_args),
        )


@dataclass(frozen=True)
class AgentArguments(FlattenedAccess, FrozenSerializable):
    """Configure the agent's behaviour (templates, parse functions, ...)."""

    model: ModelArguments

    # Policy can only be set via config yaml file from command line
    agent_config_path: Path | str | None = None
    # FIXME: Migrate to pydantic under issue #19
    config: AgentConfig | None = field(default=None, cmd=False)  # noqa: RUF009
    log_verbose_to_console: bool = False
    # ask for proposals, forecasts and a choice at decision points, when the agent config has a decision template
    forecasts: bool = True
    # number of proposals asked for at each decision point: 2, 4 or 8
    num_proposals: int = 2
    # who answers the choice prompt: "model", or "greedy" (lowest forecast, first on ties; chosen in code, no model call)
    choice_rule: str = "model"
    # litellm model for the choice reply only, e.g. hosted_vllm/inkling-2-mini-dpo; every other reply uses the main model
    choice_model: str | None = None
    # litellm model for the forecast side call only, e.g. hosted_vllm/grpo-final; every other reply uses the main model
    forecast_model: str | None = None
    # temperature of the forecast side call only; unset, it uses the model's temperature
    forecast_temperature: float | None = None
    # JM-62 disagreement tree: at each choice, also ask this litellm model for the forecasts and the choice model
    # for the choice they lead to, free of charge; the result is recorded for forking, nothing else changes
    shadow_forecast_model: str | None = None
    # JM-62 no-forecast mode: each decision is proposals then the choice, with no forecast call (needs an agent
    # config whose prompts do not mention forecasts)
    forecast_call: bool = True

    def __post_init__(self) -> None:
        if self.choice_rule not in ("model", "greedy"):
            msg = f"choice_rule must be 'model' or 'greedy', got {self.choice_rule!r}."
            raise ValueError(msg)
        if not self.forecast_call and (
            self.choice_rule == "greedy" or self.forecast_model is not None or self.shadow_forecast_model is not None
        ):
            msg = "Without a forecast call there are no forecasts for the greedy rule, a forecast model or a shadow."
            raise ValueError(msg)
        if self.choice_rule == "greedy" and self.choice_model is not None:
            msg = "choice_model is only used with choice_rule 'model'."
            raise ValueError(msg)
        if self.config is None and self.agent_config_path is not None:
            # If unassigned, we load the config from the file to store its contents with the overall arguments
            config = AgentConfig.load_yaml(self.agent_config_path)
            object.__setattr__(self, "config", config)
        assert self.config is not None


class BaseAgent:
    """
    Base agent class that handles model-environment interaction.

    The agent manages the conversation history, executes actions in the environment,
    and maintains trajectory information. It implements the core logic for:
    - Processing observations from the environment
    - Querying the model for actions
    - Executing actions and handling errors
    - Maintaining conversation history and trajectory
    - Saving results and trajectories

    Args:
        name (str): Name identifier for the agent
        args (AgentArguments): Configuration arguments for the agent
    """

    def __init__(self, name: str, args: AgentArguments) -> None:
        self.name: str = name
        # TODO: currently only used to get the model name, so might remove this later
        self._args: AgentArguments = args
        self.config: AgentConfig | None = args.config
        assert self.config is not None

        # Get tools handler
        self.tools: ToolHandler = self.config.tools_handler
        assert self.tools is not None

        # Get model details
        self.model = get_model(args.model, self.tools.commands)
        routed = (
            args.choice_model is not None
            or args.forecast_model is not None
            or args.forecast_temperature is not None
            or args.shadow_forecast_model is not None
        )
        if routed and not args.model.model_name.startswith("litellm"):
            msg = f"choice_model, forecast_model and forecast_temperature need a litellm model, got {args.model.model_name!r}."
            raise ValueError(msg)

        # Get system arguments
        self.system_args = {
            "command_docs": self.tools.command_docs,
            **self.tools.env_variables,
        }

        # FIXME: We pass this here to get the task definition and format the prompt template. But again, that is something that we can decouple from the agent.
        self.task_args: TaskConfig | None = None

        self.logger: logging.Logger = get_logger(name)

        # FIXME: Environment dependency
        self._env: MLGymEnv | None = None
        self.traj_dir: Path | None = None

        self._history: History = []
        self._trajectory: Trajectory = []
        self._info: AgentInfo
        self.forecasts: ForecastLog | None = None
        self._no_run_observation: str | None = None
        self._reply_costs: deque[float] = deque(maxlen=RECENT_REPLIES)
        self._last_prompt: list[dict[str, str]] = []
        # a reply and its spend to use in place of the next model call, when a run is resumed at a choice
        self._injected_reply: tuple[str, dict[str, Any]] | None = None
        self._last_prompt_at_choice: list[dict[str, str]] = []
        # the processed history sent with the last forecast side call, and the shadow result of the open decision
        self._side_call_history: list[HistoryItem] = []
        self._shadow: dict[str, Any] | None = None
        # FIXME: Trace is not a custom logging level, and is thus not recognized by mypy.
        self._default_logging_level = logging.INFO if args.log_verbose_to_console else logging.TRACE  # type: ignore

    def set_log_verbose_to_console(self, flag: bool) -> None:
        """
        Sets the logging verbosity level for console output.

        Args:
            flag (bool): If True, sets logging to INFO level, otherwise TRACE
        """
        if flag:
            self._default_logging_level = logging.INFO

    @property
    def history(self) -> History:
        """
        History that is passed on to the model.
        Use `_append_history` to modify.
        """
        return self._history

    @history.setter
    def history(self, value: History) -> None:
        self._history = value

    @property
    def trajectory(self) -> Trajectory:
        """
        Trajectory of the agent for the current task. In contrast to `history`,
        this is mostly for the informational value of how the agent interacted with
        the environment and is also what is being used when replaying the trajectory
        """
        return self._trajectory

    @trajectory.setter
    def trajectory(self, value: Trajectory) -> None:
        self._trajectory = value

    @property
    def info(self) -> AgentInfo:
        """Information about the agent's run"""
        return self._info

    @info.setter
    def info(self, value: AgentInfo) -> None:
        self._info = value

    @property
    def traj_path(self) -> Path | None:
        """
        Returns path to the trajectory.
        The path is reset for every new task.
        """
        # FIXME: Environment dependency
        if self.traj_dir and self._env is not None:
            assert self._env.task is not None
            assert self._env.task.args.id
            return self.traj_dir / (self._env.task.args.id + ".traj")
        return None

    def _append_history(self, item: HistoryItem) -> None:
        """
        Adds an item to the conversation history.

        Args:
            item (HistoryItem): History item to append
        """
        self.history.append(item)

    def setup(self, task_args: TaskConfig, init_model_stats: APIStats | None = None) -> None:
        """
        Initializes the agent for a new task.

        Sets up the system message, loads demonstrations if configured, and
        prepares the conversation history.

        Args:
            task_args (TaskConfig): Task configuration
            init_model_stats (APIStats | None): Initial model usage statistics
        """
        assert self.config is not None
        self.task_args = task_args
        self._history = []
        self._trajectory = []
        self._info = AgentInfo()

        # reset model stats
        self.model.reset_stats(init_model_stats)

        system_msg = self.config.system_template.format(**self.system_args, **asdict(self.task_args))
        self.logger.log(self._default_logging_level, f"SYSTEM ({self.name})\n{system_msg}")
        self._append_history(HistoryItem({"role": "system", "content": system_msg, "agent": self.name}))
        # FIXME: We don't need to add the demonstrations in setup. Or we should separate it out into a separate method based on the user agent definition.
        if "history_to_messages" in dir(self.model):
            for demonstration_path in self.config.demonstrations:
                if self.config.demonstration_template is None and not self.config.put_demos_in_history:
                    msg = "Cannot use demonstrations without a demonstration template or put_demos_in_history=True"
                    raise ValueError(msg)

                # Load history
                self.logger.log(
                    self._default_logging_level,
                    f"DEMONSTRATION ({self.name}): {demonstration_path}",
                )
                demo_history = json.loads(Path(demonstration_path).read_text())["history"]
                demo_history = [
                    entry
                    for entry in demo_history
                    if ("agent" not in entry) or ("agent" in entry and entry["agent"] == self.name)
                ]

                if self.config.put_demos_in_history:
                    if self.config.demonstration_template is not None:
                        self.logger.warning("Demonstration template is ignored for put_demos_in_history=True")
                    # Add demonstrations to history directly as separate messages
                    for entry in demo_history:
                        if entry["role"] != "system":
                            entry["is_demo"] = True
                            self._append_history(entry)
                else:
                    # Add demonstration as single message to history if model is not a replay model
                    if not isinstance(self.model, ReplayModel):
                        demo_message = self.model.history_to_messages(
                            demo_history,
                            is_demonstration=True,
                        )
                        if self.config.demonstration_template is None:
                            msg = "Cannot use demonstrations without a demonstration template"
                            raise ValueError(msg)
                        demonstration = self.config.demonstration_template.format(demonstration=demo_message)
                        self._append_history(
                            {
                                "agent": self.name,
                                "content": demonstration,
                                "is_demo": True,
                                "role": "user",
                            },
                        )

    @property
    def local_history(self) -> list[HistoryItem]:
        """Return the history of the agent."""
        assert self.config is not None
        assert isinstance(self.config.history_processor, HistoryProcessor)
        truncated_history = self.config.history_processor(
            [entry for entry in self.history if entry.get("agent") == self.name]
        )
        return truncated_history

    def save_trajectory(self) -> None:
        """
        Save the trajectory to disk.
        This includes the history, the environment state, and the model stats
        """
        # FIXME: Environment dependency
        assert self._env is not None
        data = {
            "environment": self._env.name,
            "trajectory": self._trajectory,
            "history": self._history,
            "info": self._info,
        }
        assert self.traj_path is not None
        self.traj_path.write_text(json.dumps(data, indent=2))

    def _setup_forecasts(self, env: MLGymEnv, traj_dir: Path | None) -> None:
        """Start the decision log when the agent config asks for forecasts at decision points."""
        assert self.config is not None
        assert env.task is not None
        self.forecasts = None
        if not self._args.forecasts or self.config.decision_template is None or not env.task.args.baseline_scores:
            return
        forecast_dir = traj_dir / "forecasts" if traj_dir is not None else None
        self.forecasts = ForecastLog(
            forecast_dir,
            self.config.decision_template,
            self.config.decision_error_template,
            self.config.choice_template,
            self.config.choice_error_template,
            env.task.args.baseline_scores[0]["rmse"],
            self._args.num_proposals,
            self.config.forecast_template,
            self.config.forecast_error_template,
            self._args.forecast_call,
        )
        if forecast_dir is not None:
            try:
                (forecast_dir / "start").mkdir(parents=True, exist_ok=True)
                env.archive_workspace(forecast_dir / "start" / "workspace.tar.gz")
            except Exception:
                self.logger.warning("Failed to save the starter workspace", exc_info=True)

    def _save_choice_state(self, shell_state: str) -> None:
        """
        Save what is needed to branch at a choice: the exact messages about to be sent, the agent's history,
        the budget used, and which saved workspace holds the files. A re-shown choice prompt overwrites the file.
        """
        assert self._env is not None
        assert self.forecasts is not None
        if self.forecasts.directory is None:
            return
        version = self.forecasts.start_version
        state = {
            "decision": self.forecasts.next_decision,
            "step": self._env.current_step + 1,
            "messages": self._last_prompt,
            "history": self._history,
            "shell_state": shell_state,
            "workspace": "forecasts/start/workspace.tar.gz"
            if version is None
            else f"versions/v{version:03d}/workspace.tar.gz",
            "versions": [{k: v for k, v in item.items() if k != "test_predictions"} for item in self._env.versions],
            "budget": {
                "steps_used": self._env.current_step,
                "max_steps": self._env.max_steps,
                "per_instance_cost_limit": self.model.args.per_instance_cost_limit,
                "model_stats": self.model.stats.to_dict(),
                "recent_reply_costs": list(self._reply_costs),
            },
            "forecasts": self.forecasts.state(),
            "shadow": self._shadow
            if self._shadow and self._shadow["decision"] == self.forecasts.next_decision
            else None,
        }
        path = self.forecasts.directory / "choices" / f"d{self.forecasts.next_decision:03d}.json"
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(state, indent=2))
        except Exception:
            self.logger.warning(f"Failed to save the choice state at {path}", exc_info=True)

    def save_results(self) -> None:
        """
        Save the results to disk.
        This includes the model stats and the task info
        """
        # FIXME: Environment dependency
        results = {}
        if self._info.get("score", None) is not None:
            results["agent"] = self._info["score"]
        assert self._env is not None
        assert self._env.task is not None
        if self._env.task.args.baseline_scores:
            results["baseline"] = self._env.task.args.baseline_scores[0]
        assert self.traj_path is not None
        results_path = self.traj_path.parent / "results.json"
        results_path.write_text(json.dumps(results, indent=2))

    def forward(self, observation: str | None, available_actions: list[str], state: str) -> tuple[str, str, str]:
        """
        Processes an observation and generates the next action.

        Args:
            observation (str | None): Current observation from environment
            available_actions (list[str]): List of available actions
            state (str): Current environment state

        Returns:
            tuple[str, str, str]: Tuple containing:
                - thought: Model's reasoning
                - action: Selected action to execute
                - output: Raw model output
        """

        side_call = self.forecasts is not None and self.forecasts.side_call
        history_length = len(self._history)
        thought, action, output = self.forward_with_error_check(observation, state)
        if side_call:
            # JM-62 forecast side call: its prompt and reply stay out of the history; only the parsed forecasts
            # reach the next prompt, in the choice message.
            del self._history[history_length:]
            self.logger.log(self._default_logging_level, f"🔮 FORECAST SIDE CALL ({self.name})\n{output}")
            return thought, action, output

        self._append_history(
            {
                "role": "assistant",
                "content": output if action != FORMAT_ERROR_ACTION else BROKEN_REPLY_PLACEHOLDER,
                "thought": thought,
                "action": action,
                "agent": self.name,
            }
        )

        self.logger.log(self._default_logging_level, f"💭 THOUGHT ({self.name})\n{thought}")
        self.logger.log(self._default_logging_level, f"🎬 ACTION ({self.name})\n{action}")

        return thought, action, output

    def forward_model(self, observation: str | None, state: str) -> str:
        """
        Queries the model with current state and observation using appropriate template.

        Selects and formats the appropriate template based on conversation context,
        then queries the model for a response.

        Args:
            observation (str | None): Current observation from environment
            state (str): Current environment state as JSON string

        Returns:
            str: Raw model output

        Raises:
            ValueError: If state is not valid JSON
        """
        assert self.config is not None
        try:
            state_vars = json.loads(state)
        except json.JSONDecodeError as e:
            msg = f"State {state!r} is not valid json. This is an internal error, please report it."
            raise ValueError(msg) from e
        # add step information to state_vars
        # FIXME: Environment dependency
        assert self._env is not None
        state_vars["current_step"] = self._env.current_step
        state_vars["remaining_steps"] = self._env.max_steps - self._env.current_step
        budget = self.model.args.per_instance_cost_limit
        state_vars["budget_spent"] = self.model.stats.task_cost
        state_vars["budget_left"] = max(budget - self.model.stats.task_cost, 0.0) if budget > 0 else float("inf")
        state_vars["replies_left"] = self._replies_left(state_vars["budget_left"])

        templates: list[str] = []

        # Determine observation template based on what prior observation was
        if self.history[-1]["role"] == "system" or self.history[-1].get("is_demo", False):
            # Show task template if prev. obs. was initial system message
            templates = [self.config.task_template]
            if self.config.strategy_template is not None:
                templates.append(self.config.strategy_template)
        elif observation is None or observation.strip() == "":
            # Show no output template if observation content was empty
            assert self.config.next_step_no_output_template is not None  # linting
            templates = [self.config.next_step_no_output_template]
        else:
            # Show standard output template if there is observation content
            assert self.config.next_step_template is not None  # linting
            templates = [self.config.next_step_template]

        # Format selected template(s) with information
        messages = []
        assert self.task_args is not None
        for template in templates:
            messages.append(
                template.format(
                    **asdict(self.task_args),
                    **self.system_args,
                    **state_vars,
                    observation=(observation if observation is not None else ""),
                ),
            )

        if self.forecasts is not None and (suffix := self.forecasts.prompt_suffix()) is not None:
            messages.append(suffix)

        message = "\n".join(messages)

        self.logger.log(self._default_logging_level, f"🤖 MODEL INPUT ({self.name})\n{message}")
        self.logger.info(f"({self.name}) {state_vars=}")
        self._append_history({"role": "user", "content": message, "agent": self.name})

        # model query hooks here
        local_history = self.local_history
        self._last_prompt = self.model.history_to_messages(local_history)  # type: ignore[assignment]
        if self.forecasts is not None and self.forecasts.phase == "choice":
            if self._args.shadow_forecast_model is not None and self._injected_reply is None:
                self._shadow_choice(local_history, messages)
            self._save_choice_state(state)
        if self._injected_reply is not None:
            self._last_prompt_at_choice = self._last_prompt
            return self._use_injected_reply()
        return self._query(local_history)

    def _query(self, local_history: list[HistoryItem]) -> str:
        """Query the main model, except for a choice reply when a choice rule or choice model is set, and for the
        forecast side call when a forecast model or temperature is set."""
        if self.forecasts is not None and self.forecasts.side_call:
            self._side_call_history = list(local_history)
        forecast_routed = self._args.forecast_model is not None or self._args.forecast_temperature is not None
        if self.forecasts is not None and self.forecasts.side_call and forecast_routed:
            self.logger.info(
                f"Forecast reply from {self._args.forecast_model or 'the main model'} at temperature "
                f"{self._args.forecast_temperature if self._args.forecast_temperature is not None else 'unchanged'} "
                f"({self.name})"
            )
            return self.model.query(  # type: ignore[call-arg]
                local_history, model_name=self._args.forecast_model, temperature=self._args.forecast_temperature
            )
        if self.forecasts is not None and self.forecasts.phase == "choice":
            if self._args.choice_rule == "greedy":
                return self._greedy_choice_reply()
            if self._args.choice_model is not None:
                self.logger.info(f"Choice reply from {self._args.choice_model} ({self.name})")
                return self.model.query(local_history, model_name=self._args.choice_model)  # type: ignore[call-arg]
        return self.model.query(local_history)

    def _shadow_choice(self, local_history: list[HistoryItem], messages: list[str]) -> None:
        """
        JM-62 disagreement tree: the forecasts of the shadow forecast model on the same side-call prompt, and the
        choice the choice model makes when shown them instead, in a choice prompt that differs only in the
        forecasts. Neither call is charged or enters the history. Computed once per decision (a re-shown choice
        prompt keeps it); None on a format error or a failed call.
        """
        assert self.forecasts is not None
        assert self.forecasts.forecast is not None
        decision = self.forecasts.next_decision
        if self._shadow is not None and self._shadow["decision"] == decision:
            return
        from mlgym.backend.base import APIStats

        shadow: dict[str, Any] = {"decision": decision, "model": self._args.shadow_forecast_model, "choice": None}
        stats = self.model.stats.to_dict()
        record = self.forecasts.forecast
        main_proposals = record["proposals"]
        try:
            forecast_reply = self.model.query(  # type: ignore[call-arg]
                self._side_call_history, model_name=self._args.shadow_forecast_model
            )
            shadow["forecast_response"] = forecast_reply
            proposals = parse_forecast_only(
                forecast_reply, [{k: v for k, v in p.items() if k != "forecast_rmse"} for p in main_proposals]
            )
            shadow["proposals"] = proposals
            record["proposals"] = proposals
            try:
                suffix = self.forecasts.prompt_suffix()
            finally:
                record["proposals"] = main_proposals
            assert suffix is not None
            shadow_message = "\n".join([*messages[:-1], suffix])
            shadow_history = [*local_history[:-1], {**local_history[-1], "content": shadow_message}]
            choice_reply = self.model.query(  # type: ignore[call-arg]
                shadow_history, model_name=self._args.choice_model
            )
            shadow["choice_response"] = choice_reply
            shadow["choice"] = parse_choice(choice_reply, self.forecasts.num_proposals)
        except FormatError as e:
            shadow["error"] = f"format: {e.args[0]}"
        except Exception as e:
            shadow["error"] = f"call failed: {e}"
        finally:
            self.model.stats = APIStats(**stats)
        self.logger.info(f"Shadow choice ({self.name}) at decision {decision}: {shadow['choice']}")
        self._shadow = shadow
        self.forecasts.shadow = shadow

    def _greedy_choice_reply(self) -> str:
        """The choice reply of the greedy rule: the proposal with the lowest forecast, the first one on ties. Free."""
        assert self.forecasts is not None
        assert self.forecasts.forecast is not None
        proposals = self.forecasts.forecast["proposals"]
        low = min(p["forecast_rmse"] for p in proposals)
        choice = next(p["id"] for p in proposals if p["forecast_rmse"] == low)
        self.logger.info(f"Greedy choice ({self.name}): {choice}, forecast {low}")
        return f"CHOICE: {choice}"

    def _use_injected_reply(self) -> str:
        """Return the injected reply instead of querying the model, and charge its recorded spend."""
        from mlgym.backend.base import APIStats

        assert self._injected_reply is not None
        reply, spend = self._injected_reply
        self._injected_reply = None
        stats = self.model.stats.to_dict()
        for key in ("api_calls", "tokens_sent", "tokens_received", "total_cost"):
            stats[key] += spend[key]
        stats["task_cost"] += spend["total_cost"]
        self.model.stats = APIStats(**stats)
        self.logger.info(f"Injected reply ({self.name}): {reply!r}, charged {spend}")
        return reply

    def _replies_left(self, budget_left: float) -> str:
        """How many more replies the budget pays for at the average cost of the recent ones."""
        if budget_left == float("inf"):
            return "no budget limit"
        if not self._reply_costs or sum(self._reply_costs) <= 0:
            return "replies left not known yet"
        replies = int(budget_left / (sum(self._reply_costs) / len(self._reply_costs)))
        if replies == 0:
            return "less than one more reply at your recent rate"
        return f"about {replies} more {'reply' if replies == 1 else 'replies'} at your recent rate"

    def retry_after_format_fail(self, output: str) -> str:
        """
        Requests model to correct malformed output.

        Makes a new query to the model asking it to fix formatting issues,
        without saving the failed attempt to persistent history.

        Args:
            output (str): The malformed model output

        Returns:
            str: New model output after correction attempt
        """
        assert self.config is not None
        format_error_template = self.config.format_error_template

        self.logger.warning(f"MALFORMED OUTPUT ({self.name})\n{output}")
        self.logger.warning(f"FORMAT ERROR ({self.name})\n{format_error_template}")

        temp_history = [
            *self.local_history,
            HistoryItem({"role": "assistant", "content": output, "agent": self.name}),
            HistoryItem({"role": "user", "content": format_error_template, "agent": self.name}),
        ]

        return self.model.query(temp_history)

    def retry_after_blocklist_fail(self, output: str, action: str) -> str:
        """
        Requests model to correct blocked command usage.

        Makes a new query to the model after it attempted to use a blocked command,
        without saving the failed attempt to persistent history.

        Args:
            output (str): The original model output
            action (str): The blocked action that was attempted

        Returns:
            str: New model output after correction attempt
        """
        assert self.config is not None
        name = action.strip().split()[0]
        blocklist_error_message = self.tools.config.blocklist_error_template.format(name=name)

        self.logger.warning(f"BLOCKLISTED OUTPUT ({self.name})\n{output}")
        self.logger.warning(f"BLOCKLIST ERROR ({self.name})\n{blocklist_error_message}")

        temp_history = [
            *self.local_history,
            HistoryItem({"role": "assistant", "content": output, "agent": self.name}),
            HistoryItem({"role": "user", "content": blocklist_error_message, "agent": self.name}),
        ]

        return self.model.query(temp_history)

    def check_format_and_requery(self, output: str) -> tuple[str, str, str]:
        """
        Validates model output format and handles any necessary requerying.

        A malformed output is returned as FORMAT_ERROR_ACTION, which costs the agent a step.
        Blocked actions are requeried up to 2 times.

        Args:
            output (str): Raw model output to validate

        Returns:
            tuple[str, str, str]: Tuple containing:
                - thought: Model's reasoning
                - action: Selected action
                - output: Raw model output

        Note:
            Special handling for 'human' and 'human_thought' model types.
        """
        # Condition for handling outputs with no thought (just action)
        assert self.config is not None
        if self.model.args.model_name == "human":
            return "", output, output
        elif self.model.args.model_name == "human_thought":
            thought, action = ParseFunction.get("ThoughtActionParser")(output, self.tools.commands, strict=False)
            return thought, action, output

        if self.forecasts is not None and self.forecasts.pending:
            return self._read_decision_reply(output)

        blocklist_fails = 0

        while blocklist_fails <= 2:
            try:
                thought, action = self.config.output_parser(output, self.tools.commands, strict=False)  # type: ignore
            except KeyboardInterrupt:
                raise
            except FormatError as e:
                reason = e.args[0] if e.args else "unknown"
                self.logger.warning(f"MALFORMED OUTPUT ({self.name}): {reason}\n{output}")
                self._no_run_observation = (
                    f"Your last reply was not run. What was wrong: {reason}\n\n{self.config.format_error_template}"
                )
                return "", FORMAT_ERROR_ACTION, output
            if self.tools.should_block_action(action):
                blocklist_fails += 1
                output = self.retry_after_blocklist_fail(output, action)
            else:
                return thought, action, output
        self.logger.warning(f"Malformat limit reached: \n{output}")
        return "Exit due to format error", "exit_format", output

    def _read_decision_reply(self, output: str) -> tuple[str, str, str]:
        """Read a forecast or choice reply at a decision point; anything invalid is a format error."""
        assert self.config is not None
        assert self.forecasts is not None
        phase = self.forecasts.phase
        error = self.forecasts.read_reply(output, self._last_prompt)
        if error is not None:
            self.logger.warning(f"NO VALID {str(phase).upper()} REPLY ({self.name})\n{error}")
            self._no_run_observation = error
            return output, FORMAT_ERROR_ACTION, output
        if phase == "propose":
            self._no_run_observation = self.config.proposals_recorded_template
            return output, PROPOSALS_ACTION, output
        if phase == "forecast":
            self._no_run_observation = self.config.forecasts_recorded_template
            return output, FORECAST_ACTION, output
        self._no_run_observation = self.config.decision_recorded_template.format(
            choice=self.forecasts.parsed, proposal=self.forecasts.chosen()["text"]
        )
        return output, CHOICE_ACTION, output

    def forward_with_error_check(self, observation: str | None, state: str) -> tuple[str, str, str]:
        """
        Wraps forward_model with comprehensive error handling.

        Handles various error conditions including context window exceeded,
        cost limits, API errors, and other runtime errors.

        Args:
            observation (str | None): Current observation
            state (str): Current environment state

        Returns:
            tuple[str, str, str]: Tuple containing:
                - thought: Model's reasoning or error message
                - action: Selected action or error action
                - output: Raw output or error message
        """
        try:
            return self.check_format_and_requery(self.forward_model(observation, state))
        except KeyboardInterrupt:
            raise
        except RuntimeError as e:
            self.logger.warning(f"Runtime error: {e}")
            return (
                f"Exit due to runtime error: {e}",
                "exit_error",
                f"exit due to runtime error: {e}",
            )
        except ContextWindowExceededError:
            self.logger.warning("Context window exceeded")
            return (
                "Exit due to context window",
                "exit_context",
                "Exit due to context window",
            )
        except CostLimitExceededError:
            self.logger.warning("Cost limit exceeded")
            return "Exit due to cost limit", "exit_cost", "Exit due to cost limit"
        except RetryError as e:
            self.logger.warning(f"Retry error: {e}")
            return (
                f"Exit due to retry error: {e}",
                "exit_api",
                f"exit due to retry error: {e}",
            )
        except APIError as e:
            self.logger.warning(f"Unexpected error: {e}")
            return (
                f"Exit due to unexpected error: {e}",
                "exit_api",
                f"exit due to unexpected error: {e}",
            )

    # FIXME: move to environment api
    def init_environment_vars(self, env: MLGymEnv) -> None:
        """
        Initializes environment variables for a new environment.

        Args:
            env (MLGymEnv): Environment to initialize
        """
        assert self.config is not None
        self.set_environment_vars(env, self.config.env_variables)

    # FIXME: move to environment api
    def set_environment_vars(self, env: MLGymEnv, env_variables: dict[str, Any]) -> None:
        """
        Sets environment variables and configures command files.

        Sets up environment variables and handles different types of command files:
        - Shell scripts with shebang
        - Source files (.sh extension)
        - Utility files (prefixed with underscore)

        Args:
            env (MLGymEnv): Environment to configure
            env_variables (dict[str, Any]): Variables to set

        Raises:
            ValueError: If a non-shell script file lacks proper configuration
            RuntimeError: If setting environment variables fails
        """
        assert self.config is not None  # mypy
        commands_to_execute = [self.tools.state_command.code] + [f"{k}={v}" for k, v in env_variables.items()]
        commands = "\n".join(commands_to_execute)
        try:
            output = env.communicate(commands)
            # FIXME: remove dependency on environment
            if env.returncode != 0:
                msg = f"Nonzero return code: {env.returncode}\nOutput: {output}"
                raise RuntimeError(msg)  # noqa: TRY301
        except KeyboardInterrupt:
            raise
        except Exception:
            self.logger.warning("Failed to set environment variables")
            raise
        command_files = []
        for file in self.tools.config.command_files:
            datum = {}
            with open(file) as f:
                contents = f.read()
            datum["contents"] = contents
            filename = Path(file).name
            if not contents.strip().startswith("#!"):
                if filename.endswith(".sh"):
                    # files are sourced, so they are not executable
                    datum["name"] = Path(file).name
                    datum["type"] = "source_file"
                elif filename.startswith("_"):
                    # files are sourced, so they are not executable
                    datum["name"] = Path(file).name
                    datum["type"] = "utility"
                else:
                    msg = (
                        f"Non-shell script file {file} does not start with shebang.\n"
                        "Either add a shebang (#!) or change the file extension to .sh if you want to source it.\n"
                        "You can override this behavior by adding an underscore to the file name (e.g. _utils.py)."
                    )
                    raise ValueError(msg)
            else:
                # scripts are made executable
                datum["name"] = Path(file).name.rsplit(".", 1)[0]
                datum["type"] = "script"
            command_files.append(datum)
        env.add_commands(command_files)

    def get_environment_vars(self, env: MLGymEnv) -> dict[str, Any]:
        """
        Retrieves current environment variables from container.

        Args:
            env (MLGymEnv): Environment to query

        Returns:
            dict[str, Any]: Dictionary of environment variable names and values
        """
        assert self.config is not None
        env_vars = {}
        for var in self.tools.config.env_variables:
            env_vars[var] = env.communicate(f"echo ${var}").strip()
        return env_vars

    def _run_step(self, observation: str | None) -> tuple[str | None, bool]:
        """
        Executes a single step of the agent's decision-making loop.

        Gets environment state, queries model for action, executes action,
        and updates trajectory information.

        Args:
            observation (str | None): Current observation

        Returns:
            tuple[str | None, bool]: Tuple containing:
                - observation: New observation or None
                - done: Whether episode is complete
        """
        # FIXME: Environment dependency
        assert self._env is not None
        assert self.config is not None

        # NOTE: changed the state to be an empty string instead of None
        state = self._env.communicate(self.tools.state_command.name) if self.tools.state_command else ""
        stats_before = self.model.stats.to_dict()
        self._no_run_observation = None
        thought, action, output = self.forward(observation, self._env.get_available_actions(), state)

        # TODO: actions generated hooks here

        run_action: str = self.tools.guard_multiline_input(action).strip()

        done = False
        observation = None
        execution_t0 = time.perf_counter()

        assert self._env is not None
        assert self.config is not None
        versions_before = len(self._env.versions)
        if action in NO_RUN_ACTIONS and self._env.current_step < self._env.max_steps:
            # A malformed reply or a decision reply costs a step and runs nothing; the model sees the reason or
            # the recorded reply next. Past the step cap it goes to env.step, which ends the run.
            self._env.current_step += 1
            observation, done = self._no_run_observation or self.config.format_error_template, False
            if action == CHOICE_ACTION:
                self._env.snapshot_for_diff()
        else:
            observation, _, done, _info = self._env.step(run_action)
            self.info.update(_info)
        new_version = self._env.versions[-1] if len(self._env.versions) > versions_before else None
        self._reply_costs.append(self.model.stats.total_cost - stats_before["total_cost"])
        if run_action.strip() == self.tools.submit_command and any(
            command.name == self.tools.submit_command for command in self.tools.commands
        ):
            done = True
        if self.forecasts is not None:
            decision_active = self.forecasts.open is not None or self.forecasts.parsed is not None
            self.forecasts.record_step(
                step=self._env.current_step,
                action=action,
                response=output,
                observation=observation,
                spend=stats_delta(stats_before, self.model.stats.to_dict()),
                format_error=action == FORMAT_ERROR_ACTION,
                reply=action if action in DECISION_ACTIONS else None,
                ran=action not in NO_RUN_ACTIONS
                and not action.startswith("exit")
                and self._env.current_step <= self._env.max_steps,
                new_version=new_version,
                done=done,
                exit_status=self.info.get("exit_status"),
                diff=self._env.diff_since_snapshot() if decision_active and (new_version or done) else None,
            )

        execution_time = time.perf_counter() - execution_t0

        trajectory_step = TrajectoryStep(
            state=state,
            response=output,
            thought=thought,
            action=action,
            execution_time=execution_time,
            observation=observation,
        )
        self.trajectory.append(trajectory_step)
        model_stats: APIStats = self.model.stats
        self.info["model_stats"] = model_stats.to_dict()
        return observation, done

    def _run_loop(
        self,
        observation: str | None,
        start_stats: dict[str, Any],
        max_new_steps: int | None = None,
        stop_at_score: bool = False,
    ) -> None:
        """
        Run steps until the run ends, or until `max_new_steps` steps have run, or with `stop_at_score` until the
        first decision closes with a score (both without final scoring).
        """
        done = False
        new_steps = 0
        while not done:
            try:
                observation, done = self._run_step(observation)
            except Exception as e:
                self.logger.warning(f"Error in run step: {e}\nExiting environment...")
                done = True
                if self.forecasts is not None:
                    self.forecasts.finish(f"run error: {e}")
            new_steps += 1
            self.save_trajectory()
            if done:
                self.save_results()
            elif (max_new_steps is not None and new_steps >= max_new_steps) or (
                stop_at_score and self.forecasts is not None and self.forecasts.records
            ):
                break
        if self.forecasts is not None:
            self.forecasts.write({"spend_check": self.forecasts.reconcile(self.model.stats.to_dict(), start_stats)})

    def resume_at_choice(
        self,
        env: MLGymEnv,
        checkpoint: dict[str, Any],
        observation: str | None,
        reply: str,
        spend: dict[str, Any],
        traj_dir: Path | None = None,
        max_new_steps: int | None = None,
        stop_at_score: bool = False,
    ) -> dict[str, Any]:
        """
        Continue a run from a choice checkpoint (`forecasts/choices/dNNN.json`) in an environment whose workspace,
        versions and step count were already restored. The choice prompt is rebuilt from the saved history and
        state, `reply` stands in for the model's choice reply and `spend` is charged for it, and the run goes on
        as usual. Returns whether the rebuilt choice prompt matched the saved one.
        """
        assert env.task is not None
        assert env.container is not None
        self.init_environment_vars(env)
        self.setup(env.task.args)
        self.trajectory = Trajectory()
        self._env = env
        self.info = AgentInfo()
        self.traj_dir = traj_dir
        self._setup_forecasts(env, traj_dir)
        assert self.forecasts is not None, "the agent config does not ask for forecasts"

        shell = json.loads(checkpoint["shell_state"])
        env.communicate(f"cd {shell['working_dir']}")
        if shell["open_file"] != "n/a":
            env.communicate(f"export CURRENT_FILE={shell['open_file']}")

        from mlgym.backend.base import APIStats

        budget = checkpoint["budget"]
        self.model.stats = APIStats(**budget["model_stats"])
        self._reply_costs.clear()
        self._reply_costs.extend(budget["recent_reply_costs"])
        saved_prompt = checkpoint["history"][-1]
        self._history = [dict(item) for item in checkpoint["history"][:-1]]
        self.forecasts.restore(checkpoint["forecasts"], checkpoint["decision"], checkpoint["messages"][:-2])
        start_stats = self.model.stats.to_dict()
        self._injected_reply = (reply, spend)

        self._run_loop(observation, start_stats, max_new_steps, stop_at_score)
        rebuilt = self._history[len(checkpoint["history"]) - 1]
        return {
            "choice_prompt_matches": rebuilt["role"] == "user" and rebuilt["content"] == saved_prompt["content"],
            "messages_match": self._last_prompt_at_choice == checkpoint["messages"],
        }

    def run(
        self,
        env: MLGymEnv,
        observation: str | None = None,
        traj_dir: Path | None = None,
        return_type: str = "info_trajectory",
        init_model_stats: APIStats | None = None,
    ) -> AgentInfo | tuple[AgentInfo, Trajectory]:
        """
        Runs the agent in the given environment until completion.

        Manages the main interaction loop between agent and environment,
        including initialization, step execution, and result saving.

        Args:
            env (MLGymEnv): Environment to run in
            observation (str | None): Initial observation
            traj_dir (Path | None): Directory to save trajectory files
            return_type (str): Type of return value to provide
            init_model_stats (APIStats | None): Initial model statistics

        Returns:
            Various types depending on return_type:
                - "info_trajectory": Tuple of (info dict, trajectory list)
                - "info": Just the info dictionary
                - others: Specific field from last trajectory step

        Note:
            Saves trajectory and results to disk if traj_dir is provided.
        """
        assert env.task is not None
        assert env.container is not None

        if env.container is not None:
            self.logger.info(f"Initializing commands for container pid {env.container.pid}")
            self.init_environment_vars(env)

        self.setup(env.task.args, init_model_stats)
        # TODO: configure summarizer here

        # Save/reset some attributes
        # FIXME: Environment dependency
        self.trajectory = Trajectory()
        self._reply_costs.clear()
        self._env = env
        self.info = AgentInfo()
        self.traj_dir = traj_dir

        self.logger.info(f"Trajectory will be saved to {self.traj_path}")

        start_stats = self.model.stats.to_dict()
        self._setup_forecasts(env, traj_dir)
        self._run_loop(observation, start_stats)

        if self.traj_path is not None:
            self.logger.info(f"Trajectory saved to {self.traj_path}")
            self.logger.info(f"Results saved to {self.traj_path.parent / 'results.json'}")

        if return_type == "info":
            return self.info
        if return_type == "info_trajectory":
            return self.info, self.trajectory
        # FIXME: this is a hack so that users can get any specific field from the last trajectory step
        return self.trajectory[-1][return_type]  # type: ignore
