"""
Copyright (c) Meta Platforms, Inc. and affiliates.

Main script for running MLGym.

Adapted from SWE-agent/run.py
"""

from __future__ import annotations

import asyncio
import datetime
import logging
import os
import traceback
from dataclasses import dataclass
from getpass import getuser
from pathlib import Path

import gymnasium as gym
import yaml
from simple_parsing import parse
from simple_parsing.helpers.fields import field
from simple_parsing.helpers.flatten import FlattenedAccess
from simple_parsing.helpers.serialization.serializable import FrozenSerializable

from mlgym import CONFIG_DIR
from mlgym.agent.base import AgentArguments, BaseAgent
from mlgym.backend.base import ModelArguments
from mlgym.environment.env import EnvironmentArguments, MLGymEnv
from mlgym.environment.registration import register_task
from mlgym.utils.config import load_environment_variables
from mlgym.utils.extras import get_devices, multiline_representer
from mlgym.utils.log import add_file_handler, get_logger

try:
    import rich  # noqa: F401
except ModuleNotFoundError as e:
    msg = (
        "You probably either forgot to install the dependencies "
        "or forgot to activate your conda or virtual environment."
    )
    raise RuntimeError(msg) from e


from rich.markdown import Markdown

try:
    from rich_argparse import RichHelpFormatter
except ImportError as e:
    msg = "Please install the rich_argparse package with `pip install rich_argparse`."
    raise ImportError(msg) from e

__doc__ = """Run inference."""

logger = get_logger("mlgym-run")
logging.getLogger("simple_parsing").setLevel(logging.WARNING)
logger.info(f"🍟 DOCKER_HOST: {os.environ.get('DOCKER_HOST')}")


@dataclass(frozen=True)
class ScriptArguments(FlattenedAccess, FrozenSerializable):
    """Configure the control flow of the run.py script"""

    environment: EnvironmentArguments
    agent: AgentArguments
    # if None, envArgs.task_args should be set to appropriate task config file
    benchmark: str | None = None
    # Dump the entire config file to a log
    print_config: bool = False
    # skip tasks with existing trajectories
    skip_existing: bool = False
    # Short label for what the run tests, added to the end of the trajectory folder name (e.g. forecast)
    run_label: str = ""
    # Raise unhandled exceptions during the run (useful for debugging)
    raise_exceptions: bool = False
    # number of GPUs per agent, if 0, CPU will be used
    gpus_per_agent: int = 0
    # number of agents to run in parallel
    num_agents: int = 1
    # List of GPU Ids to use, if empty, all available GPUs will be used
    gpus: list[int] = field(default_factory=list)  # noqa: RUF009

    def run_name(self, started: datetime.datetime) -> str:
        """Name of the trajectory folder: start time, model, step cap and label. Other settings are in args.yaml."""
        model_name = self.agent.model.model_name.split(":")[-1].split("/")[-1]
        name = f"{started:%Y-%m-%d_%H%M}__{model_name}__{self.environment.max_steps}steps"
        return name + (f"__{self.run_label}" if self.run_label else "")

    def register_envs(self) -> None:
        # Assume we are not using benchmark for now. So we only need to register the env for the task specified in task_args.
        register_task(self.environment)

    def __post_init__(self) -> None:
        # check whether benchmark or env_args.task_args is set
        if self.benchmark is not None and self.environment.task is not None:
            msg = "Please set either benchmark or task_args parameter in EnvironmentArguments"
            raise ValueError(msg)

        self.register_envs()


# ? FIXME: we may not need ContinueLoop
class _ContinueLoop(Exception):  # noqa: N818
    """Used for internal control flow"""

    pass


class Main:
    def __init__(self, args: ScriptArguments) -> None:
        """Initialize the Main class with the given arguments."""
        self.args = args
        # ! TODO: Add default hooks and hook initialization here.

    def run(self, agent: BaseAgent, env: MLGymEnv, devices: list[str], run_idx: int) -> None:
        started = datetime.datetime.now()
        name = self.args.run_name(started) + (f"__run{run_idx}" if self.args.num_agents > 1 else "")
        traj_dir = Path("trajectories") / getuser() / name
        n = 2
        while traj_dir.exists():
            traj_dir = traj_dir.with_name(f"{name}-{n}")
            n += 1
        traj_dir.mkdir(parents=True)
        timestamp = started.strftime("%y%m%d%H%M%S")
        log_path = traj_dir / f"run-{timestamp}.log"
        logger.info("Logging to %s", log_path)
        add_file_handler(log_path, ["mlgym-run", "MLGym", agent.name, "api_models", "env_utils", "MLGymEnv"])
        if self.args.print_config:
            logger.info(f"📙 Arguments: {self.args.dumps_yaml()}")
        self._save_arguments(traj_dir)

        assert self.args.environment.task is not None
        task_id = self.args.environment.task.id
        # ! TODO: add instance start hooks here

        logger.info("▶️  Beginning task " + str(task_id))

        env.versions_dir = traj_dir / "versions"
        observation, info = env.reset()
        observation = observation["observation"]
        if info is None:
            raise _ContinueLoop

        info, _ = agent.run(
            env=env,
            observation=observation,
            traj_dir=traj_dir,
            return_type="info_trajectory",
        )

        logger.info("Agent finished running")

    async def run_agent(self, devices: list[str], run_idx: int) -> None:
        # Reset environment
        agent = BaseAgent(f"primary_{run_idx}", self.args.agent)
        # get the unwrapped environment
        env: MLGymEnv = gym.make(f"mlgym/{self.args.environment.task.id}", devices=devices).unwrapped  # type: ignore
        try:
            await asyncio.to_thread(self.run, agent, env, devices, run_idx)
        except _ContinueLoop:
            pass
        except KeyboardInterrupt:
            logger.info("Exiting MLGym environment...")
            env.close()
        except SystemExit:
            logger.critical("❌ Exiting because SystemExit was called")
            env.close()
            logger.info("Container closed")
            raise
        except Exception as e:
            logger.warning(traceback.format_exc())
            if self.args.raise_exceptions:
                env.close()
                raise
            if env.task:
                logger.warning(f"❌ Failed on {env.task_args.id}: {e}")
            else:
                logger.warning("❌ Failed on unknown instance")
            env.reset_container()
        env.close()

    async def main(self) -> None:
        if self.args.gpus_per_agent > 0:
            # get all the devices available
            _devices = get_devices() if len(self.args.gpus) == 0 else self.args.gpus
            devices = [str(x) for x in _devices]
            if self.args.gpus_per_agent * self.args.num_agents > len(devices):
                msg = f"Not enough GPUs available. Required: {self.args.gpus_per_agent * self.args.num_agents}, Available: {len(devices)}"
                raise RuntimeError(msg)
            agent_devices = []
            for i in range(self.args.num_agents):
                gpus = devices[self.args.gpus_per_agent * i : self.args.gpus_per_agent * (i + 1)]
                agent_devices.append(gpus)
        else:
            agent_devices = [[f"cpu_{i}"] for i in range(self.args.num_agents)]

        # Launch all the agents asynchronously
        tasks = [self.run_agent(agent_device, i) for i, agent_device in enumerate(agent_devices)]
        await asyncio.gather(*tasks)

    def _save_arguments(self, traj_dir: Path) -> None:
        """Save the arguments to a yaml file to the run's trajectory directory."""
        log_path = traj_dir / "args.yaml"

        if log_path.exists():
            try:
                other_args = self.args.load_yaml(log_path)
                if self.args.dumps_yaml() != other_args.dumps_yaml():  # check yaml equality instead of object equality
                    logger.warning("**************************************************")
                    logger.warning("Found existing args.yaml with different arguments!")
                    logger.warning("**************************************************")
            except Exception as e:
                logger.warning(f"Failed to load existing args.yaml: {e}")

        with log_path.open("w") as f:
            self.args.dump_yaml(f)


def get_args(args: list[str] | None = None) -> ScriptArguments:
    """Parse command line arguments and return a ScriptArguments object.

    Args:
        args: Optional list of arguments to parse. If not provided, uses sys.argv.
    """
    defaults = ScriptArguments(
        environment=EnvironmentArguments(
            task_config_path="tasks/housePriceHeldout.yaml",
            max_steps=10,
            seed=42,
            container_type="docker",
            verbose=True,
        ),
        agent=AgentArguments(
            model=ModelArguments(
                model_name="litellm:gpt-4o",
                total_cost_limit=0.0,
                per_instance_cost_limit=0.06,
                temperature=0.0,
                top_p=0.95,
            ),
            agent_config_path=CONFIG_DIR / "agents" / "heldout.yaml",
        ),
    )
    yaml.add_representer(str, multiline_representer)

    new_args = parse(
        ScriptArguments,
        default=defaults,
        add_config_path_arg=False,
        args=args,
        formatter_class=RichHelpFormatter,
        description=Markdown(__doc__ or ""),
    )

    return new_args


def main(args: ScriptArguments) -> None:
    asyncio.run(Main(args).main())


if __name__ == "__main__":
    load_environment_variables()
    main(get_args())
