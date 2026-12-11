"""
Copyright (c) Meta Platforms, Inc. and affiliates.

Litellm model implementation for the MLGym framework.

This module provides a model implementation that uses the Litellm library
to interact with different LLM providers. It handles cost tracking,
context window management, and API interactions.

Adapted from SWE-agent/sweagent/agent/models.py
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import litellm
import litellm.types.utils
from tenacity import (
    retry,
    retry_if_not_exception_type,
    stop_after_attempt,
    wait_random_exponential,
)

from mlgym.backend import _MAX_RETRIES
from mlgym.backend.base import BaseModel, ModelArguments
from mlgym.exceptions import ContextWindowExceededError, CostLimitExceededError

if TYPE_CHECKING:
    from mlgym.types import HistoryItem

# litellm._turn_on_debug()

# Prices for models we serve ourselves, in USD per million tokens. A served model name (base model or
# LoRA adapter) that contains the key gets that price. Inkling 2 Mini: public price on Prime Intellect
# and OpenRouter, 2026-12-03. No cache discount; reasoning tokens count as output.
SELF_SERVED_PRICES_PER_MILLION = {
    "inkling-2-mini": {"input": 0.06, "output": 0.24},
}

# Request settings for self-served models, fixed so that base and tuned runs are identical.
# The output cap guards against long reasoning loops, which the Inkling 2 Mini model card warns about.
SELF_SERVED_REQUEST_DEFAULTS = {
    "inkling-2-mini": {"reasoning_effort": "low", "max_tokens": 8192},
}


def _match(model_name: str, table: dict[str, dict]) -> dict | None:
    name = model_name.lower()
    return next((value for key, value in table.items() if key in name), None)


def self_served_price(model_name: str) -> dict[str, float] | None:
    return _match(model_name, SELF_SERVED_PRICES_PER_MILLION)


class LiteLLMModel(BaseModel):
    def __init__(self, args: ModelArguments) -> None:
        """Model served by the `litellm` library."""
        super().__init__(args)

        self._setup_client()

    def _setup_client(self) -> None:
        self.model_name = self.args.model_name.split(":")[1]
        self.model_max_input_tokens = litellm.model_cost.get(self.model_name, {}).get("max_input_tokens")
        self.model_max_output_tokens = litellm.model_cost.get(self.model_name, {}).get("max_output_tokens")
        self.lm_provider = litellm.model_cost.get(self.model_name, {}).get("litellm_provider")
        self.price = self_served_price(self.model_name)
        if self.price is not None:
            self.logger.info(f"Pricing {self.model_name!r} at {self.price} USD per million tokens")
        elif self.lm_provider is None and self.args.host_url is not None:
            # ! TODO: Add an option to provide custom model metadata.
            self.logger.warning(
                f"Using a custom API base: {self.args.host_url}. Cost management and context length error checking will not work."
            )

    def update_stats(self, input_tokens: int, output_tokens: int, cost: float = 0.0) -> float:
        self.stats.total_cost += cost
        self.stats.task_cost += cost
        self.stats.tokens_sent += input_tokens
        self.stats.tokens_received += output_tokens
        self.stats.api_calls += 1

        # Log updated cost values to std. err
        self.logger.debug(
            f"input_tokens={input_tokens:,}, "
            f"output_tokens={output_tokens:,}, "
            f"instance_cost={self.stats.task_cost:.6f}, "
            f"cost={cost:.6f}",
        )
        self.logger.debug(
            f"total_tokens_sent={self.stats.tokens_sent:,}, "
            f"total_tokens_received={self.stats.tokens_received:,}, "
            f"total_cost={self.stats.total_cost:.6f}, "
            f"total_api_calls={self.stats.api_calls:,}",
        )

        # Check whether total cost or instance cost limits have been exceeded
        if 0 < self.args.total_cost_limit <= self.stats.total_cost:
            self.logger.warning(f"Cost {self.stats.total_cost:.2f} exceeds limit {self.args.total_cost_limit:.2f}")
            msg = "Total cost limit exceeded"
            raise CostLimitExceededError(msg)

        if 0 < self.args.per_instance_cost_limit <= self.stats.task_cost:
            self.logger.warning(
                f"Cost {self.stats.task_cost:.2f} exceeds limit {self.args.per_instance_cost_limit:.2f}"
            )
            msg = "Instance cost limit exceeded"
            raise CostLimitExceededError(msg)

        return cost

    @retry(
        wait=wait_random_exponential(min=60, max=180),
        reraise=True,
        stop=stop_after_attempt(_MAX_RETRIES),
        retry=retry_if_not_exception_type(
            (
                CostLimitExceededError,
                RuntimeError,
                litellm.exceptions.UnsupportedParamsError,
                litellm.exceptions.NotFoundError,
                litellm.exceptions.PermissionDeniedError,
                litellm.exceptions.ContextWindowExceededError,
                litellm.exceptions.APIError,
            )
        ),
    )
    def query(
        self,
        history: list[HistoryItem],
        is_demonstration: bool = False,
        model_name: str | None = None,
        temperature: float | None = None,
    ) -> str:
        """Query the model; `model_name` sends this one request to another model on the same server, at this price,
        and `temperature` overrides the model's temperature for it."""
        messages = self.history_to_messages(history, is_demonstration)
        # ensure that we are not just passing the demostratin (str)
        assert isinstance(messages, list)

        input_tokens: int = litellm.utils.token_counter(messages=messages, model=self.model_name)
        if self.model_max_input_tokens is None:
            self.logger.warning(f"No max input tokens found for model {self.model_name!r}")
        elif input_tokens > self.model_max_input_tokens:
            msg = f"Input tokens {input_tokens} exceed max tokens {self.model_max_input_tokens}"
            raise ContextWindowExceededError(msg)
        extra_args = {}
        if self.args.host_url:
            extra_args["api_base"] = self.args.host_url

        completion_kwargs = {**(_match(self.model_name, SELF_SERVED_REQUEST_DEFAULTS) or {}), **self.args.completion_kwargs}
        if self.lm_provider == "anthropic":
            completion_kwargs["max_tokens"] = self.model_max_output_tokens
        if self.args.sampling_seed is not None:
            completion_kwargs["seed"] = self.args.sampling_seed
        try:
            response: litellm.types.utils.ModelResponse = litellm.completion(
                model=model_name or self.model_name,
                messages=messages,
                temperature=self.args.temperature if temperature is None else temperature,
                top_p=self.args.top_p,
                api_version=self.args.api_version,
                **completion_kwargs,
                **extra_args,
            )
        except Exception:
            self.logger.exception("Error during LLM query")
            raise
        choices: litellm.types.utils.Choices = response.choices  # type: ignore
        output = choices[0].message.content or ""
        # output_dict = {"message": output}

        # update stats
        if self.price is not None:
            # Use the server's token counts, which include reasoning tokens in the completion.
            input_tokens = response.usage.prompt_tokens  # type: ignore[attr-defined]
            output_tokens = response.usage.completion_tokens  # type: ignore[attr-defined]
            cost = (input_tokens * self.price["input"] + output_tokens * self.price["output"]) / 1e6
        else:
            cost = litellm.cost_calculator.completion_cost(response)
            output_tokens = litellm.utils.token_counter(text=output, model=self.model_name)
        self.update_stats(input_tokens=input_tokens, output_tokens=output_tokens, cost=cost)

        return output

    def history_to_messages(
        self,
        history: list[HistoryItem],
        is_demonstration: bool = False,
    ) -> str | list[dict[str, str]]:
        if is_demonstration:
            history = [entry for entry in history if entry["role"] != "system"]
            return "\n".join([entry.get("content") or "" for entry in history])

        messages = []
        for entry in history:
            messages.append({"role": entry["role"], "content": entry.get("content") or ""})
        return messages
