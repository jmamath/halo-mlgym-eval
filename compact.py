"""
Compact a saved choice prompt so that a DPO example fits Halo's training length.

A choice checkpoint (`<run>/forecasts/choices/dNNN.json`) holds the exact messages sent at a choice: the system
prompt, the task, every step so far, the decision prompt, the model's proposals and the choice prompt. After a
few steps that is far more than Halo's 8,192-token training length. The compact prompt keeps the parts a choice
depends on, word for word, and replaces the steps in between with a short summary:

1. system: the original system prompt;
2. user: the task as first shown (everything before its status line), a summary of the session so far (the
   workspace's version and score, the best version and score), then the decision prompt from its
   status line on, which lists every method tried with the validation RMSE it reached;
3. assistant: the model's proposals and forecasts, as it wrote them;
4. user: the choice prompt, as sent.

The command output shown with the decision prompt and any malformed replies are left out. At the first
decision there are no steps to summarise, so the original messages are kept.

    python compact.py <run>/forecasts/choices/d012.json --show     # print the compact prompt
    python compact.py <run> [<run> ...]                             # lengths of every choice in these runs

Lengths are estimated at 3.6 characters per token (the first choice prompts' ratio of characters to vLLM's
serving input tokens) unless `--tokenizer` points to a local copy of the model's tokenizer, which then applies
its chat template.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

STATUS = "(Current Step:"
DECISION = "DECISION POINT."
CHOICE = "CHOICE POINT."
FORECAST = "FORECAST POINT."
PROPOSAL = "PROPOSAL A:"
CHARS_PER_TOKEN = 3.6

Message = dict[str, str]


def parts(messages: list[Message], last: str = CHOICE) -> tuple[Message, Message, Message, Message, Message]:
    """
    The system prompt, first user message, decision prompt, proposals reply and the prompt after it (the choice
    prompt, or with `last=FORECAST` the forecast prompt of a forecast side call).
    """
    reply = max(i for i, m in enumerate(messages) if m["role"] == "assistant" and PROPOSAL in m["content"])
    decision = max(i for i in range(reply) if messages[i]["role"] == "user" and DECISION in messages[i]["content"])
    choice = messages[reply + 1]
    if messages[0]["role"] != "system" or messages[1]["role"] != "user" or last not in choice["content"]:
        msg = f"The messages do not have the expected system, task, decision, proposals and {last!r} prompt."
        raise ValueError(msg)
    return messages[0], messages[1], messages[decision], messages[reply], choice


def summary(checkpoint: dict[str, Any]) -> str:
    versions = {v["version"]: v["validation"]["rmse"] for v in checkpoint["versions"]}
    workspace = checkpoint["forecasts"].get("start_version")
    lines = ["SESSION SO FAR. The earlier steps are not shown. Summary:"]
    if versions:
        best = min(versions, key=lambda v: versions[v])
        lines.append(f"- Saved versions: {len(versions)}. Best validation RMSE: {versions[best]:.0f} (version {best}).")
    else:
        lines.append("- No validated version yet.")
    if workspace is not None and workspace in versions:
        lines.append(
            f"- Your workspace holds the files of version {workspace} (validation RMSE {versions[workspace]:.0f})."
        )
    return "\n".join(lines) + "\n\n"


def compact_messages(
    checkpoint: dict[str, Any], messages: list[Message] | None = None, last: str = CHOICE
) -> tuple[list[Message], bool]:
    """
    The compact prompt, and whether anything was left out of the original. `messages` defaults to the checkpoint's
    choice messages; a forecast side call's prompt (`last=FORECAST`) shares its checkpoint's state.
    """
    messages = checkpoint["messages"] if messages is None else messages
    system, task, decision, reply, choice = parts(messages, last)
    if decision is task:
        kept = [dict(system), dict(task), dict(reply), dict(choice)]
        return kept, len(messages) != len(kept)
    static = task["content"][: task["content"].index(STATUS)]
    status_on = decision["content"][decision["content"].index(STATUS) :]
    user = {"role": "user", "content": static + summary(checkpoint) + status_on}
    return [dict(system), user, dict(reply), dict(choice)], True


class Lengths:
    """Prompt plus reply length in tokens, from the model's tokenizer if given, otherwise estimated."""

    def __init__(self, tokenizer_dir: Path | None) -> None:
        self.tokenizer: Any = None
        if tokenizer_dir is not None:
            from transformers import AutoTokenizer

            self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_dir)

    @property
    def exact(self) -> bool:
        return self.tokenizer is not None

    def __call__(self, messages: list[Message], reply: str = "CHOICE: A") -> int:
        full = [*messages, {"role": "assistant", "content": reply}]
        if self.tokenizer is not None:
            return len(self.tokenizer.apply_chat_template(full, tokenize=True, return_dict=True)["input_ids"])
        return round(sum(len(m["content"]) for m in full) / CHARS_PER_TOKEN)


def checkpoints(paths: list[Path]) -> list[Path]:
    found = []
    for path in paths:
        if path.is_file():
            found.append(path)
        else:
            found.extend(sorted(path.glob("forecasts/choices/d*.json")))
    return found


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("paths", nargs="+", type=Path, help="choice checkpoints, or runs to take all of them from")
    parser.add_argument("--show", action="store_true", help="print each compact prompt")
    parser.add_argument("--tokenizer", type=Path, help="local directory with the model's tokenizer")
    parser.add_argument("--max_length", type=int, default=8192)
    args = parser.parse_args()

    length = Lengths(args.tokenizer)
    over = 0
    paths = checkpoints(args.paths)
    for path in paths:
        checkpoint = json.loads(path.read_text())
        messages, compacted = compact_messages(checkpoint)
        tokens = length(messages)
        original = length(checkpoint["messages"])
        over += tokens > args.max_length
        print(
            f"{path}: {'compacted' if compacted else 'original'}, {tokens} tokens "
            f"(original {original}){'' if length.exact else ', estimated'}"
            f"{'  OVER ' + str(args.max_length) if tokens > args.max_length else ''}"
        )
        if args.show:
            for message in messages:
                print(f"\n===== {message['role']} =====\n{message['content']}")
    print(f"{len(paths)} choices, {over} over {args.max_length} tokens")
    return 0 if over == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
