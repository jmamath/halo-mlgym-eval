"""
Convert an Inkling 2 Mini LoRA adapter saved by Halo into the adapter vLLM loads.

Halo saves the adapter under the live model's module names
(`base_model.model.model.language_model.layers.N.self_attn.q_proj.linear.lora_A.weight`), while vLLM reads the
checkpoint's names (`base_model.model.model.llm.layers.N.attn.wq_du.lora_A.weight`), the reverse of transformers'
`inkling2_loop` weight renaming. Halo's own exporter (`halo run export-engine-adapter`) does this for Inkling 2 but
refuses Mini, whose adapters no engine run had served. Only attention adapters are handled, the targets of Halo's
Inkling 2 Mini recipes; any other tensor stops the conversion.

As Halo's exporter does, the LoRA scaling (`lora_alpha / r`) is folded into B in fp32 and rounded once to bf16, and
the written config sets `lora_alpha` to `r`, so the engine scales by exactly 1.

    python convert_adapter.py <halo checkpoint dir> <output dir>

Serve it with `vllm serve thinkingmachines/Inkling-2-Mini --enable-lora --max-lora-rank <r>
--lora-modules <name>=<output dir>`, and give MLGym `--model litellm:hosted_vllm/<name>`, with a name containing
`inkling-2-mini` so MLGym applies the base model's price and request settings.
"""

from __future__ import annotations

import argparse
import json
import re
import struct
import sys
from pathlib import Path
from typing import Any

import numpy as np

LIVE = re.compile(
    r"base_model\.model\.model\.language_model\.layers\.(\d+)\.self_attn\."
    r"(q_proj|k_proj|v_proj|relative_position_bias|o_proj)\.linear\.lora_(A|B)\.weight"
)
CHECKPOINT = {
    "q_proj": "wq_du",
    "k_proj": "wk_dv",
    "v_proj": "wv_dv",
    "relative_position_bias": "wr_du",
    "o_proj": "wo_ud",
}
UNSUPPORTED = ("use_dora", "use_rslora", "lora_bias", "modules_to_save", "rank_pattern", "alpha_pattern")


def read_safetensors(path: Path) -> dict[str, tuple[list[int], np.ndarray]]:
    """Each bf16 tensor's shape and raw bits (uint16)."""
    data = path.read_bytes()
    size = struct.unpack("<Q", data[:8])[0]
    header = json.loads(data[8 : 8 + size])
    header.pop("__metadata__", None)
    tensors = {}
    for name, info in header.items():
        if info["dtype"] != "BF16":
            msg = f"{name} is {info['dtype']}, not BF16."
            raise ValueError(msg)
        start, end = info["data_offsets"]
        tensors[name] = (info["shape"], np.frombuffer(data[8 + size + start : 8 + size + end], dtype="<u2"))
    return tensors


def write_safetensors(path: Path, tensors: dict[str, tuple[list[int], np.ndarray]]) -> None:
    header: dict[str, Any] = {"__metadata__": {"format": "pt"}}
    offset = 0
    for name, (shape, bits) in tensors.items():
        header[name] = {"dtype": "BF16", "shape": shape, "data_offsets": [offset, offset + bits.nbytes]}
        offset += bits.nbytes
    encoded = json.dumps(header, separators=(",", ":")).encode()
    encoded += b" " * (-len(encoded) % 8)
    path.write_bytes(struct.pack("<Q", len(encoded)) + encoded + b"".join(b.tobytes() for _, b in tensors.values()))


def scale_bf16(bits: np.ndarray, scaling: float) -> np.ndarray:
    """`bits` (bf16) times `scaling` in fp32, rounded to the nearest bf16, ties to even, as torch rounds."""
    value = (bits.astype(np.uint32) << 16).view(np.float32) * np.float32(scaling)
    wide = value.view(np.uint32)
    return ((wide + 0x7FFF + ((wide >> 16) & 1)) >> 16).astype("<u2")


def convert(adapter_dir: Path, output_dir: Path) -> int:
    config = json.loads((adapter_dir / "adapter_config.json").read_text())
    refused = [key for key in UNSUPPORTED if config.get(key)]
    if refused:
        msg = f"The adapter sets {', '.join(refused)}, which this conversion does not handle."
        raise ValueError(msg)
    rank, scaling = config["r"], config["lora_alpha"] / config["r"]

    converted = {}
    for name, (shape, bits) in read_safetensors(adapter_dir / "adapter_model.safetensors").items():
        match = LIVE.fullmatch(name)
        if match is None:
            msg = f"{name} is not an Inkling 2 attention adapter tensor."
            raise ValueError(msg)
        layer, module, side = match.groups()
        target = f"base_model.model.model.llm.layers.{layer}.attn.{CHECKPOINT[module]}.lora_{side}.weight"
        converted[target] = (shape, scale_bf16(bits, scaling) if side == "B" else bits)

    output_dir.mkdir(parents=True)
    write_safetensors(output_dir / "adapter_model.safetensors", converted)
    modules = sorted({name.split(".")[-3] for name in converted})
    engine_config = {
        "peft_type": "LORA",
        "task_type": "CAUSAL_LM",
        "base_model_name_or_path": config["base_model_name_or_path"],
        "revision": config.get("revision"),
        "r": rank,
        "lora_alpha": rank,
        "target_modules": modules,
        "use_dora": False,
        "use_rslora": False,
        "lora_dropout": 0.0,
        "bias": "none",
    }
    (output_dir / "adapter_config.json").write_text(json.dumps(engine_config, indent=2) + "\n")
    print(
        f"{len(converted)} tensors, rank {rank}, scaling {scaling:g} folded into B, modules {modules} -> {output_dir}"
    )
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("adapter_dir", type=Path, help="a checkpoint directory of a Halo LoRA run")
    parser.add_argument("output_dir", type=Path, help="where to write the vLLM adapter (must not exist)")
    args = parser.parse_args()
    return convert(args.adapter_dir, args.output_dir)


if __name__ == "__main__":
    sys.exit(main())
