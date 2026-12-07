# /// script
# requires-python = ">=3.12"
# dependencies = [
#     "huggingface-hub==1.30.0",
#     "mlx==0.32.0",
#     "mlx-lm==0.31.3",
# ]
# ///

import argparse
import json
import time
from importlib.metadata import version
from pathlib import Path

import mlx.core as mx
from huggingface_hub import snapshot_download
from mlx_lm import load
from mlx_lm.generate import generate_step, generation_stream, wired_limit

ENGINE = "mlx"


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run the scenario of a Foundry report.json with MLX: same model, prompt IDs, "
        "new token count, warmup and run counts. Greedy, EOS ignored."
    )
    parser.add_argument("--report", type=Path, required=True, help="Foundry report.json to reproduce.")
    parser.add_argument("--out", type=Path, required=True, help="Directory that receives mlx.json.")
    return parser.parse_args()


def read_scenario(report):
    config = report["config"]
    if config["batch_size"] != 1 or config["depth_token_count"] != 0:
        raise ValueError("Only reports with batch size 1 and depth 0 can be reproduced.")
    if config["prompt_token_count"] == 0 or config["new_token_count"] < 2:
        raise ValueError("The report needs a prompt and at least one decode step.")
    [prompt_ids] = report["prompt_ids"]
    return {
        "model_id": report["metadata"]["model_id"],
        "prompt_ids": prompt_ids,
        "new_token_count": config["new_token_count"],
        "warmup_run_count": report["warmup_run_count"],
        "run_count": config["run_count"],
    }


# Same boundaries as Foundry's generation scope: the prompt duration ends when
# the first token is on the host, the decode duration runs from there to the
# last token. generate_step has no EOS test and samples greedily by default.
def run(model, prompt_ids, new_token_count):
    mx.synchronize()
    mx.reset_peak_memory()
    token_count = 0
    start_ns = time.perf_counter_ns()
    with wired_limit(model, [generation_stream]):
        for _token, _logprobs in generate_step(mx.array(prompt_ids), model, max_tokens=new_token_count):
            now_ns = time.perf_counter_ns()
            if token_count == 0:
                first_ns = now_ns
            last_ns = now_ns
            token_count += 1
    mx.synchronize()
    if token_count != new_token_count:
        raise RuntimeError(f"Generated {token_count} tokens instead of {new_token_count}.")
    return {
        "prompt_ns": first_ns - start_ns,
        "decode_ns": last_ns - first_ns,
        "peak_memory_bytes": mx.get_peak_memory(),
    }


def main():
    args = parse_args()
    if not mx.metal.is_available():
        raise RuntimeError("A Metal GPU is required to benchmark MLX.")
    mx.set_default_device(mx.gpu)
    scenario = read_scenario(json.loads(args.report.read_text()))
    snapshot = Path(snapshot_download(scenario["model_id"], local_files_only=True))
    model, _tokenizer = load(str(snapshot))
    prompt_ids = scenario["prompt_ids"]
    new_token_count = scenario["new_token_count"]

    for _ in range(scenario["warmup_run_count"]):
        run(model, prompt_ids, new_token_count)
    runs = []
    for index in range(scenario["run_count"]):
        result = run(model, prompt_ids, new_token_count)
        runs.append(result)
        prompt_tps = len(prompt_ids) * 1e9 / result["prompt_ns"]
        decode_tps = (new_token_count - 1) * 1e9 / result["decode_ns"]
        print(
            f"Run {index + 1}: prompt_tokens_per_s={prompt_tps:.2f} decode_tokens_per_s={decode_tps:.2f} "
            f"peak_memory_bytes={result['peak_memory_bytes']}",
            flush=True,
        )

    output = {
        "engine": ENGINE,
        "model_id": scenario["model_id"],
        "snapshot": snapshot.name,
        "versions": {package: version(package) for package in ["mlx", "mlx-lm"]},
        "device": str(mx.default_device()),
        "prompt_ids": prompt_ids,
        "new_token_count": new_token_count,
        "warmup_run_count": scenario["warmup_run_count"],
        "runs": runs,
    }
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "mlx.json").write_text(json.dumps(output, indent=2) + "\n")
    print(f"Wrote {len(runs)} runs to {args.out / 'mlx.json'}.")


if __name__ == "__main__":
    main()
