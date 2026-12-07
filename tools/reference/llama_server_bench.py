# /// script
# requires-python = ">=3.12"
# dependencies = []
# ///

import argparse
import json
import re
import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path

ENGINE = "llama-server"
EXPECTED_COMMIT = "1579b0254"
HEALTH_TIMEOUT_S = 120
REQUEST_TIMEOUT_S = 600


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run the scenario of a Foundry report.json with llama-server: same prompt IDs, "
        "new token count, warmup and run counts. Greedy, EOS ignored, no prompt cache."
    )
    parser.add_argument("--report", type=Path, required=True, help="Foundry report.json to reproduce.")
    parser.add_argument("--gguf", type=Path, required=True, help="GGUF file of the same model.")
    parser.add_argument("--out", type=Path, required=True, help="Directory that receives llama_server.json.")
    parser.add_argument("--port", type=int, default=8089)
    return parser.parse_args()


def read_scenario(report):
    config = report["config"]
    if config["batch_size"] != 1 or config["depth_token_count"] != 0:
        raise ValueError("Only reports with batch size 1 and depth 0 can be reproduced.")
    if config["prompt_token_count"] == 0 or config["new_token_count"] < 2:
        raise ValueError("The report needs a prompt and at least one decode step.")
    [prompt_ids] = report["prompt_ids"]
    return {
        "prompt_ids": prompt_ids,
        "new_token_count": config["new_token_count"],
        "warmup_run_count": report["warmup_run_count"],
        "run_count": config["run_count"],
    }


def server_version():
    output = subprocess.run(["llama-server", "--version"], capture_output=True, text=True, check=True)
    text = output.stdout + output.stderr
    match = re.search(r"version: \S+ \(build (\d+), commit ([0-9a-f]+)\)", text)
    if match is None:
        raise RuntimeError(f"Cannot read the llama-server version from: {text!r}")
    build, commit = match.groups()
    if commit != EXPECTED_COMMIT:
        raise RuntimeError(f"llama-server commit is {commit!r}, expected {EXPECTED_COMMIT!r}.")
    return f"build {build} ({commit})"


def post(port, path, body):
    request = urllib.request.Request(
        f"http://127.0.0.1:{port}{path}",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=REQUEST_TIMEOUT_S) as response:
        return json.loads(response.read())


def wait_until_healthy(port, server):
    deadline = time.monotonic() + HEALTH_TIMEOUT_S
    while time.monotonic() < deadline:
        if server.poll() is not None:
            raise RuntimeError("llama-server exited before becoming healthy.")
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=5) as response:
                if response.status == 200:
                    return
        except (urllib.error.URLError, ConnectionError):
            pass
        time.sleep(0.5)
    raise RuntimeError("llama-server did not become healthy in time.")


# llama-server times the prompt evaluation (prompt_ms) and the generation from
# the first sampled token to the last one (predicted_ms), which covers
# new_token_count - 1 decode steps, like Foundry's decode duration.
def run(port, prompt_ids, new_token_count):
    response = post(
        port,
        "/completion",
        {
            "prompt": prompt_ids,
            "n_predict": new_token_count,
            "ignore_eos": True,
            "temperature": 0.0,
            "cache_prompt": False,
            "return_tokens": True,
        },
    )
    timings = response["timings"]
    if timings["prompt_n"] != len(prompt_ids) or timings["predicted_n"] != new_token_count:
        raise RuntimeError(
            f"llama-server processed {timings['prompt_n']} prompt tokens and generated "
            f"{timings['predicted_n']}, expected {len(prompt_ids)} and {new_token_count}."
        )
    return {
        "prompt_ns": round(timings["prompt_ms"] * 1e6),
        "decode_ns": round(timings["predicted_ms"] * 1e6),
        "token_ids": response.get("tokens", []),
    }


def main():
    args = parse_args()
    scenario = read_scenario(json.loads(args.report.read_text()))
    version = server_version()
    prompt_ids = scenario["prompt_ids"]
    new_token_count = scenario["new_token_count"]
    context = len(prompt_ids) + new_token_count
    command = [
        "llama-server",
        "-m", str(args.gguf),
        "--host", "127.0.0.1",
        "--port", str(args.port),
        "-c", str(context),
        "-np", "1",
        "-ngl", "999",
    ]
    server = subprocess.Popen(command, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        wait_until_healthy(args.port, server)
        for _ in range(scenario["warmup_run_count"]):
            run(args.port, prompt_ids, new_token_count)
        runs = []
        for index in range(scenario["run_count"]):
            result = run(args.port, prompt_ids, new_token_count)
            runs.append(result)
            prompt_tps = len(prompt_ids) * 1e9 / result["prompt_ns"]
            decode_tps = (new_token_count - 1) * 1e9 / result["decode_ns"]
            print(
                f"Run {index + 1}: prompt_tokens_per_s={prompt_tps:.2f} decode_tokens_per_s={decode_tps:.2f}",
                flush=True,
            )
    finally:
        server.terminate()
        server.wait(timeout=30)

    output = {
        "engine": ENGINE,
        "gguf": args.gguf.name,
        "versions": {"llama.cpp": version},
        "command": command,
        "prompt_ids": prompt_ids,
        "new_token_count": new_token_count,
        "warmup_run_count": scenario["warmup_run_count"],
        "runs": runs,
    }
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "llama_server.json").write_text(json.dumps(output, indent=2) + "\n")
    print(f"Wrote {len(runs)} runs to {args.out / 'llama_server.json'}.")


if __name__ == "__main__":
    main()
