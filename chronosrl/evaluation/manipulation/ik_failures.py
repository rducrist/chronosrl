"""Render failed IK-controller episodes on arm_binpick_hard into one HTML page.

A batched screen over seeds 0..N-1 (PRNGKey(seed), as rollout.py --ik) finds the failures; each
is then rendered with rollout.py --ik in its own process, since Warp leaks GPU memory across
single-env rollouts in one process. Batched and single rollouts can diverge, so only seeds that
also fail in the single rollout are shown.

pixi run -e manipulation python -m chronosrl.evaluation.manipulation.ik_failures
"""

import json
import subprocess
import sys
import tomllib
from pathlib import Path

import jax

N, SHOW = 128, 8
OUT = Path("runs/ik_controller/failed_episodes")


def screen() -> list[int]:
    """Seeds in 0..N-1 whose episode fails in one batched (vmapped) run."""
    import jax.numpy as jnp
    from ml_collections import config_dict

    from chronosrl.environments import jaxgcrl
    from chronosrl.environments.jaxgcrl.manipulation import ik_controller as ikc

    with open("configs/arm_binpick_hard.toml", "rb") as f:
        env_config = config_dict.ConfigDict(tomllib.load(f)["environment"])
    env = jaxgcrl.TASKS[env_config.name](jaxgcrl.eval_config(env_config))
    act = ikc.make_controller(env)

    def episode(key: jax.Array) -> jax.Array:
        def body(carry: tuple, _: None) -> tuple:
            state, done = carry
            nxt = env.step(state, act(state.obs))
            return (nxt, done | (nxt.done > 0)), (nxt.metrics["success"] > 0) & ~done

        init = (env.reset(key), jnp.array(False))
        _, succ = jax.lax.scan(body, init, None, length=env.episode_length)
        return succ.any()

    succ = jax.jit(jax.vmap(episode))(jax.vmap(jax.random.PRNGKey)(jnp.arange(N)))
    return [int(s) for s in jnp.arange(N)[~succ]]


def run(*args: str) -> str:
    """Stdout of a fresh Python process with args."""
    return subprocess.run(
        [sys.executable, *args], capture_output=True, text=True, check=True
    ).stdout


def page(failed: list[int], shown: list[int], mismatched: list[int]) -> str:
    """Index page: a seed list on the left, the selected episode's viewer on the right."""
    items = "\n".join(f'<li><button data-src="seed{s}.html">seed {s}</button></li>' for s in shown)
    return f"""<!doctype html>
<html><head><meta charset="utf-8"><title>IK controller failures</title>
<style>
body{{margin:0;display:flex;height:100vh;font:14px system-ui,sans-serif}}
nav{{width:260px;padding:12px;overflow:auto;border-right:1px solid #ccc}}
ul{{list-style:none;padding:0}} li{{margin:0 0 8px}}
button{{font:inherit;padding:4px 10px;cursor:pointer;width:100%;text-align:left}}
button.on{{font-weight:bold}}
iframe{{flex:1;border:0}}
</style></head><body>
<nav><h3>IK controller failures</h3>
<p>Batched screen: {len(failed)}/{N} seeds failed (seeds 0–{N - 1}).
Shown: {len(shown)} that also fail in a single rollout.
Skipped {mismatched}: they failed in the batch but succeed alone.</p>
<p>Reproduce: <code>python -m chronosrl.rollout --ik --seed S</code></p>
<ul>{items}</ul></nav>
<iframe id="v"></iframe>
<script>
const v = document.getElementById("v"), bs = document.querySelectorAll("button");
bs.forEach(b => b.onclick = () => {{
  bs.forEach(x => x.classList.remove("on")); b.classList.add("on"); v.src = b.dataset.src;
}});
bs[0].click();
</script></body></html>
"""


def main() -> None:
    """Screen in a subprocess, render failures one process each, then write the index page."""
    failed = json.loads(run("-m", __spec__.name, "screen").strip().splitlines()[-1])
    print(f"batched screen: {len(failed)}/{N} failed", flush=True)

    OUT.mkdir(parents=True, exist_ok=True)
    shown, mismatched = [], []
    for s in failed:
        if len(shown) == SHOW:
            break
        html = OUT / f"seed{s}.html"
        run("-m", "chronosrl.rollout", "--ik", "--seed", str(s), "--output", str(html))
        if json.loads(html.with_suffix(".json").read_text())["goal_reached"]:
            mismatched.append(s)
            html.unlink()
            html.with_suffix(".json").unlink()
        else:
            shown.append(s)
        print(f"seed {s}: {'succeeded alone, skipped' if s in mismatched else 'failed'}")

    (OUT / "index.html").write_text(page(failed, shown, mismatched))
    print(f"Page: {(OUT / 'index.html').resolve()}")


if __name__ == "__main__":
    if sys.argv[1:] == ["screen"]:
        print(json.dumps(screen()))
    else:
        main()
