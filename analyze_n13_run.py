#!/usr/bin/env python3
"""
Summarize progress for the ongoing n=13 sorting-network training run.

The script parses the trainer log, extracts per-episode statistics, and prints a
few aggregated insights so we can check on the run without scrolling through
hundreds of thousands of log lines.
"""

from __future__ import annotations

import argparse
import ast
import math
import re
from collections import Counter
from pathlib import Path
from statistics import mean
from typing import Dict, Iterable, List, Optional, Tuple

WORKSPACE_ROOT = Path(__file__).resolve().parent
DEFAULT_LOG = WORKSPACE_ROOT / "logs" / "n13_logs_mlpqnet.logs"

EPISODE_RE = re.compile(r"Episode\s+(\d+)\s*/\s*(\d+)")
NEW_BEST_RE = re.compile(
    r"New best:\s+(\d+)\s+comparators(?:\s+\(target:\s+(\d+)\))?", re.IGNORECASE
)

FIELD_MAP = [
    ("Avg reward (last 10 eps)", "avg_reward_10", float),
    ("Avg loss (last 100)", "avg_loss_100", float),
    ("Avg Q-value (last 100)", "avg_q_100", float),
    ("Avg steps (last 10 eps)", "avg_steps_10", int),
    ("Epsilon", "epsilon", float),
    ("Learning rate", "lr", float),
    ("Time per episode", "time_per_episode_s", float),
    ("Time per step", "time_per_step_ms", float),
    ("Steps per second", "steps_per_second", float),
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Summarize the ongoing n13 training run."
    )
    parser.add_argument(
        "--log-path",
        type=Path,
        default=DEFAULT_LOG,
        help="Path to the trainer log (default: %(default)s)",
    )
    parser.add_argument(
        "--max-lines",
        type=int,
        default=None,
        help="Only parse the first N lines (useful while prototyping).",
    )
    parser.add_argument(
        "--plots-dir",
        type=Path,
        default=None,
        help="If set, export line plots (reward, loss, epsilon, best comparators).",
    )
    return parser.parse_args()


def parse_numeric_field(raw_line: str, cast) -> Optional[float]:
    try:
        _, rhs = raw_line.split(":", 1)
    except ValueError:
        return None
    token = rhs.strip().split()[0]
    if token.lower() == "inf":
        return math.inf
    try:
        value = float(token)
    except ValueError:
        return None
    if cast is int:
        return int(round(value))
    return cast(value)


def parse_log(
    path: Path, max_lines: Optional[int] = None
) -> Tuple[List[Dict], List[Dict]]:
    episodes: List[Dict] = []
    improvements: List[Dict] = []
    current: Optional[Dict] = None
    last_episode_number: Optional[int] = None

    with path.open("r", encoding="utf-8", errors="ignore") as handle:
        for idx, raw_line in enumerate(handle, 1):
            if max_lines is not None and idx > max_lines:
                break
            line = raw_line.rstrip("\n")
            stripped = line.strip()
            if not stripped:
                continue

            episode_match = EPISODE_RE.match(stripped)
            if episode_match:
                if current:
                    episodes.append(current)
                    last_episode_number = current.get("episode")
                current = {
                    "episode": int(episode_match.group(1)),
                    "episode_limit": int(episode_match.group(2)),
                }
                continue

            new_best_match = NEW_BEST_RE.search(stripped)
            if new_best_match:
                episode_for_improvement: Optional[int] = None
                if current and current.get("episode") is not None:
                    episode_for_improvement = current["episode"]
                elif last_episode_number is not None:
                    episode_for_improvement = last_episode_number
                if episode_for_improvement is not None:
                    improvements.append(
                        {
                            "episode": episode_for_improvement,
                            "comparators": int(new_best_match.group(1)),
                            "target": (
                                int(new_best_match.group(2))
                                if new_best_match.group(2)
                                else None
                            ),
                        }
                    )
                continue

            if current is None:
                # We haven't seen an episode header yet.
                continue

            # Episode-specific lines.
            for prefix, key, caster in FIELD_MAP:
                if stripped.startswith(prefix):
                    value = parse_numeric_field(stripped, caster)
                    if value is not None:
                        current[key] = value
                    break
            else:
                if stripped.startswith("Best found"):
                    best_value = parse_numeric_field(stripped, int)
                    current["best_found"] = best_value
                elif stripped.startswith("Action distribution"):
                    payload = stripped.split(":", 1)[1].strip()
                    try:
                        current["action_distribution"] = ast.literal_eval(payload)
                    except (ValueError, SyntaxError):
                        current["action_distribution"] = {}
                elif stripped.startswith("Estimated time remaining"):
                    current["eta"] = stripped.split(":", 1)[1].strip()

    if current:
        episodes.append(current)

    return episodes, improvements


def summarize_actions(episodes: Iterable[Dict]) -> Tuple[Counter, int]:
    counter: Counter = Counter()
    for episode in episodes:
        dist = episode.get("action_distribution")
        if isinstance(dist, dict):
            normalized = {int(k): int(v) for k, v in dist.items()}
            counter.update(normalized)
    return counter, sum(counter.values())


def safe_mean(values: Iterable[float]) -> Optional[float]:
    data = list(values)
    return mean(data) if data else None


def fmt(value: Optional[float], precision: int = 3, suffix: str = "") -> str:
    if value is None:
        return "n/a"
    if isinstance(value, float) and math.isinf(value):
        return "inf"
    return f"{value:.{precision}f}{suffix}"


def fmt_best(value: Optional[float]) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, float) and math.isinf(value):
        return "inf"
    return f"{int(value)}"


def print_section(title: str) -> None:
    print(title)
    print("-" * len(title))


def extract_series(episodes: Iterable[Dict], key: str) -> Tuple[List[int], List[float]]:
    series = [
        (int(ep["episode"]), ep[key])
        for ep in episodes
        if key in ep and ep[key] is not None
    ]
    series.sort(key=lambda item: item[0])
    if not series:
        return [], []
    xs, ys = zip(*series)
    return list(xs), list(ys)


def best_so_far_series(episodes: Iterable[Dict]) -> Tuple[List[int], List[float]]:
    xs: List[int] = []
    ys: List[float] = []
    best = math.inf
    for ep in sorted(episodes, key=lambda item: item.get("episode", 0)):
        ep_best = ep.get("best_found")
        if isinstance(ep_best, (int, float)) and not math.isinf(ep_best):
            best = min(best, ep_best)
        if not math.isinf(best) and ep.get("episode") is not None:
            xs.append(int(ep["episode"]))
            ys.append(best)
    return xs, ys


def generate_plots(
    episodes: List[Dict], output_dir: Path, *, max_lines: Optional[int] = None
) -> None:
    try:
        import matplotlib  # type: ignore[import-not-found]

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt  # type: ignore[import-not-found]
    except ImportError:  # pragma: no cover - optional dependency
        print(
            "matplotlib is not installed; skipping plot export. "
            "Run `pip install matplotlib` to enable."
        )
        return

    output_dir.mkdir(parents=True, exist_ok=True)
    if max_lines:
        print(f"Exporting plots (parsed first {max_lines} lines only)...")
    else:
        print("Exporting plots...")

    def save_line_plot(
        key: str,
        ylabel: str,
        title: str,
        filename: str,
        *,
        series_fn=None,
    ) -> None:
        if series_fn is None:
            xs, ys = extract_series(episodes, key)
        else:
            xs, ys = series_fn(episodes, key)
        if not xs:
            print(f"  Skipping {title.lower()} plot — no data yet.")
            return
        fig, ax = plt.subplots(figsize=(8, 3.5))
        ax.plot(xs, ys, linewidth=1.5)
        ax.set_xlabel("Episode")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.grid(True, alpha=0.25)
        fig.tight_layout()
        out_path = output_dir / filename
        fig.savefig(out_path, dpi=150)
        plt.close(fig)
        print(f"  Saved {title.lower()} plot -> {out_path}")

    save_line_plot(
        "avg_reward_10",
        "Reward (avg last 10)",
        "Reward Trend",
        "reward.png",
    )
    save_line_plot(
        "avg_loss_100",
        "Loss (avg last 100)",
        "Loss Trend",
        "loss.png",
    )
    save_line_plot(
        "avg_q_100",
        "Avg Q-value (last 100)",
        "Q-value Trend",
        "q_value.png",
    )
    save_line_plot(
        "epsilon",
        "Epsilon",
        "Exploration Schedule",
        "epsilon.png",
    )
    save_line_plot(
        "best",
        "Comparators",
        "Best Comparator Progress",
        "best_comparator.png",
        series_fn=lambda eps, _key: best_so_far_series(eps),
    )
    save_line_plot(
        "steps_per_second",
        "Steps / second",
        "Throughput",
        "steps_per_second.png",
    )
    save_line_plot(
        "time_per_episode_s",
        "Seconds",
        "Time per Episode",
        "time_per_episode.png",
    )


def render_report(
    log_path: Path,
    episodes: List[Dict],
    improvements: List[Dict],
    max_lines: Optional[int],
) -> None:
    first = episodes[0]
    last = episodes[-1]

    print(f"Log file: {log_path}")
    if max_lines:
        print(f"(parsed first {max_lines} lines only)")
    print()

    print_section("Run Progress")
    print(
        f"  Episodes parsed: {len(episodes)} "
        f"(latest {last.get('episode')}/{last.get('episode_limit')})"
    )
    eps_change = (
        last.get("epsilon") - first.get("epsilon")
        if first.get("epsilon") is not None and last.get("epsilon") is not None
        else None
    )
    if last.get("epsilon") is not None:
        eps_line = f"  Epsilon now {last['epsilon']:.4f}"
        if eps_change is not None:
            eps_line += f" (Δ {eps_change:+.4f} from episode {first['episode']})"
        print(eps_line)
    if last.get("lr") is not None:
        print(f"  Learning rate: {last['lr']:.6f}")

    best_candidates = [
        ep["best_found"]
        for ep in episodes
        if isinstance(ep.get("best_found"), (int, float))
        and not math.isinf(ep["best_found"])
    ]
    best_candidates.extend(imp["comparators"] for imp in improvements)
    overall_best = min(best_candidates) if best_candidates else None
    print(f"  Best comparator so far: {fmt_best(overall_best)}")
    if last.get("eta"):
        print(f"  Latest ETA: {last['eta']}")
    print()

    print_section("Reward / Loss Snapshot")
    reward_points = [
        (ep["episode"], ep["avg_reward_10"])
        for ep in episodes
        if "avg_reward_10" in ep
    ]
    if reward_points:
        best_reward_episode, best_reward = max(reward_points, key=lambda item: item[1])
        worst_reward_episode, worst_reward = min(reward_points, key=lambda item: item[1])
        print(
            f"  Avg reward range (last 10 eps): {worst_reward:.3f} "
            f"(ep {worst_reward_episode}) ➜ {best_reward:.3f} (ep {best_reward_episode})"
        )
        print(
            f"  Latest avg reward: {last.get('avg_reward_10', 'n/a')} "
            f"(episode {last.get('episode')})"
        )
    loss_values = [
        (ep["episode"], ep["avg_loss_100"])
        for ep in episodes
        if "avg_loss_100" in ep
    ]
    if loss_values:
        max_loss_episode, max_loss = max(loss_values, key=lambda item: item[1])
        min_loss_episode, min_loss = min(loss_values, key=lambda item: item[1])
        print(
            f"  Avg loss range (last 100): {min_loss:.4f} (ep {min_loss_episode}) "
            f"➜ {max_loss:.4f} (ep {max_loss_episode})"
        )
        print(f"  Latest avg loss: {last.get('avg_loss_100', 'n/a')}")
    if last.get("avg_q_100") is not None:
        print(f"  Latest avg Q-value: {last['avg_q_100']:.3f}")
    print()

    print_section("Best Comparator Improvements")
    if improvements:
        for imp in improvements:
            target_msg = f" (target {imp['target']})" if imp.get("target") else ""
            print(
                f"  Episode {imp['episode']:>5}: {imp['comparators']} comparators{target_msg}"
            )
    else:
        print("  No improvements recorded yet.")
    print()

    print_section("Action Usage Snapshot")
    aggregated_actions, total_actions = summarize_actions(episodes)
    if total_actions:
        print("  Aggregated top actions:")
        for action, count in aggregated_actions.most_common(8):
            pct = (count / total_actions) * 100
            print(f"    #{action:>2}: {count:>8} ({pct:5.1f}%)")
    last_actions = last.get("action_distribution") or {}
    if last_actions:
        print("  Latest 10-episode window:")
        for action, count in sorted(
            last_actions.items(), key=lambda item: item[1], reverse=True
        )[:10]:
            print(f"    #{int(action):>2}: {int(count):>5}")
    print()

    print_section("Performance Metrics")
    time_per_episode_vals = [
        ep["time_per_episode_s"] for ep in episodes if "time_per_episode_s" in ep
    ]
    if time_per_episode_vals:
        avg_time = safe_mean(time_per_episode_vals)
        print(
            "  Time per episode (s): "
            f"avg {fmt(avg_time)} / min {fmt(min(time_per_episode_vals))} / "
            f"max {fmt(max(time_per_episode_vals))}"
        )
    step_time_vals = [
        ep["time_per_step_ms"] for ep in episodes if "time_per_step_ms" in ep
    ]
    if step_time_vals:
        avg_step_time = safe_mean(step_time_vals)
        print(
            "  Time per step (ms): "
            f"avg {fmt(avg_step_time)} / min {fmt(min(step_time_vals))} / "
            f"max {fmt(max(step_time_vals))}"
        )
    sps_vals = [ep["steps_per_second"] for ep in episodes if "steps_per_second" in ep]
    if sps_vals:
        avg_sps = safe_mean(sps_vals)
        print(
            "  Steps per second: "
            f"avg {fmt(avg_sps)} / min {fmt(min(sps_vals))} / max {fmt(max(sps_vals))}"
        )
    steps_vals = [ep["avg_steps_10"] for ep in episodes if "avg_steps_10" in ep]
    if steps_vals:
        print(
            f"  Avg steps (last 10) range: min {min(steps_vals)} / "
            f"max {max(steps_vals)}"
        )


def main() -> None:
    args = parse_args()
    if not args.log_path.exists():
        raise SystemExit(f"Log file not found: {args.log_path}")
    episodes, improvements = parse_log(args.log_path, args.max_lines)
    if not episodes:
        print("No episode data found in the log yet.")
        return
    render_report(args.log_path, episodes, improvements, args.max_lines)
    if args.plots_dir:
        generate_plots(episodes, args.plots_dir, max_lines=args.max_lines)


if __name__ == "__main__":
    main()
