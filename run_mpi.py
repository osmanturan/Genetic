import os
import time
import pandas as pd
from mpi4py import MPI

from ga_rl_rcpsp import run_folder_experiments, paired_comparison


# ---------------------------------------------------------------------
# Campaign configuration
# Keep these synchronized with ga_rl_rcpsp_experiments.py
# ---------------------------------------------------------------------

SEEDS = [42, 99, 123]

MODES = [
    "joint",
    "none",
    "mutation_only",
    "crossover_only",
]

CAMPAIGN = {
    "J30":  ("j30_ins",  [100, 500], "j30_opt.csv"),
    "J60":  ("j60_ins",  [100, 500], "j60_opt.csv"),
    "J120": ("j120_ins", [100, 500], "j120_ref.csv"),
}


def make_tasks():
    """Create one independent task for each set × generation budget × mode."""
    tasks = []

    for set_name, (folder, budgets, ref_csv) in CAMPAIGN.items():
        for generations in budgets:
            for mode in MODES:
                tasks.append({
                    "set_name": set_name,
                    "folder": folder,
                    "generations": generations,
                    "mode": mode,
                    "reference_csv": ref_csv,
                })

    return tasks


def summarize(csv_path, label):
    """Create one summary row from one configuration-level result CSV."""
    df = pd.read_csv(csv_path)

    out = {
        "config": label,
        "runs": len(df),
        "instances": df["instance"].nunique(),
        "mean_runtime_s": round(df["runtime_sec"].mean(), 2),
        "mean_best_gen": round(df["best_makespan_gen"].mean(), 1),
    }

    if "relative_gap_pct" in df.columns:
        out.update({
            "hit_rate_per_run_%": round(
                100 * df["reference_hit"].mean(), 2
            ),
            "avg_gap_%": round(
                df["relative_gap_pct"].mean(), 2
            ),
            "median_gap_%": round(
                df["relative_gap_pct"].median(), 2
            ),
            "max_gap_%": round(
                df["relative_gap_pct"].max(), 2
            ),
        })

        best = df.groupby("instance").agg(
            best_ms=("best_makespan", "min"),
            ref=("reference_makespan", "first"),
        )

        best["gap"] = (
            100
            * (best["best_ms"] - best["ref"])
            / best["ref"]
        )

        out["hit_rate_best_of_seeds_%"] = round(
            100 * (best["gap"] <= 0).mean(), 2
        )

        out["avg_gap_best_of_seeds_%"] = round(
            best["gap"].clip(lower=0).mean(), 2
        )

    else:
        out["gaps"] = "Reference CSV unavailable"

    return out


def run_task(task, rank):
    """Run exactly one independent campaign configuration."""
    set_name = task["set_name"]
    folder = task["folder"]
    generations = task["generations"]
    mode = task["mode"]
    reference_csv = task["reference_csv"]

    if not os.path.isdir(folder):
        raise FileNotFoundError(
            f"Rank {rank}: folder does not exist: {folder}"
        )

    print(
        f"[Rank {rank}] START "
        f"{set_name} | generations={generations} | mode={mode}",
        flush=True,
    )

    start_time = time.time()

    df, csv_path = run_folder_experiments(
        folder_path=folder,
        generations=generations,
        seeds=SEEDS,
        control_mode=mode,
        reference_csv=reference_csv,
        make_plots=False,
        verbose=False,
    )

    elapsed = time.time() - start_time

    print(
        f"[Rank {rank}] DONE  "
        f"{set_name} | generations={generations} | mode={mode} | "
        f"rows={len(df)} | {elapsed:.1f}s | output={csv_path}",
        flush=True,
    )

    return {
        "set_name": set_name,
        "generations": generations,
        "mode": mode,
        "csv_path": csv_path,
        "rows": len(df),
        "elapsed_sec": elapsed,
    }


def main():
    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    size = comm.Get_size()

    tasks = make_tasks()

    if rank == 0:
        print(f"Prepared {len(tasks)} independent tasks.")
        print(f"MPI processes launched: {size}")

        if size > len(tasks):
            print(
                f"Warning: {size - len(tasks)} rank(s) will have no task. "
                f"This is harmless, but use -np {len(tasks)} for this campaign."
            )

    # Each rank receives task rank, rank+size, rank+2*size, ...
    # With 24 ranks and 24 tasks, every rank receives exactly one task.
    my_tasks = tasks[rank::size]
    my_results = []

    for task in my_tasks:
        try:
            my_results.append(run_task(task, rank))
        except Exception as exc:
            print(
                f"[Rank {rank}] FAILED task={task} | "
                f"{type(exc).__name__}: {exc}",
                flush=True,
            )
            raise

    gathered_results = comm.gather(my_results, root=0)

    # Only rank 0 writes global/aggregate outputs.
    if rank != 0:
        return

    results = [
        item
        for rank_results in gathered_results
        for item in rank_results
    ]

    if len(results) != len(tasks):
        raise RuntimeError(
            f"Expected {len(tasks)} completed tasks but received "
            f"{len(results)} result records."
        )

    result_files = {
        (r["set_name"], r["generations"], r["mode"]): r["csv_path"]
        for r in results
    }

    print("\n=== All MPI tasks completed ===")

    # ---------------------------------------------------------------
    # One aggregate summary CSV: rank 0 only.
    # ---------------------------------------------------------------
    summary_rows = []

    for key in sorted(result_files):
        set_name, generations, mode = key
        csv_path = result_files[key]

        summary_rows.append(
            summarize(
                csv_path,
                f"{set_name} g={generations} {mode}",
            )
        )

    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv("campaign_summary.csv", index=False)

    print("Saved aggregate summary: campaign_summary.csv")

    # ---------------------------------------------------------------
    # Paired statistics: static GA versus joint GA-RL.
    # ---------------------------------------------------------------
    paired_rows = []

    for set_name, (_, budgets, _) in CAMPAIGN.items():
        for generations in budgets:
            ga_csv = result_files.get((set_name, generations, "none"))
            rl_csv = result_files.get((set_name, generations, "joint"))

            if not ga_csv or not rl_csv:
                print(
                    f"Skipping paired comparison for "
                    f"{set_name}, g={generations}: missing CSV."
                )
                continue

            print(
                f"\n=== {set_name}, {generations} generations: "
                f"static GA vs GA-RL ==="
            )

            stats = paired_comparison(
                ga_csv,
                rl_csv,
                label_a="GA",
                label_b="GA-RL",
            )

            stats["set"] = set_name
            stats["generations"] = generations
            stats["comparison"] = "none_vs_joint"
            paired_rows.append(stats)

    if paired_rows:
        paired_df = pd.DataFrame(paired_rows)
        paired_df.to_csv("paired_statistics.csv", index=False)
        print("Saved paired statistical results: paired_statistics.csv")


if __name__ == "__main__":
    main()
