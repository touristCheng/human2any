#!/usr/bin/env python3
"""Write SLURM jobs that run the sim eval for every (task name, seed), plus a submit_all.sh.

Arguments after `--` go to the eval script, e.g. the rejection-sampling baseline:

    python slurm/make_eval_jobs.py --task-domain pour_in_bowl \\
        --task-names task1 task2 task3 --exp-name baseline \\
        -- --disable_steer

Jobs are written to slurm/jobs/<exp-name>/ and results to eval_results/<exp-name>/;
calls with the same --exp-name add to the same directories. paper_experiments.sh lists the
runs reported in the paper.
"""

from __future__ import annotations

import argparse
import shlex
import sys
from pathlib import Path

REPO_DIR = Path(__file__).resolve().parents[1]
EVAL_SCRIPT = "scripts/eval_sim.py"

JOB_TEMPLATE = """#!/bin/bash
#SBATCH --job-name={job_id}
#SBATCH --output={log_dir}/{job_id}.out
#SBATCH --error={log_dir}/{job_id}.err
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task={cpus}
#SBATCH --gpus-per-node=1
#SBATCH --mem-per-gpu={memory}
{sbatch_extra}
set -euo pipefail

echo "[launcher] host=$(hostname -s)"

cd {repo_dir}
{pythonpath}mkdir -p {save_dir}

python {eval_script} \\
    --save_dir {save_dir} \\
    --seed {seed} \\
    --task_domain {task_domain} \\
    --task_name {task_name}{eval_args}
"""


def parse_seed_spec(spec: str) -> list[int]:
    """Parse either ``START:STOP[:STEP]`` or a comma-separated seed list."""
    if ":" in spec:
        return list(range(*[int(x) for x in spec.split(":")]))
    return [int(x) for x in spec.split(",") if x]


def main() -> None:
    argv = sys.argv[1:]
    eval_args = []
    if "--" in argv:
        split = argv.index("--")
        argv, eval_args = argv[:split], argv[split + 1:]

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--task-domain", required=True, help="a domain in configs/sim_tasks.yaml")
    parser.add_argument("--task-names", nargs="+", required=True, help="mimiclabs task names, e.g. task1 task2")
    parser.add_argument("--exp-name", required=True, help="names the job and result directories")
    parser.add_argument("--seeds", default="0:50", help="START:STOP[:STEP] or comma-separated seeds")
    parser.add_argument("--save-dir", type=Path, default=None,
                        help="eval --save_dir (default: eval_results/<exp-name>)")
    parser.add_argument("--pythonpath", default="",
                        help="prepended to PYTHONPATH in each job, e.g. the LIBERO/mimiclabs checkout")
    parser.add_argument("--partition", default=None)
    parser.add_argument("--sbatch", action="append", default=[],
                        help="extra #SBATCH option, e.g. --sbatch=--exclude=node1 (repeatable)")
    parser.add_argument("--memory", default="5G", help="memory per GPU")
    parser.add_argument("--cpus", type=int, default=6)
    args = parser.parse_args(argv)

    seeds = parse_seed_spec(args.seeds)
    if not seeds:
        parser.error("seed specification produced no seeds")
    save_dir = (args.save_dir or REPO_DIR / "eval_results" / args.exp_name).resolve()
    script_dir = REPO_DIR / "slurm" / "jobs" / args.exp_name
    log_dir = REPO_DIR / "slurm_logs"
    script_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)

    sbatch = ([f"--partition={args.partition}"] if args.partition else []) + args.sbatch
    sbatch_extra = "".join(f"#SBATCH {opt}\n" for opt in sbatch)
    pythonpath = f"export PYTHONPATH={args.pythonpath}:${{PYTHONPATH:-}}\n" if args.pythonpath else ""
    # one "--flag value" per line
    lines, i = [], 0
    while i < len(eval_args):
        n = 2 if i + 1 < len(eval_args) and not eval_args[i + 1].startswith("--") else 1
        lines.append(" ".join(shlex.quote(a) for a in eval_args[i:i + n]))
        i += n
    eval_args_str = "".join(f" \\\n    {line}" for line in lines)

    for task_name in args.task_names:
        for seed in seeds:
            job_id = f"{args.exp_name}_{args.task_domain}_{task_name}_{seed}"
            script_path = script_dir / f"{job_id}.sh"
            script_path.write_text(JOB_TEMPLATE.format(
                job_id=job_id, log_dir=log_dir, cpus=args.cpus, memory=args.memory,
                sbatch_extra=sbatch_extra, repo_dir=REPO_DIR, pythonpath=pythonpath,
                save_dir=save_dir, eval_script=EVAL_SCRIPT, seed=seed,
                task_domain=args.task_domain, task_name=task_name, eval_args=eval_args_str))
            script_path.chmod(0o755)

    # list every job in the directory, so repeated calls with one --exp-name accumulate
    submit_path = script_dir / "submit_all.sh"
    jobs = sorted(p for p in script_dir.glob("*.sh") if p != submit_path)
    submit_path.write_text("#!/bin/bash\nset -euo pipefail\n\n" + "".join(f"sbatch {p}\n" for p in jobs))
    submit_path.chmod(0o755)
    print(f"{len(args.task_names) * len(seeds)} jobs written to {script_dir}; submit with: bash {submit_path}")


if __name__ == "__main__":
    main()
