import os
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "travnav_results"
TABLE = OUT / "results_table.md"

CKPT = "../train/logs/travnav/travnav_stage2_2026_11_19_10_17_56/ema_6.pth"
SEED = 0
TRAV_STEPS = 400
DEVICE = "cuda"

MEDIA_EXT = {".png", ".jpg", ".gif", ".mp4", ".avi", ".webm"}
SKIP_DIRS = {".git", ".venv", "logs", "travnav_results", "__pycache__"}

RUNS = [
    ("01", 1.0, 0.5),
    ("02", 1.0, 0.6),
    ("03", 1.0, 0.8),
    ("04", 1.0, 1.0),
    ("05", 1.0, 1.2),
    ("06", 0.8, 0.5),
    ("07", 0.8, 0.8),
    ("08", 0.8, 1.0),
    ("09", 0.8, 1.2),
    ("10", 0.6, 0.5),
    ("12", 0.6, 0.8),
    ("13", 0.6, 1.0),
    ("14", 0.6, 1.2),
]


def snapshot():
    found = {}
    for dirpath, dirnames, filenames in os.walk(ROOT):
        dirnames[:] = [d for d in dirnames if d not in SKIP_DIRS]
        for name in filenames:
            p = Path(dirpath) / name
            if p.suffix.lower() in MEDIA_EXT:
                found[p] = p.stat().st_mtime
    return found


def run_cmd(cmd, log_file):
    proc = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    with open(log_file, "a", encoding="utf-8") as f:
        f.write("$ " + " ".join(cmd) + "\n")
        f.write(proc.stdout)
        f.write(proc.stderr)
        f.write("\n")
    return proc


def dot(value):
    return f"{value:.1f}".replace(".", "d")


def clean(text):
    return text.replace("|", "/").replace("\n", " ").strip()


def write_table(results):
    lines = [
        "| no | Gap | Shift | Result |",
        "| --- | --- | --- | --- |",
    ]
    for no, gap, shift in RUNS:
        lines.append(f"| {no} | {gap:.1f} | {shift:.1f} | {results.get(no, '')} |")
    TABLE.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    OUT.mkdir(exist_ok=True)
    results = {}
    write_table(results)

    for no, gap, shift in RUNS:
        tag = f"gap_{gap:.1f}_shift_{shift:.1f}"
        run_dir = OUT / f"{no}_{tag}"
        run_dir.mkdir(exist_ok=True)
        log_file = run_dir / "log.txt"
        log_file.write_text("", encoding="utf-8")

        short = f"g_{dot(gap)}_s{dot(shift)}"
        frames_path = run_dir / f"robot_view_{short}.mp4"
        map_path = run_dir / f"map_{short}.png"

        steps = [
            ("make_world", ["python", "make_world.py", "--gap", str(gap), "--seed", str(SEED), "--shift", str(shift)]),
            ("travnav", [
                "uv", "run", "run_sim_travnav.py",
                "--ckpt", CKPT,
                "--steps", str(TRAV_STEPS),
                "--save-frames", str(frames_path),
                "--save-map", str(map_path),
                "--device", DEVICE,
            ]),
        ]

        before = snapshot()
        result = "done"

        print(f"[{no}] gap={gap} shift={shift}")
        for name, cmd in steps:
            proc = run_cmd(cmd, log_file)
            if proc.returncode != 0:
                result = f"failed at {name} (code {proc.returncode})"
                break
            if name == "travnav":
                out_lines = [l for l in proc.stdout.strip().splitlines() if l.strip()]
                if out_lines:
                    result = out_lines[-1]

        after = snapshot()
        for p, mtime in after.items():
            if p not in before or mtime > before[p]:
                shutil.move(str(p), str(run_dir / p.name))

        results[no] = clean(result)
        write_table(results)
        print(f"[{no}] {results[no]}")


if __name__ == "__main__":
    main()