"""Read campaign progress without loading any policy or connecting to a player."""
import argparse
import json
from pathlib import Path
import zipfile


def saved_steps(path):
    # SB3 stores scalar metadata in JSON. Never unpickle model data here.
    with zipfile.ZipFile(path) as archive:
        return int(json.loads(archive.read("data"))["num_timesteps"])


def status(root):
    trained = evaluated = 0
    pending = []
    for config in sorted((root / "train").glob("*/*/configs/*_seed*.json")):
        folder = config.parent.parent
        group, task = folder.parent.name, folder.name
        intermediate = folder.parent.joinpath("tasks", task + ".json").exists()
        name = config.stem
        engine = name.split("_seed")[0]
        other = "unity" if engine == "godot" else "godot"
        if (folder / config.name).exists():
            if intermediate:
                continue
            trained += 1
            if (root / "transfer" / group / task / f"{name}_to_{other}.json").exists():
                evaluated += 1
            else:
                pending.append(f"{group}/{task}/{name} awaiting transfer to {other}")
            continue
        target = json.loads(config.read_text(encoding="utf-8"))["budget"]
        final = folder / (name + ".zip")
        checkpoint = folder / "checkpoints" / (name + ".zip")
        if final.exists():
            pending.append(f"{group}/{task}/{name} awaiting source evaluation")
        else:
            steps = saved_steps(checkpoint) if checkpoint.exists() else 0
            pending.append(f"{group}/{task}/{name} saved {steps:,} of {target:,} steps ({steps/target:.1%})")
    return trained, evaluated, pending


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parent / "results" / "campaign")
    args = parser.parse_args()
    if not args.out.is_dir():
        parser.error(f"Missing campaign directory {args.out}")
    trained, evaluated, pending = status(args.out)
    print(f"Source evaluations {trained}/36, transfers {evaluated}/36")
    if (args.out / "PAUSE").exists():
        print("Pause marker present.")
    for line in pending:
        print(line)


if __name__ == "__main__":
    main()
