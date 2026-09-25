import argparse
import random
from pathlib import Path


def parse_args():
    parser = argparse.ArgumentParser(
        description="Create UPINet-style train/test lists for ljsjj.")
    parser.add_argument("--data-root", default="/data/student/daihaotian/ljsjj")
    parser.add_argument("--train-list", default="train_ljsjj_list.txt")
    parser.add_argument("--test-list", default="test_ljsjj_list.txt")
    parser.add_argument("--test-ratio", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def existing_views(data_root, sample_id):
    gt_dir = data_root / "GT" / sample_id
    part_dir = data_root / "partial" / sample_id
    view_dir = data_root / "images" / sample_id / "rendering"
    views = []
    for gt_file in sorted(gt_dir.glob("*.dat")):
        view_id = gt_file.stem
        if (part_dir / f"{view_id}.dat").exists() and (view_dir / f"{view_id}.png").exists():
            views.append(view_id)
    return views


def write_lines(path, lines):
    with open(path, "w", encoding="utf-8") as f:
        for line in lines:
            f.write(line + "\n")


def main():
    args = parse_args()
    data_root = Path(args.data_root)
    rng = random.Random(args.seed)
    train_lines = []
    test_lines = []

    sample_ids = sorted(p.name for p in (data_root / "GT").iterdir() if p.is_dir())
    for sample_id in sample_ids:
        views = existing_views(data_root, sample_id)
        if not views:
            continue
        rng.shuffle(views)
        test_count = max(1, int(round(len(views) * args.test_ratio)))
        test_views = set(views[:test_count])
        for view_id in sorted(views):
            line = f"ljsjj;{sample_id};{view_id}"
            if view_id in test_views:
                test_lines.append(line)
            else:
                train_lines.append(line)

    overlap = set(train_lines) & set(test_lines)
    if overlap:
        raise RuntimeError(f"train/test contain identical sample-view lines: {len(overlap)}")

    write_lines(args.train_list, train_lines)
    write_lines(args.test_list, test_lines)
    print(f"train: {len(train_lines)} -> {args.train_list}")
    print(f"test: {len(test_lines)} -> {args.test_list}")
    print("same sample with different views is allowed; exact sample-view overlap is 0")


if __name__ == "__main__":
    main()
