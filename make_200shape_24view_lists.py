import argparse
import random
from collections import defaultdict


CATEGORY_IDS = {
    "plane": "02691156",
    "bench": "02828884",
    "cabinet": "02933112",
    "car": "02958343",
    "chair": "03001627",
    "monitor": "03211117",
    "lamp": "03636649",
    "speaker": "03691459",
    "firearm": "04090263",
    "couch": "04256520",
    "table": "04379243",
    "cellphone": "04401088",
    "watercraft": "04530566",
}


TRAIN_CATEGORIES = [
    "plane",
    "cabinet",
    "car",
    "chair",
    "lamp",
    "couch",
    "table",
    "watercraft",
]

TEST_CATEGORIES = [
    "bench",
    "monitor",
    "speaker",
    "cellphone",
]


def read_shapes_by_category(list_path):
    shapes_by_cat = defaultdict(set)
    bad_lines = []

    with open(list_path, "r") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue

            parts = line.split(";")
            if len(parts) != 3:
                bad_lines.append((line_no, line))
                continue

            cat_id, shape_id, _ = parts
            shapes_by_cat[cat_id].add(shape_id)

    if bad_lines:
        preview = ", ".join(f"{line_no}: {line}" for line_no, line in bad_lines[:5])
        raise ValueError(f"{list_path} has malformed lines: {preview}")

    return shapes_by_cat


def build_subset_lines(list_path, categories, num_shapes, num_views, rng):
    shapes_by_cat = read_shapes_by_category(list_path)
    selected_lines = []
    summary = []

    for category in categories:
        cat_id = CATEGORY_IDS[category]
        shapes = sorted(shapes_by_cat[cat_id])

        if len(shapes) < num_shapes:
            raise ValueError(
                f"{list_path} category {category} ({cat_id}) only has "
                f"{len(shapes)} shapes, fewer than requested {num_shapes}."
            )

        chosen_shapes = rng.sample(shapes, num_shapes)
        for shape_id in chosen_shapes:
            for view_id in range(num_views):
                selected_lines.append(f"{cat_id};{shape_id};{view_id:02d}")

        summary.append((category, cat_id, len(shapes), len(chosen_shapes)))

    rng.shuffle(selected_lines)
    return selected_lines, summary


def write_lines(path, lines):
    with open(path, "w") as f:
        for line in lines:
            f.write(line + "\n")


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Sample 200 random shapes per requested category and expand each "
            "shape to 24 view entries in ShapeNetViPC list format."
        )
    )
    parser.add_argument("--train-list", default="train_list2.txt")
    parser.add_argument("--test-list", default="test_list2.txt")
    parser.add_argument("--train-out", default="train_8cls_200shape_24view.txt")
    parser.add_argument("--test-out", default="test_4cls_200shape_24view.txt")
    parser.add_argument("--num-shapes", type=int, default=200)
    parser.add_argument("--num-views", type=int, default=24)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    train_rng = random.Random(args.seed)
    test_rng = random.Random(args.seed + 1)

    train_lines, train_summary = build_subset_lines(
        args.train_list,
        TRAIN_CATEGORIES,
        args.num_shapes,
        args.num_views,
        train_rng,
    )
    test_lines, test_summary = build_subset_lines(
        args.test_list,
        TEST_CATEGORIES,
        args.num_shapes,
        args.num_views,
        test_rng,
    )

    write_lines(args.train_out, train_lines)
    write_lines(args.test_out, test_lines)

    print("Train categories:")
    for category, cat_id, available, selected in train_summary:
        print(f"  {category:10s} {cat_id}: available {available}, selected {selected}")
    print(f"Saved {len(train_lines)} train samples to {args.train_out}")

    print("Test categories:")
    for category, cat_id, available, selected in test_summary:
        print(f"  {category:10s} {cat_id}: available {available}, selected {selected}")
    print(f"Saved {len(test_lines)} test samples to {args.test_out}")


if __name__ == "__main__":
    main()
