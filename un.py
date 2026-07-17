import random
from collections import defaultdict

src_list = "train_list2.txt"
dst_list = "train_8cls_800shape_4view.txt"

seed = 42
num_shapes_per_cat = 1000
num_views_per_shape = 8

train_categories = {
    "02691156",  # plane / airplane
    "02933112",  # cabinet
    "02958343",  # car
    "03001627",  # chair
    "03636649",  # lamp
    "04256520",  # couch / sofa
    "04379243",  # table
    "04530566",  # watercraft
}

random.seed(seed)

cat_shape_to_lines = defaultdict(list)
cat_to_shapes = defaultdict(set)

with open(src_list, "r") as f:
    for line in f:
        line = line.strip()
        if not line:
            continue

        cat_id, shape_id, view_id = line.split(";")

        if cat_id not in train_categories:
            continue

        shape_key = cat_id + ";" + shape_id
        cat_shape_to_lines[shape_key].append(line)
        cat_to_shapes[cat_id].add(shape_key)

selected = []

for cat_id, shapes in cat_to_shapes.items():
    shapes = list(shapes)
    random.shuffle(shapes)

    chosen_shapes = shapes[:min(num_shapes_per_cat, len(shapes))]

    cat_selected = []

    for shape_key in chosen_shapes:
        lines = cat_shape_to_lines[shape_key]
        random.shuffle(lines)
        chosen_views = lines[:min(num_views_per_shape, len(lines))]
        cat_selected.extend(chosen_views)

    selected.extend(cat_selected)

    print(
        cat_id,
        "available shapes:", len(shapes),
        "selected shapes:", len(chosen_shapes),
        "selected samples:", len(cat_selected)
    )

random.shuffle(selected)

with open(dst_list, "w") as f:
    for line in selected:
        f.write(line + "\n")

print("Total selected samples:", len(selected))
print("Saved to:", dst_list)