import os
import json
import random
import shutil
from pycocotools.coco import COCO

# ================= CONFIG =================
COCO_ROOT = "coco"
ANNOTATION_FILE = os.path.join(COCO_ROOT, "annotations/instances_train2017.json")
IMAGE_DIR = os.path.join(COCO_ROOT, "train2017")

OUTPUT_ROOT = "mini_coco"

CLASSES = [
    "person", "car", "dog", "cat", "chair",
    "bottle", "bus", "motorcycle", "laptop", "tv"
]

IMAGES_PER_CLASS = 50
TRAIN_RATIO = 0.7
VAL_RATIO = 0.15
# ==========================================

os.makedirs(os.path.join(OUTPUT_ROOT, "train"), exist_ok=True)
os.makedirs(os.path.join(OUTPUT_ROOT, "val"), exist_ok=True)
os.makedirs(os.path.join(OUTPUT_ROOT, "test"), exist_ok=True)
os.makedirs(os.path.join(OUTPUT_ROOT, "annotations"), exist_ok=True)

coco = COCO(ANNOTATION_FILE)

cat_ids = coco.getCatIds(catNms=CLASSES)

selected_images = set()

# Select 50 per class
for cat_id in cat_ids:
    img_ids = coco.getImgIds(catIds=[cat_id])
    sampled = random.sample(img_ids, IMAGES_PER_CLASS)
    selected_images.update(sampled)

selected_images = list(selected_images)

print("Total unique images:", len(selected_images))

random.shuffle(selected_images)

train_end = int(len(selected_images) * TRAIN_RATIO)
val_end = int(len(selected_images) * (TRAIN_RATIO + VAL_RATIO))

train_ids = selected_images[:train_end]
val_ids = selected_images[train_end:val_end]
test_ids = selected_images[val_end:]

def create_subset(image_ids, split_name):

    images = []
    annotations = []

    for img_id in image_ids:
        img_info = coco.loadImgs(img_id)[0]
        images.append(img_info)

        src = os.path.join(IMAGE_DIR, img_info["file_name"])
        dst = os.path.join(OUTPUT_ROOT, split_name, img_info["file_name"])
        shutil.copy(src, dst)

        ann_ids = coco.getAnnIds(imgIds=[img_id], catIds=cat_ids)
        anns = coco.loadAnns(ann_ids)

        for ann in anns:
            if ann["iscrowd"] == 0:
                annotations.append(ann)

    subset_json = {
        "images": images,
        "annotations": annotations,
        "categories": coco.loadCats(cat_ids)
    }

    with open(
        os.path.join(OUTPUT_ROOT, "annotations", f"instances_{split_name}.json"),
        "w"
    ) as f:
        json.dump(subset_json, f)

# Create splits
create_subset(train_ids, "train")
create_subset(val_ids, "val")
create_subset(test_ids, "test")

print("Mini conference-ready dataset created successfully.")