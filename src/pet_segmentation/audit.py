import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image


def audit_annotations(root, split="test"):
    annotations = Path(root) / "oxford-iiit-pet" / "annotations"
    image_ids = [line.split()[0] for line in (annotations / f"{split}.txt").read_text().splitlines()]
    flagged = []
    for index, name in enumerate(image_ids):
        with Image.open(annotations / "trimaps" / f"{name}.png") as original:
            labels = np.array(original)
        if not (labels == 1).any():
            flagged.append({
                "index": index, "image_id": name,
                "pet_pixels": int((labels == 1).sum()),
                "border_pixels": int((labels == 3).sum()),
                "all_background": bool((labels == 2).all()),
            })
    return {"split": split, "images": len(image_ids), "missing_foreground": flagged, "annotations_modified": False}


def main(argv=None):
    command = argparse.ArgumentParser(description="Flag native trimaps with no foreground; do not alter the dataset.")
    command.add_argument("--data-dir", type=Path, default=Path("data"))
    command.add_argument("--split", choices=("trainval", "test"), default="test")
    command.add_argument("--output", type=Path)
    args = command.parse_args(argv)
    try:
        result = audit_annotations(args.data_dir, args.split)
    except (FileNotFoundError, OSError) as error:
        command.exit(1, f"Error: {error}\n")
    text = json.dumps(result, indent=2) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text)
    print(text, end="")


if __name__ == "__main__":
    main()
