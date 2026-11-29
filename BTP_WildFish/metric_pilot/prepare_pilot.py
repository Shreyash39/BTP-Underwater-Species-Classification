"""Create a fresh run and an offline annotation page from selected photos."""

import argparse
import base64
import json
import tempfile
from pathlib import Path

from PIL import Image, ImageFile

from pilot_common import DEFAULT_RUN, IMAGE_SIZE, SAMPLE_FIELDS, atomic_write, file_digest, load_samples, write_csv


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}


def refresh_annotation(run, destination=None):
    entries = []
    for sample in load_samples(run):
        encoded = base64.b64encode(sample.preview.read_bytes()).decode("ascii")
        entries.append(dict(id=sample.image_id, name=sample.source_name, src=f"data:image/png;base64,{encoded}"))
    data = json.dumps(dict(id=file_digest(run / "sample.csv"), images=entries)).replace("<", "\\u003c")
    template = Path(__file__).with_name("annotation_template.html").read_text(encoding="utf-8")
    page = template.replace("__RUN_DATA__", data).encode("utf-8")
    target = destination or run / "annotate.html"
    atomic_write(target, lambda file: file.write(page))
    return target


def prepare(images, run):
    if not images.is_dir():
        raise ValueError(f"Create {images} and place the selected WildFish JPG or PNG files there.")
    sources = sorted((p for p in images.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS),
                     key=lambda p: (p.name.casefold(), p.name))
    if not sources:
        raise ValueError(f"No JPG or PNG files in {images}. Put the photos directly in that folder.")
    if run.exists():
        raise ValueError(f"{run} already exists. Use that run to continue or choose a new --run folder.")
    run.parent.mkdir(parents=True, exist_ok=True)
    ImageFile.LOAD_TRUNCATED_IMAGES = True  # Match the existing WildFish image loader.
    with tempfile.TemporaryDirectory(dir=run.parent, prefix=".prepare_pilot_") as temp:
        staging = Path(temp) / "run"
        (staging / "inputs").mkdir(parents=True)
        rows = []
        seen = set()
        for index, source in enumerate(sources, start=1):
            image_id = f"image_{index:02d}"
            source_digest = file_digest(source)
            if source_digest in seen:
                raise ValueError(f"Duplicate photo content in {source.name}. Keep one copy in the selection.")
            seen.add(source_digest)
            preview = staging / "inputs" / f"{image_id}.png"
            with Image.open(source) as image:
                image.convert("RGB").resize((IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.BILINEAR).save(preview)
            rows.append(dict(image_id=image_id, source_name=source.name, source_sha256=source_digest,
                             preview_sha256=file_digest(preview)))
        sample_csv = staging / "sample.csv"
        write_csv(sample_csv, rows, SAMPLE_FIELDS)
        refresh_annotation(staging)
        staging.rename(run)
    print(f"Prepared {len(rows)} photos in {run}", flush=True)
    print(f"Open {run / 'annotate.html'} in a browser and save annotations.json in that run folder.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", type=Path, default=Path("pilot_images"))
    parser.add_argument("--run", type=Path, default=DEFAULT_RUN)
    parser.add_argument("--refresh-annotation", action="store_true",
                        help="Refresh only the annotation page for the already prepared photos")
    args = parser.parse_args()
    try:
        if args.refresh_annotation:
            print(f"Updated {refresh_annotation(args.run)} from the existing photo selection.")
        else:
            prepare(args.images, args.run)
    except (OSError, ValueError) as exc:
        parser.exit(2, f"Photo preparation stopped: {exc}\n")


if __name__ == "__main__":
    main()
