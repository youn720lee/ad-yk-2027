"""File helpers shared by the external industrial data sources."""
import hashlib
import json
from pathlib import Path
import zipfile

import numpy as np
from PIL import Image
from scipy import ndimage


def mask_boxes(path):
    with Image.open(path) as image:
        array = np.asarray(image)
        if image.mode in {"RGBA", "LA"}:
            array = array[..., :-1]
        foreground = array != 0
        if foreground.ndim == 3:
            foreground = foreground.any(axis=-1)
        if foreground.ndim != 2:
            raise ValueError(f"Expected a 2D mask: {path}")
        labels, _ = ndimage.label(foreground, structure=np.ones((3, 3), dtype=bool))
    return [[x.start, y.start, x.stop, y.stop] for y, x in ndimage.find_objects(labels)]


def extract_zip(archive, dest, *, force=False):
    """Extract a pinned download. Publish its completion marker only after all CRC checks."""
    archive, dest = Path(archive), Path(dest).resolve()
    dest.mkdir(parents=True, exist_ok=True)
    stamp = [archive.name, archive.stat().st_size, archive.stat().st_mtime_ns]
    key = hashlib.sha256(archive.name.encode()).hexdigest()[:16]
    marker = dest / f".unpacked-{key}.json"
    if not force and marker.is_file() and json.loads(marker.read_text()) == stamp:
        return
    with zipfile.ZipFile(archive) as bundle:
        for item in bundle.infolist():
            if not (dest / item.filename).resolve().is_relative_to(dest):
                raise ValueError(f"Path outside extraction root: {item.filename}")
        bundle.extractall(dest)
    tmp = marker.with_suffix(".tmp")
    tmp.write_text(json.dumps(stamp))
    tmp.replace(marker)
