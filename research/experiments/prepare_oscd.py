"""Convert the OSCD (13-band Sentinel-2) Hugging Face parquet mirror into per-city .npz files.

Source: https://huggingface.co/datasets/blanchon/OSCD_MSI (mirror of Daudt et al. 2018, https://rcdaudt.github.io/oscd/).
Usage:  python research/experiments/prepare_oscd.py --src data_cache/oscd/data --dst data_cache/oscd/npz
The script never modifies pixel values; it only re-serialises them and records SHA-256 hashes in a manifest.
"""

import argparse
import hashlib
import io
import json
import pathlib

import numpy as np
import pyarrow.parquet as pq
from PIL import Image


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="data_cache/oscd/data")
    ap.add_argument("--dst", default="data_cache/oscd/npz")
    a = ap.parse_args()
    dst = pathlib.Path(a.dst)
    dst.mkdir(parents=True, exist_ok=True)
    manifest = []
    for split in ("train", "test"):
        pf = pq.ParquetFile(f"{a.src}/{split}-00000-of-00001.parquet")
        idx = 0
        for batch in pf.iter_batches(batch_size=1):
            row = batch.to_pylist()[0]
            im1 = np.asarray(row["image1"], dtype=np.uint16)
            im2 = np.asarray(row["image2"], dtype=np.uint16)
            mask = np.array(Image.open(io.BytesIO(row["mask"]["bytes"])))
            if mask.ndim == 3:
                mask = mask[..., 0]
            mask = (mask > 0).astype(np.uint8)
            path = row["mask"].get("path") or ""
            name = pathlib.Path(path).stem if path else f"{split}_{idx:02d}"
            out = dst / f"{split}_{idx:02d}.npz"
            np.savez_compressed(out, image1=im1, image2=im2, mask=mask)
            h = hashlib.sha256(out.read_bytes()).hexdigest()
            manifest.append(
                dict(
                    split=split,
                    index=idx,
                    source_name=name,
                    file=out.name,
                    shape=list(im1.shape),
                    change_fraction=float(mask.mean()),
                    sha256=h,
                )
            )
            print(split, idx, name, im1.shape, im2.shape, mask.shape, round(float(mask.mean()), 4))
            idx += 1
    (dst / "manifest.json").write_text(json.dumps(manifest, indent=1))


if __name__ == "__main__":
    main()
