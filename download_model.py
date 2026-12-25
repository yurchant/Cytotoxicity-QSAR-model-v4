#!/usr/bin/env python3
"""Download the trained model file (mcf7_model_v4.joblib, ~276 MB).

The file exceeds GitHub's 100 MB per-file limit, so it is distributed as a
release asset (or via Git LFS). Run:

    python download_model.py

Optionally pass a direct URL:

    python download_model.py https://github.com/<user>/<repo>/releases/download/v1.0/mcf7_model_v4.joblib
"""
import os
import sys
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
DEST = os.path.join(HERE, "model", "mcf7_model_v4.joblib")

# Replace <user>/<repo> with the actual GitHub repository after upload.
DEFAULT_URL = "https://github.com/<user>/<repo>/releases/download/v1.0/mcf7_model_v4.joblib"


def main():
    url = sys.argv[1] if len(sys.argv) > 1 else os.environ.get("MCF7_QSAR_MODEL_URL", DEFAULT_URL)
    if os.path.exists(DEST):
        print(f"model already present: {DEST}")
        return
    if "<user>" in url:
        sys.exit(
            "Model URL not configured yet.\n"
            "After uploading mcf7_model_v4.joblib as a release asset (or to Git LFS),\n"
            "edit DEFAULT_URL in this script, or pass the URL:\n"
            "  python download_model.py <url>\n"
            "or set the environment variable MCF7_QSAR_MODEL_URL."
        )
    os.makedirs(os.path.dirname(DEST), exist_ok=True)
    tmp = DEST + ".part"
    print(f"downloading {url} ...")

    def hook(blocks, bs, total):
        if total > 0:
            done = blocks * bs
            if done % (20 * bs) < bs:
                print(f"  {done / 1e6:.0f} / {total / 1e6:.0f} MB", flush=True)

    try:
        urllib.request.urlretrieve(url, tmp, reporthook=hook)
    except Exception as e:
        if os.path.exists(tmp):
            os.remove(tmp)
        sys.exit(f"download failed: {e}")
    os.replace(tmp, DEST)
    print(f"saved -> {DEST}")


if __name__ == "__main__":
    main()
