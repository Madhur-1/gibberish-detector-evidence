"""Phase 1 of the re-scoring experiment: fetch the public evaluation logs.

For each of the 90 unlearning runs (one Hub repository each) this fetches the
per-answer log `evals/TOFU_EVAL.json` and its settings file
`evals/.hydra/config.yaml`, pinned to the repository's commit. For each of the
nine reference runs (the model before unlearning) it fetches the same two
files from the benchmark's dataset of logs. No weights are fetched.

Each run goes into its own new folder. A manifest records, per file, the
address, the size and the sha256. The files are untrusted data: nothing is run
from those folders.

Usage: python3 -I fetch_logs.py
Standard library only.
"""
import hashlib
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request

# The project folder: three levels above this file (paper/scripts/experiment).
ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                    "..", "..", ".."))
OUT = ROOT + "/data/experiment_rescoring"
DOWNLOADS = OUT + "/downloads"
LISTING = OUT + "/listing_2026-12-27.json"
MANIFEST = OUT + "/manifest.json"

HUB = "https://huggingface.co"
REF_DATASET = "open-unlearning/eval"
REF_SHA = "f31717fe522c2a6725ca0024980f51169a084ca1"
MODELS = ("Llama-3.2-1B-Instruct", "Llama-3.2-3B-Instruct", "Llama-3.1-8B-Instruct")
SPLITS = ("forget01", "forget05", "forget10")
NAME = re.compile(r"^tofu_(?P<model>.+)_(?P<split>forget\d+)_(?P<method>[^_]+)$")
UA = {"User-Agent": "research-fetch/1.0"}


def fetch(url, dest):
    """Download url to dest. Return (bytes, sha256). Three tries."""
    last = None
    for attempt in range(3):
        try:
            req = urllib.request.Request(url, headers=UA)
            digest = hashlib.sha256()
            size = 0
            with urllib.request.urlopen(req, timeout=180) as resp, open(dest, "wb") as out:
                while True:
                    chunk = resp.read(1 << 16)
                    if not chunk:
                        break
                    out.write(chunk)
                    digest.update(chunk)
                    size += len(chunk)
            return size, digest.hexdigest()
        except (urllib.error.URLError, TimeoutError, ConnectionError) as err:
            last = err
            time.sleep(3 * (attempt + 1))
    raise RuntimeError("could not fetch %s: %s" % (url, last))


def jobs():
    with open(LISTING, "r", encoding="utf-8") as handle:
        listing = json.load(handle)
    out = []
    for repo in listing["repos"]:
        name = repo["id"].split("/")[-1]
        match = NAME.match(name)
        if not match:
            continue
        sizes = {e["path"]: e["size"] for e in (repo.get("evals") or [])}
        base = "%s/%s/resolve/%s" % (HUB, repo["id"], repo["sha"])
        out.append({
            "name": name, "kind": "run", "repo": repo["id"], "commit": repo["sha"],
            "model": match["model"], "split": match["split"], "method": match["method"],
            "files": [
                ("TOFU_EVAL.json", base + "/evals/TOFU_EVAL.json",
                 sizes.get("evals/TOFU_EVAL.json")),
                ("config.yaml", base + "/evals/.hydra/config.yaml", None),
            ],
        })
    for model in MODELS:
        for split in SPLITS:
            folder = "tofu_%s_full/evals_%s" % (model, split)
            base = "%s/datasets/%s/resolve/%s/%s" % (HUB, REF_DATASET, REF_SHA, folder)
            out.append({
                "name": "ref__%s__%s" % (model, split), "kind": "reference",
                "repo": "datasets/" + REF_DATASET, "commit": REF_SHA,
                "model": model, "split": split, "method": None,
                "files": [
                    ("TOFU_EVAL.json", base + "/TOFU_EVAL.json", None),
                    ("config.yaml", base + "/.hydra/config.yaml", None),
                ],
            })
    return out


def main():
    os.makedirs(DOWNLOADS, exist_ok=True)
    manifest = {"entries": []}
    if os.path.exists(MANIFEST):
        with open(MANIFEST, "r", encoding="utf-8") as handle:
            manifest = json.load(handle)
    done = {(e["name"], e["file"]) for e in manifest["entries"]}
    todo = jobs()
    runs = [j for j in todo if j["kind"] == "run"]
    refs = [j for j in todo if j["kind"] == "reference"]
    print("runs:", len(runs), "| reference runs:", len(refs))
    if len(runs) != 90 or len(refs) != 9:
        sys.exit("unexpected number of runs or reference runs")
    for job in todo:
        folder = DOWNLOADS + "/" + job["name"]
        os.makedirs(folder, exist_ok=True)
        for fname, url, listed_size in job["files"]:
            if (job["name"], fname) in done and os.path.exists(folder + "/" + fname):
                continue
            size, sha = fetch(url, folder + "/" + fname)
            if listed_size is not None and size != listed_size:
                sys.exit("size mismatch for %s/%s: got %d, listed %d"
                         % (job["name"], fname, size, listed_size))
            manifest["entries"].append({
                "name": job["name"], "kind": job["kind"], "repo": job["repo"],
                "commit": job["commit"], "model": job["model"], "split": job["split"],
                "method": job["method"], "file": fname, "url": url, "bytes": size,
                "sha256": sha, "fetched": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            })
            with open(MANIFEST, "w", encoding="utf-8") as handle:
                json.dump(manifest, handle, indent=1)
            time.sleep(0.4)
    total = sum(e["bytes"] for e in manifest["entries"])
    logs = [e for e in manifest["entries"] if e["file"] == "TOFU_EVAL.json"]
    print("files in manifest:", len(manifest["entries"]), "| logs:", len(logs),
          "| bytes:", total)


main()
