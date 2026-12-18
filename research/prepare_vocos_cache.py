"""Resolve the pinned F3-VA Vocos revision once before offline audio export."""

MODEL = "charactr/vocos-mel-24khz"
REVISION = "e7e2fcf"
FILES = ("config.yaml", "pytorch_model.bin")


def ensure_cached(download, missing_error):
    paths = {}
    for name in FILES:
        arguments = {"repo_id": MODEL, "filename": name, "revision": REVISION}
        try:
            path = download(**arguments, local_files_only=True)
            print(f"Vocos cache hit: {name}", flush=True)
        except missing_error:
            print(f"Preparing pinned Vocos cache: {name} ({REVISION})", flush=True)
            path = download(**arguments, local_files_only=False)
        paths[name] = str(path)
    # Exercise the exact short revision lookup used by offline Vocos.from_pretrained.
    # Having a main/full-SHA snapshot alone does not guarantee this lookup succeeds.
    for name in FILES:
        download(repo_id=MODEL, filename=name, revision=REVISION, local_files_only=True)
    return paths


def main():
    import json
    from huggingface_hub import hf_hub_download
    from huggingface_hub.errors import LocalEntryNotFoundError

    paths = ensure_cached(hf_hub_download, LocalEntryNotFoundError)
    print(json.dumps({"model": MODEL, "revision": REVISION, "files": paths}, indent=2), flush=True)
    print("Pinned Vocos cache ready for offline export", flush=True)


if __name__ == "__main__":
    main()
