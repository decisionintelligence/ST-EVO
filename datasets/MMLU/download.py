from pathlib import Path
import shutil
import tarfile


DATA_PATH = Path(__file__).resolve().parent / "data"


def download(split: str | None = None):
    """Cache the official archive and unpack only missing benchmark splits."""
    splits = (split,) if split else ("dev", "val", "test")
    missing = {name for name in splits if not (DATA_PATH / name).is_dir()}
    if not missing:
        return

    tar_path = DATA_PATH.with_suffix(".tar")
    if not tar_path.exists():
        import requests

        url = "https://people.eecs.berkeley.edu/~hendrycks/data.tar"
        with requests.get(url, stream=True, timeout=60) as response:
            response.raise_for_status()
            partial = tar_path.with_suffix(".part")
            with partial.open("wb") as target:
                for chunk in response.iter_content(1024 * 1024):
                    target.write(chunk)
            partial.replace(tar_path)

    with tarfile.open(tar_path) as archive:
        for member in archive:
            path = Path(member.name)
            if (not member.isfile() or path.suffix != ".csv" or len(path.parts) != 3
                    or path.parts[0] != "data" or path.parts[1] not in missing):
                continue
            directory = DATA_PATH / path.parts[1]
            directory.mkdir(parents=True, exist_ok=True)
            with archive.extractfile(member) as source, (directory / path.name).open("wb") as target:
                shutil.copyfileobj(source, target)


if __name__ == "__main__":
    download()
