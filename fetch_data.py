"""Download NASA C-MAPSS and extract the FD001 files."""
import io
import urllib.request
import zipfile

from pdm import config

URL = "https://data.nasa.gov/docs/legacy/CMAPSSData.zip"
FILES = ("train_FD001.txt", "test_FD001.txt", "RUL_FD001.txt", "readme.txt")


def main():
    config.DATA_DIR.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(URL, timeout=300) as response:
        archive = zipfile.ZipFile(io.BytesIO(response.read()))
    for name in FILES:   # fixed names only, so the archive cannot choose paths
        (config.DATA_DIR / name).write_bytes(archive.read(name))
        print("wrote", config.DATA_DIR / name)


if __name__ == "__main__":
    main()
