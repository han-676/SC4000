"""Download and unzip the competition data into $SC4000_DATA (default ./data).

Needs a Kaggle API token (~/.kaggle/kaggle.json, or KAGGLE_USERNAME/KAGGLE_KEY)
and the competition rules accepted on the Kaggle website.
"""
import shutil
import subprocess
import sys
import zipfile

from sc4000.data import DATA_DIR

COMPETITION = "predict-ai-model-runtime"


def main():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    free_gb = shutil.disk_usage(DATA_DIR).free / 1e9
    print(f"data dir: {DATA_DIR}  (free space: {free_gb:.0f} GB)")

    zip_path = DATA_DIR / f"{COMPETITION}.zip"
    if not zip_path.exists():
        subprocess.run([sys.executable, "-m", "kaggle", "competitions", "download",
                        "-c", COMPETITION, "-p", str(DATA_DIR)], check=True)

    with zipfile.ZipFile(zip_path) as z:
        need_gb = sum(i.file_size for i in z.infolist()) / 1e9
        free_gb = shutil.disk_usage(DATA_DIR).free / 1e9
        print(f"unzipped size: {need_gb:.1f} GB, free: {free_gb:.1f} GB")
        if need_gb > free_gb * 0.95:
            sys.exit("not enough disk space to unzip; use another drive (set SC4000_DATA) or a Kaggle notebook")
        z.extractall(DATA_DIR)
    zip_path.unlink()  # the zip is as big as the data; free the space
    print("done:", DATA_DIR)


if __name__ == "__main__":
    main()
