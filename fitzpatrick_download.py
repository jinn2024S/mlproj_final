"""
Downloads Fitzpatrick17k images needed for the skin tone test and builds a table of them called splits/fitzpatrick.csv
Only downloads images that are labeled benign or malignant and have known skin type.
"""
import concurrent.futures as cf
import urllib.request # for downloading files from the web
from pathlib import Path
import pandas as pd
from PIL import Image

CSV_URL = "https://raw.githubusercontent.com/mattgroh/fitzpatrick17k/main/fitzpatrick17k.csv"
CSV_PATH = Path("fitzpatrick17k.csv")
IMAGE_DIR = Path("fitzpatrick17k_images")
OUT_INDEX = Path("splits") / "fitzpatrick.csv"
FAILED = Path("fitzpatrick_failed.csv")
WORKERS = 16 # downloads at the same time
TIMEOUT = 20 # seconds before giving up on one link

# Fitzpatrick skin types grouped in pairs
GROUP = {1: "I-II", 2: "I-II", 3: "III-IV", 4: "III-IV", 5: "V-VI", 6: "V-VI"}

# Fitzpatrick17k diagnoses that match the seven HAM10000 types
HAM_MATCH = {
    "melanoma": "mel", "superficial spreading melanoma ssm": "mel", "malignant melanoma": "mel", "lentigo maligna": "mel",
    "basal cell carcinoma": "bcc", "solid cystic basal cell carcinoma": "bcc", "basal cell carcinoma morpheiform": "bcc",
    "actinic keratosis": "akiec", "nevocytic nevus": "nv", "halo nevus": "nv", "congenital nevus": "nv",
    "seborrheic keratosis": "bkl", "dermatofibroma": "df", "pyogenic granuloma": "vasc", "granuloma pyogenic": "vasc",
}


def download_one(row):
    """Download one image. Returns photo id along with None or error message if failed."""
    dest = IMAGE_DIR / f"{row.md5hash}.jpg" # save photo with its ID as the file name

    if dest.exists():
        return row.md5hash, None # skip if already downloaded
    try:
        req = urllib.request.Request(row.url, headers={"User-Agent": "Mozilla/5.0"})

        # open link and read the whole file and giveup up after TIMEOUT seconds
        with urllib.request.urlopen(req, timeout=TIMEOUT) as resp:
            data = resp.read()

        # save under a temporary name ending in ".part"
        tmp = dest.with_suffix(".part")
        tmp.write_bytes(data)

        Image.open(tmp).convert("RGB").save(dest, "JPEG", quality=95) # open as an image and save it as a JPEG.
        tmp.unlink() # delete temp file
        return row.md5hash, None
    
    except Exception as e:
        # if something goes wrong, delete temp files
        for p in (dest, dest.with_suffix(".part")):
            p.unlink(missing_ok=True)
        # return error message
        return row.md5hash, f"{type(e).__name__}: {e}"


def main():
    # get Fitzpatrick17k table 
    if not CSV_PATH.exists():
        print("Downloading the Fitzpatrick17k label file")
        urllib.request.urlretrieve(CSV_URL, CSV_PATH)
    df = pd.read_csv(CSV_PATH)

    # keep benign/malignant lesions with a known skin type (-1 = unknown) and a link
    df = df[df["three_partition_label"].isin(["benign", "malignant"])
            & (df["fitzpatrick_scale"] > 0) & df["url"].notna()].copy()
    
    df = df.drop_duplicates("md5hash") # remove repeated photos
    print(f"{len(df)} images to fetch (benign or malignant, known skin type)")

    # download images 16 at a time
    IMAGE_DIR.mkdir(exist_ok=True)
    failed = [] # store links that dont work
    with cf.ThreadPoolExecutor(max_workers=WORKERS) as pool:
        for i, (md5, err) in enumerate(pool.map(download_one, df.itertuples()), start=1):
            if err:
                failed.append({"md5hash": md5, "error": err})

            # print progress every 250 photos and when finished
            if i % 250 == 0 or i == len(df):
                print(f"  {i}/{len(df)} done, {len(failed)} failed")
    pd.DataFrame(failed, columns=["md5hash", "error"]).to_csv(FAILED, index=False) # save failed links

    # build the table of images that downloaded successfully
    df["path"] = df["md5hash"].map(lambda h: str((IMAGE_DIR / f"{h}.jpg").resolve())) # find where is image is
    df = df[df["path"].map(lambda p: Path(p).exists())] # keep rows only with existing photo files

    # make final table
    index = pd.DataFrame({
        "image_id": df["md5hash"],
        "diagnosis": df["label"], # diagnosis name in Fitzpatrick17k
        "dx": df["label"].map(HAM_MATCH).fillna(""), # HAM10000 code if it matches
        "ham_matched": df["label"].isin(HAM_MATCH), # True if one of the HAM10000 types
        "label": (df["three_partition_label"] == "malignant").astype(int), # 1 = cancer, 0 = harmless
        "fitzpatrick_scale": df["fitzpatrick_scale"].astype(int), # skin type 1 to 6
        "skin_group": df["fitzpatrick_scale"].map(GROUP), # "I-II", "III-IV", or "V-VI"
        "path": df["path"], # photo saved location
    })
    OUT_INDEX.parent.mkdir(exist_ok=True)
    index.to_csv(OUT_INDEX, index=False)

    # print number of photos in each skin group
    print(f"\n{len(index)} images downloaded; {len(failed)} links failed (see {FAILED})")
    for name, part in [("All benign/malignant", index), ("HAM10000-matched diagnoses", index[index["ham_matched"]])]:
        counts = pd.crosstab(part["skin_group"], part["label"].map({0: "benign", 1: "malignant"}), margins=True)
        print(f"\n{name}:\n{counts}")
    print(f"\nSaved {OUT_INDEX}")


if __name__ == "__main__":
    main()