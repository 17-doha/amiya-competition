"""Build the Egyptian MT dev CSVs that AL-QASIDA does not ship, using AL-QASIDA's own formatter.

FLORES-200: downloaded from Meta's public tarball; ONLY the dev split is extracted (never devtest).
MADAR-26: needs a manual download (registration). If MADAR.corpus.Cairo.tsv is present it is
          used with the dev split filter; otherwise it is skipped.
Output goes to <al-qasida>/data_processing/data/bi/... with AL-QASIDA's prompt format and sampling
(200 rows, same seed), so the files equal what create_dataset.py would write.
"""

import argparse
import os
import sys
import tarfile
import urllib.request

if not sys.flags.utf8_mode:
    # AL-QASIDA's formatter opens files without an encoding; on Windows that means cp1252. Restart in UTF-8 mode.
    import subprocess

    sys.exit(subprocess.call([sys.executable, "-X", "utf8"] + sys.argv))

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ALQASIDA_DATA_PROCESSING = os.path.join(PROJECT_ROOT, "..", "al-qasida", "data_processing")
sys.path.insert(0, ALQASIDA_DATA_PROCESSING)

from format_xtext import FormatBitext  # noqa: E402  (AL-QASIDA's own code)

FLORES_URL = "https://dl.fbaipublicfiles.com/nllb/flores200_dataset.tar.gz"
FLORES_FILES = ["arz_Arab", "arb_Arab", "eng_Latn"]
ISO_OF = {"egy": "arz", "msa": "arb", "eng": "eng"}
FLORES_NAME_OF = {"arz": "arz_Arab", "arb": "arb_Arab", "eng": "eng_Latn"}
MADAR_DEV_FILTER = "split == 'corpus-6-test-corpus-26-dev'"  # same as AL-QASIDA's src2info.py (dev)
DIRECTIONS = [("eng", "egy"), ("egy", "eng"), ("msa", "egy"), ("egy", "msa")]


def download_flores_dev(bitext_dir: str) -> str:
    """Download the FLORES-200 tarball and extract only dev files. Returns the dev folder."""
    dev_dir = os.path.join(bitext_dir, "flores200_dataset", "dev")
    wanted = [f"flores200_dataset/dev/{name}.dev" for name in FLORES_FILES]
    if all(os.path.exists(os.path.join(bitext_dir, path)) for path in wanted):
        return dev_dir
    os.makedirs(bitext_dir, exist_ok=True)
    tar_path = os.path.join(bitext_dir, "flores200_dataset.tar.gz")
    if not os.path.exists(tar_path):
        print("Downloading FLORES-200 (25 MB)...", flush=True)
        urllib.request.urlretrieve(FLORES_URL, tar_path)
    with tarfile.open(tar_path) as archive:
        for member in archive.getmembers():
            if member.name.replace("./", "", 1) in wanted:  # explicit allow-list: devtest is never extracted
                archive.extract(member, bitext_dir)
    return dev_dir


def build_flores(dev_dir: str, out_dir: str) -> None:
    for source, target in DIRECTIONS:
        source_iso, target_iso = ISO_OF[source], ISO_OF[target]
        in_files = [
            os.path.join(dev_dir, f"{FLORES_NAME_OF[source_iso]}.dev"),
            os.path.join(dev_dir, f"{FLORES_NAME_OF[target_iso]}.dev"),
        ]
        config = {
            "xtext": "bi", "in_files": in_files, "ftype": "txt", "src_txt_key": "", "tgt_txt_key": "",
            "src_lang": source_iso, "tgt_lang": target_iso, "lang_type": "iso", "source": "FLORES-200-dev",
            "genre": "wiki", "prompt_json": "", "filter_str": "",
            "out_csv": os.path.join(out_dir, "bi", "wiki", "flores", f"{source}-{target}.csv"),
        }
        FormatBitext(config=config).format()


def build_madar(madar_dir: str, english_tsv: str, out_dir: str) -> None:
    """MADAR-26 (BTEC) dev split for Cairo <-> English and Cairo <-> MSA, if the Cairo file exists."""
    cairo_tsv = os.path.join(madar_dir, "MADAR.corpus.Cairo.tsv")
    msa_tsv = os.path.join(madar_dir, "MADAR.corpus.MSA.tsv")
    if not os.path.exists(cairo_tsv):
        print(f"[skip] MADAR: {cairo_tsv} not found (needs a manual download, see README).")
        return
    for source, target in DIRECTIONS:
        files = {"egy": cairo_tsv, "eng": english_tsv, "msa": msa_tsv}
        if not (os.path.exists(files[source]) and os.path.exists(files[target])):
            print(f"[skip] MADAR {source}-{target}: input file missing")
            continue
        config = {
            "xtext": "bi", "in_files": [files[source], files[target]], "ftype": "tsv",
            "src_txt_key": "sent", "tgt_txt_key": "sent",
            "src_lang": {"egy": "CAI", "eng": "ENG", "msa": "MSA"}[source],
            "tgt_lang": {"egy": "CAI", "eng": "ENG", "msa": "MSA"}[target],
            "lang_type": "city", "source": "MADAR-26", "genre": "btec", "prompt_json": "",
            "filter_str": MADAR_DEV_FILTER,
            "out_csv": os.path.join(out_dir, "bi", "btec", "madar26", f"{source}-{target}.csv"),
        }
        FormatBitext(config=config).format()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", default=os.path.join(ALQASIDA_DATA_PROCESSING, "data"))
    parser.add_argument("--bitext-dir", default=os.path.join(ALQASIDA_DATA_PROCESSING, "bitexts"))
    args = parser.parse_args()
    dev_dir = download_flores_dev(args.bitext_dir)
    build_flores(dev_dir, args.data_dir)
    madar_dir = os.path.join(args.bitext_dir, "MADAR.Parallel-Corpora-Public-Version1.1-25MAR2021", "MADAR_Corpus")
    build_madar(madar_dir, os.path.join(madar_dir, "MADAR.corpus.English.tsv"), args.data_dir)


if __name__ == "__main__":
    main()
