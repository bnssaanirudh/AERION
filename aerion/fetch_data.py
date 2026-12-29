"""Fetch pinned official UCI HAR zip; verify exact audited bytes."""
import argparse
import hashlib
from pathlib import Path
import urllib.request
from .data import URL

SHA256="c00b803081a5c797cd5e4b83700a9810b38d53d9d84e01917e090e1fdbc81031"

def main():
    p=argparse.ArgumentParser()
    p.add_argument("output",nargs="?",default="uci_har.zip")
    a=p.parse_args()
    dest=Path(a.output)
    if dest.exists():
        raise FileExistsError(f"{dest} already exists; inspect before replacing")
    temp=dest.with_suffix(dest.suffix+".part")
    if temp.exists(): raise FileExistsError(temp)
    try:
        if not URL.startswith("https://"):
            raise ValueError(f"refusing non-HTTPS dataset URL: {URL!r}")
        # HTTPS scheme checked above and pinned SHA-256 verified below.
        with urllib.request.urlopen(URL,timeout=90) as src,temp.open("xb") as f:  # nosec B310
            h=hashlib.sha256()
            while chunk:=src.read(1024*1024):
                h.update(chunk); f.write(chunk)
        if h.hexdigest()!=SHA256:
            raise ValueError("dataset hash differs from audited source")
        temp.rename(dest)
        print(f"Verified {dest}: {SHA256}")
    finally:
        if temp.exists(): temp.unlink()
if __name__=="__main__": main()
