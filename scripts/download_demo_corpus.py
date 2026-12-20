import urllib.request
from pathlib import Path

PAPERS = {
    "patchcore": "2106.08265",
    "sam": "2304.02643",
    "sam2": "2408.00714",
    "lora": "2106.09685",
    "padim": "2011.08785",
    "rag": "2005.11401",
    "dpr": "2004.04906",
}

out = Path("data/papers")
out.mkdir(parents=True, exist_ok=True)
for name, arxiv_id in PAPERS.items():
    dest = out / f"{name}_{arxiv_id}.pdf"
    if dest.exists():
        continue
    print("Downloading", name, arxiv_id)
    req = urllib.request.Request(f"https://arxiv.org/pdf/{arxiv_id}",
                                 headers={"User-Agent": "ragcheck-demo/0.1"})
    dest.write_bytes(urllib.request.urlopen(req, timeout=120).read())
print("Done:", len(list(out.glob('*.pdf'))), "PDFs in", out)