"""Save every team's logo into site/logos, sized for the page.

Run at deploy time so the site doesn't hotlink. The source images are 500px;
the page shows them at 52px or less, so 160px stays sharp on 3x screens. A
logo that can't be fetched is skipped and the page falls back on its own.
"""

import io
import json
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from PIL import Image

SITE = Path(__file__).resolve().parent.parent / "site"
SIZE = 160


def shrink(data: bytes) -> bytes:
    image = Image.open(io.BytesIO(data)).convert("RGBA")
    image.thumbnail((SIZE, SIZE), Image.Resampling.LANCZOS)
    out = io.BytesIO()
    image.save(out, "PNG", optimize=True)
    return out.getvalue()


def bundle(team: dict) -> tuple[int, int]:
    try:
        with urllib.request.urlopen(team["logo"], timeout=30) as response:
            data = response.read()
        small = shrink(data)
    except Exception as exc:
        print("skipped", team["team"], exc)
        return 0, 0
    (SITE / "logos" / f"{team['team']}.png").write_bytes(small)
    return len(data), len(small)


if __name__ == "__main__":
    (SITE / "logos").mkdir(exist_ok=True)
    teams = json.loads((SITE / "rankings.json").read_text())["teams"]
    with ThreadPoolExecutor(8) as pool:
        sizes = list(pool.map(bundle, teams))
    before, after = (sum(s) // 1024 for s in zip(*sizes))
    print(f"{sum(1 for _, a in sizes if a)} logos, {before} KB -> {after} KB")
