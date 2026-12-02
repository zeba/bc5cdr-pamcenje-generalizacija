"""Ukloni metadata.widgets iz bilježnice prije commita.

Colab stanje traka napretka sprema bez ključa "state", pa GitHub umjesto
bilježnice prikazuje "Invalid Notebook". Skripta briše metadata.widgets
(bilježnice i ćelija) i izlaze koji su samo traka napretka. Ostale izlaze
ostavlja kako jesu. Koristi samo standardnu biblioteku (json).

    python notebooks/strip_widgets.py notebooks/bc5cdr_projekt.ipynb
"""
import json
import sys
from pathlib import Path

WIDGET = "application/vnd.jupyter.widget-view+json"


def strip(path):
    nb = json.loads(path.read_text(encoding="utf-8"))
    removed = int(nb.get("metadata", {}).pop("widgets", None) is not None)
    dropped = 0
    for cell in nb.get("cells", []):
        removed += int(cell.get("metadata", {}).pop("widgets", None) is not None)
        kept = []
        for out in cell.get("outputs", []):
            data = out.get("data")
            if data is not None and WIDGET in data:
                del data[WIDGET]
                dropped += 1
                if not data:  # izlaz je bio samo traka napretka
                    continue
            kept.append(out)
        if "outputs" in cell:
            cell["outputs"] = kept
    path.write_text(json.dumps(nb, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"{path}: uklonjeno metadata.widgets {removed}, izlaza s widgetom {dropped}")


if __name__ == "__main__":
    for name in sys.argv[1:] or ["notebooks/bc5cdr_projekt.ipynb"]:
        strip(Path(name))
