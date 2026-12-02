"""Demonstracija: kemikalije i bolesti u sažetku, rječnikom (model 1), CRF-om (model 3) i PubMedBERT-om (model 5).

Radi na CPU-u i bez interneta i ništa ne uči.

    python demo/demo.py --download     prvi put: preuzima model 5 s Hugging Face Huba
    python demo/demo.py                zatim bez interneta, sažetak iz demo/primjer_sazetka.txt
    python demo/demo.py --input moj_sazetak.txt

Obrada je ista kao u bilježnici: tekst se dijeli na rečenice i riječi kao u
tner/bc5cdr, riječ dobiva oznaku svoje prve podriječi, a osamljeni I-X postaje
B-X. Prije označavanja demonstracija na 20 test rečenica provjerava da daje
iste oznake kao spremljena predviđanja iz bilježnice. Svaki korak se mjeri, a
uz vrijeme se ispisuje i konfiguracija računala. Rezultat je HTML datoteka
koja se otvara u pregledniku.
"""
import time

START = time.perf_counter()   # prvi redak skripte; sve prije njega je pokretanje Pythona
START_WALL = time.time()

import argparse  # noqa: E402
import csv  # noqa: E402
import html  # noqa: E402
import json  # noqa: E402
import os  # noqa: E402
import platform  # noqa: E402
import re  # noqa: E402
import string  # noqa: E402
import sys  # noqa: E402
import unicodedata  # noqa: E402
import webbrowser  # noqa: E402
from datetime import datetime  # noqa: E402
from pathlib import Path  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT / "models"
TABLES_DIR = ROOT / "results" / "tables"
SAMPLE_FILE = ROOT / "results" / "predictions" / "bc5cdr_test_first100.csv"
N_CHECK = 20            # test rečenica za provjeru podudaranja s bilježnicom
MAX_LENGTH = 512        # kao u bilježnici: ništa se ne skraćuje
BATCH_SIZE = 64
TARGET_SECONDS = 10     # cilj iz specifikacije projekta za demonstraciju uživo
TYPE_NAMES = {"Chemical": "kemikalija", "Disease": "bolest"}
DEMO_MODELS = {"m1": "rječnik", "m3": "CRF", "m5": "PubMedBERT"}
COST_NAMES = {"m1": "1 rječnik", "m2": "2 logistička regresija", "m3": "3 CRF",
              "m4": "4 opći BERT", "m5": "5 PubMedBERT"}   # nazivi redaka u results/tables/cost.csv
NO_REFERENCE = "nema referentnog mjerenja u projektu"


# ── Mjerenje vremena ─────────────────────────────────────────────────
STEPS = []      # svaki korak: naziv, izmjereno, očekivano (ili None) i osnova očekivanja
_mark = START


def record(name, expected=None, basis=NO_REFERENCE):
    """Zapiši trajanje koraka od prethodnog zapisa do sada."""
    global _mark
    now = time.perf_counter()
    STEPS.append({"name": name, "seconds": now - _mark, "expected": expected, "basis": basis})
    _mark = now


def process_start_epoch():
    """Kad je operacijski sustav pokrenuo ovaj proces (Unix sekunde), ako se može doznati."""
    try:
        if sys.platform == "win32":
            import ctypes
            from ctypes import wintypes
            times = [wintypes.FILETIME() for _ in range(4)]
            kernel32 = ctypes.windll.kernel32
            kernel32.GetCurrentProcess.restype = wintypes.HANDLE
            kernel32.GetProcessTimes.argtypes = [wintypes.HANDLE] + [ctypes.POINTER(wintypes.FILETIME)] * 4
            if kernel32.GetProcessTimes(kernel32.GetCurrentProcess(), *[ctypes.byref(t) for t in times]):
                ticks = (times[0].dwHighDateTime << 32) | times[0].dwLowDateTime
                return ticks / 1e7 - 11644473600   # FILETIME broji 100 ns od 1. 1. 1601.
        elif sys.platform.startswith("linux"):
            fields = Path("/proc/self/stat").read_text().rsplit(")", 1)[1].split()
            boot = next(int(line.split()[1]) for line in Path("/proc/stat").read_text().splitlines()
                        if line.startswith("btime"))
            return boot + int(fields[19]) / os.sysconf("SC_CLK_TCK")   # 22. polje: početak procesa
    except Exception:  # samo informacija; bez nje demonstracija radi jednako
        pass
    return None


_started = process_start_epoch()
if _started is not None and 0 <= START_WALL - _started < 600:
    STEPS.append({"name": "pokretanje Pythona (prije prvog retka skripte)",
                  "seconds": START_WALL - _started, "expected": None, "basis": NO_REFERENCE})


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--input", type=Path, default=ROOT / "demo" / "primjer_sazetka.txt",
                        help="tekst sažetka; redovi koji počinju s # su podaci o izvoru")
    parser.add_argument("--download", action="store_true",
                        help="preuzmi model 5 s Huba (treba internet samo prvi put)")
    parser.add_argument("--model-dir", type=Path, default=ROOT / "demo" / "model_cache" / "m5_pubmedbert",
                        help="lokalna mapa s modelom 5")
    parser.add_argument("--output", type=Path, default=ROOT / "demo" / "output" / "demo.html")
    parser.add_argument("--no-browser", action="store_true", help="samo zapiši HTML")
    return parser.parse_args()


def download(model_dir):
    """Model 5 s Huba, točno revizija zapisana pri objavi (models/hub_models.json)."""
    from huggingface_hub import snapshot_download
    hub_file = MODELS_DIR / "hub_models.json"
    if not hub_file.exists():
        sys.exit("Nema models/hub_models.json: model 5 još nije objavljen (bilježnica, ćelija 50).")
    info = json.loads(hub_file.read_text(encoding="utf-8"))["m5_pubmedbert"]
    print(f"Preuzimam {info['repo_id']} (revizija {info['revision'][:7]}) u {model_dir} ...")
    snapshot_download(info["repo_id"], revision=info["revision"], local_dir=model_dir)


ARGS = parse_args()
record("uvoz standardnih modula i čitanje argumenata")
if ARGS.download:
    download(ARGS.model_dir)
    record("preuzimanje modela 5 s Huba (samo uz --download)")
# Sve što slijedi radi bez interneta. Mora se postaviti prije uvoza
# transformers, jer ga biblioteka čita pri uvozu.
os.environ["HF_HUB_OFFLINE"] = "1"

import torch  # noqa: E402
record("uvoz biblioteke torch")
from transformers import AutoModelForTokenClassification, AutoTokenizer  # noqa: E402
record("uvoz biblioteke transformers")
import joblib  # noqa: E402
import sklearn_crfsuite  # noqa: E402,F401  (bez njega se CRF ne može učitati iz datoteke)
record("uvoz biblioteka joblib i sklearn-crfsuite")


# ── Iste funkcije kao u bilježnici (ćelije 9, 12, 16, 18 i 26) ───────
def repair_orphan_i(labels):
    """Osamljeni I-X (na početku, nakon O ili nakon oznake druge vrste) -> B-X."""
    fixed, n_fixed, prev = [], 0, "O"
    for label in labels:
        if label.startswith("I-") and prev[2:] != label[2:]:
            label = "B-" + label[2:]
            n_fixed += 1
        fixed.append(label)
        prev = label
    return fixed, n_fixed


def spans(labels):
    """Nazivi kao (početak, kraj, vrsta), kraj isključen, iz valjanog IOB2 niza."""
    out, start, kind = [], None, None
    for i, label in enumerate(list(labels) + ["O"]):
        if start is not None and not (label.startswith("I-") and label[2:] == kind):
            out.append((start, i, kind))
            start = None
        if label.startswith("B-"):
            start, kind = i, label[2:]
    return out


PUNCTUATION = set(string.punctuation)


def normalize_name(text):
    """Naziv za usporedbu: mala slova, bez interpunkcije i bez razmaka."""
    return "".join(ch for ch in text.lower()
                   if not ch.isspace() and ch not in PUNCTUATION
                   and not unicodedata.category(ch).startswith("P"))


def dictionary_tag(tokens, model):
    """Model 1: najdulje poklapanje bez preklapanja, s lijeva na desno; vraća oznake."""
    entries, max_len = model["entries"], model["max_len"]
    lower = [t.lower() for t in tokens]
    tags, i = ["O"] * len(tokens), 0
    while i < len(tokens):
        for length in range(min(max_len, len(tokens) - i), 0, -1):
            kind = entries.get(tuple(lower[i:i + length]))
            if kind:
                tags[i] = f"B-{kind}"
                tags[i + 1:i + length] = [f"I-{kind}"] * (length - 1)
                i += length
                break
        else:
            i += 1
    return tags


# Svojstva za CRF, točno kao u bilježnici (ćelija 18): riječ i njezin oblik,
# prefiksi i sufiksi, zastavice i duljina, za riječ i po dvije riječi lijevo i desno.
FEATURE_WINDOW = (-2, -1, 0, 1, 2)
TOKEN_FEATURES = ["lower", "shape", "pre2", "pre3", "pre4", "suf2", "suf3", "suf4",
                  "len", "title", "upper", "digit", "hyphen"]
_FEATURE_KEYS = {o: {k: f"{o:+d}:{k}" for k in TOKEN_FEATURES + ["pad"]} for o in FEATURE_WINDOW}


def word_shape(token):
    out = []
    for c in token:
        ch = "X" if c.isupper() else "x" if c.islower() else "d" if c.isdigit() else c
        if len(out) >= 3 and out[-1] == out[-2] == out[-3] == ch:
            continue
        out.append(ch)
    return "".join(out)


def token_features(token):
    low = token.lower()
    f = {"lower": low, "shape": word_shape(token),
         "pre2": low[:2], "pre3": low[:3], "pre4": low[:4],
         "suf2": low[-2:], "suf3": low[-3:], "suf4": low[-4:],
         "len": str(min(len(token), 10))}
    if token[:1].isupper():
        f["title"] = True
    if token.isupper():
        f["upper"] = True
    if any(c.isdigit() for c in token):
        f["digit"] = True
    if "-" in token:
        f["hyphen"] = True
    return f


def sentence_features(tokens):
    base = [token_features(t) for t in tokens]
    out = []
    for i in range(len(tokens)):
        f = {"bias": 1.0}
        for o in FEATURE_WINDOW:
            j = i + o
            if 0 <= j < len(tokens):
                for k, v in base[j].items():
                    f[_FEATURE_KEYS[o][k]] = v
            else:
                f[_FEATURE_KEYS[o]["pad"]] = True
        out.append(f)
    return out


def crf_tag(sentences, model):
    """Model 3: najbolji cijeli niz oznaka (Viterbi) iz istih svojstava kao u bilježnici."""
    return [list(s) for s in model.predict([sentence_features(t) for t in sentences])]


def word_predictions(word_ids, subtoken_preds, n_words):
    """Riječ dobiva predviđanje svoje prve podriječi."""
    out, previous = [0] * n_words, None
    for pos, w in enumerate(word_ids):
        if w is not None and w != previous:
            out[w] = int(subtoken_preds[pos])
        previous = w
    return out


def predict_transformer(model, tokenizer, sentences):
    """Kao u bilježnici: rečenice sortirane po duljini, grupe od 64, fp32, prva podriječ."""
    order = sorted(range(len(sentences)), key=lambda i: len(sentences[i]))
    out = [None] * len(sentences)
    with torch.no_grad():
        for start in range(0, len(order), BATCH_SIZE):
            idx = order[start:start + BATCH_SIZE]
            batch = [list(sentences[i]) for i in idx]
            enc = tokenizer(batch, is_split_into_words=True, truncation=True,
                            max_length=MAX_LENGTH, padding=True, return_tensors="pt")
            pred = model(**enc).logits.argmax(-1).numpy()
            for j, i in enumerate(idx):
                ids = word_predictions(enc.word_ids(j), pred[j], len(batch[j]))
                out[i] = [model.config.id2label[k] for k in ids]
    return out


# ── Rečenice i riječi kao u tner/bc5cdr ──────────────────────────────
# tner interpunkciju odvaja od riječi, a crticu između dviju riječi odvaja
# („drug - induced”). Crticu zadržava u nazivima tvari kao „5-FU” ili „L-dopa”,
# pa je i ovdje zadržana kad je s jedne strane broj ili jedno slovo.
WORD = re.compile(r"\d+(?:[.,]\d+)+|[^\W_]+(?:[-'’][^\W_]+)*|\S")
ABBREVIATIONS = {"al", "vs", "fig", "figs", "dr", "approx", "ca", "no", "nos"}  # riječ ispred točke


def keeps_hyphen(left, right):
    return any(c.isdigit() for c in left + right) or len(left) == 1 or len(right) == 1


def split_word(text, start):
    """Riječ s crticama -> dijelovi (tekst, početak, kraj) po pravilu iznad."""
    parts = re.split(r"(-)", text)
    out, pos, i = [], start, 0
    while i < len(parts):
        piece = parts[i]
        while i + 2 < len(parts) and parts[i + 1] == "-" and keeps_hyphen(piece.split("-")[-1], parts[i + 2]):
            piece += "-" + parts[i + 2]
            i += 2
        out.append((piece, pos, pos + len(piece)))
        pos += len(piece)
        if i + 1 < len(parts):
            out.append(("-", pos, pos + 1))
            pos += 1
        i += 2
    return out


def tokenize(text):
    """Tekst -> rečenice; svaka je popis (riječ, početak, kraj) u izvornom tekstu."""
    tokens = []
    for m in WORD.finditer(text):
        word = m.group()
        tokens += split_word(word, m.start()) if "-" in word[1:-1] else [(word, m.start(), m.end())]
    sentences, current = [], []
    for i, tok in enumerate(tokens):
        current.append(tok)
        nxt = tokens[i + 1][0] if i + 1 < len(tokens) else ""
        prev = tokens[i - 1][0].lower() if i > 0 else ""
        if tok[0] in ".!?" and (not nxt or nxt[0].isupper() or nxt[0].isdigit()) and prev not in ABBREVIATIONS:
            sentences.append(current)
            current = []
    return sentences + ([current] if current else [])


# ── Tablice iz bilježnice (cijena i uređaj mjerenja) ─────────────────
def read_cost():
    """results/tables/cost.csv po modelu i uređaj na kojem je mjereno vrijeme na CPU-u."""
    with open(TABLES_DIR / "cost.csv", encoding="utf-8") as f:
        rows = {r["model"]: r for r in csv.DictReader(f)}
    number = lambda v: None if v in ("", "—") else float(v)
    cost = {key: {"params": int(float(rows[name]["parametara"])), "mb": number(rows[name]["na disku (MB)"]),
                  "gpu": rows[name]["GPU potreban"], "cpu_1000": number(rows[name]["1000 rečenica, CPU (s)"]),
                  "f1": number(rows[name]["mikro F1 (test)"])} for key, name in COST_NAMES.items()}
    with open(TABLES_DIR / "cost_settings.csv", encoding="utf-8") as f:
        settings = {r["postavka"]: r["vrijednost"] for r in csv.DictReader(f)}
    return cost, settings["uređaj mjerenja, CPU"]


# ── Konfiguracija računala ───────────────────────────────────────────
def cpu_name():
    try:
        if sys.platform == "win32":
            import winreg
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,
                                r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
                return winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
        if sys.platform.startswith("linux"):
            for line in Path("/proc/cpuinfo").read_text().splitlines():
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
        if sys.platform == "darwin":
            import subprocess
            return subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"],
                                  capture_output=True, text=True).stdout.strip()
    except Exception:
        pass
    return platform.processor() or platform.machine()


def memory_text():
    try:
        if sys.platform == "win32":
            import ctypes

            class MemoryStatus(ctypes.Structure):
                _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                            ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                            ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                            ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                            ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]
            stat = MemoryStatus()
            stat.dwLength = ctypes.sizeof(stat)
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat))
            return f"{hr(stat.ullTotalPhys / 1e9, 1)} GB ukupno, {hr(stat.ullAvailPhys / 1e9, 1)} GB slobodno"
        if sys.platform.startswith("linux"):
            info = {line.split(":")[0]: int(line.split()[1]) for line in
                    Path("/proc/meminfo").read_text().splitlines() if line.split()}
            return f"{hr(info['MemTotal'] / 1e6, 1)} GB ukupno, {hr(info['MemAvailable'] / 1e6, 1)} GB slobodno"
    except Exception:
        pass
    return "—"


def power_text():
    """Napajanje: na bateriji ili uz štednju energije procesor često radi sporije."""
    if sys.platform != "win32":
        return "—"
    try:
        import ctypes

        class PowerStatus(ctypes.Structure):
            _fields_ = [("ACLineStatus", ctypes.c_ubyte), ("BatteryFlag", ctypes.c_ubyte),
                        ("BatteryLifePercent", ctypes.c_ubyte), ("SystemStatusFlag", ctypes.c_ubyte),
                        ("BatteryLifeTime", ctypes.c_ulong), ("BatteryFullLifeTime", ctypes.c_ulong)]
        s = PowerStatus()
        ctypes.windll.kernel32.GetSystemPowerStatus(ctypes.byref(s))
        text = {0: "baterija", 1: "mreža"}.get(s.ACLineStatus, "nepoznato")
        if s.BatteryLifePercent != 255:
            text += f", baterija {s.BatteryLifePercent} %"
        if s.SystemStatusFlag == 1:
            text += ", uključena štednja baterije"
        return text
    except Exception:
        return "—"


def package_info():
    """Broj instaliranih paketa i paketi instalirani dvaput (npr. u sustavnoj i u korisničkoj mapi).

    Važno za vrijeme: transformers pri uvozu pročita popis datoteka svakog
    instaliranog paketa, pa svaki paket, a posebno dvostruki torch, produljuje uvoz.
    """
    try:
        import importlib.metadata as md
        names = [(d.metadata["Name"] or "").lower() for d in md.distributions()]
        return len(names), sorted({n for n in names if names.count(n) > 1})
    except Exception:
        return None, []


def machine_info(model_dir, packages):
    n_packages, duplicates = packages
    package_text = "—" if n_packages is None else f"{n_packages} instaliranih"
    if duplicates:
        package_text += f"; dvaput instalirano {len(duplicates)}: {', '.join(duplicates)}"
    return {
        "paketi u ovom Pythonu": package_text,
        "torch učitan iz": str(Path(torch.__file__).parent.parent),
        "operacijski sustav": platform.platform(),
        "procesor": cpu_name(),
        "logičkih jezgri": str(os.cpu_count()),
        "niti koje koristi torch": str(torch.get_num_threads()),
        "radna memorija": memory_text(),
        "napajanje": power_text(),
        "Python": f"{platform.python_version()} ({sys.executable})",
        "torch / transformers": f"{torch.__version__} / {sys.modules['transformers'].__version__}",
        "model 5 učitan iz": str(model_dir),
    }


# ── Provjera: iste oznake kao u bilježnici ───────────────────────────
def consistency_check(m1, m3, m5, tokenizer):
    """Na prvih 20 test rečenica BC5CDR-a (NE na sažetku) usporedi oznake s bilježnicom."""
    with open(SAMPLE_FILE, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))[:N_CHECK]
    sentences = [r["tokens"].split(" ") for r in rows]
    produced = {"m1": [dictionary_tag(s, m1) for s in sentences], "m3": crf_tag(sentences, m3),
                "m5": predict_transformer(m5, tokenizer, sentences)}
    columns = {"m1": "m1_dictionary", "m3": "m3_crf", "m5": "m5_pubmedbert"}
    same = {k: sum(p == r[columns[k]].split(" ") for p, r in zip(produced[k], rows)) for k in produced}
    return len(rows), same


# ── HTML ─────────────────────────────────────────────────────────────
def hr(x, digits=2):
    """Broj s decimalnim zarezom, kao u hrvatskom tekstu."""
    return f"{x:.{digits}f}".replace(".", ",")


def sec(x):
    return "—" if x is None else hr(x, 1 if x >= 10 else 2 if x >= 0.1 else 3)


def thousands(n):
    return f"{n:,}".replace(",", " ")


STYLE = """
body { font-family: system-ui, -apple-system, "Segoe UI", sans-serif; max-width: 1000px; margin: 24px auto;
       padding: 0 16px; color: #0b0b0b; background: #fcfcfb; line-height: 1.55; }
h1 { font-size: 1.5rem; margin-bottom: 4px; } h2 { font-size: 1.15rem; margin-top: 30px; }
p { margin: 8px 0; } .meta, .note { color: #52514e; font-size: 0.9rem; }
.text { background: #fff; border: 1px solid #e1e0d9; border-radius: 6px; padding: 12px 16px; }
mark { padding: 1px 2px; border-radius: 3px; color: inherit; }
mark.Chemical { background: #e8e5fb; border-bottom: 2px solid #6250d6; }
mark.Disease { background: #fde6e6; border-bottom: 2px dashed #e34948; }
table { border-collapse: collapse; width: 100%; font-size: 0.9rem; margin: 6px 0 10px; }
th, td { border-bottom: 1px solid #e1e0d9; padding: 5px 8px; text-align: left; vertical-align: top; }
th { color: #52514e; font-weight: 600; } td.num { text-align: right; white-space: nowrap; }
td.yes { font-weight: 600; } tr.out td { color: #898781; } tr.total td { font-weight: 600; }
details { margin-top: 10px; } summary { cursor: pointer; color: #52514e; }
"""


def highlighted(text, found):
    """Tekst s označenim nazivima; found = [(početak, kraj, vrsta)] u znakovima."""
    out, pos = [], 0
    for a, b, kind in sorted(found):
        out.append(html.escape(text[pos:a]))
        out.append(f'<mark class="{kind}" title="{TYPE_NAMES[kind]}">{html.escape(text[a:b])}</mark>')
        pos = b
    out.append(html.escape(text[pos:]))
    return "".join(out)


def name_rows(text, found, train_names):
    """Jedan redak po (normalizirani naziv, vrsta), redom prvog pojavljivanja."""
    rows = {}
    for key, mentions in found.items():
        for a, b, kind in mentions:
            row = rows.setdefault((normalize_name(text[a:b]), kind),
                                  {"name": text[a:b], "kind": kind, "first": a, **{k: False for k in found}})
            row[key] = True
            row["first"] = min(row["first"], a)
    for (norm, kind), row in rows.items():
        row["seen"] = norm in train_names[kind]
    return sorted(rows.values(), key=lambda r: r["first"])


def render(text, meta, found, rows, train_names, check, cost, colab_cpu, run_times, info, total, history,
           n_sentences):
    yes_no = lambda v: '<td class="yes">da</td>' if v else "<td>ne</td>"
    # sažetak po modelu: koliko različitih naziva i koliko ih nije viđeno u učenju
    summary = []
    for key, label in DEMO_MODELS.items():
        mine = [r for r in rows if r[key]]
        unseen = sum(not r["seen"] for r in mine)
        summary.append(f"<tr><td>{label}</td><td class='num'>{len(mine)}</td><td class='num'>{unseen}</td>"
                       f"<td class='num'>{len(found[key])}</td><td class='num'>{sec(run_times[key])}</td></tr>")
    names_table = "\n".join(
        f"<tr><td>{html.escape(r['name'])}</td><td>{TYPE_NAMES[r['kind']]}</td>"
        + "".join(yes_no(r[k]) for k in DEMO_MODELS) + yes_no(r["seen"]) + "</tr>" for r in rows)

    # cijena: svih pet modela iz tablice bilježnice, uz vrijeme na ovom računalu
    cost_rows = []
    for key, name in COST_NAMES.items():
        c, used = cost[key], key in DEMO_MODELS
        cost_rows.append(
            f"<tr class='{'' if used else 'out'}'><td>{name}</td><td class='num'>{thousands(c['params'])}</td>"
            f"<td class='num'>{hr(c['mb'], 2 if c['mb'] < 10 else 0)}</td><td>{c['gpu']}</td>"
            f"<td class='num'>{sec(c['cpu_1000'])}</td><td class='num'>{hr(c['f1'], 2)}</td>"
            f"<td>{'da' if used else 'ne'}</td><td class='num'>{sec(run_times.get(key))}</td></tr>")
    lr, crf, bert, pub = cost["m2"], cost["m3"], cost["m4"], cost["m5"]
    crf_wins = crf["f1"] > lr["f1"] and crf["mb"] < lr["mb"] and crf["cpu_1000"] < lr["cpu_1000"]
    why_lr = (f"<b>Logistička regresija (model 2)</b> koristi ista svojstva riječi kao CRF. CRF ima "
              f"mikro-F1 {hr(crf['f1'])} prema {hr(lr['f1'])}, na disku zauzima {hr(crf['mb'])} prema "
              f"{hr(lr['mb'])} MB i za 1000 rečenica treba {sec(crf['cpu_1000'])} prema {sec(lr['cpu_1000'])} s.")
    why_lr += (" Točniji je, manji i brži, pa logistička regresija ne bi pokazala ništa što CRF ne pokazuje."
               if crf_wins else " Logistička regresija u tablici ne bi dodala novu vrstu modela.")
    same_size = bert["params"] == pub["params"]
    why_bert = (f"<b>Opći BERT (model 4)</b> ima {'jednako parametara kao' if same_size else 'sličan broj parametara kao'} "
                f"PubMedBERT ({thousands(bert['params'])}) i zauzima {hr(bert['mb'], 0)} MB, a ima manji mikro-F1 "
                f"({hr(bert['f1'])} prema {hr(pub['f1'])}). U demonstraciji bi tražio još jedno preuzimanje od "
                f"{hr(bert['mb'], 0)} MB i još jedno učitavanje velikog modela (koliko traje učitavanje, vidi "
                f"tablicu koraka niže), a ne bi pokazao ništa što PubMedBERT ne pokazuje.")
    ratio = pub["cpu_1000"] / crf["cpu_1000"]
    seen_by = {k: sum(r[k] and not r["seen"] for r in rows) for k in DEMO_MODELS}
    load_m5 = next(s["seconds"] for s in STEPS if s["name"].startswith("učitavanje PubMedBERT"))
    load_text = (f"njegovo učitavanje ovdje traje {sec(load_m5)} s, dulje od same obrade"
                 if load_m5 > run_times["m5"] else f"njegovo učitavanje ovdje traje {sec(load_m5)} s")
    cost_text = (f"Za 1000 rečenica PubMedBERT je u Colabu trebao {sec(pub['cpu_1000'])} s, a CRF "
                 f"{sec(crf['cpu_1000'])} s, dakle oko {hr(ratio, 0)} puta više. Na ovom računalu ovaj je sažetak "
                 f"PubMedBERT obradio za {sec(run_times['m5'])} s, a CRF za {sec(run_times['m3'])} s. Za tu cijenu "
                 f"PubMedBERT je u ovom sažetku našao {seen_by['m5']} naziva koji nisu viđeni u učenju, a CRF "
                 f"{seen_by['m3']}; na testu je točniji za {hr(pub['f1'] - crf['f1'], 1)} boda mikro-F1. CRF ne "
                 f"treba grafički procesor ni za učenje ni za obradu. PubMedBERT ga treba samo za učenje, ali "
                 f"zauzima {hr(pub['mb'], 0)} MB na disku, a {load_text}.")

    n_check, same = check
    check_rows = "".join(f"<tr><td>{DEMO_MODELS[k]}</td><td class='num'>{same[k]} od {n_check}</td></tr>"
                         for k in DEMO_MODELS)

    step_rows = "\n".join(
        f"<tr><td>{s['name']}</td><td class='num'>{sec(s['seconds'])}</td>"
        f"<td class='num'>{sec(s['expected'])}</td><td>{html.escape(s['basis'])}</td></tr>" for s in STEPS)
    imports = sum(s["seconds"] for s in STEPS if s["name"].startswith(("pokretanje", "uvoz")))
    history_rows = "\n".join(
        f"<tr><td>{h['time']}</td><td class='num'>{sec(h['total'])}</td><td class='num'>{sec(h['imports'])}</td>"
        f"<td class='num'>{sec(h['load_m5'])}</td></tr>" for h in history[-5:])
    info_rows = "\n".join(f"<tr><td>{k}</td><td>{html.escape(v)}</td></tr>" for k, v in info.items())
    meta_html = "".join(f"<div>{html.escape(line)}</div>" for line in meta)

    return f"""<!doctype html>
<html lang="hr"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Kemikalije i bolesti u sažetku</title><style>{STYLE}</style></head>
<body>
<h1>Kemikalije i bolesti u sažetku</h1>
<p>Tri modela iz projekta označavaju nazive kemikalija i bolesti u sažetku koji nije dio skupa BC5CDR:
<b>rječnik</b> (model 1, samo pamti nazive iz učenja), <b>CRF</b> (model 3, najbolji model bez grafičkog
procesora) i <b>PubMedBERT</b> (model 5, najbolji model). Pitanje je isto kao u projektu: koliko naziva
model nalazi samo zato što ih je vidio u učenju, a koliko ih prepoznaje bez toga.</p>
<div class="meta">{meta_html}</div>

<h2>1. Sažetak rezultata</h2>
<table><tr><th>model</th><th>različitih naziva</th><th>od toga neviđenih u učenju</th>
<th>označenih mjesta u tekstu</th><th>vrijeme obrade sažetka na ovom računalu (s)</th></tr>
{''.join(summary)}</table>
<p class="note">Sažetak ima {n_sentences} rečenica. „Neviđen u učenju” znači da isti naziv nije bio označen u train
dijelu skupa BC5CDR (pravilo je opisano uz tablicu naziva).</p>

<h2>2. Označeni tekst</h2>
<p class="meta">Oznake: <mark class="Chemical">kemikalija</mark> (puna crta) i <mark class="Disease">bolest</mark>
(isprekidana crta). Prikazana su dva krajnja modela; CRF je u tablici naziva, a njegov tekst je ispod, sklopljen.</p>
<h3>Model 1: rječnik</h3>
<div class="text">{highlighted(text, found["m1"])}</div>
<h3>Model 5: PubMedBERT</h3>
<div class="text">{highlighted(text, found["m5"])}</div>
<details><summary>Model 3: CRF (otvori)</summary><div class="text">{highlighted(text, found["m3"])}</div></details>

<h2>3. Nazivi</h2>
<p>Svaki redak je jedan naziv koji je našao barem jedan model. Stupci „našao …” kažu je li ga taj model
označio u ovom sažetku. Stupac „viđen u učenju” je nešto drugo: kaže je li isti naziv bio označen u train
dijelu BC5CDR-a, dakle je li ga model mogao zapamtiti. Ti se stupci ne moraju poklapati, i upravo su retci
u kojima se ne poklapaju zanimljivi: naziv koji model nađe, a nije ga vidio u učenju, pokazuje
generalizaciju. Rječnik može naći samo viđene nazive, pa kod njega „da” uvijek ide uz „viđen: da”, ali i
pogrešno, kad se zapamćeni naziv slučajno poklopi s običnom riječi ili kraticom.</p>
<table><tr><th>naziv</th><th>vrsta</th><th>našao rječnik</th><th>našao CRF</th><th>našao PubMedBERT</th>
<th>viđen u učenju</th></tr>
{names_table}
</table>
<p class="note">Naziv se uspoređuje malim slovima, bez interpunkcije i razmaka. Za novi tekst može se utvrditi
samo je li naziv viđen, a ne i pojam: novi tekst nema MeSH identifikatore, pa se novi naziv poznatog pojma ne
može razlikovati od pojma neviđenog u učenju.</p>

<h2>4. Cijena modela</h2>
<p>Svih pet modela iz tablice cijene bilježnice (results/tables/cost.csv). Vrijeme za 1000 rečenica izmjereno
je u Colabu ({html.escape(colab_cpu)}); zadnji stupac je vrijeme obrade ovog sažetka na ovom računalu.</p>
<table><tr><th>model</th><th>parametara</th><th>na disku (MB)</th><th>GPU potreban</th>
<th>1000 rečenica, CPU u Colabu (s)</th><th>mikro-F1 na testu</th><th>u demonstraciji</th>
<th>ovaj sažetak, ovo računalo (s)</th></tr>
{''.join(cost_rows)}</table>
<p>{cost_text}</p>
<p><b>Zašto modeli 2 i 4 nisu u demonstraciji.</b> {why_lr} {why_bert}</p>

<h2>5. Provjera obrade</h2>
<p>Prije označavanja sažetka demonstracija je obradila <b>{n_check} rečenica iz testnog dijela BC5CDR-a</b>
(results/predictions/bc5cdr_test_first100.csv), a ne ovaj sažetak. Za te rečenice bilježnica ima spremljena
predviđanja, pa se može provjeriti daje li demonstracija potpuno iste oznake: isti model, ista podjela na
podriječi i isto pravilo prve podriječi. Rečenica se broji kao ista samo ako je svaka oznaka u njoj ista.</p>
<table><tr><th>model</th><th>rečenica s istim oznakama kao u bilježnici</th></tr>{check_rows}</table>
<p class="note">Kod PubMedBERT-a pojedina razlika može nastati od zaokruživanja na drugom procesoru: u Colabu se
CPU s GPU predviđanjima slagao u gotovo svim rečenicama (bilježnica, ćelija 45). Više razlika značilo bi
drukčiju obradu.</p>

<h2>6. Vrijeme i računalo</h2>
<p>Ukupno od pokretanja do zapisa ovog HTML-a: <b>{sec(total)} s</b>, uz cilj od {TARGET_SECONDS} s. Od toga je
pokretanje Pythona i uvoz biblioteka {sec(imports)} s.</p>
<table><tr><th>korak</th><th>izmjereno (s)</th><th>očekivano (s)</th><th>osnova očekivanja</th></tr>
{step_rows}
<tr class="total"><td>ukupno</td><td class="num">{sec(total)}</td><td class="num">{TARGET_SECONDS}</td>
<td>cilj iz specifikacije projekta za demonstraciju uživo, a ne procjena iz sklopovlja</td></tr></table>
<p><b>Odakle očekivanja.</b> Cilj od {TARGET_SECONDS} s zadan je u specifikaciji projekta kao cilj za
demonstraciju uživo; nije izveden iz mjerenja. Izračunati se mogu samo očekivanja za korake označavanja i
provjere: vrijeme za 1000 rečenica izmjereno u Colabu (tablica cijene) preračunato je na broj rečenica ovdje.
To je samo orijentacija, jer je ovdje drugi procesor, a mala grupa rečenica ima relativno više fiksnog troška.
Za pokretanje Pythona, uvoz biblioteka i učitavanje modela s diska u projektu nema referentnog mjerenja: ti
koraci ovise o disku, o antivirusnom programu, koji pregledava svaku datoteku koju Python učita, i o tome je li
ovo prvo pokretanje nakon paljenja računala ili nakon instalacije paketa (tada se datoteke čitaju s diska, a ne
iz predmemorije sustava, a antivirusni program nove datoteke pregledava prvi put). Ako je drugo pokretanje
zaredom znatno brže od prvog, razlika je upravo u tome; mjerodavna su ponovljena pokretanja.</p>
<p><b>Zašto su uvoz i učitavanje spori.</b> Biblioteka transformers pri uvozu provjerava koji su paketi
instalirani i pritom pročita popis datoteka svakog instaliranog paketa (funkcija
importlib.metadata.packages_distributions). Uvoz zato traje to dulje što je u Pythonu više paketa, a paket
instaliran dvaput, u sustavnoj i u korisničkoj mapi, čita se dvaput; torch ima najdulji popis. Broj paketa i
dvostruke instalacije su u tablici računala niže. Zasebno virtualno okruženje (python -m venv) s paketima iz
requirements.txt ima samo potrebne pakete, svaki jednom. Uvoz sklearn-crfsuite, potreban za CRF, uvozi i
scikit-learn, i to je cijena dodavanja CRF-a u demonstraciju. Učitavanje PubMedBERT-a čita velik model s
diska u radnu memoriju; ako je slobodne memorije malo, sustav mora dio memorije drugih programa prebaciti na
disk, pa učitavanje traje dulje.</p>
<p><b>Ranija pokretanja na ovom računalu</b> (do pet zadnjih):</p>
<table><tr><th>vrijeme pokretanja</th><th>ukupno (s)</th><th>Python i uvoz biblioteka (s)</th>
<th>učitavanje PubMedBERT-a (s)</th></tr>
{history_rows}</table>
<p><b>Računalo.</b></p>
<table>{info_rows}</table>
<p class="note">Niti koje koristi torch određuju koliko jezgri radi na PubMedBERT-u. Na bateriji ili uz
štednju baterije procesor često radi na nižem taktu, pa su svi koraci sporiji.</p>
</body></html>
"""


def main():
    if not (ARGS.model_dir / "config.json").exists():
        sys.exit(f"Model 5 nije u {ARGS.model_dir}. Prvi put pokreni s --download (treba internet).")
    torch.set_grad_enabled(False)
    m1 = joblib.load(MODELS_DIR / "m1_dictionary.joblib")
    m3 = joblib.load(MODELS_DIR / "m3_crf.joblib")
    train_names = {k: set(v) for k, v in json.loads(
        (MODELS_DIR / "train_names.json").read_text(encoding="utf-8")).items() if k in TYPE_NAMES}
    cost, colab_cpu = read_cost()
    record("učitavanje rječnika, CRF-a, popisa naziva i tablice cijene (mapa models/ i results/)")
    weights = ARGS.model_dir / "model.safetensors"
    size_mb = weights.stat().st_size / 1e6 if weights.exists() else 0
    tokenizer = AutoTokenizer.from_pretrained(ARGS.model_dir)
    m5 = AutoModelForTokenClassification.from_pretrained(ARGS.model_dir).eval()
    record(f"učitavanje PubMedBERT-a s diska ({hr(size_mb, 0)} MB)")
    load_m5 = STEPS[-1]["seconds"]
    STEPS[-1]["basis"] = f"{NO_REFERENCE}; brzina čitanja ovdje {hr(size_mb / load_m5, 0)} MB/s"

    def expected(keys, n):
        return sum(cost[k]["cpu_1000"] for k in keys) * n / 1000

    def basis(keys, n):
        parts = ", ".join(f"{DEMO_MODELS[k]} {sec(cost[k]['cpu_1000'])} s" for k in keys)
        return f"Colab ({colab_cpu}), 1000 rečenica: {parts}; preračunato na {n} rečenica"

    check = consistency_check(m1, m3, m5, tokenizer)
    record(f"provjera na {check[0]} test rečenica BC5CDR-a (tri modela)",
           expected(DEMO_MODELS, check[0]), basis(DEMO_MODELS, check[0]))

    raw = ARGS.input.read_text(encoding="utf-8").splitlines()
    meta = [line.lstrip("# ").strip() for line in raw if line.startswith("#")]
    text = " ".join(line.strip() for line in raw if line.strip() and not line.startswith("#"))
    sentences = tokenize(text)
    words = [[t for t, _, _ in s] for s in sentences]
    record("čitanje sažetka i podjela na rečenice i riječi")

    labels, run_times = {}, {}
    taggers = {"m1": lambda: [dictionary_tag(w, m1) for w in words], "m3": lambda: crf_tag(words, m3),
               "m5": lambda: predict_transformer(m5, tokenizer, words)}
    for key, tag in taggers.items():
        labels[key] = tag()
        record(f"označavanje sažetka: {DEMO_MODELS[key]}", expected([key], len(words)), basis([key], len(words)))
        run_times[key] = STEPS[-1]["seconds"]

    found = {}
    for key, per_sentence in labels.items():
        found[key] = []
        for sent, sent_labels in zip(sentences, per_sentence):
            for a, b, kind in spans(repair_orphan_i(sent_labels)[0]):
                found[key].append((sent[a][1], sent[b - 1][2], kind))  # u znakovima izvornog teksta
    rows = name_rows(text, found, train_names)
    packages = package_info()
    info = machine_info(ARGS.model_dir, packages)
    record("izdvajanje naziva i čitanje konfiguracije računala")

    total = sum(s["seconds"] for s in STEPS)
    history_file = ARGS.output.parent / "timings.jsonl"
    ARGS.output.parent.mkdir(parents=True, exist_ok=True)
    imports = sum(s["seconds"] for s in STEPS if s["name"].startswith(("pokretanje", "uvoz")))
    with open(history_file, "a", encoding="utf-8") as f:
        f.write(json.dumps({"time": datetime.now().strftime("%d. %m. %Y. %H:%M:%S"), "total": total,
                            "imports": imports, "load_m5": load_m5}) + "\n")
    history = [json.loads(line) for line in history_file.read_text(encoding="utf-8").splitlines() if line]
    ARGS.output.write_text(render(text, meta, found, rows, train_names, check, cost, colab_cpu, run_times,
                                  info, total, history, len(sentences)), encoding="utf-8")

    print(f"\nProvjera na {check[0]} test rečenica BC5CDR-a (ne na sažetku), rečenica s istim oznakama kao u "
          "bilježnici: " + ", ".join(f"{DEMO_MODELS[k]} {v}/{check[0]}" for k, v in check[1].items()))
    if any(v < check[0] for v in check[1].values()):
        print("UPOZORENJE: oznake se ne poklapaju s bilježnicom u svim rečenicama (vidi HTML, odjeljak 5).")
    print(f"Sažetak: {len(sentences)} rečenica; različitih naziva: "
          + ", ".join(f"{DEMO_MODELS[k]} {sum(r[k] for r in rows)}" for k in DEMO_MODELS))
    print("\nVrijeme po koracima (s):")
    for s in STEPS:
        exp = "" if s["expected"] is None else f"   (očekivano {sec(s['expected'])})"
        print(f"  {sec(s['seconds']):>7}  {s['name']}{exp}")
    print(f"  {sec(total):>7}  UKUPNO (cilj {TARGET_SECONDS} s)")
    print("\nRačunalo:")
    for k, v in info.items():
        print(f"  {k}: {v}")
    if packages[1]:
        print(f"\nNAPOMENA: {len(packages[1])} paketa instalirano je dvaput, što produljuje uvoz biblioteke "
              "transformers (vidi HTML, odjeljak 6). Zasebno virtualno okruženje s requirements.txt to izbjegava.")
    print(f"\nZapisano: {ARGS.output}")
    if not ARGS.no_browser:
        webbrowser.open(ARGS.output.resolve().as_uri())


if __name__ == "__main__":
    main()
