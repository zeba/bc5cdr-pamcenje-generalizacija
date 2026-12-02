# Što model zna o nazivu koji nikad nije vidio? Pamćenje i generalizacija u prepoznavanju kemikalija i bolesti u biomedicinskim sažecima

Završni projekt edukacije iz strojnog učenja, AI centar Lipik.

## 1. Problem i istraživačko pitanje

Prepoznavanje imenovanih entiteta (NER) u ovom projektu znači da model u sažetku znanstvenog rada
označi nazive kemikalija i bolesti. Projekt ne traži najbolji model, već pita odakle dolazi
uspješnost: iz **pamćenja** naziva viđenih u učenju, iz prepoznavanja **novih naziva za poznate
pojmove** ili iz prepoznavanja **pojmova bez ijednog označenog primjera** u učenju. Podjela na tri
skupine preuzeta je iz rada Kim i Kang (2022), a ovdje se primjenjuje na "ljestvicu" od pet modela.

**Nalaz u tri rečenice.** PubMedBERT na testu postiže mikro-F1 90,0,
a rječnik, koji samo pamti, 67,9. Od prednosti PubMedBERT-a nad
logističkom regresijom u odzivu (15,4 boda) 78 % dolazi iz spomena koje
model nije mogao zapamtiti (skupine 2 i 3). I samo domensko pretreniranje (opći BERT → PubMedBERT)
dodaje 4,6 boda odziva, od čega 74 % u skupinama 2 i 3.

## 2. Podaci

Koriste se samo javni skupovi. **Nema vlastitih ni sintetičkih podataka.** Podaci nisu u
repozitoriju: bilježnica ih preuzima iz izvora, sa zaključanog commita.

| Skup | Uloga | Izvor |
|---|---|---|
| [tner/bc5cdr](https://huggingface.co/datasets/tner/bc5cdr) | rečenice s oznakama BIO, ulaz u modele | Li i sur. (2016), [doi:10.1093/database/baw068](https://doi.org/10.1093/database/baw068) |
| [bigbio/bc5cdr](https://huggingface.co/datasets/bigbio/bc5cdr) | isti sažeci s MeSH identifikatorima, samo za razvrstavanje u skupine | isti rad |
| [ncbi/ncbi_disease](https://huggingface.co/datasets/ncbi/ncbi_disease) | test dio, samo za provjeru na drugom skupu | Doğan i sur. (2014), [doi:10.1016/j.jbi.2013.12.006](https://doi.org/10.1016/j.jbi.2013.12.006) |

BC5CDR čine sažeci iz PubMeda o bolestima koje izazivaju kemikalije:

| dio | sažetaka | rečenica | spomena kemikalija | spomena bolesti |
|---|---|---|---|---|
| train | 500 | 5 228 | 5 203 | 4 182 |
| validation | 500 | 5 330 | 5 347 | 4 244 |
| test | 500 | 5 865 | 5 385 | 4 424 |

**Struktura.** Svaka riječ ima jednu od pet oznaka u shemi IOB2: `B-Chemical` i `B-Disease`
počinju naziv, `I-Chemical` i `I-Disease` ga nastavljaju, a `O` je riječ izvan naziva. Verzija
po dokumentima uz svaki spomen ima MeSH identifikator pojma, iz kojeg se određuje skupina.
NCBI-disease test ima 940 rečenica i označava samo bolesti.

**Preuzimanje.** Biblioteka `datasets` od verzije 4 ne izvršava stare skripte za učitavanje, pa
bilježnica čita izvorne datoteke istih repozitorija (`load_dataset("json")`, `load_dataset("parquet")`
i `hf_hub_download`) i provjerava ih s očekivanim veličinama i neovisnom drugom verzijom (odjeljak 1).

## 3. Pristup

**Ljestvica pet modela.** Svaki sljedeći model dodaje točno jednu sposobnost, pa razlika dvaju
susjednih modela mjeri vrijednost te sposobnosti.

| | Model | Dodaje |
|---|---|---|
| 1 | rječnik (najdulje poklapanje) | — (čisto pamćenje) |
| 2 | logistička regresija po riječima | oblik riječi i uski kontekst |
| 3 | CRF | modeliranje niza oznaka |
| 4 | opći BERT (`bert-base-uncased`) | kontekst cijele rečenice, opće pretreniranje |
| 5 | PubMedBERT (`BiomedBERT-base-uncased-abstract`) | domensko pretreniranje |

**Tri skupine spomena** (Kim i Kang 2022), za svaki referentni spomen na testu:
**1 zapamćeno** (isti naziv iste vrste postoji u train dijelu), **2 novi naziv poznatog pojma**
(naziv je nov, MeSH ID je viđen), **3 pojam neviđen u učenju** (ni naziv ni ID nisu viđeni).

| vrsta | skupina | test n | test % | Kim i Kang % |
|---|---|---|---|---|
| Chemical | zapamćeno | 3 301 | 61.3 | 64.0 |
| Chemical | novi naziv poznatog pojma | 503 | 9.3 | 9.0 |
| Chemical | pojam neviđen u učenju | 1 581 | 29.4 | 27.0 |
| Disease | zapamćeno | 2 822 | 63.8 | 62.0 |
| Disease | novi naziv poznatog pojma | 907 | 20.5 | 23.0 |
| Disease | pojam neviđen u učenju | 695 | 15.7 | 15.0 |

**Rastav razlike.** Ukupni odziv je prosjek odziva po skupinama, ponderiran njihovim udjelima,
pa se razlika odziva dvaju modela točno rastavlja na doprinose triju skupina:
doprinos skupine = udio skupine × promjena odziva u skupini. Intervali pouzdanosti dobiveni su
uparenim bootstrapom (1000 uzoraka test rečenica, isti indeksi za oba modela).

**Mjerenje je strogo** (`seqeval`, `mode="strict"`, IOB2): naziv je pogođen samo ako su obje
granice i vrsta točne. Dio objavljenih brojki koristi blago poklapanje i s ovima nije usporediv.
Prije mjerenja osamljena oznaka `I-X` pretvara se u `B-X`, istom funkcijom za sve modele.

## 4. Rezultati

![Doprinos skupina svakom koraku ljestvice](results/figures/main_decomposition.png)

**P, R i F1 na testu** (modeli 4 i 5: srednja vrijednost triju sjemena):

| model | Chemical F1 | Disease F1 | mikro P | mikro R | mikro F1 | F1 mikro raspon (sjemena) |
|---|---|---|---|---|---|---|
| 1 rječnik | 66.72 | 69.27 | 75.37 | 61.72 | 67.87 | — |
| 2 logistička regresija | 85.47 | 71.00 | 81.04 | 76.57 | 78.74 | — |
| 3 CRF | 86.44 | 76.27 | 86.23 | 77.78 | 81.79 | — |
| 4 opći BERT | 90.57 | 80.87 | 84.76 | 87.63 | 86.17 | 86.11–86.24 |
| 5 PubMedBERT | 93.75 | 85.54 | 88.12 | 92.01 | 90.02 | 89.92–90.14 |

**Odziv po skupinama na testu** (%, modeli 4 i 5: medijansko sjeme):

| vrsta | skupina | n | udio % | 1 rječnik | 2 logistička regresija | 3 CRF | 4 opći BERT | 5 PubMedBERT |
|---|---|---|---|---|---|---|---|---|
| Chemical | zapamćeno | 3 301 | 61.3 | 99.2 | 94.6 | 96.0 | 97.6 | 98.9 |
| Chemical | novi naziv poznatog pojma | 503 | 9.3 | 0.0 | 50.5 | 46.3 | 79.3 | 87.3 |
| Chemical | pojam neviđen u učenju | 1 581 | 29.4 | 0.0 | 62.5 | 61.5 | 84.6 | 88.9 |
| Chemical | ukupno | 5 385 | 100.0 | 60.8 | 81.0 | 81.2 | 92.1 | 94.9 |
| Disease | zapamćeno | 2 822 | 63.8 | 98.5 | 87.3 | 88.5 | 91.5 | 94.1 |
| Disease | novi naziv poznatog pojma | 907 | 20.5 | 0.0 | 40.8 | 46.5 | 63.5 | 79.3 |
| Disease | pojam neviđen u učenju | 695 | 15.7 | 0.0 | 44.9 | 48.3 | 65.6 | 77.3 |
| Disease | ukupno | 4 424 | 100.0 | 62.8 | 71.1 | 73.6 | 81.7 | 88.4 |
| obje vrste | zapamćeno | 6 123 | 62.4 | 98.9 | 91.2 | 92.5 | 94.8 | 96.7 |
| obje vrste | novi naziv poznatog pojma | 1 410 | 14.4 | 0.0 | 44.3 | 46.5 | 69.1 | 82.1 |
| obje vrste | pojam neviđen u učenju | 2 276 | 23.2 | 0.0 | 57.1 | 57.5 | 78.8 | 85.3 |
| obje vrste | ukupno | 9 809 | 100.0 | 61.7 | 76.6 | 77.8 | 87.4 | 92.0 |

**Usporedba s objavljenim vrijednostima** (Kim i Kang 2022):

| model | vrsta | mjera | objavljeno | ovaj projekt (test, strogo) | razlika |
|---|---|---|---|---|---|
| 5 PubMedBERT | Disease | P | 83.10 | 83.07 | -0.03 |
| 5 PubMedBERT | Disease | R | 87.30 | 88.16 | 0.86 |
| 5 PubMedBERT | Disease | F1 | 85.20 | 85.54 | 0.34 |
| 5 PubMedBERT | Chemical | P | 92.10 | 92.38 | 0.28 |
| 5 PubMedBERT | Chemical | R | 94.20 | 95.17 | 0.97 |
| 5 PubMedBERT | Chemical | F1 | 93.10 | 93.75 | 0.65 |
| 1 rječnik | Disease | F1 | 68.00 | 69.27 | 1.27 |
| 1 rječnik | Chemical | F1 | 65.00 | 66.72 | 1.72 |

**Ishod hipoteza** (kriteriji su zapisani prije mjerenja, u odjeljku 2 bilježnice):

| hipoteza | ishod | broj |
|---|---|---|
| H1 | potvrđena | rječnik Chemical: 99.2 / 0.0 / 0.0; rječnik Disease: 98.5 / 0.0 / 0.0; PubMedBERT F1 Disease +0.3 od reference; PubMedBERT F1 Chemical +0.7 od reference |
| H2 | potvrđena | Chemical, novi naziv poznatog pojma: LR 50.5, PubMedBERT − LR +36.8 [31.6, 41.4]; Chemical, pojam neviđen u učenju: LR 62.5, PubMedBERT − LR +26.4 [23.6, 29.0]; Disease, novi naziv poznatog pojma: LR 40.8, PubMedBERT − LR +38.5 [34.8, 42.5]; Disease, pojam neviđen u učenju: LR 44.9, PubMedBERT − LR +32.4 [27.4, 36.7] |
| H3 | nije potvrđena | mikro-F1 CRF − LR +3.05; smanjenje pogrešaka: pogrešna granica +96, pogrešna vrsta +9, propušten +13, izmišljen +291; promjena odziva po skupinama: zapamćeno +1.3 [0.7, 2.0], novi naziv poznatog pojma +2.2 [0.2, 4.1], pojam neviđen u učenju +0.4 [-0.9, 1.7] |
| H4 | potvrđena | ukupno +4.56, skupine 2+3 +3.39; promjena odziva unutar skupina: zapamćeno +1.9, novi naziv poznatog pojma +13.0, pojam neviđen u učenju +6.5 |
| H5 | potvrđena | ukupno +15.39, skupine 2+3 +11.99 (78 % razlike) |

**Provjera na drugom skupu, NCBI-disease** (bolesti, bez dodatnog učenja). Dio pada dolazi od
različitih pravila označavanja i podjele na riječi dvaju skupova (odjeljak 11 bilježnice):

| model | BC5CDR F1 | NCBI F1 | razlika F1 (NCBI − BC5CDR) |
|---|---|---|---|
| 1 rječnik | 69.27 | 18.17 | -51.10 |
| 2 logistička regresija | 71.00 | 35.29 | -35.71 |
| 3 CRF | 76.27 | 40.26 | -36.01 |
| 4 opći BERT | 80.87 | 55.92 | -24.95 |
| 5 PubMedBERT | 85.54 | 69.30 | -16.24 |

**Cijena** (vremena su red veličine i vrijede samo za omjere među modelima, jer tablica ima
unutarnju, a ne vanjsku valjanost):

| model | parametara | na disku (MB) | GPU potreban | 1000 rečenica, CPU (s) | mikro F1 (test) |
|---|---|---|---|---|---|
| 1 rječnik | 0 | 0.02 | ne | 0.04 | 67.87 |
| 2 logistička regresija | 569 860 | 4.85 | ne | 0.74 | 78.74 |
| 3 CRF | 54 311 | 1.14 | ne | 0.42 | 81.79 |
| 4 opći BERT | 108 895 493 | 436.00 | za učenje da, za obradu ne | 31.00 | 86.17 |
| 5 PubMedBERT | 108 895 493 | 436.00 | za učenje da, za obradu ne | 24.00 | 90.02 |

**Uređaj i postavke.** Modeli 4 i 5 učeni su na uređaju „Tesla T4”, a modeli 1–3 na uređaju
„CPU, Intel(R) Xeon(R) CPU @ 2.20GHz, 2 logičkih jezgri”, u Pythonu 3.13.18. Modeli 4 i 5: 4 epohe, stopa učenja
5e-05, veličina grupe 16, max_length
512, mješovita preciznost fp16 pri učenju i fp32 pri predviđanju; tri sjemena
(13, 42, 87). Sve tablice su u [results/tables](results/tables), a popis s
opisima u [results/tables/README.md](results/tables/README.md).

## 5. Ograničenja i moguća poboljšanja

- **Primjena.** Naučeni PubMedBERT nije gotov alat: radi na jednoj rečenici, nalazi samo kemikalije
  i bolesti i ne povezuje ih s MeSH pojmovima. Za to postoje održavani alati, scispaCy (Neumann i sur.,
  BioNLP 2019) i Stanza (Qi i sur., ACL 2020; Zhang i sur., JAMIA 2021). Njihovi objavljeni rezultati
  na BC5CDR-u nisu izravno usporedivi s ovim strogim mjerenjem. Prenosiva je metoda: razvrstavanje
  spomena u tri skupine i rastav razlike primjenjivi su na svaki skup u kojem su spomeni povezani s
  pojmovima, pa i na interne podatke tvrtke. Pokazuju isplati li se jači model, dodatno označavanje
  ili popis sinonima.
- **Jedna rečenica kao ulaz.** Kratice definirane u drugoj rečenici sažetka model često promaši ili
  krivo svrsta. Obrada cijelog sažetka to bi popravila.
- **Strogo poklapanje** pogreške granice (npr. pridjev „acute” uz naziv) broji kao promašaj. Uz
  strogo bi trebalo prijaviti i blago poklapanje.
- **Skupine.** Nazivi se uspoređuju malim slovima i bez interpunkcije i razmaka. Udjeli skupina
  na validation dijelu bliži su objavljenima nego na testu, pa je analiza Kim i Kang vjerojatno
  rađena na razvojnom dijelu skupa.
- **Intervali** se dobivaju uzorkovanjem rečenica, a rečenice istog sažetka nisu neovisne, pa su
  intervali nešto uži nego kod uzorkovanja cijelih sažetaka.
- **Drugi skup.** Usporedba s NCBI-disease miješa generalizaciju i razlike u pravilima. Spajanje
  crtica prije označavanja i usklađivanje pravila vjerojatno bi smanjili pad (nije provjereno).
- **Tri sjemena** daju samo grubu sliku varijabilnosti modela 4 i 5.

## 6. Pokretanje

**Bilježnica** (`notebooks/bc5cdr_projekt.ipynb`, Google Colab): sve osim GPU bloka radi na CPU
runtimeu. Redoslijed: CPU (podaci, modeli 1–3) → jedna GPU sesija (modeli 4 i 5, odjeljak 7) →
CPU (analize, objava, mapa `repo/`). Svaki skupi korak sprema se na Google Drive, pa se bilježnica
nakon prekida pokreće od vrha bez ponovnog učenja.

**Demonstracija** (lokalno, CPU, bez interneta nakon prvog preuzimanja):

```
python -m venv .venv                                       # zasebno okruženje samo za ovaj projekt
.venv/Scripts/python -m pip install -r requirements.txt    # Windows; na Linuxu i macOS-u .venv/bin/python
.venv/Scripts/python demo/demo.py --download               # prvi put: preuzima model 5 s Huba
.venv/Scripts/python demo/demo.py                          # zatim bez interneta
```

Zasebno okruženje drži pakete projekta odvojeno od ostatka računala. Bez njega pip pakete može instalirati
u korisničku mapu, uz već instalirane sustavne, pa neki paketi postoje dvaput, a druge Python skripte na
računalu dobivaju verzije ovog projekta.

Demonstracija označi sažetak iz `demo/primjer_sazetka.txt` rječnikom, CRF-om i PubMedBERT-om i otvori HTML
sa sažetkom rezultata, označenim tekstom, tablicom naziva, cijenom modela, vremenom svakog koraka i
konfiguracijom računala. Prije toga na 20 test rečenica BC5CDR-a provjerava da daje iste oznake kao
spremljena predviđanja iz bilježnice.

## 7. Struktura repozitorija i modeli

```
README.md, requirements.txt, .gitignore
notebooks/bc5cdr_projekt.ipynb   bilježnica s izvršenim ćelijama
notebooks/strip_widgets.py       uklanja metadata.widgets prije commita
demo/demo.py, demo/primjer_sazetka.txt
models/                          modeli 1-3, train_names.json, hub_models.json
results/tables/                  sve tablice rezultata (CSV)
results/figures/                 svi grafovi (PNG, dpi 150)
results/predictions/             uzorak predviđanja (prvih 100 test rečenica)
results/demo/                    slike zaslona i snimka demonstracije
prezentacija/                    prezentacija (PDF)
```

Modeli 4 i 5 (medijansko sjeme) su na Hugging Face Hubu:

- 4 opći BERT: [Z-Bach/bc5cdr-ner-bert-base-uncased](https://huggingface.co/Z-Bach/bc5cdr-ner-bert-base-uncased) (revizija `522de77`, sjeme 13)
- 5 PubMedBERT: [Z-Bach/bc5cdr-ner-pubmedbert](https://huggingface.co/Z-Bach/bc5cdr-ner-pubmedbert) (revizija `60ec428`, sjeme 87)

## Literatura

- Kim, H. i Kang, J. (2022). How Do Your Biomedical Named Entity Recognition Models Generalize to Novel Entities? *IEEE Access*, 10.
- Li, J. i sur. (2016). BioCreative V CDR task corpus. *Database*, baw068.
- Doğan, R. I., Leaman, R. i Lu, Z. (2014). NCBI disease corpus. *Journal of Biomedical Informatics*, 47.
- Gu, Y. i sur. (2021). Domain-Specific Language Model Pretraining for Biomedical Natural Language Processing. *ACM Transactions on Computing for Healthcare*, 3(1).
- Devlin, J. i sur. (2019). BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding. *NAACL*.
