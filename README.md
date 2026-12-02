# Apprentissage actif et transfert : reproduire et prolonger Onita (2023)

Projet de Méthodologie de la recherche — Master 2 Informatique et Big Data, Université Paris 8 (2026-2027).
Bademba SANGARE, Yohann BOGAERT.

Article de référence : D. Onita, *Active Learning Based on Transfer Learning Techniques for Text Classification*,
IEEE Access, 2023.

## Organisation

| Dossier / fichier | Contenu |
|---|---|
| `etat_art_AT_Learning_bogaert_sangare_m2ibd-2.pdf` | Notre rapport : problématique et état de l'art |
| `clean/` | Scripts propres pour reproduire les expériences (voir `clean/README.md`) |
| `tests/` | Explorations et notes (`tests/NOTES.md`) |
| `presentation/` | Diapositives de la séance de suivi, texte oral, fiche de révision |

## Reproduire les résultats

```bash
cd clean
pip install -r requirements.txt
python src/01_telecharger_donnees.py      # télécharge SMS Spam, IMDB, Amazon dans clean/data/
python src/02_comparer_classifieurs.py    # tableau des classifieurs
python src/03_apprentissage_actif.py      # courbes hasard contre incertitude
```

## Avancement

- [x] État de l'art
- [x] Étape 1 : reproduction (classifieurs, hasard contre incertitude)
- [ ] Étape 2 : critère AT et transfert entre domaines (IMDB ↔ Amazon)
- [ ] Étape 3 : Sentence-BERT
