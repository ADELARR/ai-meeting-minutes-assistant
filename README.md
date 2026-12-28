# Assistant intelligent de comptes rendus de réunions

Projet NLP individuel — **EMSI (5e année)**.  
Objectif : transformer une transcription de réunion (`.txt` au format `Intervenant: phrase`) en un **compte rendu structuré en Markdown** (`outputs/compte_rendu.md`) contenant : résumé, participants, décisions, actions (`tache`, `responsable`, `echeance` ou `null`) et questions ouvertes.

> Tout fonctionne **100 % en local** avec Ollama (aucune API payante, aucune clé API, aucun appel cloud).

---

## Architecture

```mermaid
flowchart TD
    A["Transcription brute (.txt)\nFormat : Intervenant: phrase"] --> B["Nettoyage du texte\n(nettoyer_transcription)"]
    B --> C{"Chunking activé ?"}
    C -- "Oui" --> D["Découpage (Chunking)\nRecursiveCharacterTextSplitter"]
    D --> E["Map : Résumé par morceau\n(préserve décisions, actions, qui, quand)"]
    E --> F["Reduce : Fusion en un résumé unique"]
    C -- "Non" --> G["Texte nettoyé complet"]
    F --> H["Extraction structurée\nOllama + with_structured_output (Pydantic)"]
    G --> H
    H --> I["Objet CompteRendu validé\n(resume, participants, decisions, actions, questions_ouvertes)"]
    I --> J["Export Markdown\n(outputs/compte_rendu.md)"]
```

---

## Structure du projet

```text
assistant-comptes-rendus/
├── data/
│   ├── reunion_01_sprint.txt          # Courte (14 lignes) — test de base sans chunking
│   ├── reunion_01_sprint_gold.json
│   ├── reunion_02_marketing.txt       # Moyenne (21 lignes) — responsables/échéances absents
│   ├── reunion_02_marketing_gold.json
│   ├── reunion_03_budget.txt          # Moyenne (23 lignes) — propositions rejetées vs décisions
│   ├── reunion_03_budget_gold.json
│   ├── reunion_04_incident.txt        # Longue (32 lignes) — décision modifiée en cours de réunion
│   ├── reunion_04_incident_gold.json
│   ├── reunion_05_pfe.txt             # Longue (40 lignes) — multi-sujets (chunking/map-reduce)
│   └── reunion_05_pfe_gold.json
├── outputs/
│   ├── compte_rendu.md                # Dernier compte rendu exporté en Markdown
│   ├── evaluation_results.json        # Résultats détaillés de l'évaluation
│   └── evaluation_table.md            # Tableau comparatif Markdown des variantes
├── src/
│   ├── __init__.py
│   ├── schemas.py                     # Modèles Pydantic : Action, CompteRendu
│   ├── prompts.py                     # Prompts structurés (v1, v2, MAP, REDUCE) + <transcription>
│   ├── pipeline.py                    # Nettoyage, chunking, map-reduce, extraction, export MD
│   └── evaluate.py                    # Précision, rappel, hallucinations, comparaison des variantes
├── notebook.ipynb                     # Livrable principal (exécutable de haut en bas)
├── requirements.txt                   # Versions exactes des TP du cours
└── README.md
```

---

## Prérequis et installation (Windows PowerShell)

1. **Installer Python 3.11** (ou 3.12) et **Ollama** depuis [ollama.com/download](https://ollama.com/download).
2. **Télécharger le modèle local** :
   ```powershell
   ollama pull qwen2.5:3b
   ```
   *(Optionnel pour la comparaison de modèles, si le PC dispose d'assez de RAM : `ollama pull qwen2.5:7b`.)*
3. **Créer et activer l'environnement virtuel**, puis installer les versions imposées :
   ```powershell
   cd "C:\Users\Amine ADELAR\.gemini\antigravity\scratch\assistant-comptes-rendus"
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   ```

---

## Comment exécuter le projet

### 1. Tester le pipeline complet (chunking + map-reduce + export Markdown)
```powershell
python -m src.pipeline
```
Le résultat est affiché dans le terminal et sauvegardé dans `outputs/compte_rendu.md`.

### 2. Lancer l'évaluation et générer le tableau comparatif
```powershell
python -m src.evaluate
```
Le script évalue les 5 transcriptions annotées et sauvegarde progressivement les résultats après chaque variante dans `outputs/evaluation_results.json` et `outputs/evaluation_table.md`.

Variantes comparées (un seul paramètre varie à la fois) :
- Prompt `v1` vs Prompt `v2`
- Température `0` vs Température `1`
- Sans chunking vs Avec chunking (Map-Reduce)
- `qwen2.5:3b` vs `qwen2.5:7b` *(ignoré proprement si `7b` n'est pas installé)*

### 3. Ouvrir et exécuter le notebook principal
Ouvrir `notebook.ipynb` dans **VS Code** (avec le kernel `.venv`) ou **Jupyter** et exécuter les cellules de haut en bas.  
Chaque cellule de code est précédée d'une courte explication en français.

---

## Méthodologie d'évaluation

- **Normalisation** : minuscules, suppression des accents, de la ponctuation et des mots vides français courants.
- **Appariement** : similarité lexicale de **Jaccard** (seuil `0.30`, appariement glouton 1-à-1) entre prédictions et références (`*_gold.json`).
- **Métriques** :
  - **Précision** et **Rappel** sur les `decisions` et les `actions` (`tache`).
  - **Hallucinations** : nombre de responsables ou d'échéances réellement renseignés alors que la référence vaut `null` ou que la valeur n'apparaît pas dans la transcription.
- **Sécurité d'exécution** : `num_predict=1024` et `timeout=120s` sur les appels Ollama pour éviter tout blocage.

---

## Résultats d'évaluation (5 réunions annotées, `qwen2.5:3b`)

| Variante | Modèle | Prompt | Temp. | Chunking | P Déc. | R Déc. | P Act. | R Act. | Hall. Resp. | Hall. Éch. | Temps (s) | Statut |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Baseline (`v1`) | `qwen2.5:3b` | `v1` | `0.0` | Non | 0.33 | 0.57 | 0.68 | 0.69 | 4 | 3 | 242.5 | OK |
| **Prompt `v2`** | `qwen2.5:3b` | `v2` | `0.0` | Non | **0.59** | **0.70** | **0.74** | 0.64 | **0** | **0** | 249.2 | OK |
| Température `1` | `qwen2.5:3b` | `v2` | `1.0` | Non | 0.32 | 0.45 | 0.59 | 0.64 | 1 | 1 | 295.4 | OK |
| Avec chunking | `qwen2.5:3b` | `v2` | `0.0` | Oui | 0.21 | 0.50 | 0.62 | 0.63 | 1 | 0 | 1213.2 | 2 erreur(s) |
| Modèle `7b` | `qwen2.5:7b` | `v2` | `0.0` | Non | - | - | - | - | - | - | - | Modèle absent (`qwen2.5:7b`) |

**Enseignements clés :**
- **Prompt `v2` (`temp=0`, sans chunking)** est la meilleure configuration : précision décisions `+0,26`, rappel décisions `+0,13`, précision actions `+0,06`, **hallucinations réduites de `7` à `0`**.
- **Température `1`** dégrade nettement les scores et réintroduit `2` hallucinations (`temperature=0` est indispensable).
- **Chunking (Map-Reduce)** est ~5× plus lent sur des réunions de 14–40 lignes et entraîne 2 troncatures JSON (`num_predict=1024`) dues à une boucle de répétition sur `reunion_04_incident.txt` et à une sortie trop verbeuse sur `reunion_05_pfe.txt`.

---

## Interface Streamlit (optionnelle)

Après installation de Streamlit (`pip install streamlit`) :
```powershell
streamlit run app.py
```
