# Rapport de Projet — IA Générative Textuelle

**Titre du projet :** Assistant intelligent de comptes rendus de réunions  
**Réalisé par :** Mohammed Amine KERDAD *(Travail Monôme — 5ème Année IIR, Filière IA & Data, Groupe 5SDIA7)*  
**Encadré par :** Pr. Salma AIT OUSSOUS (`S.Aitoussous@emsi.ma` / `aitoussous.salma@outlook.com`)  
**Établissement :** École Marocaine des Sciences de l'Ingénieur (EMSI) — Année universitaire 2026/2027  

---

## 1. Contexte et Problématique (Définition des besoins)

Dans les organisations et équipes d'ingénierie, les réunions (suivi de sprint Agile, points budgétaires, gestion d'incidents, réunions académiques) produisent un volume important d'échanges oraux transcrits sous forme brute (`Intervenant: prise de parole`). Or, la rédaction manuelle d'un compte rendu fidèle présente trois difficultés majeures :

1. **Perte d'information actionnable** : les décisions validées et les actions concrètes (*qui fait quoi, et pour quelle échéance*) se retrouvent noyées dans des digressions ou des propositions rejetées en cours de discussion.
2. **Coût temporel élevé** : synthétiser manuellement une transcription de 30 à 60 minutes mobilise 15 à 25 minutes par réunion.
3. **Confidentialité et contraintes de coût** : les transcriptions internes contiennent souvent des données sensibles (incidents techniques, budgets, clients) qui interdisent l'envoi vers des API cloud payantes externes.

**Besoins identifiés :** disposer d'un assistant exécutable **100 % en local**, sans clé API ni coût d'inférence, capable de transformer automatiquement une transcription `.txt` en un compte rendu structuré, vérifiable et dépourvu d'hallucinations (aucun responsable ni aucune date inventés lorsqu'ils ne sont pas explicitement mentionnés).

---

## 2. Objectifs Détaillés du Projet

- **Objectif général** : concevoir, implémenter et évaluer un pipeline NLP génératif local transformant une transcription brute de réunion en français en un compte rendu Markdown structuré (`compte_rendu.md`).
- **Objectifs techniques et méthodologiques** :
  1. Nettoyer et normaliser les transcriptions brutes au format `Intervenant: phrase`.
  2. Gérer les réunions longues via un découpage contrôlé (`RecursiveCharacterTextSplitter`) couplé à une stratégie **Map-Reduce** préservant explicitement les faits clés (*décisions, actions, responsables, échéances*).
  3. Forcer une sortie JSON typée et validée par un schéma **Pydantic** (`with_structured_output`) en imposant `null` pour toute information absente.
  4. Appliquer les bonnes pratiques de **Prompt Engineering** vues en cours (structure explicite : *Rôle, Contexte, Tâche, Contraintes anti-hallucination, Format de sortie*, balises `<transcription>`, `temperature=0`).
  5. Évaluer rigoureusement le système sur un corpus annoté de **5 réunions françaises** (fichiers de référence `*_gold.json`) à l'aide de métriques objectives : **Précision**, **Rappel** et **Comptage des hallucinations** sur les responsables et échéances.

---

## 3. Utilisateurs Cibles et Fonctionnalités

### 3.1 Utilisateurs cibles
- **Chefs de projet / Scrum Masters** : extraction rapide des décisions et du tableau d'actions à l'issue des cérémonies Agile.
- **Équipes techniques (DevOps / SRE)** : synthèse post-mortem de réunions de gestion d'incidents sans fuite de données vers le cloud.
- **Étudiants et encadrants académiques (PFA / PFE)** : suivi structuré des livrables et des questions restées ouvertes.

### 3.2 Fonctionnalités implémentées
| ID | Fonctionnalité | Description technique |
|---|---|---|
| **F1** | Chargement et prétraitement | Lecture UTF-8 (`.txt`), suppression des lignes vides superflues, normalisation des espaces autour de `Intervenant: texte`. |
| **F2** | Découpage adaptatif (*Chunking*) | `RecursiveCharacterTextSplitter` (`chunk_size=1000`, `chunk_overlap=150`) respectant les retours à la ligne et tours de parole. |
| **F3** | Résumé Map-Reduce | Étape **Map** extrayant faits/décisions/actions par segment ; étape **Reduce** consolidant une synthèse globale cohérente. |
| **F4** | Extraction structurée typée | Validation Pydantic `CompteRendu` (`resume`, `participants`, `decisions`, `actions[tache, responsable, echeance]`, `questions_ouvertes`). |
| **F5** | Export Markdown professionnel | Génération automatique de `outputs/compte_rendu.md` avec tableau formaté des actions et mention explicite *Non précisé(e)* si `null`. |
| **F6** | Banc d'évaluation automatisé | Calcul Précision/Rappel par appariement lexical de Jaccard (seuil `0.30`) + détection d'hallucinations et génération de `evaluation_table.md`. |
| **F7** | Interface web interactive | Application **Streamlit** (`app.py`) permettant le téléversement d'un fichier `.txt`, l'aperçu immédiat et le téléchargement du compte rendu. |

---

## 4. Tâche NLP Identifiée et Modèle Retenu

### 4.1 Tâches NLP combinées
Le projet articule deux tâches fondamentales du Traitement Automatique du Langage Naturel génératif :
1. **Résumé automatique abstrait orienté faits (*Abstractive Dialogue Summarization*)** : condenser un dialogue multi-intervenants tout en filtrant le bruit conversationnel et les propositions écartées.
2. **Extraction d'information structurée (*Structured Information Extraction / Slot Filling*)** : projeter un texte libre vers une structure relationnelle stricte (`Action = {tache, responsable, echeance}`) sous contrainte de fidélité factuelle (*grounded generation*).

### 4.2 Choix du modèle et de la pile technologique
- **Serveur d'inférence local** : **Ollama**, garantissant une exécution hors-ligne sur CPU/GPU grand public.
- **Modèle de langage (SLM)** : **`qwen2.5:3b`** (~1,9 Go, quantification 4 bits). Ce modèle multilingue offre d'excellentes capacités de compréhension du français et supporte nativement la génération JSON contrainte (*structured outputs / tool-calling schema*) tout en tenant en mémoire vive sur un ordinateur portable.
- **Orchestration & Validation** : `langchain-core==0.3.72`, `langchain-ollama==0.3.6`, `langchain-text-splitters==0.3.9`, `pydantic==2.11.9` (versions exactes des TP du module).

---

## 5. Architecture Générale de la Solution

```text
[Transcription brute .txt] ("Intervenant: phrase")
          │
          ▼
[1. Nettoyage & Normalisation] (src/pipeline.py : nettoyer_transcription)
          │
          ├─── Chunking désactivé (réunion courte/moyenne) ───────────────┐
          │                                                               │
          ▼ Chunking activé (réunion longue)                              │
[2. Découpage RecursiveCharacterTextSplitter] (1000 car., overlap 150)    │
          │                                                               │
          ▼                                                               │
[3. Étape MAP : Résumé factuel par segment via Ollama qwen2.5:3b]         │
          │                                                               │
          ▼                                                               │
[4. Étape REDUCE : Fusion des résumés intermédiaires]                     │
          │                                                               │
          ▼◄──────────────────────────────────────────────────────────────┘
[5. Extraction Structurée : Prompt v2 (<transcription>, temp=0)]
    + llm.with_structured_output(CompteRendu Pydantic)
          │
          ▼
[6. Export Markdown (outputs/compte_rendu.md) & Interface Streamlit (app.py)]
```

### Ingénierie des Prompts (`v1` vs `v2`)
Chaque prompt suit la structure en 5 blocs : **Rôle**, **Contexte**, **Tâche**, **Contraintes**, **Format de sortie**, avec délimitation stricte du texte source entre `<transcription>...</transcription>`.
- **Prompt `v1` (Baseline)** : consignes générales d'extraction.
- **Prompt `v2` (Optimisé anti-hallucination)** : distingue explicitement une *proposition rejetée* d'une *décision actée*, retient uniquement la *décision finale* lorsqu'un choix évolue en cours de réunion, et impose strictement la valeur JSON `null` (et non une chaîne `"Non précisé"` ou un prénom deviné) dès qu'un responsable ou une échéance n'est pas formulé explicitement.

---

## 6. Protocole d'Évaluation et Résultats Expérimentaux

### 6.1 Jeu de données d'évaluation (`data/`)
Cinq transcriptions réalistes en français (14 à 40 lignes) couvrant des cas pièges variés ont été créées avec leurs fichiers de vérité terrain (`*_gold.json`) :
1. `reunion_01_sprint.txt` : sprint Agile court et explicite (test de base).
2. `reunion_02_marketing.txt` : actions volontairement sans responsable ou sans date (test anti-hallucination `null`).
3. `reunion_03_budget.txt` : propositions débattues puis refusées vs décisions réellement votées.
4. `reunion_04_incident.txt` : décision technique modifiée en cours de réunion.
5. `reunion_05_pfe.txt` : longue réunion multi-sujets destinée au test du découpage Map-Reduce.

### 6.2 Tableau comparatif réel obtenu avec `qwen2.5:3b`

| Variante | Modèle | Prompt | Temp. | Chunking | Précision Déc. | Rappel Déc. | Précision Act. | Rappel Act. | Halluc. Resp. | Halluc. Éch. | Temps total (s) | Statut |
|---|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---|
| Baseline (`v1`) | `qwen2.5:3b` | `v1` | `0.0` | Non | 0.33 | 0.57 | 0.68 | 0.69 | 4 | 3 | 242.5 | OK |
| **Prompt `v2` (Retenu)** | `qwen2.5:3b` | **`v2`** | **`0.0`** | **Non** | **0.59** | **0.70** | **0.74** | **0.64** | **0** | **0** | **249.2** | **OK** |
| Température `1.0` | `qwen2.5:3b` | `v2` | `1.0` | Non | 0.32 | 0.45 | 0.59 | 0.64 | 1 | 1 | 295.4 | OK |
| Avec Chunking (Map-Reduce) | `qwen2.5:3b` | `v2` | `0.0` | Oui | 0.21 | 0.50 | 0.62 | 0.63 | 1 | 0 | 1213.2 | 2 troncatures |

### 6.3 Analyse critique des résultats
1. **Gain majeur du Prompt Engineering (`v1` → `v2`)** : à modèle et température constants, le passage au prompt structuré `v2` améliore la précision sur les décisions de **+26 points** (`0.33 → 0.59`), la précision sur les actions de **+6 points** (`0.68 → 0.74`), et **élimine totalement les hallucinations** (passage de **7 champs inventés** à **0 hallucination** sur l'ensemble des 5 réunions).
2. **Impact de la température (`0.0` → `1.0`)** : l'échantillonnage stochastique dégrade fortement la fidélité factuelle (`0.59 → 0.32` en précision décisions) et réintroduit 2 hallucinations. Une température déterministe (`0.0`) est indispensable pour l'extraction structurée.
3. **Analyse du Chunking Map-Reduce sur petit modèle (`3B`)** : sur des réunions de 14 à 40 lignes qui tiennent déjà dans la fenêtre de contexte native de Qwen 2.5, le Map-Reduce multiplie le temps d'exécution par 5 et provoque une perte de contexte inter-segments ainsi que deux dépassements du plafond `num_predict=1024` par répétition JSON. L'extraction directe doit donc être privilégiée tant que la transcription ne dépasse pas la fenêtre utile du modèle.

---

## 7. Conclusion et Perspectives

Ce projet démontre qu'un petit modèle local (`qwen2.5:3b` sous Ollama), guidé par une validation de schéma **Pydantic** et un **prompt structuré anti-hallucination (`v2`, `temperature=0`)**, permet de produire des comptes rendus de réunions fiables, confidentiels et sans coût d'API. Les perspectives d'évolution incluent l'intégration en amont d'une brique de transcription vocale locale (*Whisper*), le passage à un modèle `7B` lorsque le matériel le permet, et l'évaluation sémantique par embeddings locaux en complément de la similarité lexicale de Jaccard.
