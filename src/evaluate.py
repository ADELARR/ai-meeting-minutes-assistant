"""Script d'évaluation : précision, rappel, hallucinations et comparaison des variantes."""

import json
import re
import subprocess
import time
import unicodedata
from pathlib import Path

from src.pipeline import (
    charger_transcription,
    generer_compte_rendu,
    nettoyer_transcription,
)

# Mots vides français courants ignorés lors du calcul de recouvrement (Jaccard)
STOPWORDS_FR = {
    "a", "au", "aux", "avec", "ce", "ces", "d", "dans", "de", "des", "du",
    "en", "est", "et", "etre", "il", "ils", "l", "la", "le", "les", "leur",
    "lui", "mais", "ne", "nous", "on", "ou", "par", "pas", "plus", "pour",
    "qu", "que", "qui", "sa", "se", "ses", "si", "sont", "sur", "tous",
    "tout", "un", "une", "vos", "vous", "faire", "mettre",
}

# Valeurs considérées comme "absentes" (ne sont pas de vrais noms ou dates inventés)
VALEURS_VIDES = {
    "", "null", "none", "n/a", "na", "aucun", "aucune",
    "non precise", "non precisee", "non specifie", "non specifiee",
    "non defini", "non definie", "non mentionne", "non mentionnee",
    "indetermine", "indeterminee", "inconnu", "inconnue", "a definir",
}


def normaliser_texte(texte: str) -> str:
    """Passe en minuscules, retire les accents et la ponctuation pour comparer facilement."""
    if not texte:
        return ""
    texte = texte.lower()
    # Retirer les accents (é -> e, à -> a, ç -> c...)
    texte = unicodedata.normalize("NFKD", texte)
    texte = "".join(c for c in texte if not unicodedata.combining(c))
    # Garder uniquement lettres, chiffres et espaces
    texte = re.sub(r"[^a-z0-9\s]", " ", texte)
    texte = re.sub(r"\s+", " ", texte).strip()
    return texte


def extraire_mots_cles(texte: str) -> set[str]:
    """Découpe un texte normalisé en ensemble de mots significatifs."""
    mots = normaliser_texte(texte).split()
    return {mot for mot in mots if mot not in STOPWORDS_FR and len(mot) > 1}


def similarite_jaccard(texte_a: str, texte_b: str) -> float:
    """Mesure le recouvrement lexical entre deux phrases (entre 0 et 1)."""
    mots_a = extraire_mots_cles(texte_a)
    mots_b = extraire_mots_cles(texte_b)
    if not mots_a or not mots_b:
        return 0.0
    return len(mots_a & mots_b) / len(mots_a | mots_b)


def apparier_elements(
    predictions: list[str],
    references: list[str],
    seuil: float = 0.30,
) -> list[tuple[int, int, float]]:
    """Apparie chaque prédiction à au plus une référence (glouton 1-à-1)."""
    paires_candidates = []
    for i, pred in enumerate(predictions):
        for j, ref in enumerate(references):
            score = similarite_jaccard(pred, ref)
            if score >= seuil:
                paires_candidates.append((score, i, j))

    # Trier du meilleur score au plus faible
    paires_candidates.sort(reverse=True)

    preds_utilisees = set()
    refs_utilisees = set()
    appariements = []

    for score, i, j in paires_candidates:
        if i not in preds_utilisees and j not in refs_utilisees:
            preds_utilisees.add(i)
            refs_utilisees.add(j)
            appariements.append((i, j, score))

    return appariements


def calculer_precision_rappel(nb_matchs: int, nb_preds: int, nb_refs: int) -> tuple[float, float]:
    """Calcule précision et rappel en gérant proprement la division par zéro."""
    precision = nb_matchs / nb_preds if nb_preds > 0 else (1.0 if nb_refs == 0 else 0.0)
    rappel = nb_matchs / nb_refs if nb_refs > 0 else (1.0 if nb_preds == 0 else 0.0)
    return precision, rappel


def est_valeur_renseignee(valeur: str | None) -> bool:
    """Retourne True seulement si le modèle a donné un vrai nom ou une vraie échéance."""
    if valeur is None:
        return False
    return normaliser_texte(valeur) not in VALEURS_VIDES


def est_hallucination(
    valeur_pred: str | None,
    valeur_gold: str | None,
    transcription_norm: str,
) -> bool:
    """Détecte un responsable ou une échéance inventée (absente du gold null ou du texte)."""
    if not est_valeur_renseignee(valeur_pred):
        return False

    # Cas 1 : l'action de référence indique explicitement null (non précisé dans le texte)
    if valeur_gold is None:
        return True

    # Cas 2 : la valeur prédite n'apparaît pas du tout dans la transcription normalisée
    valeur_norm = normaliser_texte(valeur_pred)
    return valeur_norm not in transcription_norm


def charger_jeu_evaluation(dossier_data: str | Path = "data") -> list[tuple[Path, Path]]:
    """Retourne la liste triée des paires (transcription.txt, transcription_gold.json)."""
    dossier = Path(dossier_data)
    paires = []
    for fichier_txt in sorted(dossier.glob("reunion_*.txt")):
        fichier_gold = dossier / f"{fichier_txt.stem}_gold.json"
        if fichier_gold.exists():
            paires.append((fichier_txt, fichier_gold))
    return paires


def evaluer_transcription(
    fichier_txt: Path,
    fichier_gold: Path,
    modele: str = "qwen2.5:3b",
    temperature: float = 0.0,
    version_prompt: str = "v1",
    utiliser_chunking: bool = False,
    seuil: float = 0.30,
) -> dict:
    """Exécute le pipeline sur une réunion et calcule ses métriques."""
    texte_brut = charger_transcription(fichier_txt)
    texte_propre = nettoyer_transcription(texte_brut)
    texte_norm = normaliser_texte(texte_propre)

    gold = json.loads(fichier_gold.read_text(encoding="utf-8"))
    gold_decisions = gold.get("decisions", [])
    gold_actions = gold.get("actions", [])

    debut = time.perf_counter()
    try:
        cr = generer_compte_rendu(
            texte_propre,
            modele=modele,
            temperature=temperature,
            version_prompt=version_prompt,
            utiliser_chunking=utiliser_chunking,
        )
        duree = time.perf_counter() - debut
    except Exception as err:
        # À temperature=1 par exemple, la génération JSON peut échouer
        return {
            "fichier": fichier_txt.name,
            "erreur": str(err),
            "duree_s": round(time.perf_counter() - debut, 2),
        }

    # --- Évaluation des décisions ---
    matchs_dec = apparier_elements(cr.decisions, gold_decisions, seuil=seuil)
    p_dec, r_dec = calculer_precision_rappel(
        len(matchs_dec), len(cr.decisions), len(gold_decisions)
    )

    # --- Évaluation des actions (appariement sur la tâche) ---
    taches_pred = [a.tache for a in cr.actions]
    taches_gold = [a["tache"] for a in gold_actions]
    matchs_act = apparier_elements(taches_pred, taches_gold, seuil=seuil)
    p_act, r_act = calculer_precision_rappel(
        len(matchs_act), len(taches_pred), len(taches_gold)
    )

    # --- Comptage des hallucinations (responsables et échéances inventés) ---
    hall_resp = 0
    hall_ech = 0
    index_matchs_pred = {i: j for i, j, _ in matchs_act}

    for i, action_pred in enumerate(cr.actions):
        if i in index_matchs_pred:
            action_gold = gold_actions[index_matchs_pred[i]]
            gold_resp = action_gold.get("responsable")
            gold_ech = action_gold.get("echeance")
        else:
            # Action non présente dans le gold : on vérifie quand même si la valeur existe dans le texte
            gold_resp = ""
            gold_ech = ""

        if est_hallucination(action_pred.responsable, gold_resp, texte_norm):
            hall_resp += 1
        if est_hallucination(action_pred.echeance, gold_ech, texte_norm):
            hall_ech += 1

    return {
        "fichier": fichier_txt.name,
        "erreur": None,
        "precision_decisions": round(p_dec, 3),
        "rappel_decisions": round(r_dec, 3),
        "precision_actions": round(p_act, 3),
        "rappel_actions": round(r_act, 3),
        "hallucinations_responsables": hall_resp,
        "hallucinations_echeances": hall_ech,
        "nb_decisions_pred": len(cr.decisions),
        "nb_actions_pred": len(cr.actions),
        "duree_s": round(duree, 2),
    }


def modele_est_installe(nom_modele: str) -> bool:
    """Vérifie via 'ollama list' si un modèle est téléchargé localement."""
    try:
        sortie = subprocess.check_output(["ollama", "list"], text=True, stderr=subprocess.DEVNULL)
        return nom_modele in sortie
    except Exception:
        return False


def evaluer_variante(
    nom: str,
    modele: str = "qwen2.5:3b",
    temperature: float = 0.0,
    version_prompt: str = "v1",
    utiliser_chunking: bool = False,
    dossier_data: str | Path = "data",
    seuil: float = 0.30,
) -> dict:
    """Évalue une configuration complète sur l'ensemble des transcriptions."""
    if not modele_est_installe(modele):
        return {
            "nom": nom,
            "modele": modele,
            "prompt": version_prompt,
            "temperature": temperature,
            "chunking": utiliser_chunking,
            "statut": f"Modèle absent ({modele})",
            "details": [],
        }

    paires = charger_jeu_evaluation(dossier_data)
    details = []
    print(f"\n=== Évaluation : {nom} ===")

    for fichier_txt, fichier_gold in paires:
        print(f"  -> {fichier_txt.name} ...", end=" ", flush=True)
        res = evaluer_transcription(
            fichier_txt,
            fichier_gold,
            modele=modele,
            temperature=temperature,
            version_prompt=version_prompt,
            utiliser_chunking=utiliser_chunking,
            seuil=seuil,
        )
        if res["erreur"] is None:
            print(f"OK ({res['duree_s']}s)", flush=True)
        else:
            print(f"ERREUR ({res['duree_s']}s) : {res['erreur'][:80]}", flush=True)
        details.append(res)

    valides = [d for d in details if d["erreur"] is None]
    nb_erreurs = len(details) - len(valides)

    def moyenne(cle: str) -> float:
        return round(sum(d[cle] for d in valides) / len(valides), 3) if valides else 0.0

    return {
        "nom": nom,
        "modele": modele,
        "prompt": version_prompt,
        "temperature": temperature,
        "chunking": utiliser_chunking,
        "statut": "OK" if nb_erreurs == 0 else f"{nb_erreurs} erreur(s)",
        "p_decisions": moyenne("precision_decisions"),
        "r_decisions": moyenne("rappel_decisions"),
        "p_actions": moyenne("precision_actions"),
        "r_actions": moyenne("rappel_actions"),
        "hall_resp": sum(d["hallucinations_responsables"] for d in valides),
        "hall_ech": sum(d["hallucinations_echeances"] for d in valides),
        "duree_totale_s": round(sum(d["duree_s"] for d in details), 1),
        "details": details,
    }


def generer_tableau_markdown(resultats: list[dict]) -> str:
    """Formate les résultats des variantes en un tableau Markdown lisible."""
    lignes = [
        "| Variante | Modèle | Prompt | Temp. | Chunking | P Déc. | R Déc. | P Act. | R Act. | Hall. Resp. | Hall. Éch. | Temps (s) | Statut |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for r in resultats:
        chunk_txt = "Oui" if r["chunking"] else "Non"
        if r["statut"].startswith("Modèle absent"):
            lignes.append(
                f"| {r['nom']} | {r['modele']} | {r['prompt']} | {r['temperature']} | {chunk_txt} | - | - | - | - | - | - | - | {r['statut']} |"
            )
        else:
            lignes.append(
                f"| {r['nom']} | {r['modele']} | {r['prompt']} | {r['temperature']} | {chunk_txt} "
                f"| {r['p_decisions']:.2f} | {r['r_decisions']:.2f} "
                f"| {r['p_actions']:.2f} | {r['r_actions']:.2f} "
                f"| {r['hall_resp']} | {r['hall_ech']} "
                f"| {r['duree_totale_s']} | {r['statut']} |"
            )
    return "\n".join(lignes)


def executer_comparaison(dossier_data: str | Path = "data") -> list[dict]:
    """Lance toutes les variantes demandées (un seul paramètre change à la fois)."""
    configurations = [
        ("Baseline (v1)", "qwen2.5:3b", 0.0, "v1", False),
        ("Prompt v2", "qwen2.5:3b", 0.0, "v2", False),
        ("Température 1", "qwen2.5:3b", 1.0, "v2", False),
        ("Avec chunking", "qwen2.5:3b", 0.0, "v2", True),
        ("Modèle 7b", "qwen2.5:7b", 0.0, "v2", False),
    ]

    dossier_sortie = Path("outputs")
    dossier_sortie.mkdir(parents=True, exist_ok=True)
    resultats = []

    for nom, modele, temp, prompt, chunking in configurations:
        res = evaluer_variante(nom, modele, temp, prompt, chunking, dossier_data=dossier_data)
        resultats.append(res)
        # Sauvegarde intermédiaire après chaque variante pour ne jamais perdre la progression
        (dossier_sortie / "evaluation_results.json").write_text(
            json.dumps(resultats, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        (dossier_sortie / "evaluation_table.md").write_text(
            generer_tableau_markdown(resultats) + "\n",
            encoding="utf-8",
        )

    tableau = generer_tableau_markdown(resultats)
    print("\n--- TABLEAU COMPARATIF ---")
    print(tableau)
    print("\nRésultats sauvegardés dans outputs/evaluation_results.json et outputs/evaluation_table.md")
    return resultats


if __name__ == "__main__":
    executer_comparaison()
