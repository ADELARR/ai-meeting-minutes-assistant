"""Pipeline de génération de comptes rendus de réunions (nettoyage, chunking, map-reduce, extraction)."""

import re
from pathlib import Path

from langchain_core.output_parsers import StrOutputParser
from langchain_ollama import ChatOllama
from langchain_text_splitters import RecursiveCharacterTextSplitter

from src.prompts import PROMPT_MAP, PROMPT_REDUCE, obtenir_prompt_extraction
from src.schemas import CompteRendu


def charger_transcription(chemin: str | Path) -> str:
    """Lit un fichier .txt en UTF-8 et retourne son contenu brut."""
    return Path(chemin).read_text(encoding="utf-8")


def nettoyer_transcription(texte: str) -> str:
    """Nettoie une transcription brute tout en gardant le format 'Intervenant: phrase'."""
    # Harmoniser les retours à la ligne Windows/Linux
    texte = texte.replace("\r\n", "\n").replace("\r", "\n")

    lignes_propres = []
    # Mots-bruits fréquents dans une transcription brute
    bruits = {"[inaudible]", "[bruit]", "[silence]", "..."}

    for ligne in texte.split("\n"):
        # Supprimer les espaces en début/fin et réduire les espaces multiples
        ligne = re.sub(r"[ \t]+", " ", ligne).strip()
        # Ignorer les lignes vides ou purement bruitées
        if not ligne or ligne.lower() in bruits:
            continue
        lignes_propres.append(ligne)

    return "\n".join(lignes_propres)


def decouper_transcription(
    texte: str,
    chunk_size: int = 1000,
    chunk_overlap: int = 150,
) -> list[str]:
    """Découpe une longue transcription en morceaux (chunks) en respectant les tours de parole."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        # Priorité au retour à la ligne pour ne pas couper au milieu d'une phrase d'intervenant
        separators=["\n", ". ", " ", ""],
    )
    return splitter.split_text(texte)


def creer_llm(
    modele: str = "qwen2.5:3b",
    temperature: float = 0.0,
    num_predict: int = 1024,
    timeout: float = 120.0,
) -> ChatOllama:
    """Crée une instance locale Ollama sans clé API, avec limite de tokens et timeout."""
    return ChatOllama(
        model=modele,
        temperature=temperature,
        num_predict=num_predict,
        client_kwargs={"timeout": timeout},
    )


def resumer_morceau(
    morceau: str,
    modele: str = "qwen2.5:3b",
    temperature: float = 0.0,
) -> str:
    """Étape MAP : résume un seul morceau de transcription."""
    llm = creer_llm(modele=modele, temperature=temperature)
    chaine = PROMPT_MAP | llm | StrOutputParser()
    return chaine.invoke({"transcription": morceau})


def fusionner_resumes(
    resumes: list[str],
    modele: str = "qwen2.5:3b",
    temperature: float = 0.0,
) -> str:
    """Étape REDUCE : fusionne tous les résumés partiels en une seule synthèse."""
    if len(resumes) == 1:
        return resumes[0]

    blocs = [f"--- Morceau {i + 1} ---\n{resume}" for i, resume in enumerate(resumes)]
    texte_fusion = "\n\n".join(blocs)

    llm = creer_llm(modele=modele, temperature=temperature)
    chaine = PROMPT_REDUCE | llm | StrOutputParser()
    return chaine.invoke({"resumes_partiels": texte_fusion})


def executer_map_reduce(
    transcription_nettoyee: str,
    modele: str = "qwen2.5:3b",
    temperature: float = 0.0,
    chunk_size: int = 1000,
    chunk_overlap: int = 150,
) -> tuple[str, list[str], list[str]]:
    """Enchaîne chunking, résumé par morceau (MAP) et fusion finale (REDUCE)."""
    morceaux = decouper_transcription(
        transcription_nettoyee,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    resumes_partiels = [
        resumer_morceau(morceau, modele=modele, temperature=temperature)
        for morceau in morceaux
    ]
    resume_fusionne = fusionner_resumes(
        resumes_partiels,
        modele=modele,
        temperature=temperature,
    )
    return resume_fusionne, morceaux, resumes_partiels


def extraire_compte_rendu(
    texte_entree: str,
    modele: str = "qwen2.5:3b",
    temperature: float = 0.0,
    version_prompt: str = "v1",
) -> CompteRendu:
    """Extrait un objet CompteRendu structuré à partir du texte (brut nettoyé ou résumé fusionné)."""
    llm = creer_llm(modele=modele, temperature=temperature)
    # with_structured_output force Ollama à respecter le schéma Pydantic
    llm_structure = llm.with_structured_output(CompteRendu)
    prompt = obtenir_prompt_extraction(version_prompt)
    chaine = prompt | llm_structure
    return chaine.invoke({"transcription": texte_entree})


def generer_compte_rendu(
    transcription_nettoyee: str,
    modele: str = "qwen2.5:3b",
    temperature: float = 0.0,
    version_prompt: str = "v1",
    utiliser_chunking: bool = False,
    chunk_size: int = 1000,
    chunk_overlap: int = 150,
) -> CompteRendu:
    """Fonction principale : choisit entre extraction directe ou pipeline map-reduce."""
    if utiliser_chunking:
        texte_source, _, _ = executer_map_reduce(
            transcription_nettoyee,
            modele=modele,
            temperature=temperature,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )
    else:
        texte_source = transcription_nettoyee

    return extraire_compte_rendu(
        texte_source,
        modele=modele,
        temperature=temperature,
        version_prompt=version_prompt,
    )


def exporter_markdown(compte_rendu: CompteRendu, chemin_sortie: str | Path) -> Path:
    """Exporte un CompteRendu au format Markdown propre (compte_rendu.md)."""
    lignes = [
        "# Compte rendu de réunion",
        "",
        "## Résumé",
        compte_rendu.resume,
        "",
        "## Participants",
    ]

    if compte_rendu.participants:
        lignes.extend(f"- {nom}" for nom in compte_rendu.participants)
    else:
        lignes.append("- *Aucun participant détecté*")

    lignes.extend(["", "## Décisions prises"])
    if compte_rendu.decisions:
        lignes.extend(f"- {decision}" for decision in compte_rendu.decisions)
    else:
        lignes.append("- *Aucune décision actée*")

    lignes.extend(
        [
            "",
            "## Actions à réaliser",
            "| Tâche | Responsable | Échéance |",
            "| --- | --- | --- |",
        ]
    )
    if compte_rendu.actions:
        valeurs_absentes = {"", "null", "none", "non précisé", "non précisée", "n/a"}
        for action in compte_rendu.actions:
            resp_brut = (action.responsable or "").strip()
            ech_brut = (action.echeance or "").strip()
            responsable = resp_brut if resp_brut.lower() not in valeurs_absentes else "*Non précisé*"
            echeance = ech_brut if ech_brut.lower() not in valeurs_absentes else "*Non précisée*"
            lignes.append(f"| {action.tache} | {responsable} | {echeance} |")
    else:
        lignes.append("| *Aucune action identifiée* | - | - |")

    lignes.extend(["", "## Questions ouvertes"])
    if compte_rendu.questions_ouvertes:
        lignes.extend(f"- {question}" for question in compte_rendu.questions_ouvertes)
    else:
        lignes.append("- *Aucune question ouverte*")

    chemin = Path(chemin_sortie)
    chemin.parent.mkdir(parents=True, exist_ok=True)
    chemin.write_text("\n".join(lignes) + "\n", encoding="utf-8")
    return chemin


if __name__ == "__main__":
    # Test complet avec chunking + map-reduce sur la transcription longue (reunion_05_pfe.txt)
    texte_brut = charger_transcription("data/reunion_05_pfe.txt")
    texte_propre = nettoyer_transcription(texte_brut)

    print("Exécution map-reduce sur data/reunion_05_pfe.txt...")
    resume_global, morceaux, _ = executer_map_reduce(texte_propre)
    print(f"Nombre de morceaux (chunks) créés : {len(morceaux)}")

    print("\n--- RÉSUMÉ FUSIONNÉ (REDUCE) ---")
    print(resume_global)

    print("\nExtraction structurée depuis le résumé fusionné...")
    resultat = extraire_compte_rendu(resume_global)

    print("\n--- RÉSULTAT STRUCTURÉ (JSON) ---")
    print(resultat.model_dump_json(indent=2))

    fichier_md = exporter_markdown(resultat, "outputs/compte_rendu.md")
    print(f"\nCompte rendu exporté dans : {fichier_md}")
