"""Prompts structurés (rôle, contexte, tâche, contraintes, format de sortie)."""

from langchain_core.prompts import ChatPromptTemplate

# Prompt v1 (version simple de référence / baseline)
PROMPT_EXTRACTION_V1 = ChatPromptTemplate.from_template(
    """Rôle :
Tu es un assistant NLP spécialisé dans la rédaction de comptes rendus de réunions en français.

Contexte :
Tu reçois la transcription nettoyée d'une réunion au format "Intervenant: phrase".

Tâche :
Analyse uniquement la transcription fournie et extrais :
- le résumé de la réunion (3 à 5 phrases),
- la liste des participants,
- la liste des décisions prises,
- la liste des actions à réaliser (tache, responsable, echeance),
- la liste des questions ouvertes.

Contraintes :
- Base-toi uniquement sur le contenu entre les balises <transcription>.
- N'invente jamais de responsable, d'échéance, de décision ni d'action.
- Si un responsable ou une échéance n'est pas indiqué, mets null.
- Écris en français clair et concis.

Format de sortie :
Réponds strictement selon le schéma JSON structuré demandé (CompteRendu).

<transcription>
{transcription}
</transcription>"""
)


# Prompt MAP : résumer un morceau (chunk) sans perdre les faits importants
PROMPT_MAP = ChatPromptTemplate.from_template(
    """Rôle :
Tu es un assistant NLP chargé de résumer une partie d'une transcription de réunion.

Contexte :
Le texte reçu est un extrait (chunk) issu du découpage d'une réunion plus longue.

Tâche :
Résume fidèlement cet extrait en listant :
- les points principaux discutés,
- les participants mentionnés dans cet extrait,
- les décisions explicitement validées,
- les actions à réaliser avec leur responsable et leur échéance exacte (ou "non précisé"),
- les questions restées ouvertes.

Contraintes :
- Base-toi uniquement sur le contenu entre les balises <transcription>.
- N'invente aucune information, aucun nom et aucune date.
- Conserve exactement les noms et les échéances présents dans l'extrait.
- Écris en français clair et structuré.

Format de sortie :
Texte structuré en puces courtes avec les rubriques : Points clés, Participants, Décisions, Actions, Questions ouvertes.

<transcription>
{transcription}
</transcription>"""
)

# Prompt REDUCE : fusionner les résumés de tous les morceaux en un seul texte cohérent
PROMPT_REDUCE = ChatPromptTemplate.from_template(
    """Rôle :
Tu es un assistant NLP spécialisé dans la synthèse de comptes rendus de réunions.

Contexte :
Tu reçois plusieurs résumés partiels correspondant aux morceaux successifs d'une même réunion.

Tâche :
Fusionne ces résumés en une synthèse unique et cohérente qui conserve :
- tous les participants uniques,
- toutes les décisions validées (sans doublon),
- toutes les actions avec leur responsable et leur échéance exacte (ou "non précisé"),
- toutes les questions restées ouvertes.

Contraintes :
- Base-toi uniquement sur les résumés entre les balises <transcription>.
- Élimine les répétitions dues au chevauchement entre morceaux.
- Si une décision a été modifiée plus tard, garde uniquement la décision finale.
- N'invente jamais de responsable ni d'échéance.

Format de sortie :
Texte structuré en français avec les rubriques : Résumé global, Participants, Décisions, Actions, Questions ouvertes.

<transcription>
{resumes_partiels}
</transcription>"""
)


# Prompt v2 (version améliorée anti-hallucination et meilleure distinction décisions/actions)
PROMPT_EXTRACTION_V2 = ChatPromptTemplate.from_template(
    """Rôle :
Tu es un assistant NLP rigoureux spécialisé dans la rédaction de comptes rendus de réunions en français.

Contexte :
Tu reçois soit une transcription nettoyée au format "Intervenant: phrase", soit un résumé fusionné issu de plusieurs morceaux de réunion.

Tâche :
Extrais fidèlement et exhaustivement :
1. resume : synthèse claire de la réunion en 3 à 5 phrases.
2. participants : liste des noms UNIQUES des intervenants (sans doublon).
3. decisions : uniquement les décisions explicitement validées ("on valide", "c'est acté", "d'accord", "on garde").
4. actions : TOUTES les tâches concrètes à réaliser avec leur tache, responsable et echeance.
5. questions_ouvertes : les sujets discutés sans accord final, ou les tâches sans décision d'attribution.

Contraintes :
- Base-toi EXCLUSIVEMENT sur le texte entre les balises <transcription>.
- Ne confonds jamais une proposition rejetée ou reportée avec une décision.
- Ne mets pas une simple tâche individuelle dans "decisions" : mets-la dans "actions".
- N'attribue un responsable QUE si la personne s'est proposée ou a été explicitement désignée pour cette tâche précise.
- Si aucun responsable n'est explicitement nommé, mets null (jamais de chaîne "Non précisé").
- Si aucune échéance n'est explicitement donnée, mets null (jamais de chaîne "Non précisé").
- Pour une échéance présente, recopie exactement l'expression du texte (ex: "jeudi après-midi", "15 mai") sans la reformuler ni l'arrondir.
- Avant de répondre, vérifie chaque responsable et chaque échéance : s'il n'est pas clairement écrit dans <transcription>, remplace-le par null.

Format de sortie :
Réponds strictement selon le schéma JSON structuré demandé (CompteRendu).

<transcription>
{transcription}
</transcription>"""
)


def obtenir_prompt_extraction(version: str = "v1") -> ChatPromptTemplate:
    """Retourne le template de prompt correspondant à la version choisie."""
    if version == "v1":
        return PROMPT_EXTRACTION_V1
    if version == "v2":
        return PROMPT_EXTRACTION_V2
    raise ValueError(f"Version de prompt inconnue : {version}")
