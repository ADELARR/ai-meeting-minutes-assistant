"""Schémas Pydantic pour structurer la sortie du compte rendu de réunion."""

from typing import Optional

from pydantic import BaseModel, Field


class Action(BaseModel):
    """Représente une action concrète à réaliser après la réunion."""

    tache: str = Field(
        description="Description courte et claire de la tâche à réaliser."
    )
    responsable: Optional[str] = Field(
        default=None,
        description="Nom de la personne responsable, ou null si non mentionné dans la transcription.",
    )
    echeance: Optional[str] = Field(
        default=None,
        description="Date ou délai mentionné tel quel dans la transcription, ou null si absent.",
    )


class CompteRendu(BaseModel):
    """Structure complète d'un compte rendu de réunion validé par Pydantic."""

    resume: str = Field(
        description="Résumé synthétique de la réunion en 3 à 5 phrases."
    )
    participants: list[str] = Field(
        description="Liste des noms des personnes qui interviennent dans la réunion."
    )
    decisions: list[str] = Field(
        description="Liste des décisions explicitement validées pendant la réunion."
    )
    actions: list[Action] = Field(
        description="Liste des actions à réaliser avec tâche, responsable et échéance."
    )
    questions_ouvertes: list[str] = Field(
        description="Liste des questions ou sujets restés sans décision finale."
    )
