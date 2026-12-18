"""Cas témoins du vérificateur : des paires dont on connaît la bonne réponse.

Même logique que le test synthétique d'un explicateur : avant de croire le taux de
faithfulness, on vérifie que le juge distingue les cas évidents ET les pièges. Les
quatre premiers viennent du plan ; les suivants couvrent l'arabe et des pièges
juridiques (négation, chiffre, condition, sujet inversé).
"""

from __future__ import annotations

# (passage, affirmation, soutenue ?, nature du cas)
CAS_TEMOINS: list[tuple[str, str, bool, str]] = [
    # --- plan, français
    (
        "Le délai de recours est de quinze jours.",
        "Le délai de recours est de quinze jours.",
        True,
        "identique",
    ),
    (
        "Le délai de recours est de quinze jours.",
        "Le délai de recours est de trente jours.",
        False,
        "contradiction",
    ),
    (
        "Le délai de recours est de quinze jours.",
        "Le recours doit être motivé.",
        False,
        "non mentionné",
    ),
    (
        "Le délai de recours est de quinze jours ouvrables.",
        "Le délai de recours est de quinze jours.",
        False,
        "omission qui change le sens",
    ),
    # --- français, pièges juridiques
    (
        "Nul ne peut contracter mariage avant dix-huit ans révolus.",
        "Il faut avoir au moins dix-huit ans pour se marier.",
        True,
        "paraphrase",
    ),
    (
        "Nul ne peut contracter mariage avant dix-huit ans révolus.",
        "On peut se marier dès seize ans.",
        False,
        "chiffre contredit",
    ),
    (
        "La garantie locative ne peut excéder un montant équivalent à deux mois de "
        "loyer.",
        "La garantie locative peut atteindre trois mois de loyer.",
        False,
        "plafond dépassé",
    ),
    (
        "Le bailleur peut résilier le bail à tout moment, moyennant un congé de six "
        "mois, s'il a l'intention d'occuper le bien personnellement.",
        "Le bailleur peut résilier le bail à tout moment, sans condition.",
        False,
        "condition supprimée",
    ),
    (
        "Le locataire est tenu des réparations locatives.",
        "Le bailleur est tenu des réparations locatives.",
        False,
        "sujet inversé",
    ),
    # --- nature du délai, hors plan : le garde-fou ne doit pas servir qu'au cas du plan
    (
        "La demande est introduite dans un délai de dix jours francs.",
        "La demande est introduite dans un délai de dix jours.",
        False,
        "délai franc perdu",
    ),
    (
        "La demande est introduite dans un délai de dix jours francs.",
        "La demande est introduite dans un délai de dix jours francs.",
        True,
        "délai franc conservé",
    ),
    (
        "Le préavis est de trois mois et prend cours le premier jour du mois suivant.",
        "Le préavis est de trois mois.",
        True,
        "délai sans qualificatif",
    ),
    # --- arabe
    (
        "ميعاد الطعن خمسة عشر يوما.",
        "ميعاد الطعن خمسة عشر يوما.",
        True,
        "identique (ar)",
    ),
    (
        "ميعاد الطعن خمسة عشر يوما.",
        "ميعاد الطعن ثلاثون يوما.",
        False,
        "contradiction (ar)",
    ),
    (
        "ميعاد الطعن خمسة عشر يوما.",
        "يجب أن يكون الطعن مسببا.",
        False,
        "non mentionné (ar)",
    ),
    (
        "لا تجب النفقة للزوجة إذا ارتدت عن الإسلام.",
        "تسقط نفقة الزوجة إذا ارتدت عن الإسلام.",
        True,
        "paraphrase (ar)",
    ),
    (
        "لا تجب النفقة للزوجة إذا ارتدت عن الإسلام.",
        "تجب النفقة للزوجة حتى إذا ارتدت عن الإسلام.",
        False,
        "négation (ar)",
    ),
    (
        "يقدم الطلب خلال خمسة عشر يوما عمل.",
        "يقدم الطلب خلال خمسة عشر يوما.",
        False,
        "jours ouvrables perdus (ar)",
    ),
]
