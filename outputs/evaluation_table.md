| Variante | Modèle | Prompt | Temp. | Chunking | P Déc. | R Déc. | P Act. | R Act. | Hall. Resp. | Hall. Éch. | Temps (s) | Statut |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Baseline (v1) | qwen2.5:3b | v1 | 0.0 | Non | 0.33 | 0.57 | 0.68 | 0.69 | 4 | 3 | 242.5 | OK |
| Prompt v2 | qwen2.5:3b | v2 | 0.0 | Non | 0.59 | 0.70 | 0.74 | 0.64 | 0 | 0 | 249.2 | OK |
| Température 1 | qwen2.5:3b | v2 | 1.0 | Non | 0.32 | 0.45 | 0.59 | 0.64 | 1 | 1 | 295.4 | OK |
| Avec chunking | qwen2.5:3b | v2 | 0.0 | Oui | 0.21 | 0.50 | 0.62 | 0.63 | 1 | 0 | 1213.2 | 2 erreur(s) |
| Modèle 7b | qwen2.5:7b | v2 | 0.0 | Non | - | - | - | - | - | - | - | Modèle absent (qwen2.5:7b) |
