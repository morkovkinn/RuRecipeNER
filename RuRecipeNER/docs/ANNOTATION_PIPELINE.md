# Weak supervision v0.1
Run from repository root with Python 3.11+ (standard library):

    python -m scripts.split_data data/processed/recipes.jsonl quality/groups.csv --output data/splits
    python -m scripts.annotate_data data/splits --output data/annotated
    python -m unittest discover -s tests -v

Groups are shuffled with seed 42 before building the training-only ingredient lexicon. Train/dev weak labels are not gold. Test is not automatically labeled. Gold pending packets contain 100 randomly selected recipes per dev/test; annotate independently using character offsets, mark status reviewed only after checking all entities (including genuinely empty cases). Do not use test for tuning. The split manifest must be retained. Ingredient lists are reconstructed, not original continuous text. Offsets refer to the exact text field. Suffix heuristics and action regex are incomplete; O means no rule fired, not verified negative. No relation extraction yet. Review ambiguous measurements, homonyms, durations and ingredient boundaries. Do not commit corpus or annotation packets to public Git until rights are verified.
