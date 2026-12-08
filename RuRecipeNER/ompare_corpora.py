import json
from pathlib import Path
from collections import Counter


def load_jsonl(path):
    with Path(path).open(encoding="utf-8-sig") as f:
        return [json.loads(line) for line in f if line.strip()]


old = load_jsonl("data/processed/recipes.jsonl")
new = load_jsonl("data/recovered/recipes.jsonl")

print("Исходный корпус:", len(old))
print("Восстановленный корпус:", len(new))

old_by_id = {r["id"]: r for r in old}
new_by_id = {r["id"]: r for r in new}

print("Уникальных ID в исходном:", len(old_by_id))
print("Уникальных ID в восстановленном:", len(new_by_id))

old_ids = set(old_by_id)
new_ids = set(new_by_id)
common_ids = old_ids & new_ids

print("Совпадающих ID:", len(common_ids))
print("Потерянных ID:", len(old_ids - new_ids))
print("Новых ID:", len(new_ids - old_ids))

print(
    "Порядок записей совпадает:",
    [r["id"] for r in old] == [r["id"] for r in new]
)

differences = Counter()
changed_ids = []

for recipe_id in common_ids:
    a = old_by_id[recipe_id]
    b = new_by_id[recipe_id]

    changed = [
        key for key in a.keys() | b.keys()
        if key not in a or key not in b or a[key] != b[key]
    ]

    if changed:
        changed_ids.append(recipe_id)
        differences.update(changed)

print("\nИзменённых записей:", len(changed_ids))

print("\nРазличия по полям:")
for field, count in differences.most_common():
    print(f"  {field}: {count}")

print("\nПримеры изменённых ID:")
print(changed_ids[:10])

print("\nПолное содержимое совпадает:", old == new)