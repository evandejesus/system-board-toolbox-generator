# import torch
# import numpy as np
import sqlite3
import re
import os

HOLD_PATTERN = re.compile(r'p(\d+)r(12|13|14|15)')
holdAlphabet = set()

def validate_climb(climb):
    tokens = HOLD_PATTERN.findall(climb)
    if len(tokens) < 2:
        return False

    hold_ids = [int(hid) for hid, _ in tokens]
    hold_types = [int(t) for _, t in tokens]

    # Hold ID range check
    for hid in hold_ids:
        if not (1073 <= hid <= 1599):
            return False

    # Required semantic constraints
    if 12 not in hold_types:  # start
        return False

    if 14 not in hold_types:  # finish
        return False

    return True

def tokenize(climb):
    tokens = re.findall(r'p\d+r(?:12|13|14|15)', climb)
    for t in tokens:
        holdAlphabet.add(t)
    return tokens


db_file = os.path.join(os.path.dirname(__file__), "boardlib/kilter.db")
conn = sqlite3.connect(db_file)
conn.row_factory = sqlite3.Row
curr = conn.execute("SELECT c.*, ROUND(cs.difficulty_average) as diff FROM climbs c INNER JOIN climb_stats cs ON c.uuid = cs.climb_uuid WHERE cs.difficulty_average <= 30 AND layout_id = 1 AND c.angle IS NOT NULL and c.angle != 0 ORDER BY cs.difficulty_average ASC;")

with open("climbs.txt", "w") as f:
    for row in curr.fetchall():
        climb_str = row["frames"]
        if validate_climb(climb_str):
            climb_str = f'<G={int(row["diff"])}><A={row["angle"]}><M={True if row["is_nomatch"] else False}>|CLIMB|{climb_str}\n'
            f.write(climb_str)
            tokenize(climb_str)

print(f"Unique holds: {len(holdAlphabet)}")
