import numpy as np


def bearing_split(rows):
    meta = [r.get("meta", {}) for r in rows]
    if any(not isinstance(m.get("bearing"), str) or type(m.get("snapshot")) is not int for m in meta):
        return None, None
    groups = np.array([m["bearing"] for m in meta])
    probe = np.array([((m["snapshot"] - 1) // 8) % 5 == 2 for m in meta])
    if not np.any(probe) or set(groups[~probe]) != set(groups):
        return groups, None
    return groups, probe


def bearing_diagnostic(groups, labels, before, after):
    changes = []
    for key in np.unique(groups):
        mask = groups == key
        parent, child = (np.sqrt(np.mean((p[mask] - labels[mask]) ** 2)) for p in (before, after))
        changes.append(float((parent - child) / max(parent, 1e-9)))
    return {"bearings": len(changes), "probe_rows": len(labels), "improved": sum(g > 0 for g in changes),
            "median_relative_gain": float(np.median(changes)), "min_relative_gain": float(min(changes)), "passes": 2}


def skill_order(actions, summary):
    values = {action: [0., 2.] for action in actions}
    for row in summary:
        if row["action"] in values:
            weight = 1. if row["scope"] == "current" else .25
            values[row["action"]][0] += weight * (2 * row["eligible"] - row["seen"])
            values[row["action"]][1] += weight * row["seen"]
    return sorted(actions, key=lambda a: values[a][0] / values[a][1], reverse=True)
