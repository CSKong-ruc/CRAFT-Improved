"""新实验的三套验证网格与测试方案。只用标准库，不读取旧分数或权重。"""

import math

HEADS = (1, 32)
# 坐标统一为 (alpha, decay, mix)。顺序沿用原实验，MRR 并列时保留第一项。
AXES = {
    "Joint36": (
        (0., .125, .25, .5, 1., 2., 4., 8., 16.),
        (0., .25),
    ),
    "Joint216": (
        (0., .125, .25, .5, .75, 1., 1.5, 2., 3., 4., 8., 16.),
        (0., .025, .05, .1, .15, .25, .5, 1., 2.),
    ),
    "Joint176": (
        (0., .0625, .125, .25, .5, .75, 1., 2., 4., 8., 16.),
        (0., .01, .05, .1, .25, .5, 1., 2.),
    ),
}
GRIDS = {
    name: [(a, d, m) for m in (False, True) for d in decays for a in alphas]
    for name, (alphas, decays) in AXES.items()
}
# A = 结构分，B = 混合采样，C = 时间衰减。
TEMPORAL = {"Baseline": (0., False), "B": (0., True), "C": (.25, False), "BC": (.25, True)}


def score_key(negatives, alpha, decay, mix):
    """α=0 时两种头均不参与计算，所有配置复用同一份纯主干得分。"""
    return negatives if alpha else 0, alpha, decay, mix


def grid_keys():
    """三套网格中重合的项只算一次。"""
    return list(dict.fromkeys(
        score_key(n, *point)
        for grid in GRIDS.values() for n in HEADS for point in grid
    ))


def validation_cells(scores):
    cells = []
    for grid, points in GRIDS.items():
        for n in HEADS:
            best = max(points, key=lambda point: scores[score_key(n, *point)])
            for point in points:
                alpha, decay, mix = point
                cells.append(dict(
                    grid=grid, negatives=n, alpha=alpha, decay=decay, mix=mix,
                    mrr=scores[score_key(n, *point)], selected=point == best,
                ))
    return cells


def locked_plan(cells):
    """仅凭验证记录确定全部测试项，拒绝缺项、重叠格不一致和擅改的选择。"""
    scores = {}
    for row in cells:
        key = score_key(row["negatives"], row["alpha"], row["decay"], row["mix"])
        value = row["mrr"]
        if not math.isfinite(value) or not 0. < value <= 1. or scores.setdefault(key, value) != value:
            raise ValueError("Invalid or inconsistent validation MRR")
    if set(scores) != set(grid_keys()) or validation_cells(scores) != cells:
        raise ValueError("Validation grid or selected configuration changed")

    plan = []

    def add(method, n, alpha, decay, mix):
        plan.append(dict(method=method, negatives=n, alpha=alpha, decay=decay, mix=mix))

    for method, (d, m) in TEMPORAL.items():
        add(method, 0, 0., d, m)
    for n in HEADS:
        add("GraphHead", n, 1., 0., False)
        for row in cells:
            if row["selected"] and row["negatives"] == n:
                add(row["grid"], n, row["alpha"], row["decay"], row["mix"])

        # 附录 C 只用原版采样、无衰减的 36 格首行选择 α，跨四种时序条件固定。
        reference = max(AXES["Joint36"][0], key=lambda a: scores[score_key(n, a, 0., False)])
        for label, (d, m) in TEMPORAL.items():
            method = "A" if label == "Baseline" else "A" + label
            add(method, n, 1., d, m)
            add("Selected" + method, n, reference, d, m)

    # 报告第 8.1 节的补充对照，关闭结构分，在 216 格中只选时序参数。
    temporal = max((p for p in GRIDS["Joint216"] if p[0] == 0.), key=lambda p: scores[(0, *p)])
    add("Temporal216", 0, *temporal)
    return plan
