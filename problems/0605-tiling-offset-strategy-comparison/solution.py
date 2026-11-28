import numpy as np


def compare_tiling_offsets(
    states, num_tilings, tiles_per_dim, state_low, state_high, strategy
):
    tiles = np.asarray(tiles_per_dim, dtype=int)
    low = np.asarray(state_low, dtype=float)
    high = np.asarray(state_high, dtype=float)
    widths = (high - low) / tiles

    if strategy == "uniform":
        units = np.ones(tiles.size)
    elif strategy == "asymmetric":
        units = 2 * np.arange(tiles.size) + 1
    else:
        raise ValueError(f"Unknown offset strategy: {strategy}")

    if len(states) == 0:
        return [], []

    states = np.asarray(states, dtype=float)
    grid_shape = tuple(tiles.tolist())
    tiles_per_tiling = int(np.prod(tiles))
    active = np.empty((len(states), num_tilings), dtype=int)

    for t in range(num_tilings):
        offsets = t * units * widths / num_tilings

        # 算出所有状态在第 t 层的格子坐标。
        coords = np.floor((states - low + offsets) / widths)
        coords = np.clip(coords, 0, tiles - 1).astype(int)

        # 把多维坐标按行优先顺序转成编号，再加上层偏移。
        local_indices = np.ravel_multi_index(tuple(coords.T), grid_shape, order="C")
        active[:, t] = local_indices + t * tiles_per_tiling

    similarity = [
        [
            round(np.count_nonzero(a == b) / num_tilings, 4)
            for b in active
        ]
        for a in active
    ]

    return active.tolist(), similarity