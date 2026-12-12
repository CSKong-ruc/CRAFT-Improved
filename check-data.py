import numpy as np
import pandas as pd

for name in ("GoogleLocal", "YouTube", "Flickr", "ML-20M"):
    edge_file = f"data/{name}/{name}.csv"
    edges = pd.read_csv(edge_file, dtype={"src": "int32", "dst": "int32", "split": "int8"})
    negatives = np.load(f"data/{name}/{name}_test_ns.npy", mmap_mode="r")
    time = edges["time"].to_numpy()
    split = edges["split"].to_numpy()
    assert np.all(time[:-1] <= time[1:]), name
    assert np.all(split[:-1] <= split[1:]), name
    counts = np.bincount(split)
    assert negatives.shape == (counts[2], 100), (name, negatives.shape, counts)
    positives = edges.loc[split == 2, "dst"].to_numpy()
    collisions = sum(np.count_nonzero(negatives[i:i + 8192] == positives[i:i + 8192, None])
                     for i in range(0, len(positives), 8192))
    assert collisions == 0, (name, collisions)
    print(name, "splits", counts, "negatives", negatives.shape, negatives.dtype,
          "ranges", edges["src"].min(), edges["src"].max(),
          edges["dst"].min(), edges["dst"].max(), "timestamp", time.dtype, flush=True)
