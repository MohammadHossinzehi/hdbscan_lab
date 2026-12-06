# hdbscan_lab

HDBSCAN built from first principles in NumPy: core distances, the mutual reachability minimum spanning tree, the single linkage dendrogram, the condensed cluster tree, excess of mass cluster selection, membership probabilities and GLOSH outlier scores. Classic DBSCAN and DBSCAN* sit on top of the same hierarchy, and every stage is checked against an independent brute force oracle. The only dependency is NumPy.

```
$ python -m hdblab demo
dataset=varied  n=600  min_cluster_size=15
+------------------------------------------------------------------------+
|                                                  xx                    |
|       .          o        o .                  x         xx            |
|                ooooo                      x   xxxxxxxxxxxxxxx  x       |
|                ooooo      o              xx   x xxxxxxxxx xxx   xx     |
|                                 +++++++                    .          .|
|          .                +  + ++++++++++                    .         |
|    .      .                   + ++++++++++                             |
|                                 +++++ ++  +        .                   |
+------------------------------------------------------------------------+
HDBSCAN found 3 clusters, 28 noise points, ARI vs truth = 0.906

DBSCAN needs one global radius. Sweeping it on the same data:
     eps  clusters  noise     ARI
   0.490         3    234   0.684
   0.789         3    117   0.820
   1.110         3     74   0.900
   2.200         3     37   0.930
   3.712         2     11   0.483
   5.532         1      2   0.003
```

(plot trimmed; the real one is 24 rows tall)

## Why this exists

DBSCAN is the classic answer to "find clusters of any shape and tell me what is noise", but it asks for one global radius `eps`. Real data rarely has one density. In the demo above the three blobs have spreads of 0.25, 0.8 and 1.6: a radius small enough to keep the tight blob clean throws away a third of the diffuse one as noise, and a radius large enough for the diffuse blob merges everything. DBSCAN can match HDBSCAN here only if you sweep `eps` while peeking at the ground truth, and the good window is narrow.

HDBSCAN removes that knob. It effectively runs DBSCAN at every radius at once, arranges the results into a tree, and picks the clusters that persist longest across scales. You give it one intuitive number, the smallest group you would call a cluster, and it gives back labels, a confidence for each point and an outlier score.

Libraries hide all of this behind `fit`. This repo is the readable version: each stage is a short function you can inspect, and the test suite proves each one against a slow reference implementation.

## The pipeline

| Stage | File | What happens |
|---|---|---|
| Core distances | `distances.py` | Distance to the `min_samples`th nearest neighbour, the point itself counting as the first. Computed in row chunks, so memory stays linear. |
| Mutual reachability MST | `mst.py` | `mreach(a,b) = max(core(a), core(b), d(a,b))`. Prim's algorithm on the implicit complete graph: O(n^2) time, O(n) memory, no distance matrix. |
| Single linkage tree | `mst.py` | Sort MST edges, merge with union find, emit a SciPy style linkage matrix. |
| Condensed tree | `hierarchy.py` | Walk the dendrogram top down in density `lambda = 1/d`. A split counts only when both sides have `min_cluster_size` points; anything smaller is points falling out of the parent. |
| Stability | `hierarchy.py` | Excess of mass: each point contributes `lambda_out - lambda_birth` to the cluster it leaves. |
| Selection | `hierarchy.py` | Excess of mass (bottom up dynamic program over the cluster tree) or leaf selection, optionally with a `cluster_selection_epsilon` floor that merges clusters which only split at tiny distances. |
| Labels and scores | `hierarchy.py` | Membership probability is a point's lambda relative to the densest point in its cluster. GLOSH outlier score is `1 - lambda_point / lambda_max` of the cluster it fell out of. |
| DBSCAN* | `dbscan.py` | Cutting the MST at any `eps` gives DBSCAN* clusters for free, so `model.dbscan_labels(eps)` answers every radius without refitting. |

## Quick start

```bash
pip install numpy            # the only dependency
python -m hdblab demo                                   # varied densities plus background noise
python -m hdblab demo --dataset moons --min-cluster-size 10
python -m hdblab tree --dataset nested --min-cluster-size 20
python -m hdblab cluster points.csv --min-cluster-size 25 --out labels.csv
```

`cluster` reads a numeric CSV (an optional header line is skipped) and writes `label,probability,outlier_score` for every row; noise is label `-1`. `pip install .` also installs an `hdblab` command.

The `tree` command prints the condensed tree, which is the best way to understand a result:

```
cluster 500: 500 pts, born at d=inf, stability=139.3
  cluster 501: 400 pts, born at d=3.589, stability=73.04
    cluster 503: 250 pts, born at d=2.168, stability=144  <== selected
      cluster 505: 185 pts, born at d=0.9548, stability=18.31
        cluster 507: 47 pts, born at d=0.866, stability=9.935
        cluster 508: 111 pts, born at d=0.866, stability=30.85
      cluster 506: 21 pts, born at d=0.9548, stability=3.165
    cluster 504: 150 pts, born at d=2.168, stability=447.2  <== selected
  cluster 502: 100 pts, born at d=3.589, stability=280.2  <== selected
```

Cluster 503 (the ring, stability 144) beats the best its descendants can offer together (about 44), so the ring is kept whole instead of being shattered into arcs. That single comparison, repeated up the tree, is excess of mass selection.

### As a library

```python
from hdblab import HDBSCAN
from hdblab.datasets import varied_density

X, y = varied_density(seed=0)
model = HDBSCAN(min_cluster_size=15).fit(X)

model.labels_            # cluster id per point, -1 for noise
model.probabilities_     # membership strength in [0, 1]
model.outlier_scores_    # GLOSH, near 1 means isolated
model.condensed_tree_    # parent / child / lambda_val / child_size arrays
model.dbscan_labels(1.1) # DBSCAN* at radius 1.1, no refit
```

Options: `min_samples` (smoothing, defaults to `min_cluster_size`), `metric` (`euclidean`, `manhattan`, `chebyshev`, `cosine`), `cluster_selection_method` (`eom` or `leaf`), `cluster_selection_epsilon`, and `allow_single_cluster`.

## Testing

```bash
python -m unittest discover -s tests
```

25 tests, under half a second. The interesting ones compare against oracles in `tests/oracles.py`, which share no code with the library:

1. **MST**: total weight equals Kruskal on the dense mutual reachability matrix, for several `min_samples`.
2. **Dendrogram**: merge heights equal an O(n^3) naive agglomerative clustering that literally recomputes the closest pair of clusters each round.
3. **Condensed tree**: a recursive implementation that names clusters by their point *sets* produces exactly the same rows, so labelling choices cannot hide a bug.
4. **Selection**: on every small cluster tree, excess of mass reaches the same total stability as brute force enumeration of all antichains.
5. **DBSCAN***: for several radii and `min_samples`, cutting the MST gives exactly textbook DBSCAN's partition of the core points.
6. **Metamorphic**: labels survive permuting the input rows, translating and uniformly scaling the data.
7. Edge cases: one point, fewer points than `min_cluster_size`, exact duplicates (zero distance, infinite density), a single real cluster, every metric, and the CLI end to end.

ARI is also checked against direct pair counting.

## Design notes

**Ties are real.** Mutual reachability is full of exact ties, since many edges from a point equal its core distance. That makes the single linkage dendrogram non unique, and an early version of the condensed tree oracle "failed" on valid alternative trees. The set based oracle therefore runs with `min_samples=1` (plain distances, tie free on continuous data) where the hierarchy is unique, while the MST and merge height tests, which are tie invariant, run with larger `min_samples`.

**Duplicates.** Zero distance means infinite density. Infinite lambdas are clamped to the densest finite level so stabilities stay finite and duplicates still cluster together.

**Single cluster mode.** When `allow_single_cluster` selects the root, points that fall straight out of it are labelled noise if their GLOSH score exceeds 0.8, meaning their local density is under a fifth of the cluster's peak. On a Gaussian blob with distant outliers this keeps about 97% of the blob and rejects every outlier. The reference library uses a different rule here; this one is easier to reason about and is exposed as `single_cluster_outlier_threshold`.

**Exact Euclidean rows.** The vectorised `|a|^2 + |b|^2 - 2ab` trick loses precision through cancellation, which can reorder near ties. The MST and core distances use direct differences instead.

**Complexity.** O(n^2) time and O(n) memory. A 3000 point fit takes about 0.2 seconds. A KD tree or dual tree Boruvka would be the next step for large n, but would obscure the algorithm.

## References

1. Campello, Moulavi, Sander. *Density Based Clustering Based on Hierarchical Density Estimates*. PAKDD 2013.
2. Campello, Moulavi, Zimek, Sander. *Hierarchical Density Estimates for Data Clustering, Visualization, and Outlier Detection*. TKDD 2015 (GLOSH).
3. McInnes, Healy. *Accelerated Hierarchical Density Clustering*. ICDMW 2017.
4. Malzer, Baum. *A Hybrid Approach To Hierarchical Density Based Cluster Selection*. MFI 2020 (`cluster_selection_epsilon`).
5. Ester, Kriegel, Sander, Xu. *A Density Based Algorithm for Discovering Clusters*. KDD 1996.

## License

MIT
