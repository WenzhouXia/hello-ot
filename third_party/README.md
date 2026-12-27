# Optional third-party experiment baselines

The `hello_ot` wheel does not contain third-party experiment implementations.

To run the optional HiRef exactness baseline, clone its official repository:

```bash
git clone https://github.com/raphael-group/HiRef third_party/HiRef
```

The adapter uses the upstream torch implementation under `third_party/HiRef/src`.
The upstream repository currently does not expose a license file, so its source
is fetched directly by users rather than redistributed by HELLO.

## MSGW (Houry, Feydy and Vialard, ICML 2026)

The [GW adapter](../paper_experiments_gw/common/msgw.py) imports the official
implementation from a separate checkout. The pinned revision has no license
file. Keep the upstream code and mesh assets outside the distributed package.

```bash
git clone https://github.com/guillaumeHoury/egw-solvers.git third_party/egw_solvers
git -C third_party/egw_solvers checkout bb5f80afc399aa12a12d3b44a4c5f8ab704fa4af
```

See the [shape pilot](../experiments/gw/cnt_shapes/README.md) for dependencies,
preprocessing and the comparison on shared embeddings.
