import csv
import json

import pytest

import check_exercise4 as ex4
import part_graphs as pg


@pytest.fixture(scope="module")
def small_out(tmp_path_factory):
    """out/ layout with a 5-part dataset (one per feature type), seed 4."""
    out = tmp_path_factory.mktemp("out")
    root = out / "data" / "part_graphs"
    data_list, rows, _ = pg.generate(seed=4, n_families=5, n_variants=1, pitch=0.3)
    path = root / "processed" / pg.dataset_filename(4, 5)
    path.parent.mkdir(parents=True)
    pg.PartGraphDataset.save(data_list, str(path))
    (root / "meta.json").write_text(json.dumps(dict(n_families=5, n_variants=1, pitch_mm=0.3)))
    (out / "tables").mkdir()
    with (out / "tables" / "part_graphs_params.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    return out


def test_block_checks():
    v = {name: value for _, name, value in ex4.check_block()}
    assert v["block nodes (faces)"] == 6
    assert v["block directed edges in PyG"] == 24
    assert v["block undirected edges (shared B-rep edges)"] == 12
    assert v["edge_index is undirected"] == 1
    assert v["min node degree"] == v["max node degree"] == 4
    assert v["min dihedral angle, deg"] == pytest.approx(90.0)
    assert v["max dihedral angle, deg"] == pytest.approx(90.0)
    assert v["convex edges (directed)"] == 24
    assert v["concave edges (directed)"] == v["smooth edges (directed)"] == 0


def test_leakage_checks(small_out):
    rows = ex4.check_leakage(small_out / "data" / "part_graphs", seed=4, n_rebuild=5)
    v = {name: value for _, name, value in rows}
    assert v["feature names that name an outcome"] == 0
    assert v["z_true or noise stored on the graphs"] == 0
    assert v["max |data.y - params-table y|"] < 1e-6
    gaps = [value for _, name, value in rows if name.startswith("min over")]
    assert len(gaps) == 2 and min(gaps) > 1e-3
    rebuilt = next(value for name, value in v.items() if name.startswith("max |rebuilt"))
    assert rebuilt == 0.0
    assert v["parts whose y changes when the noise is redrawn"] == 5


def test_main_writes_table(small_out):
    ex4.main(["--seed", "4", "--outdir", str(small_out)])
    text = (small_out / "tables" / "exercise4_checks.csv").read_text()
    assert text.startswith("check,quantity,value") and "block nodes" in text
