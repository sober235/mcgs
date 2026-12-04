"""The real echo-train order of the hyw T2W scan as an acquisition order of the motion simulator.

schedule.build (first version) knows "linear" and "interleaved"; install() adds order "real": every phase-encode point
of the support gets the echo train in which the scanner acquired it (t2_order_hyw.csv.gz, first repeat of every train;
the second repeat follows one TR later on the same path, so a train stands for both averages). The simulator's
support equals the raw positions index for index (ky unchanged, kz = raw kz - 44; checked 2026-12-04: 35014 points,
no flip), which build_real asserts. numpy only."""
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
TABLE = HERE / "t2_order_hyw.csv.gz"
KZ0 = 44                       # raw partition index of simulator kz 0 (raw imaging partitions 44..219, centre 132)
ETL_REAL = 315


def load_table(table=TABLE):
    """(train, echo, ky, kz, flag) of every raw line, file order (gzip CSV written by probe_t2_order.py)."""
    a = np.loadtxt(table, delimiter=",", skiprows=1, dtype=np.int64)
    assert a.ndim == 2 and a.shape[1] == 5, a.shape
    return tuple(a[:, i] for i in range(5))


def real_positions(table=TABLE):
    """(ky, kz on the simulator grid, distinct train 0..111, echo) of the first repeat of every imaging train."""
    tr, ec, ky, kz, fl = load_table(table)
    noise = (ky == 0) & (kz == 0) & (tr == 0)
    prescan = (fl == 1) & (tr == 0)
    first = ~noise & ~prescan & (tr % 2 == 0)
    return ky[first], kz[first] - KZ0, tr[first] // 2, ec[first]


def build_real(support, k_seg, table=TABLE):
    """Schedule dict with the keys of schedule.build, trains in the scanner's order."""
    support = np.asarray(support, dtype=bool)
    y, z, t, _ = real_positions(table)
    grid = np.full(support.shape, -1, dtype=np.int32)
    grid[y, z] = t
    assert np.array_equal(grid >= 0, support), \
        f"support differs from the raw positions: {int((support & (grid < 0)).sum())} / {int(((grid >= 0) & ~support).sum())}"
    n_trains = int(t.max()) + 1
    train_of = grid
    seg_of = np.where(train_of >= 0, train_of * k_seg // n_trains, -1).astype(np.int32)
    centre = (support.shape[0] // 2, support.shape[1] // 2)
    assert support[centre], "the k-space centre is not inside the support"
    frac = np.arange(n_trains, dtype=np.float64) / max(n_trains - 1, 1)
    return dict(train_of=train_of, seg_of=seg_of, n_trains=n_trains, ref_train=int(train_of[centre]),
                ref_seg=int(seg_of[centre]), train_time_frac=frac,
                seg_of_train=(np.arange(n_trains) * k_seg // n_trains).astype(np.int32))


def install():
    """Teach schedule.build the order "real" (idempotent). schedule must be importable (the first version's folder
    on sys.path, which mcommon does)."""
    import schedule
    if getattr(schedule.build, "_real_order", False):
        return
    orig = schedule.build

    def build(support, k_seg=None, etl=None, order="linear"):
        if order == "real":
            return build_real(support, k_seg if k_seg is not None else schedule.K_SEG)
        kw = {}
        if k_seg is not None:
            kw["k_seg"] = k_seg
        if etl is not None:
            kw["etl"] = etl
        return orig(support, order=order, **kw)

    build._real_order = True
    build.__doc__ = orig.__doc__ + "\n\nThis study adds order \"real\" (rorder.build_real)."
    schedule.build = build
