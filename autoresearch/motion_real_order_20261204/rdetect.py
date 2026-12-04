"""Part 2 of the real-order study (PLAN_B.md): the junction detector (arm Bj) and the known-boundary arm (Ob) on top
of the second version's M2 / M3 (mpatch.MMState).

Under an order that walks along kz, the echo trains of one head pose form one block of k-space; the model takes the
block's shift up as image content and only the two trains where two blocks meet keep a high residual. Bj turns such
junctions into states: trains j-1 and j, both off the rim and both with z >= zb, mark a junction at j; segments
shorter than min_len between junctions are brief excursions (weight 0 from then on, merged into the previous long
segment); the long segments become states whose poses are learned from zero. Ob opens the states at the truth's
boundaries instead (only the boundaries, not the truth's poses or weights).

Both arms leave the rim trains out of M2's statistic: a train whose mean normalised k-space radius is >= m2.rim lies
on the rim of the elliptical support, where the shell-normalised residual is biased (part 1, RESULTS.md section 2).
Its z is 0 and it is never down-weighted.

Pure functions first (numpy only); install(mpatch) teaches the second version's runtime patch the two M3 modes
"boundary" and "junction" and the key m2.rim inside the trainer's process (rpatch.py). Without m2.rim and with the
second version's M3 modes, MMState behaves exactly as before. The second version's files are not changed.
"""
import numpy as np

NEW_MODES = ("boundary", "junction")


def train_radius(train_of, n_trains):
    """Mean normalised (ky, kz) radius of every echo train: 0 at the centre, 1 at the rim of the ky-kz grid (the
    radius of M2's shells, weights._radius)."""
    train_of = np.asarray(train_of)
    n1, n2 = train_of.shape
    ky, kz = np.meshgrid(np.arange(n1) - n1 // 2, np.arange(n2) - n2 // 2, indexing="ij")
    r = np.sqrt((ky / (n1 / 2.0)) ** 2 + (kz / (n2 / 2.0)) ** 2)
    ok = train_of >= 0
    cnt = np.bincount(train_of[ok], minlength=int(n_trains))
    return np.bincount(train_of[ok], weights=r[ok], minlength=int(n_trains)) / np.maximum(cnt, 1)


def rim_trains(train_of, n_trains, thr):
    """Boolean per train: mean normalised radius >= thr."""
    return train_radius(train_of, n_trains) >= float(thr)


def junctions(z, rim, zb):
    """Junctions: positions j (the first train after it) where trains j-1 and j are both off the rim with z >= zb.
    Returns (positions, strengths); the strength of a junction is the smaller z of its two trains."""
    z = np.asarray(z, dtype=np.float64)
    hi = ~np.asarray(rim, dtype=bool) & np.isfinite(z) & (z >= float(zb))
    js = np.flatnonzero(hi[:-1] & hi[1:]) + 1
    return [int(j) for j in js], [float(min(z[j - 1], z[j])) for j in js]


def junction_states(z, rim, zb, min_len, max_states):
    """The junction rule. Junctions split the scan into segments; a segment shorter than min_len is an excursion
    (its trains get weight 0) and joins the previous long segment (the next one at the start of the scan); every long
    segment is a state. With more long segments than max_states, the weakest junction is dropped until they fit.
    Returns dict(boundaries = first train of every state after the first, excursion = trains at weight 0,
    junctions = all junctions found, kept = the junctions used, degenerate = no long segment at all (then nothing
    is changed))."""
    n = len(z)
    js, strength = junctions(z, rim, zb)
    keep = list(zip(js, strength))
    while True:
        cuts = [0] + [j for j, _ in keep] + [n]
        segs = list(zip(cuts[:-1], cuts[1:]))
        is_long = [b - a >= int(min_len) for a, b in segs]
        if sum(is_long) <= int(max_states) or not keep:
            break
        keep.remove(min(keep, key=lambda x: x[1]))
    out = dict(junctions=js, kept=[j for j, _ in keep], boundaries=[], excursion=[], degenerate=False)
    if not any(is_long):
        out["degenerate"] = True
        return out
    label, last = [], None
    first_long = is_long.index(True)
    for i in range(len(segs)):
        if is_long[i]:
            last = i
        label.append(first_long if last is None else last)
    out["boundaries"] = [int(segs[i][0]) for i in range(1, len(segs)) if label[i] != label[i - 1]]
    out["excursion"] = [int(t) for i, (a, b) in enumerate(segs) if not is_long[i] for t in range(a, b)]
    return out


def min_len_of(m3, n_trains):
    """The second version's minimum segment length (weights.changepoints): ceil(min_frac * n), at least 2."""
    return max(int(np.ceil(float(m3["min_frac"]) * int(n_trains))), 2)


def truth_boundaries(truth):
    raw = np.asarray(truth["state_of_train"], dtype=np.int64)
    return [int(b) for b in np.flatnonzero(np.diff(raw)) + 1]


# ------------------------------------------------------------------------------------------- the runtime patch
def install(mpatch):
    """Extend the second version's mpatch module in place (idempotent)."""
    if getattr(mpatch, "_rdetect_installed", False):
        return
    import weights

    mpatch.M3_MODES = tuple(mpatch.M3_MODES) + tuple(m for m in NEW_MODES if m not in mpatch.M3_MODES)
    orig_validate = mpatch.validate

    def validate(cfg):
        cfg = orig_validate(cfg)
        m2, m3 = cfg["m2"], cfg["m3"]
        if m2.get("rim") is not None:
            assert 0.0 < float(m2["rim"]) <= 1.5, m2["rim"]
        if m3 is not None and m3["mode"] in NEW_MODES:
            assert m2.get("rim") is not None, "the part-2 arms leave the rim trains out (m2.rim)"
            assert m2["mode"] == "adaptive", "the part-2 arms keep M2's adaptive weights"
            assert m3["mode"] != "junction" or float(m3.get("zb", 0)) > 0, "the junction rule needs m3.zb"
            assert m3["mode"] != "boundary" or cfg["truth_path"], "the known-boundary arm needs the motion truth"
        return cfg

    mpatch.validate = validate
    MM = mpatch.MMState
    orig = dict(init=MM.__init__, step=MM.step, detect=MM.detect, record=MM.record, record_m3=MM.record_m3)

    def __init__(self, cfg, train_of, n_trains, truth=None, ref_train=None):
        orig["init"](self, cfg, train_of, n_trains, truth, ref_train)
        thr = self.m2.get("rim")
        self.rim = rim_trains(self.train_of, self.n, thr) if thr is not None else np.zeros(self.n, dtype=bool)
        self.excursion = np.zeros(self.n, dtype=bool)
        self.junction_rec = None
        # only the known-boundary arm may see the truth, and only its boundaries
        self._truth_boundaries = (truth_boundaries(truth) if (self.m3 is not None and self.m3["mode"] == "boundary")
                                  else None)

    def _statistic(self, e2d_fn):
        e2d, sampled = e2d_fn()
        self.rho = weights.train_stat(e2d, sampled, self.train_of, self.n, self.shells,
                                      kind=self.m2.get("stat", mpatch.M2_STAT))
        rho = np.where(self.rim, np.nan, self.rho) if self.rim.any() else self.rho
        self.z = weights.robust_z(rho, self.state_of_train)          # within each state; rim trains: z = 0
        self._rho_it = self.it

    def step(self, e2d_fn):
        changed = orig["step"](self, e2d_fn)
        if self.excursion.any():
            w = np.where(self.excursion, 0.0, self.w)
            if not np.array_equal(w, self.w):
                self.w, changed = w, True
            if self.history and self.history[-1]["it"] == self.it:
                self.history[-1].update(n_down=int((self.w < 1.0).sum()), w_sum=float(self.w.sum()))
        return changed

    def detect_due(self):
        return (self.m3 is not None and self.m3["mode"] in ("detect",) + NEW_MODES and self.detected_at is None
                and self.it == int(self.m3["at"]))

    def detect(self, e2d_fn, shift_fn=None):
        if self.m3["mode"] not in NEW_MODES:
            return orig["detect"](self, e2d_fn, shift_fn)
        if self._rho_it != self.it:
            self._statistic(e2d_fn)
        if self.m3["mode"] == "boundary":
            res = dict(junctions=None, kept=None, boundaries=list(self._truth_boundaries), excursion=[],
                       degenerate=False)
        else:
            res = junction_states(self.z, self.rim, float(self.m3["zb"]), min_len_of(self.m3, self.n),
                                  int(self.m3["max_states"]))
        self.junction_rec = dict(res, it=int(self.it), rim=[int(i) for i in np.flatnonzero(self.rim)],
                                 z=[round(float(v), 4) for v in self.z])
        self.detected_at, self.boundaries = self.it, list(res["boundaries"])
        self.excursion = np.zeros(self.n, dtype=bool)
        self.excursion[np.asarray(res["excursion"], dtype=np.int64)] = True
        if not self.boundaries:
            if self.excursion.any():
                self.w = np.where(self.excursion, 0.0, self.w)
            return []
        self.state_of_train = mpatch.relabel_states(self.n, self.boundaries, self.ref_train)
        self.n_states = len(self.boundaries) + 1
        self.w = np.where(self.excursion, 0.0, 1.0)
        self._version += 1
        return list(range(1, self.n_states))

    def record(self):
        rec = orig["record"](self)
        rec["rim"] = [int(i) for i in np.flatnonzero(self.rim)]
        rec["settings"]["rim"] = self.m2.get("rim")
        return rec

    def record_m3(self, final_poses=None):
        rec = orig["record_m3"](self, final_poses)
        if rec is not None and self.m3["mode"] in NEW_MODES:
            rec["settings"]["zb"] = self.m3.get("zb")
            rec["junction"] = self.junction_rec
            rec["excursion"] = [int(i) for i in np.flatnonzero(self.excursion)]
        return rec

    MM.__init__, MM._statistic, MM.step, MM.detect_due, MM.detect = __init__, _statistic, step, detect_due, detect
    MM.record, MM.record_m3 = record, record_m3
    mpatch._rdetect_installed = True
