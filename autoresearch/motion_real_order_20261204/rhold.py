"""Part 3 of the real-order study (PLAN_C.md): echo-train weights and states that come from a FILE -- not from the
motion truth and not from learning.

    m2.mode "hold"    the file's weights w (0 or 1 per echo train) from the first iteration on, never recomputed
    m3.mode "given"   the file's states (boundaries; state 0 = the state of the reference train) with the file's
                      poses from the first iteration on, never learned -- the mechanism of the truth states of arm
                      Op (second version), only the source of the states and poses differs

The file (cfg["given_path"]) is written on the server by hold_prep.py (the scout: the segment found by the junction
rule is held out) and by hold_reg.py (the refit: the pose registered against the scout). A run in these modes has
an empty truth_path, so its trainer process cannot read the motion truth.

Pure functions first (numpy only); install(mpatch) extends the second version's runtime patch in place, after
rdetect.install. Without the two modes nothing changes. The second version's files are not changed.
"""
import json
from pathlib import Path

import numpy as np

M2_NEW, M3_NEW = "hold", "given"


def load_given(path, n_trains, ref_train):
    """(file content, weights). The file must belong to this schedule and keep the reference train."""
    g = json.loads(Path(path).read_text())
    assert int(g["n_trains"]) == int(n_trains) and int(g["ref_train"]) == int(ref_train), \
        f"{path}: written for another schedule"
    w = np.asarray(g["w"], dtype=np.float64)
    assert w.shape == (int(n_trains),) and np.isin(w, (0.0, 1.0)).all(), "w: 0 or 1 for every echo train"
    assert w[int(ref_train)] == 1.0, "the reference echo train cannot be held out"
    return g, w


def given_poses(g, n_states):
    """The file's poses in the run's numbering (state 0 = reference, identity): [{theta_deg, t_mm}, ...]."""
    poses = g["poses"]
    assert len(poses) == int(n_states), "one pose per state"
    out = []
    for k, p in enumerate(poses):
        th, t = [float(v) for v in p["theta_deg"]], [float(v) for v in p["t_mm"]]
        assert len(th) == 3 and len(t) == 3 and np.isfinite(th + t).all(), p
        assert k > 0 or not (np.any(th) or np.any(t)), "the reference state's pose is the identity"
        out.append(dict(theta_deg=th, t_mm=t))
    return out


def given_boundaries(g, n_trains, max_states):
    b = sorted(int(x) for x in g["boundaries"])
    assert b and len(set(b)) == len(b) and all(0 < x < int(n_trains) for x in b), f"boundaries {b}"
    assert len(b) + 1 <= int(max_states), "the file has more states than m3.max_states"
    return b


def rigid_of(pose):
    """{theta_deg (axis-angle vector, degrees), t_mm} -> geom.Rigid (the convention of pose_probe.xpose)."""
    import geom
    return geom.Rigid(geom.rotmat(np.deg2rad(np.asarray(pose["theta_deg"], dtype=np.float64))),
                      np.asarray(pose["t_mm"], dtype=np.float64))


# ------------------------------------------------------------------------------------------- the runtime patch
def install(mpatch):
    """Extend the second version's mpatch module in place (idempotent)."""
    if getattr(mpatch, "_rhold_installed", False):
        return
    if M2_NEW not in mpatch.M2_MODES:
        mpatch.M2_MODES = (*mpatch.M2_MODES, M2_NEW)
    if M3_NEW not in mpatch.M3_MODES:
        mpatch.M3_MODES = (*mpatch.M3_MODES, M3_NEW)
    orig_validate = mpatch.validate

    def validate(cfg):
        cfg = orig_validate(cfg)
        m2, m3 = cfg["m2"], cfg["m3"]
        hold, given = m2["mode"] == M2_NEW, (m3 is not None and m3["mode"] == M3_NEW)
        if hold or given:
            assert cfg.get("given_path"), "the modes hold / given need given_path"
            assert not cfg["truth_path"], "a run on given weights or states must not get the motion truth"
        if given:
            assert hold, "given states come with given weights (m2.mode hold)"
        return cfg

    mpatch.validate = validate
    MM = mpatch.MMState
    orig = dict(init=MM.__init__, record=MM.record, record_m3=MM.record_m3)

    def __init__(self, cfg, train_of, n_trains, truth=None, ref_train=None):
        orig["init"](self, cfg, train_of, n_trains, truth, ref_train)
        self.given, self.given_path, self.given_poses = None, None, None
        hold = self.mode == M2_NEW
        given = self.m3 is not None and self.m3["mode"] == M3_NEW
        if not (hold or given):
            return
        assert truth is None, "a run on given weights or states must not get the motion truth"
        assert ref_train is not None, "the given file is checked against the reference echo train"
        self.given_path = str(cfg["given_path"])
        self.given, self.w = load_given(self.given_path, self.n, ref_train)
        if given:
            self.boundaries = given_boundaries(self.given, self.n, self.m3["max_states"])
            self.state_of_train = mpatch.relabel_states(self.n, self.boundaries, ref_train)
            self.n_states = len(self.boundaries) + 1
            self.given_poses = given_poses(self.given, self.n_states)
            self.init_poses = self.given_poses

    def record(self):
        rec = orig["record"](self)
        if self.given is not None:
            rec["given"] = dict(path=self.given_path, kind=self.given.get("kind"), source=self.given.get("source"))
        return rec

    def record_m3(self, final_poses=None):
        rec = orig["record_m3"](self, final_poses)
        if rec is not None and self.m3["mode"] == M3_NEW:
            rec["given_poses"] = self.given_poses
        return rec

    MM.__init__, MM.record, MM.record_m3 = __init__, record, record_m3
    orig_install = mpatch.install

    def install_cfg(cfg):
        """The second version's install, then (mode given) the file's poses put on the adapter right after the
        second version's setup has built it. Every adapter parameter is frozen there, so the poses never learn."""
        res = orig_install(cfg)
        m3 = cfg["m3"]
        if m3 is not None and m3["mode"] == M3_NEW:
            import torch
            import trainers.joint_trainer as JT

            J = JT.JointTrainer
            setup = J._setup_optimizer

            def setup_given(self):
                setup(self)
                st, ad = self._mm, self.motion
                with torch.no_grad():
                    for k in range(1, st.n_states):
                        ad.set_segment_pose(k, rigid_of(st.given_poses[k]))
                assert not any(p.requires_grad for p in ad.parameters()), "a given pose must stay fixed"
                print(f"[mm] M3: given states, boundaries {st.boundaries}, trains per state "
                      f"{[int((st.state_of_train == k).sum()) for k in range(st.n_states)]}, poses fixed: "
                      f"{json.dumps(st.given_poses[1:])}", flush=True)

            J._setup_optimizer = setup_given
        return res

    mpatch.install = install_cfg
    mpatch._rhold_installed = True
