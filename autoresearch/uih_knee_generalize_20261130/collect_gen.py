#!/usr/bin/env python3
"""collect_gen.py -- generalisation study on the UIH knee (T1 + T2, AF12): one scoring of all methods (CPU).

Per subject and contrast it scores, with ONE function and against ONE reference (the trainer's reference volume,
magnitude, divided by its 99.9th percentile):
  nine comparator methods      <OUT>/arms/topics/knee_sNN_af12/recon/<method>_<T1|FLAIR>_complex.npy  (FLAIR = knee T2)
  GS-single, MC-GS, knee recipe   knee_sNN_gen_geo00875_single_T1 / knee_sNN_gen_geo0_single_T2 / knee_sNN_gen_keep_full
  GS-single, MC-GS, brain recipe  knee_sNN_single_T1 / knee_sNN_single_T2 / knee_sNN_full
  GS-single, MC-GS, knee2 recipe  GS-single as for the knee recipe / knee_sNN_k2fz_frozen_full (knee tuning loop 2,
                                  ../uih_knee_tune2_20261202, frozen 2026-12-04; held-out subjects only)
  GS-single, MC-GS, knee3 recipe  GS-single as for the knee recipe / knee_sNN_k2t1fz_frozen_full in the patched trainer
                                  copy <OUT>/trainer_k2t1 (loop 2, part 2: knee2 + T2-guided directional TV on T1)
  GS-single, MC-GS, knee4 recipe  GS-single as for the knee recipe / knee_sNN_k2s1fz_frozen_full in trainer_k2t1
                                  (loop 2, part 3: knee3 with the T1-guided dTV weight floor on T2 at -0.8)
Scores: head PSNR, SSIM, HFEN = diag_artefact.headonly.score_headonly (the function of fig_knee_11methods.py);
head NMSE = sum_head (|rec| - ref)^2 / sum_head ref^2 with head = headonly.head_mask(ref), the definition used in the
T1 + FLAIR test-set study (collect_stats.py). The comparators' own reference must agree with the trainer's (max
absolute difference < 2e-3) and the two recipes' references must be identical. The score that the trainer logged for
a GS row is compared with the recomputed one.

A volume is scored once and cached under <OUT>/gen/score_cache (key = file name and size). Run it when the chains of
the subjects have ended: a comparator file that is still being written would be read incomplete.

Outputs (MCGS_ARTIFACT_DIR): gen_scores.json, gen_source.csv, gen_table.md. No clock value or duration is read.

  gpu.py run --cpu -- @python autoresearch/uih_knee_generalize_20261130/collect_gen.py 6 7 14 15
"""
import os

for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "24"
import csv      # noqa: E402
import json     # noqa: E402
import sys      # noqa: E402
from pathlib import Path    # noqa: E402

import numpy as np          # noqa: E402

ROOT = Path("/data0/congcong/code/GS/Paired_ARC_GS_general_framework")
sys.path.insert(0, str(ROOT))
from diag_artefact.headonly import head_mask, score_headonly    # noqa: E402

OUT = Path("/data0/congcong/code/GS/3DGS/outputs/codex_artifacts/mcgs_uih_knee_t1t2_20261125")
RES = OUT / "trainer/results_arc"
CACHE = OUT / "gen/score_cache"
ART = Path(os.environ.get("MCGS_ARTIFACT_DIR", "."))
DEV, HELD = 6, (7, 14, 15)
# label, file pattern in the comparator clone (exactly one file may match per contrast)
ARMS = [("Zero-filled", "zf"), ("CG-SENSE", "cgsense"), ("CS-SENSE", "cssense_o200_lam*"),
        ("Joint CS-SENSE", "jcssense_o200_lam*"), ("SPIRiT", "spirit_ks5_lam*"), ("ZS-SSDU", "zsssdu"),
        ("3D-DIP", "dip"), ("3D-INR", "inr"), ("MC-INR", "mcinr")]
# further comparison methods (user, 2026-12-02: at least 11 comparison methods; ZF not counted, GS-single counted),
# from recon_extra.py in <OUT>/arms_extra; the setting of each (per contrast) was chosen on S06 and frozen:
# extra_selected.json = {label: {"method": m, "T1": suffix, "T2": suffix}}
EXTRA_DIR = OUT / "arms_extra"
_SEL = Path(__file__).resolve().parent / "extra_selected.json"
EXTRA = json.load(open(_SEL)) if _SEL.exists() else {}
EDITIONS = {"knee": dict(full="gen_keep", T1="gen_geo00875", T2="gen_geo0"), "brain": dict(full="", T1="", T2=""),
            # knee tuning loop 2 (uih_knee_tune2_20261202, user chose "freeze and verify" 2026-12-04): MC-GS = knee
            # recipe + lambda_dtv 0.01 with dTV weight floor 0; GS-single unchanged (its best settings on S06), so its
            # rows equal those of "knee". No S06 volumes of this recipe exist (S06 was tuned without volumes).
            "knee2": dict(full="k2fz_frozen", T1="gen_geo00875", T2="gen_geo0"),
            # loop 2, part 2 (user 2026-12-04 "First do 1, then do 2."): knee2 + T2-guided directional TV on T1
            # (weight 0.01, floor 0); joint volumes in the patched trainer copy trainer_k2t1 (full_res), GS-single as above
            "knee3": dict(full="k2t1fz_frozen", T1="gen_geo00875", T2="gen_geo0", full_res="trainer_k2t1"),
            # loop 2, part 3 (user 2026-12-04 "continue"): knee3 with dtv_w_floor -0.8 (edge-promoting T1-guided dTV on T2)
            "knee4": dict(full="k2s1fz_frozen", T1="gen_geo00875", T2="gen_geo0", full_res="trainer_k2t1")}
KEYS = ("head_psnr", "head_ssim", "head_nmse", "head_hfen")
LOWER = {"head_psnr": False, "head_ssim": False, "head_nmse": True, "head_hfen": True}
log = lambda *a: print(*a, flush=True)


def exp(si, row, tag):
    return f"knee_s{si:02d}" + (f"_{tag}" if tag else "") + f"_{row}"


def full_npz(si, tags):
    """joint volumes of one edition: in RES, or in the results of the trainer copy named by tags['full_res']"""
    res = OUT / tags["full_res"] / "results_arc" if tags.get("full_res") else RES
    return res / f"{exp(si, 'full', tags['full'])}_volumes.npz"


def score(vol, ref, head):
    s = score_headonly(np.asarray(vol, np.float32), ref)
    d = np.asarray(vol, np.float64)[head] - ref.astype(np.float64)[head]
    return {"head_psnr": float(s["head_psnr"]), "head_ssim": float(s["head_ssim"]), "head_hfen": float(s["head_hfen"]),
            "head_nmse": float((d * d).sum() / (ref.astype(np.float64)[head] ** 2).sum())}


def cached(path, member, fn):
    """score of one stored volume, computed once: the key names the file, its size and the array inside it"""
    import hashlib
    CACHE.mkdir(parents=True, exist_ok=True)
    where = hashlib.sha1(str(path.resolve()).encode()).hexdigest()[:12]     # the subject is in the path, not the name
    key = f"{where}__{path.name}__{member or 'array'}__{path.stat().st_size}.json"
    c = CACHE / key
    if c.exists():
        return json.load(open(c))
    out = fn()
    tmp = c.with_name(c.name + f".tmp{os.getpid()}")
    tmp.write_text(json.dumps(out))
    os.replace(tmp, c)
    return out


def subject(si):
    """{contrast: {method label: scores}}, notes"""
    out, notes = {"T1": {}, "T2": {}}, []
    refs = {}
    for ed, tags in EDITIONS.items():                      # the reference comes from a joint run; both must agree
        p = full_npz(si, tags)
        if p.exists():
            z = np.load(p)
            refs[ed] = {"T1": z["gtT1"].astype(np.float32), "T2": z["gtFL"].astype(np.float32)}
    if not refs:
        return out, [f"S{si:02d}: no joint volumes yet, nothing scored"]
    eds = list(refs)                                        # every recipe must have seen the same reference
    for ed in eds[1:]:
        for c in ("T1", "T2"):
            assert np.array_equal(refs[eds[0]][c], refs[ed][c]), f"S{si:02d} {c}: recipes {eds[0]} and {ed} saw different references"
    ref0 = next(iter(refs.values()))
    rec = OUT / f"arms/topics/knee_s{si:02d}_af12/recon"
    for c, key, fl in (("T1", "T1", "T1"), ("T2", "FL", "FLAIR")):
        sc = float(np.percentile(ref0[c].astype(np.float64), 99.9))
        ref = (ref0[c].astype(np.float64) / sc).astype(np.float32)
        head = head_mask(ref)
        pg = rec / f"gt_{fl}_complex.npy"
        if pg.exists():
            d = float(np.abs(np.abs(np.load(pg)) - ref).max())
            assert d < 2e-3, f"S{si:02d} {c}: comparator reference differs from the trainer reference (max abs {d})"
            notes.append(f"S{si:02d} {c}: comparator reference agrees with the trainer reference, max abs difference {d:.2e}")
        for label, pat in ARMS:
            hit = sorted(rec.glob(f"{pat}_{fl}_complex.npy")) if rec.is_dir() else []
            assert len(hit) <= 1, (si, c, label, [h.name for h in hit])
            if hit:
                out[c][label] = cached(hit[0], None, lambda: score(np.abs(np.load(hit[0])), ref, head))
        for label, sel in EXTRA.items():
            p = EXTRA_DIR / f"knee_s{si:02d}_af12/recon/{sel['method']}{sel[c]}_{fl}_complex.npy"
            if p.exists():
                out[c][label] = cached(p, None, lambda: score(np.abs(np.load(p)), ref, head))
            else:
                notes.append(f"S{si:02d} {c} {label}: {p.name} not found")
        for ed, tags in EDITIONS.items():
            pj = full_npz(si, tags)
            ps = RES / f"{exp(si, 'single_' + c, tags[c])}_volumes.npz"
            for label, p, member in ((f"GS-single ({ed})", ps, "rec"), (f"MC-GS ({ed})", pj, f"rec{key}")):
                if not p.exists():
                    continue
                out[c][label] = cached(p, member, lambda: score(np.load(p)[member].astype(np.float64) / sc, ref, head))
                js = p.with_name(p.name.replace("_volumes.npz", "_score.json"))
                if js.exists():                             # the trainer's own score of the same volume
                    t = json.load(open(js))
                    blk = t["plain"] if member == "rec" or c == "T1" else t["contrast"]
                    dd = abs(blk["head_psnr"] - out[c][label]["head_psnr"])
                    notes.append(f"S{si:02d} {c} {label}: trainer score minus this score, head PSNR {dd:.4f} dB")
    return out, notes


def table(S):
    L = ["# UIH knee, T1 + T2, AF12: all methods, one scoring\n",
         "PSNR in dB, NMSE as a fraction; head = tissue mask of the reference. `(knee)` = recipe frozen on S06, "
         "`(brain)` = brain recipe unchanged. S06 is the development subject; S07, S14 and S15 were held out.\n"]
    for si, d in S.items():
        L += [f"\n## S{si:02d}{' (development subject)' if si == DEV else ''}\n",
              "| method | T1 PSNR | T1 SSIM | T1 NMSE | T2 PSNR | T2 SSIM | T2 NMSE |", "|---|---|---|---|---|---|---|"]
        names = [n for n in dict.fromkeys(list(d["T1"]) + list(d["T2"]))]
        best = {(c, k): (min if LOWER[k] else max)((d[c][n][k] for n in d[c]), default=None) for c in d for k in KEYS}
        for n in names:
            cells = []
            for c in ("T1", "T2"):
                for k, f in (("head_psnr", "%.3f"), ("head_ssim", "%.4f"), ("head_nmse", "%.5f")):
                    v = d[c].get(n, {}).get(k)
                    cells.append("" if v is None else ("**" + f % v + "**" if v == best[(c, k)] else f % v))
            L.append(f"| {n} | " + " | ".join(cells) + " |")
    held = [s for s in HELD if s in S and all(S[s][c] for c in ("T1", "T2"))]
    common = None
    for s in held:
        for c in ("T1", "T2"):
            common = set(S[s][c]) if common is None else common & set(S[s][c])
    if held and common:
        order = [n for n in S[held[0]]["T1"] if n in common]
        L += [f"\n## Held-out subjects ({', '.join('S%02d' % s for s in held)}): mean ± s.d. (n = {len(held)}, s.d. with n − 1)\n",
              "| method | T1 PSNR | T1 SSIM | T1 NMSE | T2 PSNR | T2 SSIM | T2 NMSE |", "|---|---|---|---|---|---|---|"]
        for n in order:
            cells = []
            for c in ("T1", "T2"):
                for k, f in (("head_psnr", "%.2f"), ("head_ssim", "%.4f"), ("head_nmse", "%.5f")):
                    a = np.array([S[s][c][n][k] for s in held])
                    cells.append((f + " ± " + f) % (a.mean(), a.std(ddof=1) if a.size > 1 else 0.0))
            L.append(f"| {n} | " + " | ".join(cells) + " |")
        n_cmp = len([n for n in common if "(" not in n and n != "Zero-filled"]) + 1
        L.append(f"\nComparison methods in every held-out subject: {n_cmp} (zero-filled not counted, GS-single counted).\n")
        L.append("\n## Rank of MC-GS among all methods of the same recipe (zero-filled, the comparison methods, GS-single, "
                 "MC-GS), per subject\n")
        L += ["| subject | recipe | T1 PSNR | T1 SSIM | T1 NMSE | T2 PSNR | T2 SSIM | T2 NMSE |", "|---|---|---|---|---|---|---|---|"]
        for si, d in S.items():
            for ed in EDITIONS:
                if f"MC-GS ({ed})" not in d["T1"]:
                    continue
                cells = []
                for c in ("T1", "T2"):
                    pool = {n: v for n, v in d[c].items() if "(" not in n or n.endswith(f"({ed})")}
                    for k in ("head_psnr", "head_ssim", "head_nmse"):
                        vals = sorted((v[k] for v in pool.values()), reverse=not LOWER[k])
                        cells.append(f"{vals.index(pool[f'MC-GS ({ed})'][k]) + 1} of {len(vals)}")
                L.append(f"| S{si:02d} | {ed} | " + " | ".join(cells) + " |")
    return "\n".join(L) + "\n"


def main():
    subs = [int(v) for v in sys.argv[1:]] or [DEV, *HELD]
    S, notes = {}, []
    for si in subs:
        S[si], n = subject(si)
        notes += n
        log(f"S{si:02d}: " + ", ".join(f"{c} {len(S[si][c])} methods" for c in ("T1", "T2")))
    json.dump({"scores": {f"S{si:02d}": d for si, d in S.items()}, "notes": notes, "development_subject": "S06",
               "held_out": ["S%02d" % s for s in HELD]}, open(ART / "gen_scores.json", "w"), indent=1)
    with open(ART / "gen_source.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["subject", "contrast", "method", *KEYS])
        for si, d in S.items():
            for c in ("T1", "T2"):
                for n, v in d[c].items():
                    w.writerow([f"S{si:02d}", c, n, *(repr(v[k]) for k in KEYS)])
    text = table(S)
    (ART / "gen_table.md").write_text(text)
    dest = OUT / "gen/collect"                              # the figure scripts read the scores from here
    dest.mkdir(parents=True, exist_ok=True)
    keep12 = dest / "stage12_knee3"                         # the stage-twelve version (before the knee4 recipe), once
    if (dest / "gen_source.csv").exists() and not keep12.exists() and "(knee4)" not in (dest / "gen_source.csv").read_text():
        keep12.mkdir()
        for n in ("gen_scores.json", "gen_source.csv", "gen_table.md"):
            if (dest / n).exists():
                (keep12 / n).write_bytes((dest / n).read_bytes())
        log(f"kept the earlier version in {keep12}")
    keep11 = dest / "stage11_knee2"                         # the stage-eleven version (before the knee3 recipe), once
    if (dest / "gen_source.csv").exists() and not keep11.exists() and "(knee3)" not in (dest / "gen_source.csv").read_text():
        keep11.mkdir()
        for n in ("gen_scores.json", "gen_source.csv", "gen_table.md"):
            if (dest / n).exists():
                (keep11 / n).write_bytes((dest / n).read_bytes())
        log(f"kept the earlier version in {keep11}")
    keep10 = dest / "stage10_14methods"                     # the stage-ten version (before the knee2 recipe), once
    if (dest / "gen_source.csv").exists() and not keep10.exists() and "(knee2)" not in (dest / "gen_source.csv").read_text():
        keep10.mkdir()
        for n in ("gen_scores.json", "gen_source.csv", "gen_table.md"):
            if (dest / n).exists():
                (keep10 / n).write_bytes((dest / n).read_bytes())
        log(f"kept the earlier version in {keep10}")
    keep = dest / "stage9_11methods"                        # the stage-nine version (before the further methods), once
    if (dest / "gen_source.csv").exists() and not keep.exists():
        keep.mkdir()
        for n in ("gen_scores.json", "gen_source.csv", "gen_table.md"):
            if (dest / n).exists():
                (keep / n).write_bytes((dest / n).read_bytes())
        log(f"kept the earlier version in {keep}")
    for n in ("gen_scores.json", "gen_source.csv", "gen_table.md"):
        tmp = dest / (n + f".tmp{os.getpid()}")
        tmp.write_bytes((ART / n).read_bytes())
        os.replace(tmp, dest / n)
    log(text)
    log("\n".join(notes))
    log("COLLECT_DONE")


if __name__ == "__main__":
    main()
