#!/usr/bin/env python3
"""probe_t2_order.py -- READ-ONLY. Echo-train order of the hyw T2W scan, read from the line headers of the UIH raw file.

Run on amax with any Python 3 + numpy, script on stdin:
    ssh -p 2222 alias 'python3 -' < probe_t2_order.py > probe.out
The last line of the output is base64 of a gzip CSV (t2_order_hyw.csv.gz, header train,echo,ky,kz,flag) with one
row per raw line (file order = acquisition order):
    train  (header bytes 70-71)  echo-train counter, 0..223
    echo   (bytes 72-73)         echo index inside the train, 0..314
    ky     (bytes 74-75)         phase-encode index, 0..255 (centre 128)
    kz     (bytes 76-77)         partition index on the 264 grid (centre 132; imaging lines 44..219)
    flag   (bytes 4-5)           1 on the 945 prescan lines of train 0
Layout found on 2026-12-04: 'RAWDATA-V004' file, XML protocol up to '</UProtocol>', then records of 131776 bytes =
704-byte line header + 32 channels x 512 samples x complex64. Only these five small index fields leave the server: no
name, date, time stamp, UID or the exam directory name (it carries a date) is read out or printed."""
import base64, glob, gzip, io, os, re
import numpy as np

ROOT = "/data1/data1_congcong/data/MC_Jia"
D = sorted(glob.glob(ROOT + "/Train_3dBrain_huangyuwei*"))[0]
RP = [p for p in sorted(glob.glob(D + "/*.raw"))
      if re.sub(r"^UID_\d+_", "", os.path.basename(p)).startswith("t2_mx3d_sag_1mm_avg2")]
assert len(RP) == 1, len(RP)
RP = RP[0]
with open(RP, "rb") as fh:
    head = fh.read(1 << 20)
assert head[:12] == b"RAWDATA-V004", "unexpected raw format"
XE = head.find(b"</UProtocol>") + len(b"</UProtocol>")
STRIDE, HDR = 131776, 704
n = (os.path.getsize(RP) - XE) // STRIDE
mm = np.memmap(RP, dtype=np.uint8, mode="r", offset=XE, shape=(n, STRIDE))
h = np.array(mm[:, :80])
assert np.all(h[:, 6:8].copy().view("<u2").ravel() == HDR), "line header size is not 704 bytes"
u16 = h.view("<u2")
cols = (u16[:, 35], u16[:, 36], u16[:, 37], u16[:, 38], u16[:, 2])     # train, echo, ky, kz, flag
text = "train,echo,ky,kz,flag\n" + "".join(f"{a},{b},{c},{d},{e}\n" for a, b, c, d, e in zip(*(x.tolist() for x in cols)))
print("records", n, "xml_end", XE)
print(base64.b64encode(gzip.compress(text.encode(), mtime=0)).decode())
