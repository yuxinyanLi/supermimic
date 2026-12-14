#!/usr/bin/env python3
"""Read-only numerical/shape checks. Does not prove motion is physically feasible."""
import argparse
from pathlib import Path
import numpy as np

REQUIRED={
"joint_pos":29,"joint_vel":29,"root_pos_w":3,"root_quat_w":4,
"root_lin_vel_w":3,"root_ang_vel_w":3,
}
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("file",type=Path)
    args=ap.parse_args()
    errors=[]
    with np.load(args.file,allow_pickle=False) as z:
        missing=(set(REQUIRED)|{"fps","joint_names"})-set(z.files)
        if missing:
            print("BLOCK missing:",sorted(missing)); return 2
        fps=np.asarray(z["fps"]).reshape(-1)
        if fps.size != 1 or not np.isfinite(fps[0]) or float(fps[0])!=50.0:
            errors.append("fps must equal 50.0")
        names=z["joint_names"].tolist()
        if len(names)!=29 or len(set(map(str,names)))!=29:
            errors.append("joint_names must have 29 unique names; compare ordering against G1 asset separately")
        n=None
        for key,width in REQUIRED.items():
            a=z[key]
            print(key,a.shape,a.dtype)
            if a.ndim!=2 or a.shape[1]!=width:
                errors.append(key+" wrong width")
            if not np.issubdtype(a.dtype,np.number) or not np.isfinite(a).all():
                errors.append(key+" non-finite or non-numeric")
            if n is None: n=a.shape[0]
            elif n!=a.shape[0]: errors.append(key+" frame length mismatch")
        q=z["root_quat_w"]
        if q.ndim==2 and q.shape[1]==4 and np.isfinite(q).all():
            deviation=np.max(np.abs(np.linalg.norm(q,axis=1)-1))
            if deviation>0.01: errors.append("quaternion not normalized")
        if n is None or n<2: errors.append("too few frames")
        print("frames:",n,"fps:",fps.tolist())
    for error in errors: print("BLOCK",error)
    if errors: return 2
    print("Basic format OK; physics/retargeting validity not evaluated")
    return 0
if __name__=="__main__":
    raise SystemExit(main())
