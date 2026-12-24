"""Temporal Scan Comparison (VDT) using NumPy."""
import numpy as np
def compare_scans(a: np.ndarray, b: np.ndarray) -> dict:
    a=np.asarray(a,dtype=float); b=np.asarray(b,dtype=float)
    if a.shape!=b.shape:
        # resize not available; pad/crop
        sh=tuple(min(x,y) for x,y in zip(a.shape,b.shape))
        a=a[tuple(slice(0,s) for s in sh)]
        b=b[tuple(slice(0,s) for s in sh)]
    diff=b-a
    return {"mean_change": float(np.mean(diff)), "max_change": float(np.max(diff)),
            "min_change": float(np.min(diff)), "l2": float(np.linalg.norm(diff))}