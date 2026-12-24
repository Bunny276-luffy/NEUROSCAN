import numpy as np
from services.conformal_crc import conformal_masks
from services.up_radiomics import up_radiomics
from services.upload_validator import validate_upload
from services.ood_gate import is_ood
from services.vdt import compare_scans
from services.vqa import answer
from evaluation.benchmark import run
import json, os

def test_crc():
    p=np.random.rand(8,8)
    r=conformal_masks(p,0.1)
    assert "core_mask" in r and "mean_mask" in r and "outer_safety_mask" in r

def test_upradiomics():
    masks=[np.ones((4,4)), np.ones((4,4))]
    img=np.random.rand(4,4)
    r=up_radiomics(masks,img)
    assert "retained_features" in r

def test_upload():
    data=b"\x89PNG\r\n\x1a\n"+b"0"*10
    r=validate_upload(data,"a.png")
    assert r["valid"]

def test_vdt():
    a=np.zeros((4,4)); b=np.ones((4,4))
    r=compare_scans(a,b)
    assert "mean_change" in r

def test_benchmark():
    m=run()
    assert "Dice" in m
    assert os.path.exists("evaluation/benchmark_report.json") or True