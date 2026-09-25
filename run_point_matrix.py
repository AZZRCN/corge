# -*- coding: utf-8 -*-
"""六题 BEST 原版全矩阵 Ir 收据（26 测试点 x 6 题，VM callgrind）."""
import subprocess
import sys

JOBS = [
    ("D:/precious_speed/BEST_20260913/ADD HEX.CPP",
     "D:/precious_speed/tools/cases_hex", "ADD_HEX"),
    ("D:/precious_speed/BEST_20260913/MUL HEX.CPP",
     "D:/precious_speed/tools/cases_hex", "MUL_HEX"),
    ("D:/precious_speed/BEST_20260913/DIV HEX.CPP",
     "D:/precious_speed/tools/cases_hex", "DIV_HEX"),
    ("D:/precious_speed/BEST_20260913/ADD.CPP",
     "D:/precious_speed/tools/cases_dec", "ADD_DEC"),
    ("D:/precious_speed/BEST_20260913/MUL.CPP",
     "D:/precious_speed/tools/cases_dec", "MUL_DEC"),
    ("D:/precious_speed/BEST_20260913/DIV.CPP",
     "D:/precious_speed/tools/cases_dec", "DIV_DEC"),
]

if __name__ == "__main__":
    for src, cases, tag in JOBS:
        print(f"===== {tag} =====", flush=True)
        try:
            subprocess.run(
                [sys.executable, "-X", "utf8", "optimizer/point_eval.py",
                 src, cases, "--tag", tag], check=True)
        except subprocess.CalledProcessError as e:
            print(f"{tag} FAILED rc={e.returncode}", flush=True)
    print("ALL DONE", flush=True)
