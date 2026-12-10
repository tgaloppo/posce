#!/usr/bin/env python3
import argparse
import json
import os
import re
import subprocess
import time
from pathlib import Path

POSCE_BIN = os.environ.get("POSCE_BIN", "./build/posce_bench")
IBEX_BIN = os.environ.get("IBEX_BIN", "ibexopt")

FLOAT_RE = r"([+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)"
INT_RE = r"([0-9,]+)"


def extract_float(pattern: str, text: str):
    m = re.search(pattern, text, re.MULTILINE | re.IGNORECASE)
    if not m:
        return None
    try:
        return float(m.group(1))
    except ValueError:
        return None


def extract_int(pattern: str, text: str):
    m = re.search(pattern, text, re.MULTILINE | re.IGNORECASE)
    if not m:
        return None
    try:
        return int(m.group(1).replace(",", ""))
    except ValueError:
        return None


def parse_posce_line(text: str, prob_name: str):
    pat = re.compile(
        rf"^\s*{re.escape(prob_name)}\s*\|\s*([^|]+?)\s*\|\s*{FLOAT_RE}\s*s\s*\|\s*"
        rf"f_best=\s*{FLOAT_RE}\s*\|\s*lb=\s*{FLOAT_RE}\s*\|\s*waves=\s*{INT_RE}\s*\|\s*boxes=\s*{INT_RE}",
        re.MULTILINE | re.IGNORECASE,
    )
    m = pat.search(text)
    if not m:
        return None
    return {
        "solver_status": m.group(1).strip(),
        "wall_sec": float(m.group(2)),
        "f_best": float(m.group(3)),
        "global_lb": float(m.group(4)),
        "work_units": int(m.group(6).replace(",", "")),
    }


def parse_ibex_log(text: str) -> dict:
    m_interval = re.search(
        rf"f\*\s*in\s*\[\s*{FLOAT_RE}\s*,\s*{FLOAT_RE}\s*\]",
        text,
        re.IGNORECASE,
    )
    if m_interval:
        global_lb = float(m_interval.group(1))
        f_best = float(m_interval.group(2))
    else:
        f_best = extract_float(rf"(?:f\*|loup|upper\s*bound)\s*[:=]\s*{FLOAT_RE}", text)
        global_lb = extract_float(rf"(?:uplo|lower\s*bound)\s*[:=]\s*{FLOAT_RE}", text)

    work = extract_int(rf"(?:number\s*of\s*cells|cells)\s*[:=]\s*{INT_RE}", text)
    return {"f_best": f_best, "global_lb": global_lb, "work_units": work}


def check_bound_soundness(f_best, global_lb, ref_f, eps_abs: float) -> str:
    if ref_f is None:
        return "na"
    ok = True
    if global_lb is not None and global_lb > ref_f + eps_abs:
        ok = False
    if f_best is not None and f_best < ref_f - eps_abs:
        ok = False
    return "pass" if ok else "fail"


def run_solver_cmd(cmd: list[str], timeout_sec: float):
    t0 = time.perf_counter()
    status = "ok"
    output = ""
    try:
        proc = subprocess.run(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            timeout=timeout_sec,
        )
        output = proc.stdout
        if proc.returncode != 0:
            status = f"exit_{proc.returncode}"
    except subprocess.TimeoutExpired as exc:
        status = "timeout"
        output = exc.stdout or ""
        if isinstance(output, bytes):
            output = output.decode("utf-8", errors="replace")
    except FileNotFoundError as exc:
        status = "missing_bin"
        output = str(exc)

    wall_sec = time.perf_counter() - t0
    return status, wall_sec, output


def record_row(rows: list[dict], **kwargs):
    f_best = kwargs["f_best"]
    global_lb = kwargs["global_lb"]
    eps_abs = kwargs["eps_abs"]
    ref_f = kwargs["reference_f"]
    gap = abs(f_best - global_lb) if (f_best is not None and global_lb is not None) else None
    bound_ok = check_bound_soundness(f_best, global_lb, ref_f, eps_abs)
    row = {k: v for k, v in kwargs.items() if k != "eps_abs"}
    row["gap"] = gap
    row["bound_ok"] = bound_ok
    rows.append(row)
    print(
        f"[{row['solver']:5s}] {row['problem']:14s} trial={row['trial']} status={row['status']:10s} "
        f"wall={row['wall_sec']:8.4f}s f_best={str(f_best)} lb={str(global_lb)} work={str(row['work_units'])}"
    )


def run_suite(manifest_path: Path, solver_filter: set[str] | None, problem_filter: set[str] | None) -> list[dict]:
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    defaults = data.get("defaults", {})
    def_eps_abs = float(defaults.get("eps_abs", 1e-4))
    def_eps_rel = float(defaults.get("eps_rel", 1e-4))
    def_timeout = float(defaults.get("timeout_sec", 300.0))
    def_repeats = int(defaults.get("repeats", 1))

    rows: list[dict] = []
    problems = [
        p for p in data.get("problems", [])
        if not problem_filter or p["name"] in problem_filter
    ]

    if not solver_filter or "posce" in solver_filter:
        for prob in problems:
            posce_test = prob.get("posce_test")
            if not posce_test:
                continue
            name = prob["name"]
            p_timeout = float(prob.get("timeout_sec", def_timeout))
            p_eps_abs = float(prob.get("eps_abs", def_eps_abs))
            p_eps_rel = float(prob.get("eps_rel", def_eps_rel))
            p_repeats = int(prob.get("repeats", def_repeats))

            for trial in range(1, p_repeats + 1):
                cmd = [POSCE_BIN, posce_test, "-t", str(p_eps_abs), "-r", str(p_eps_rel)]
                status, wall_sec, text = run_solver_cmd(cmd, p_timeout)
                parsed = parse_posce_line(text, posce_test)
                row_status = status
                if parsed is None and status == "ok":
                    row_status = "parse_miss"
                record_row(
                    rows,
                    problem=name,
                    solver="posce",
                    trial=trial,
                    status=row_status,
                    wall_sec=round(parsed["wall_sec"] if parsed else wall_sec, 6),
                    f_best=parsed["f_best"] if parsed else None,
                    global_lb=parsed["global_lb"] if parsed else None,
                    work_units=parsed["work_units"] if parsed else None,
                    reference_f=prob.get("reference_f", None),
                    eps_abs=p_eps_abs,
                )

    if not solver_filter or "ibex" in solver_filter:
        for prob in problems:
            if "ibex_mbx" not in prob:
                continue
            name = prob["name"]
            p_timeout = float(prob.get("timeout_sec", def_timeout))
            p_eps_abs = float(prob.get("eps_abs", def_eps_abs))
            p_eps_rel = float(prob.get("eps_rel", def_eps_rel))
            p_repeats = int(prob.get("repeats", def_repeats))
            mbx = prob["ibex_mbx"]

            for trial in range(1, p_repeats + 1):
                cmd = [
                    IBEX_BIN,
                    f"--abs-eps-f={p_eps_abs}",
                    f"--rel-eps-f={p_eps_rel}",
                    f"--timeout={p_timeout}",
                    "--output=/dev/null",
                    mbx,
                ]
                status, wall_sec, text = run_solver_cmd(cmd, p_timeout)
                metrics = parse_ibex_log(text)
                record_row(
                    rows,
                    problem=name,
                    solver="ibex",
                    trial=trial,
                    status=status,
                    wall_sec=round(wall_sec, 6),
                    f_best=metrics["f_best"],
                    global_lb=metrics["global_lb"],
                    work_units=metrics["work_units"],
                    reference_f=prob.get("reference_f", None),
                    eps_abs=p_eps_abs,
                )

    return rows


def _fmt_interval(rows: list[dict]) -> str:
    valid = [
        r for r in rows
        if r["global_lb"] is not None and r["f_best"] is not None
    ]
    if valid:
        med_row = sorted(valid, key=lambda r: float(r["wall_sec"]))[len(valid) // 2]
        return f"[{float(med_row['global_lb']):.6g}, {float(med_row['f_best']):.6g}]"
    lb_vals = [float(r["global_lb"]) for r in rows if r["global_lb"] is not None]
    f_vals = [float(r["f_best"]) for r in rows if r["f_best"] is not None]
    lb_str = f"{lb_vals[0]:.6g}" if lb_vals else "n/a"
    ub_str = f"{f_vals[0]:.6g}" if f_vals else "n/a"
    return f"[{lb_str}, {ub_str}]"


def _status_label(rows: list[dict]) -> str:
    bad_bounds = sum(1 for r in rows if r["bound_ok"] == "fail")
    non_ok = [r["status"] for r in rows if r["status"] != "ok"]
    if bad_bounds > 0:
        return f"FAIL({bad_bounds})"
    if non_ok:
        counts: dict[str, int] = {}
        for s in non_ok:
            counts[s] = counts.get(s, 0) + 1
        parts = [
            f"{st.upper()}" if cnt == len(rows) else f"{st.upper()}({cnt}/{len(rows)})"
            for st, cnt in counts.items()
        ]
        return ",".join(parts)
    if any(r["bound_ok"] == "pass" for r in rows):
        return "PASS"
    return "OK"


def print_summary(all_rows: list[dict]):
    if not all_rows:
        print("No benchmark results collected.")
        return

    groups: dict[tuple[str, str], list[dict]] = {}
    for row in all_rows:
        key = (row["problem"], row["solver"])
        groups.setdefault(key, []).append(row)

    print("\nSummary (median wall_sec across runs):")
    print(f"{'Problem':15s} {'Solver':7s} {'Runs':4s} {'Median_s':10s} {'Achieved [lb, ub]':28s} {'Status':12s}")
    print("-" * 82)
    for (prob, solver), rows in sorted(groups.items()):
        times = sorted(float(r["wall_sec"]) for r in rows if r["wall_sec"] is not None)
        med_t = times[len(times) // 2] if times else float("nan")
        interval_str = _fmt_interval(rows)
        st_str = _status_label(rows)
        print(f"{prob:15s} {solver:7s} {len(rows):4d} {med_t:10.4f} {interval_str:28s} {st_str:12s}")


def main():
    ap = argparse.ArgumentParser(description="In-memory benchmark runner and collator for posce and baseline solvers.")
    ap.add_argument("--manifest", type=Path, default=Path("bench/problems.json"))
    ap.add_argument("--solvers", type=str, default="", help="Comma-separated filter, e.g. posce,ibex")
    ap.add_argument("--problems", type=str, default="", help="Comma-separated problem names")
    args = ap.parse_args()

    s_filter = {s.strip() for s in args.solvers.split(",") if s.strip()} or None
    p_filter = {p.strip() for p in args.problems.split(",") if p.strip()} or None
    rows = run_suite(args.manifest, s_filter, p_filter)
    print_summary(rows)


if __name__ == "__main__":
    main()
