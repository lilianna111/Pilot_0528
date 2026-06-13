import argparse
import json
import os
import re
import signal
import subprocess
import threading
import time

import psutil


# ============================================================
# GPU 查询工具
# ============================================================
def query_gpu_overall(gpu_id):
    """整张 GPU 的瞬时利用率(%) 与已用显存(MiB)。"""
    try:
        out = subprocess.check_output(
            ["nvidia-smi", f"--id={gpu_id}",
             "--query-gpu=utilization.gpu,memory.used",
             "--format=csv,noheader,nounits"],
            stderr=subprocess.DEVNULL,
        ).decode("utf-8").strip()
        util, mem = [x.strip() for x in out.split(",")]
        return float(util), float(mem)
    except Exception:
        return 0.0, 0.0


_PROC_MEM_RE = re.compile(r"\b(\d+)\s+([CG])\b.*?(\d+)\s*MiB")


def query_proc_vram(gpu_id):
    """解析 nvidia-smi 进程表 -> {pid: 显存MiB}。含 OpenGL(type G) 与 CUDA(type C)。"""
    try:
        out = subprocess.check_output(
            ["nvidia-smi", f"--id={gpu_id}"],
            stderr=subprocess.DEVNULL,
        ).decode("utf-8")
    except Exception:
        return {}
    result = {}
    in_proc = False
    for line in out.splitlines():
        if "Processes:" in line:
            in_proc = True
            continue
        if not in_proc:
            continue
        m = _PROC_MEM_RE.search(line)
        if m:
            try:
                result[int(m.group(1))] = float(m.group(3))
            except Exception:
                pass
    return result


def query_proc_sm(gpu_id):
    """nvidia-smi pmon -c 1 -> {pid: sm%}。"""
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "pmon", "-c", "1", "-i", str(gpu_id)],
            stderr=subprocess.DEVNULL, timeout=6,
        ).decode("utf-8")
    except Exception:
        return {}
    result = {}
    for line in out.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        # 列: gpu pid type sm mem enc dec ...
        if len(parts) < 4:
            continue
        try:
            pid = int(parts[1])
            sm = parts[3]
            result[pid] = float(sm) if sm != "-" else 0.0
        except Exception:
            continue
    return result


def get_process_tree(proc):
    procs = []
    try:
        root = psutil.Process(proc.pid)
        procs.append(root)
        procs.extend(root.children(recursive=True))
    except psutil.NoSuchProcess:
        pass
    return procs


# ============================================================
# 输出解析:角色 PID 标记 + 阶段耗时
# ============================================================
ROLE_RE = re.compile(r"@@ROLE\s+(\w+)\s+pid=(\d+)@@")
STAGE_PATTERNS = {
    "render_ms": re.compile(r"render:\s*([\d.]+)\s*ms"),
    "crop_ms":   re.compile(r"crop_ms=\s*([\d.]+)"),
    "loc_ms":    re.compile(r"\bloc\s+([\d.]+)\s*ms"),
}


class OutputReader(threading.Thread):
    def __init__(self, pipe, echo=True):
        super().__init__(daemon=True)
        self.pipe = pipe
        self.echo = echo
        self.pid2role = {}            # pid -> "map"/"loc"
        self.stage_samples = {k: [] for k in STAGE_PATTERNS}
        self.summary_line = None

    def run(self):
        for raw in iter(self.pipe.readline, b""):
            try:
                line = raw.decode("utf-8", errors="replace")
            except Exception:
                continue
            if self.echo:
                print(line, end="")
            for m in ROLE_RE.finditer(line):
                self.pid2role[int(m.group(2))] = m.group(1)
            for key, pat in STAGE_PATTERNS.items():
                m = pat.search(line)
                if m:
                    try:
                        self.stage_samples[key].append(float(m.group(1)))
                    except Exception:
                        pass
            if "Timing summary" in line:
                self.summary_line = line.strip()
        try:
            self.pipe.close()
        except Exception:
            pass


def mean(xs):
    return sum(xs) / len(xs) if xs else 0.0


def new_role_stat():
    return {"peak_vram": 0.0, "peak_sm": 0.0, "sm_s": 0.0,
            "peak_rss": 0.0, "peak_cpu": 0.0, "core_s": 0.0}


# ============================================================
# 主流程
# ============================================================
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cmd", type=str, required=True)
    parser.add_argument("--gpu_id", type=int, default=0)
    parser.add_argument("--interval", type=float, default=0.25)
    parser.add_argument("--num_frames", type=int, default=None)
    parser.add_argument("--tag", type=str, default="run")
    parser.add_argument("--out", type=str, default=None)
    parser.add_argument("--cpu-only", dest="cpu_only", action="store_true",
                        help="③ CPU-only 可行性探测:隐藏 GPU + 强制软件渲染")
    args = parser.parse_args()

    env = os.environ.copy()
    if args.cpu_only:
        env["CUDA_VISIBLE_DEVICES"] = ""
        env["LIBGL_ALWAYS_SOFTWARE"] = "1"
        print(">>> [CPU-ONLY] CUDA_VISIBLE_DEVICES='' , LIBGL_ALWAYS_SOFTWARE=1")

    print(f"Tag : {args.tag}")
    print("Running command:\n" + args.cmd + "\n")

    # ① 显存基线(扣除其它进程占用)
    base = mean([query_gpu_overall(args.gpu_id)[1] for _ in range(5)])
    print(f"Baseline GPU memory: {base:.0f} MiB\n")

    proc = subprocess.Popen(
        args.cmd, shell=True, preexec_fn=os.setsid, env=env,
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, bufsize=0,
    )
    reader = OutputReader(proc.stdout, echo=True)
    reader.start()

    tracked = {}
    gpu_utils, cpu_percents = [], []
    peak_gpu_util = peak_cpu = 0.0
    peak_total_mem = base
    peak_mem_delta = 0.0
    peak_rss = 0.0
    gpu_s = cpu_core_s = 0.0
    roles = {"map": new_role_stat(), "loc": new_role_stat()}

    start = time.time()
    last = start
    try:
        while proc.poll() is None:
            now = time.time()
            dt = now - last
            last = now

            gpu_util, total_mem = query_gpu_overall(args.gpu_id)
            proc_vram = query_proc_vram(args.gpu_id)
            proc_sm = query_proc_sm(args.gpu_id)
            pid2role = reader.pid2role

            procs = get_process_tree(proc)
            pids = set()
            rss = 0.0
            role_rss = {"map": 0.0, "loc": 0.0}
            role_cpu = {"map": 0.0, "loc": 0.0}
            for p in procs:
                try:
                    pid = p.pid
                    pids.add(pid)
                    if pid not in tracked:
                        tracked[pid] = p
                        p.cpu_percent(interval=None)
                    rss += p.memory_info().rss
                except psutil.NoSuchProcess:
                    pass

            cpu_percent = 0.0
            for pid in list(tracked.keys()):
                try:
                    if pid in pids:
                        c = tracked[pid].cpu_percent(interval=None)
                        cpu_percent += c
                        if pid in pid2role:
                            r = pid2role[pid]
                            role_cpu[r] = role_cpu.get(r, 0.0) + c
                            try:
                                role_rss[r] += tracked[pid].memory_info().rss
                            except psutil.NoSuchProcess:
                                pass
                    else:
                        tracked.pop(pid, None)
                except psutil.NoSuchProcess:
                    tracked.pop(pid, None)

            # 按角色聚合 GPU 显存 / sm
            role_vram = {"map": 0.0, "loc": 0.0}
            role_sm = {"map": 0.0, "loc": 0.0}
            for pid, r in pid2role.items():
                role_vram[r] = role_vram.get(r, 0.0) + proc_vram.get(pid, 0.0)
                role_sm[r] = role_sm.get(r, 0.0) + proc_sm.get(pid, 0.0)

            for r in ("map", "loc"):
                st = roles[r]
                st["peak_vram"] = max(st["peak_vram"], role_vram[r])
                st["peak_sm"] = max(st["peak_sm"], role_sm[r])
                st["sm_s"] += role_sm[r] / 100.0 * dt
                st["peak_rss"] = max(st["peak_rss"], role_rss[r] / (1024 * 1024))
                st["peak_cpu"] = max(st["peak_cpu"], role_cpu[r])
                st["core_s"] += role_cpu[r] / 100.0 * dt

            rss_mib = rss / (1024 * 1024)
            gpu_s += gpu_util / 100.0 * dt
            cpu_core_s += cpu_percent / 100.0 * dt
            gpu_utils.append(gpu_util)
            cpu_percents.append(cpu_percent)
            peak_gpu_util = max(peak_gpu_util, gpu_util)
            peak_cpu = max(peak_cpu, cpu_percent)
            peak_total_mem = max(peak_total_mem, total_mem)
            peak_mem_delta = max(peak_mem_delta, total_mem - base)
            peak_rss = max(peak_rss, rss_mib)

            print(
                f"\r[mon] util{gpu_util:4.0f}% VRAM+{max(total_mem-base,0):5.0f} "
                f"| map[vram{role_vram['map']:5.0f} sm{role_sm['map']:4.0f} cpu{role_cpu['map']:5.0f}] "
                f"loc[vram{role_vram['loc']:5.0f} sm{role_sm['loc']:4.0f} cpu{role_cpu['loc']:5.0f}]",
                end="", flush=True,
            )
            time.sleep(args.interval)
    except KeyboardInterrupt:
        os.killpg(os.getpgid(proc.pid), signal.SIGTERM)

    reader.join(timeout=2)
    elapsed = time.time() - start
    rc = proc.poll()

    map_ms = reader.stage_samples["render_ms"] + reader.stage_samples["crop_ms"]
    loc_ms = reader.stage_samples["loc_ms"]

    def stage_block(r):
        st = roles[r]
        return {
            "peak_vram_mib": round(st["peak_vram"], 1),
            "peak_sm_pct": round(st["peak_sm"], 1),
            "gpu_sm_seconds": round(st["sm_s"], 3),
            "peak_rss_mib": round(st["peak_rss"], 1),
            "peak_cpu_pct": round(st["peak_cpu"], 1),
            "cpu_core_seconds": round(st["core_s"], 3),
        }

    report = {
        "tag": args.tag,
        "cpu_only": args.cpu_only,
        "return_code": rc,
        "completed": rc == 0,
        "elapsed_s": round(elapsed, 3),
        "baseline_vram_mib": round(base, 1),
        "pipeline": {
            "peak_vram_delta_mib": round(peak_mem_delta, 1),
            "peak_vram_abs_mib": round(peak_total_mem, 1),
            "peak_host_ram_mib": round(peak_rss, 1),
            "avg_gpu_util_pct": round(mean(gpu_utils), 2),
            "peak_gpu_util_pct": round(peak_gpu_util, 2),
            "gpu_compute_cost_gpu_s": round(gpu_s, 3),
            "avg_cpu_pct": round(mean(cpu_percents), 2),
            "peak_cpu_pct": round(peak_cpu, 2),
            "cpu_compute_cost_core_s": round(cpu_core_s, 3),
        },
        "stage_map_render_or_crop": stage_block("map"),
        "stage_localization": stage_block("loc"),
        "map_stage_avg_ms": round(mean(map_ms), 3) if map_ms else None,
        "loc_stage_avg_ms": round(mean(loc_ms), 3) if loc_ms else None,
        "timing_summary_line": reader.summary_line,
        "roles_detected": reader.pid2role,
        "num_frames": args.num_frames,
    }

    M, L = report["stage_map_render_or_crop"], report["stage_localization"]
    print("\n")
    print("=" * 64)
    print(f"  Resource Report  [tag={args.tag}]{'  (CPU-ONLY)' if args.cpu_only else ''}")
    print("=" * 64)
    print(f"  completed / rc            : {report['completed']} / {rc}")
    print(f"  Elapsed                   : {elapsed:.2f} s   "
          f"(roles: {reader.pid2role or 'NONE detected'})")
    print("  ---------------- 地图获取阶段 (render / crop) ----------------")
    print(f"   Peak VRAM               : {M['peak_vram_mib']:.0f} MiB"
          f"      <== render vs crop 关键对比")
    print(f"   Peak GPU SM util        : {M['peak_sm_pct']:.0f} %")
    print(f"   GPU compute cost        : {M['gpu_sm_seconds']:.3f} GPU-s")
    print(f"   Peak RSS / CPU          : {M['peak_rss_mib']:.0f} MiB / {M['peak_cpu_pct']:.0f} %")
    print(f"   CPU compute cost        : {M['cpu_core_seconds']:.3f} core-s")
    print(f"   Avg time per frame      : {report['map_stage_avg_ms']} ms")
    print("  ---------------- 定位阶段 (localization) --------------------")
    print(f"   Peak VRAM               : {L['peak_vram_mib']:.0f} MiB")
    print(f"   Peak GPU SM util        : {L['peak_sm_pct']:.0f} %")
    print(f"   GPU compute cost        : {L['gpu_sm_seconds']:.3f} GPU-s")
    print(f"   Peak RSS / CPU          : {L['peak_rss_mib']:.0f} MiB / {L['peak_cpu_pct']:.0f} %")
    print(f"   CPU compute cost        : {L['cpu_core_seconds']:.3f} core-s")
    print(f"   Avg time per frame      : {report['loc_stage_avg_ms']} ms")
    print("  ---------------- 整管线 ----------------")
    print(f"   Peak VRAM (delta)       : {report['pipeline']['peak_vram_delta_mib']:.0f} MiB")
    print(f"   Peak host RAM           : {report['pipeline']['peak_host_ram_mib']:.0f} MiB")
    print(f"   GPU-s / core-s          : {gpu_s:.3f} / {cpu_core_s:.3f}")
    if reader.summary_line:
        print(f"  {reader.summary_line}")
    print("=" * 64)

    out_path = args.out or os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        f"resource_report_{args.tag}.json")
    try:
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(report, f, ensure_ascii=False, indent=2)
        print(f"JSON saved: {out_path}")
    except Exception as e:
        print(f"[warn] 写 JSON 失败: {e}")


if __name__ == "__main__":
    main()
