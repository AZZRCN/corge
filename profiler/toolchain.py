"""工具链绑定层（L1）—— 平台差异模拟的落地点。

2026-09-13 用户问题：Ubuntu 与 Windows 有差异，即使编译器一样。
事实依据：同一 g++ 在 x86_64-pc-windows-gnu（本机 mingw）与
x86_64-linux-gnu（Ubuntu 部署目标）两个 target 下代码生成不同：
ABI 不同（Windows x64 易失寄存器集更小、参数寄存器不同）→
寄存器分配/溢出/指令选择不同 → 静态 cycles 数字随 ABI 变化。
因此：**部署口径的静态估计必须用部署 ABI 的代码生成**。

三种通道（profile.toolchains 声明）：
  local      : 本机 mingw g++ —— windows-gnu ABI，快，数字标注 approx
  remote_ssh : VM 上的 Linux g++ —— linux-gnu ABI，与部署一致，标注 deployment
  cross      : 本机 x86_64-linux-gnu-g++ 交叉 —— linux-gnu，deployment

用法：
  tc = get_toolchain(profile, "remote_ssh")   # 显式选
  tc = get_toolchain(profile)                  # 默认：profile.abi 匹配的第一个
  res = tc.compile(src, "-march=znver3 -O3")
  lines = tc.disassemble(res)                  # 统一返回 asm 行列表
失败自动回退 local，但 meta.fallback=True 且 accuracy 降级为 approx——
绝不静默把近似数字当部署口径。
"""
from __future__ import annotations
import os
import re
import subprocess
import tempfile
import shutil
from typing import Dict, List, Optional

_SSH_OPTS = ["-o", "StrictHostKeyChecking=no", "-o", "BatchMode=yes",
             "-o", "ConnectTimeout=20"]
_REMOTE_DIR = "~/lcbig/tc_cache"   # VM 侧工作目录


def _ssh(host: str, cmd: str, timeout: int = 180) -> subprocess.CompletedProcess:
    return subprocess.run(["ssh", *_SSH_OPTS, host, cmd],
                          capture_output=True, text=True, timeout=timeout)


def _scp_to(host: str, local: str, remote: str, timeout: int = 120) -> subprocess.CompletedProcess:
    return subprocess.run(["scp", *_SSH_OPTS, local, f"{host}:{remote}"],
                          capture_output=True, text=True, timeout=timeout)


def _scp_from(host: str, remote: str, local: str, timeout: int = 120) -> subprocess.CompletedProcess:
    return subprocess.run(["scp", *_SSH_OPTS, f"{host}:{remote}", local],
                          capture_output=True, text=True, timeout=timeout)


class Toolchain:
    """一个编译通道。compile() 把源码变成目标平台的 .o；disassemble() 统一取 asm。"""

    def __init__(self, name: str, conf: Dict, profile):
        self.name = name
        self.kind = conf.get("kind", "local")
        self.abi = conf.get("abi", "unknown")
        self.accuracy = conf.get("accuracy", "approx")
        self.cc = conf.get("cc", "g++")
        self.host = conf.get("host", "")
        self.profile = profile

    # ---- 内部：本地编译 ----
    def _compile_local(self, src: str, flags: str) -> Dict:
        gpp = shutil.which(self.cc) or shutil.which(self.cc + ".exe")
        # 仅 native g++ 允许 mingw 候选回落；cross 工具链缺失必须如实失败
        # （否则 windows-gnu 代码会冒充 linux-gnu 口径——静默说谎比失败更糟）
        if gpp is None and self.cc == "g++":
            for cand in ("D:/mingw64/bin/g++.exe", "C:/mingw64/bin/g++.exe"):
                if os.path.isfile(cand):
                    gpp = cand
                    break
        if gpp is None:
            return {"ok": False, "err": f"cc '{self.cc}' 不可用"}
        fd, sp = tempfile.mkstemp(suffix=".cpp", prefix="tc_")
        op = sp[:-4] + ".o"
        try:
            with os.fdopen(fd, "w") as f:
                f.write(src)
            cmd = [gpp, "-O3", "-std=c++17", "-g", "-c", "-o", op, sp]
            if flags:
                cmd.extend(flags.split())
            r = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
            if r.returncode != 0 or not os.path.isfile(op):
                return {"ok": False, "err": r.stderr[-400:]}
            return {"ok": True, "obj": op, "local": True}
        finally:
            try:
                os.remove(sp)
            except OSError:
                pass

    # ---- 内部：远端编译（Ubuntu ABI）----
    def _compile_remote(self, src: str, flags: str) -> Dict:
        fd, sp = tempfile.mkstemp(suffix=".cpp", prefix="tc_")
        os.close(fd)
        with open(sp, "w") as f:
            f.write(src)
        rs = f"{_REMOTE_DIR}/{os.path.basename(sp)}"
        ro = rs[:-4] + ".o"
        try:
            _ssh(self.host, f"mkdir -p {_REMOTE_DIR}")
            r1 = _scp_to(self.host, sp, rs)
            if r1.returncode != 0:
                return {"ok": False, "err": "scp 上传失败: " + r1.stderr[-200:]}
            r2 = _ssh(self.host,
                      f"{self.cc} -O3 -std=c++20 -g -c -o {ro} {rs}"
                      + (f" {flags}" if flags else ""), timeout=180)
            if r2.returncode != 0:
                return {"ok": False, "err": "远端编译失败: " + r2.stderr[-400:]}
            # 拉回本地 objdump？—— 否：远端 objdump 直接跑，行列表传回（避免 ABI 不同的本地 objdump 误读）
            return {"ok": True, "obj": ro, "local": False}
        finally:
            try:
                os.remove(sp)
            except OSError:
                pass

    # ---- 公开 API ----
    def compile(self, src: str, flags: str = "") -> Dict:
        """返回 {ok, obj, local, abi, toolchain, accuracy, fallback?}"""
        if self.kind == "local":
            r = self._compile_local(src, flags)
        elif self.kind == "remote_ssh":
            r = self._compile_remote(src, flags)
            if not r.get("ok") and self.abi == "linux-gnu":
                r = self._compile_local(src, flags)
                if r.get("ok"):
                    r["fallback"] = True
                    r["accuracy"] = "approx"   # ABI 降级：数字只配近似口径
        else:  # cross
            r = self._compile_local(src, flags)   # cross 工具链也走本地进程
        r.update({"abi": r.get("abi", self.abi if not r.get("fallback") else "windows-gnu"),
                  "toolchain": self.name, "accuracy": r.get("accuracy", self.accuracy)})
        return r

    def disassemble(self, res: Dict) -> List[str]:
        """统一返回 .text 段 asm 行列表（含地址/字节列，供 cost_local 正则）。"""
        if not res.get("ok"):
            return []
        if res.get("local"):
            objdump = shutil.which("objdump")
            if objdump is None:
                for cand in ("D:/mingw64/bin/objdump.exe", "C:/mingw64/bin/objdump.exe"):
                    if os.path.isfile(cand):
                        objdump = cand
                        break
            if objdump is None:
                return []
            try:
                out = subprocess.run([objdump, "-d", res["obj"]],
                                     capture_output=True, text=True, timeout=120)
                return out.stdout.splitlines() if out.returncode == 0 else []
            except Exception:
                return []
        else:
            r = _ssh(self.host, f"objdump -d {res['obj']}", timeout=120)
            return r.stdout.splitlines() if r.returncode == 0 else []

    def cleanup(self, res: Dict):
        if not res.get("ok"):
            return
        if res.get("local"):
            try:
                os.remove(res["obj"])
            except OSError:
                pass
        else:
            try:
                _ssh(self.host, f"rm -f {res['obj']}", timeout=30)
            except Exception:
                pass


def get_toolchain(profile, name: Optional[str] = None) -> Toolchain:
    """按名取通道；缺省取与 profile.abi 匹配的第一个声明通道，
    都不匹配则 local（approx 口径）。"""
    tcs = profile.raw.get("toolchains", {})
    if name:
        if name not in tcs:
            raise ValueError(f"toolchain '{name}' 不在 profile {profile.name} 的 toolchains 里")
        conf = tcs[name]
    else:
        conf = None
        for cn, c in tcs.items():
            if c.get("abi") == profile.raw.get("abi"):
                conf = dict(c)
                conf.setdefault("kind", cn if cn in ("local", "remote_ssh", "cross") else "local")
                name = cn
                break
        if conf is None:
            conf = {"kind": "local", "abi": "windows-gnu", "cc": "g++", "accuracy": "approx"}
            name = "local"
    return Toolchain(name, conf, profile)


if __name__ == "__main__":
    import sys
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from optimizer import targets
    prof = targets.load()
    print("可用通道:", list(prof.raw.get("toolchains", {}).keys()), "| 部署 ABI:", prof.raw.get("abi"))
    for ch in ("local", "remote_ssh", "cross"):
        try:
            tc = get_toolchain(prof, ch)
        except ValueError as e:
            print(f"[{ch}] 不存在")
            continue
        src = ("#include <cstdint>\nuint64_t f(uint64_t a, uint64_t b){"
               "return a / b + a * 3;}\n")
        res = tc.compile(src, f"-march={prof.arch}")
        n = len(tc.disassemble(res))
        tc.cleanup(res)
        print(f"[{ch}] kind={tc.kind} abi={res.get('abi')} accuracy={res.get('accuracy')} "
              f"fallback={res.get('fallback', False)} ok={res.get('ok')} asm_lines={n}")
