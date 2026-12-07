"""用优云智算桌面端自带的**官方 compshare CLI** 管 GPU（不用你给 SSH 密码）。

桌面端（AstraFlow / cn.compshare.desktop）里已经装好 `compshare.exe`（v0.3.5），
能力覆盖：instance list/show/start/stop/create/wait/ssh/cp/price/billing/schedule。

前提：CLI 凭据已配置（`compshare doctor` 的 Credentials=Success），两种办法：
  1) 桌面端「设置 → CompShare → Access Key」填一次公钥/私钥（自动同步给 CLI）；
  2) 自己跑：compshare config set --name default --public-key <公钥>（交互式输私钥），
     或设环境变量 COMPSHARE_PUBLIC_KEY / COMPSHARE_PRIVATE_KEY。

用法：
    python gpu/cscli.py doctor                 # 凭据/依赖自检
    python gpu/cscli.py list                   # 我的实例
    python gpu/cscli.py show <实例名>           # 详情（IP/端口/状态/计费）
    python gpu/cscli.py run <实例名> "nvidia-smi"
    python gpu/cscli.py put <实例名> ./local.txt :/root/local.txt
    python gpu/cscli.py get <实例名> :/root/out.txt ./out.txt
    python gpu/cscli.py stop <实例名>           # 省钱，跑完必做
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import time

DEFAULT_EXE = os.path.expanduser(
    r"~/AppData/Roaming/astraflow-desktop/python-environments/managed-c0cb1621a8d58eec/Scripts/compshare.exe")
EXE = os.environ.get("COMPSHARE_CLI", DEFAULT_EXE)
KEYFILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "compshare.key")


def _env():
    """把 gpu/compshare.key（两行：公钥/私钥）注入子进程环境，避免写死任何凭据。"""
    e = dict(os.environ)
    # CLI 是 Windows 上的 Python，用 GBK 解码远端输出会崩（stdout 变 null），强制 UTF-8
    e.setdefault("PYTHONUTF8", "1")
    e.setdefault("PYTHONIOENCODING", "utf-8")
    if os.path.exists(KEYFILE) and not (e.get("COMPSHARE_PUBLIC_KEY") and e.get("COMPSHARE_PRIVATE_KEY")):
        with open(KEYFILE, encoding="utf-8") as f:
            lines = [x.strip() for x in f.read().splitlines() if x.strip()]
        if len(lines) >= 2:
            e.setdefault("COMPSHARE_PUBLIC_KEY", lines[0])
            e.setdefault("COMPSHARE_PRIVATE_KEY", lines[1])
    return e


def _exe():
    if os.path.exists(EXE):
        return EXE
    raise SystemExit(f"找不到 compshare CLI：{EXE}\n可用环境变量 COMPSHARE_CLI 指定路径。")


def raw(args, timeout=180, show_sensitive=False):
    """跑一条 CLI 命令，返回 (rc, stdout, stderr)。"""
    cmd = [_exe()]
    if show_sensitive:
        cmd.append("--show-sensitive")
    cmd += ["--json"] + list(args)
    p = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8",
                       errors="replace", timeout=timeout, env=_env())
    return p.returncode, p.stdout, p.stderr


def call(args, timeout=180, show_sensitive=False, allow_fail=False):
    rc, out, err = raw(args, timeout, show_sensitive)
    try:
        j = json.loads(out.strip().splitlines()[-1]) if out.strip() else {}
    except Exception:
        raise RuntimeError(f"CLI 输出不是 JSON（rc={rc}）：\n{out[:400]}\n{err[:400]}")
    if not j.get("ok", True) and not allow_fail:
        e = j.get("error", {})
        raise RuntimeError(f"{e.get('code')}: {e.get('message')}")
    return j.get("data", j)


def doctor():
    """doctor 失败时也会返回 ok=false，但 checks 在 error.details 里，这里统一取出来。"""
    rc, out, err = raw(["doctor"])
    txt = out.strip().splitlines()[-1] if out.strip() else "{}"
    try:
        j = json.loads(txt)
    except Exception:
        raise RuntimeError(f"doctor 输出无法解析：{out[:300]} {err[:300]}")
    checks = (j.get("data") or {}).get("checks")         or ((j.get("error") or {}).get("details") or {}).get("checks") or []
    return {"checks": checks, "ok": j.get("ok", False)}


def configured():
    try:
        d = doctor()
    except Exception:
        return False
    for c in d.get("checks", []):
        if c.get("Check") == "Credentials":
            return c.get("Status") == "Success"
    return False


def instances():
    d = call(["instance", "list"])
    if isinstance(d, list):
        return d
    for k in ("instances", "items", "list", "data"):
        if isinstance(d.get(k), list):
            return d[k]
    return []


def find(name):
    for it in instances():
        for k in ("name", "instance_name", "InstanceName", "id", "uhost_id", "UHostId"):
            if str(it.get(k, "")) == name:
                return it
    raise SystemExit(f"没找到实例 {name}；现有：{[i.get('name') for i in instances()]}")


def ssh_argv(name, remote_cmd=None, print_only=False):
    a = ["instance", "ssh", name]
    if print_only:
        a.append("--print")
    if remote_cmd:
        a += ["--", remote_cmd]   # 远端由用户 shell -c 执行，整条命令作为单个参数传
    return a


# ---------------- 和 gpu/remote.py 同接口的适配器 ----------------
class CSConn:
    """让 gpu/push.py 可以直接用 CLI 当传输/执行后端。"""

    def __init__(self, name, remote_dir="/root/tf3"):
        self.name = name
        self.cfg = dict(host=f"compshare:{name}", port=None, user="root",
                        remote_dir=remote_dir, backend="cli")

    def __enter__(self):
        return self

    def __exit__(self, *a):
        pass

    def run(self, cmd, timeout=1800, quiet=False):
        t0 = time.time()
        rc, out, err = raw(ssh_argv(self.name, cmd), timeout=timeout)
        try:
            j = json.loads(out.strip().splitlines()[-1])
            d = j.get("data") or {}
            return dict(rc=int(d.get("exit_code", 0 if j.get("ok") else 1)),
                        out=(d.get("stdout") or "") + (d.get("stderr") or ""),
                        secs=round(time.time() - t0, 1), cmd=cmd)
        except Exception:
            return dict(rc=rc, out=out + err, secs=round(time.time() - t0, 1), cmd=cmd)

    def sh(self, script, timeout=3600, tail=200):
        self.run(f"mkdir -p {self.cfg['remote_dir']}")
        tmp = os.path.join(tempfile.gettempdir(), "tf3_remote.sh")
        with open(tmp, "w", encoding="utf-8", newline="\n") as f:
            f.write(script)
        remote = f"{self.cfg['remote_dir']}/.tf3_remote.sh"
        self.put(tmp, remote)
        r = self.run(f"bash {remote}", timeout=timeout)
        return dict(rc=r["rc"], out="\n".join(r["out"].splitlines()[-tail:]))

    def mkdirs(self, d):
        self.run(f"mkdir -p {d}")

    def put(self, local, remote):
        call(["instance", "cp", self.name, local, ":" + remote], timeout=3600)

    def put_text(self, text, remote):
        tmp = os.path.join(tempfile.gettempdir(), "tf3_put.txt")
        with open(tmp, "w", encoding="utf-8", newline="\n") as f:
            f.write(text)
        self.put(tmp, remote)

    def get(self, remote, local):
        call(["instance", "cp", self.name, ":" + remote, local], timeout=3600)


def conn(name, remote_dir="/root/tf3"):
    return CSConn(name, remote_dir)


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("action", nargs="?", default="list",
                    choices=["doctor", "list", "show", "run", "put", "get", "start", "stop", "schedule"])
    ap.add_argument("rest", nargs=argparse.REMAINDER)
    a = ap.parse_args()
    r = [x for x in a.rest if x != "--"]
    if a.action == "doctor":
        d = doctor()
        for c in d.get("checks", []):
            mark = "OK " if c.get("Status") == "Success" else "FAIL"
            print(f"[{mark}] {c.get('Check'):12s} {c.get('Detail')}")
        print("\n凭据可用" if configured() else "\n凭据不可用：见 gpu/cscli.py 顶部说明")
    elif a.action == "list":
        for it in instances():
            print(json.dumps(it, ensure_ascii=False))
    elif a.action == "show":
        print(json.dumps(call(["instance", "show", r[0]], show_sensitive=True), ensure_ascii=False, indent=1))
    elif a.action == "run":
        with conn(r[0]) as c:
            print(c.run(r[1])["out"])
    elif a.action == "put":
        call(["instance", "cp", r[0], r[1], r[2]], timeout=7200)
    elif a.action == "get":
        call(["instance", "cp", r[0], r[1], r[2]], timeout=7200)
    elif a.action in ("start", "stop"):
        # CLI 的 start/stop 只认 UHostId，按 Name 传会 "instance not found"
        target = r[0]
        for it in instances():
            if target in (it.get("Name"), it.get("UHostId")):
                target = it.get("UHostId")
                break
        args = ["instance", a.action, target, "--wait"]
        print(json.dumps(call(args, timeout=900), ensure_ascii=False))
    elif a.action == "schedule":
        print(json.dumps(call(["instance", "schedule", r[0]] + r[1:]), ensure_ascii=False))


if __name__ == "__main__":
    main()
