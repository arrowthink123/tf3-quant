"""优云智算 (compshare) GPU 机器的最小 SSH 遥控层。

用法（库）：
    from remote import conn
    with conn() as c:
        print(c.run("nvidia-smi -L"))

用法（命令行）：
    python gpu/remote.py --cmd "nvidia-smi"
    python gpu/remote.py --put  finetune_timesfm3  /root/tf3/finetune_timesfm3
    python gpu/remote.py --get  /root/tf3/finetune_timesfm3/logs/x.pt ./x.pt

连接参数放在 gpu/host.json（自己填，不要外传）：
    {
      "host": "1.2.3.4",          // 优云智算控制台「SSH 登录」里的 IP
      "port": 22,                  // 或者是 3xxxx 的自定义端口
      "user": "root",
      "password": "xxxx",          // 密码登录（二选一）
      "key": "C:/Users/USER/.ssh/id_ed25519_pi",   // 或私钥登录
      "remote_dir": "/root/tf3"    // 远端工作目录
    }
支持环境变量覆盖：TF3_GPU_HOST / _PORT / _USER / _PASSWORD / _KEY / _DIR
"""
from __future__ import annotations

import argparse
import json
import os
import posixpath
import stat
import sys
import time

import re

import paramiko

HERE = os.path.dirname(os.path.abspath(__file__))
CFG_PATH = os.path.join(HERE, "host.json")


_MINGW = re.compile(r"^[A-Za-z]:[/\\]Program Files[/\\]Git[/\\](.*)$")


def _fixpath(p):
    """Git-Bash 会把 /root/x 改写成 C:/Program Files/Git/root/x，这里还原。"""
    m = _MINGW.match(p or "")
    return "/" + m.group(1).replace("\\", "/") if m else p


def load_cfg(path=CFG_PATH, require_host=True):
    cfg = {}
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            cfg = json.load(f)
    env = {
        "host": os.environ.get("TF3_GPU_HOST"),
        "port": os.environ.get("TF3_GPU_PORT"),
        "user": os.environ.get("TF3_GPU_USER"),
        "password": os.environ.get("TF3_GPU_PASSWORD"),
        "key": os.environ.get("TF3_GPU_KEY"),
        "remote_dir": os.environ.get("TF3_GPU_DIR"),
    }
    for k, v in env.items():
        if v:
            cfg[k] = int(v) if k == "port" else v
    if cfg.get("remote_dir"):
        cfg["remote_dir"] = _fixpath(cfg["remote_dir"])
    cfg.setdefault("port", 22)
    cfg.setdefault("user", "root")
    cfg.setdefault("remote_dir", "/root/tf3")
    missing = [k for k in ("host",) if not cfg.get(k)]
    if missing and not require_host:
        cfg["host"] = cfg.get("instance", "cli")
        missing = []
        raise SystemExit(
            "缺少 " + ",".join(missing) + "：请在 gpu/host.json 填 host/port/user/password(或 key)，"
            "或设环境变量 TF3_GPU_HOST 等。"
        )
    return cfg


class Conn:
    def __init__(self, cfg):
        self.cfg = cfg
        self.cli = None
        self.sftp = None

    # ---------- 连接 ----------
    def __enter__(self):
        self.open()
        return self

    def __exit__(self, *a):
        self.close()

    def open(self, timeout=20):
        c = self.cfg
        cli = paramiko.SSHClient()
        cli.set_missing_host_key_policy(paramiko.AutoAddPolicy())
        kw = dict(hostname=c["host"], port=int(c["port"]), username=c["user"],
                  timeout=timeout, banner_timeout=timeout, auth_timeout=timeout,
                  allow_agent=False, look_for_keys=False)
        if c.get("key"):
            kw["key_filename"] = os.path.expanduser(c["key"])
            kw["passphrase"] = c.get("password") or None
        else:
            kw["password"] = c["password"]
        cli.connect(**kw)
        tr = cli.get_transport()
        tr.set_keepalive(30)
        self.cli = cli
        return self

    def close(self):
        try:
            if self.sftp:
                self.sftp.close()
        except Exception:
            pass
        try:
            if self.cli:
                self.cli.close()
        except Exception:
            pass
        self.cli = self.sftp = None

    # ---------- 执行 ----------
    def run(self, cmd, timeout=600, quiet=False):
        """返回 dict(rc, out, secs)。stdout/stderr 合并。"""
        assert self.cli, "先 open()"
        t0 = time.time()
        stdin, stdout, stderr = self.cli.exec_command(cmd, timeout=timeout, get_pty=False)
        out = stdout.read().decode("utf-8", "replace")
        err = stderr.read().decode("utf-8", "replace")
        rc = stdout.channel.recv_exit_status()
        res = dict(rc=rc, out=out + err, secs=round(time.time() - t0, 1), cmd=cmd)
        if not quiet:
            pass
        return res

    def sh(self, script, timeout=3600, tail=200):
        """跑一段多行脚本（bash -s），返回输出。"""
        assert self.cli, "先 open()"
        stdin, stdout, stderr = self.cli.exec_command("bash -s", timeout=timeout)
        stdin.write(script)
        stdin.channel.shutdown_write()
        out, err = [], []
        for line in stdout:
            out.append(line)
            if len(out) % 50 == 0:
                sys.stdout.write(line)
                sys.stdout.flush()
        err = stderr.read().decode("utf-8", "replace")
        rc = stdout.channel.recv_exit_status()
        txt = ("".join(out) + err)
        return dict(rc=rc, out="\n".join(txt.splitlines()[-tail:]))

    # ---------- 传输 ----------
    @property
    def sftp_cli(self):
        if self.sftp is None:
            self.sftp = self.cli.open_sftp()
        return self.sftp

    def mkdirs(self, remote_dir):
        s = self.sftp_cli
        parts = [p for p in remote_dir.split("/") if p]
        cur = "/" if remote_dir.startswith("/") else ""
        for p in parts:
            cur = posixpath.join(cur, p) if cur else p
            try:
                s.stat(cur)
            except IOError:
                s.mkdir(cur)

    def put(self, local, remote, mkdir=True):
        s = self.sftp_cli
        if mkdir:
            self.mkdirs(posixpath.dirname(remote))
        if os.path.isdir(local):
            for root, dirs, files in os.walk(local):
                dirs[:] = [d for d in dirs if d not in ("__pycache__", ".git")]
                rel = os.path.relpath(root, local)
                rd = remote if rel == "." else posixpath.join(remote, rel.replace("\\", "/"))
                self.mkdirs(rd)
                for f in files:
                    self._put_file(os.path.join(root, f), posixpath.join(rd, f))
        else:
            self._put_file(local, remote)

    def _put_file(self, local, remote):
        size = os.path.getsize(local)
        t0 = time.time()
        self.sftp_cli.put(local, remote)
        secs = max(time.time() - t0, .01)
        print(f"  ↑ {local} -> {remote}  {size/1e6:.1f}MB  {size/1e6/secs:.2f}MB/s", flush=True)

    def put_text(self, text, remote):
        """直接把一段文本写成远端文件（写脚本用，免本地中转）。"""
        self.mkdirs(posixpath.dirname(remote))
        with self.sftp_cli.open(remote, "w") as f:
            f.write(text)

    def get(self, remote, local):
        s = self.sftp_cli
        os.makedirs(os.path.dirname(os.path.abspath(local)), exist_ok=True)
        try:
            st = s.stat(remote)
        except IOError:
            print(f"  ! 远端不存在 {remote}", flush=True)
            return
        if stat.S_ISDIR(st.st_mode):
            self.mkdirs(local)
            for name in s.listdir(remote):
                self.get(posixpath.join(remote, name), os.path.join(local, name))
        else:
            t0 = time.time()
            s.get(remote, local)
            secs = max(time.time() - t0, .01)
            print(f"  ↓ {remote} -> {local}  {st.st_size/1e6:.1f}MB  {st.st_size/1e6/secs:.2f}MB/s", flush=True)


def conn(cfg_path=CFG_PATH):
    cfg = load_cfg(cfg_path, require_host=False)
    if cfg.get("backend") == "cli":
        import cscli  # 用官方 compshare CLI 当后端（免密码，凭据由 CLI 管理）
        return cscli.conn(cfg["instance"], cfg.get("remote_dir") or "/root/tf3")
    return Conn(cfg)


def main():
    from probe import probe, render  # 避免循环导入
    ap = argparse.ArgumentParser(description="优云智算 GPU 遥控")
    ap.add_argument("--cmd", help="远端执行一条命令")
    ap.add_argument("--put", nargs=2, metavar=("LOCAL", "REMOTE"))
    ap.add_argument("--get", nargs=2, metavar=("REMOTE", "LOCAL"))
    ap.add_argument("--probe", action="store_true", help="体检远端（GPU/驱动/磁盘/网络）")
    a = ap.parse_args()
    with conn() as c:
        if a.cmd:
            r = c.run(a.cmd)
            print(r["out"])
            print(f"[rc={r['rc']} {r['secs']}s]")
        if a.put:
            c.put(a.put[0], a.put[1])
        if a.get:
            c.get(a.get[0], a.get[1])
        if a.probe or not any([a.cmd, a.put, a.get]):
            rep = probe(c)
            render(rep)
            out_dir = os.path.join(HERE, "out")
            os.makedirs(out_dir, exist_ok=True)
            p = os.path.join(out_dir, f"probe_{c.cfg['host'].replace(':','_')}_{time.strftime('%Y%m%d_%H%M')}.json")
            with open(p, "w", encoding="utf-8") as f:
                json.dump(rep, f, ensure_ascii=False, indent=1)
            print(f"\n已存 {p}")


if __name__ == "__main__":
    main()
