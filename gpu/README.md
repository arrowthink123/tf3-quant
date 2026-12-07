# 云 GPU 微调 TimesFM3：接入说明

目标：本地 Windows（无显卡，torch 2.15.0+cpu）只负责写代码/出报告，
**训练放到优云智算（compshare）的 GPU 机器上**，agent 全程用 SSH 遥控：
同步代码 → 装环境 → 后台训练 → 拉日志/权重 → 出报告。

---

## 0. 现在的技术条件（2026-12-01 实测）

| 项 | 状态 | 证据 |
|---|---|---|
| 本机 GPU | ❌ 无 | `nvidia-smi` 不存在，`torch.cuda.is_available()=False` |
| 本机训练速度 | 🐢 11 秒/step | `lora_rv_run.log`：80 步 ≈ 20 分钟（CPU） |
| 出网（SSH 22） | ✅ 通 | 已用密钥登录另一台 Linux 主机跑通全流程 |
| `compeshare.cn` / `api.ucloud.cn` | ✅ 200 | curl 实测 |
| huggingface.co | ❌ 000（被墙） | 必须走 `HF_ENDPOINT=https://hf-mirror.com`（✅ 200） |
| pypi / 清华源 | ✅ 200 | 远端装依赖没问题 |
| 优云智算桌面端 | 已装 | `D:\Program Files\compshare` |
| **优云机器的 IP/端口/密码** | ❌ **缺** | 需要你从控制台复制给我（见 §1） |
| 代码可移植性 | ✅ 已改 | 10 个 `ft_*.py` 的 `BASE` 改成 `os.environ.get("TF3_BASE", r"<repo>")` |
| GPU 支持 | ✅ 已改 | `ft_lora_train.py` 新增 `--device auto/cpu/cuda`，张量自动 `.to(dev)`，存权重统一落 CPU |
| 遥测工具 | ✅ 已就绪 | `gpu/remote.py`（paramiko 5.1，已装进 `.venv`）、`gpu/probe.py`、`gpu/push.py` |
| SSH/SFTP 上传 | ✅ 实测 5.7 MB/s | 12 个文件（10 段代码 + 2 张表 25MB）已真实上传成功 |
| 远端 Linux 数据管线 | ✅ 实测通过 | 在另一台 Linux 机器上跑 `load_target('rv')`：`train=(1751,512) val=(865,512)`，与本地**完全一致**，NaN=0 |
| GPU 上的 cuda 路径 | ⚠ 待真卡验证 | 已支持 `--device cuda`，但没有卡就无法验证；上机后先跑 `--steps 2` 冒烟 |

> 结论：**技术链路全通，只差优云实例的 SSH 登录信息**。

---

## 1. 我需要你提供什么（三选一）

### A. SSH 直连（最简单，推荐）
优云智算控制台 → 我的实例 → 该实例的「登录」/「SSH」弹窗里有一行类似：

```
ssh -p 23456 root@1.2.3.4
```

把那行（含端口、IP、用户名、密码）发我。密码只落在本地 `gpu/host.json`，不外传。

或者你不想给密码：把下面这行公钥加进实例（控制台一般支持"添加 SSH 公钥"），
我就能免密登录：

```
ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAIJVr0fRU/HXJl6lrllx7VcjrUVyekEevVE3co4nFrgIW USER@LAPTOP-LPEQIQ1I
```

### B. API 密钥（能自动开关机，省机器钱）
优云控制台 → `https://console.compshare.cn/uaccount/api_manage` 生成 公钥/私钥。
我可以据此调 API 建实例/开机/关机/查价格，再走 SSH 训练，做到"用完就关"。

### C. 你手动开好实例，只给 IP + 密码
等同于 A。

---

## 2. 填好凭据后，agent 的执行顺序

```bat
cd /d <repo>

:: 1) 体检：GPU 型号/显存、torch-cuda、磁盘、hf 镜像、pip 源
.venv\Scripts\python.exe gpu\probe.py

:: 2) 上传代码 + 2 张数据表（vrp_daily 20MB + main_close 5MB，共 25MB）
.venv\Scripts\python.exe gpu\push.py sync

:: 3) 远端装环境：torch(cu124) + timesfm==3.0.2 + 依赖，预拉 1.3GB 权重
.venv\Scripts\python.exe gpu\push.py setup

:: 4) 后台训练（tmux 里跑，断线不影响）
.venv\Scripts\python.exe gpu\push.py train --target rv --steps 300 --rank 16

:: 4b) 网格自动刷：4 组超参串行跑，每组独立 tag，跑完自动出汇总表
.venv\Scripts\python.exe gpu\push.py sweep
.venv\Scripts\python.exe gpu\push.py collect      :: → finetune_timesfm3
emote\sweep_summary.csv（按 val IC 排序）

:: 5) 看进度（GPU 占用 + log 尾 25 行）
.venv\Scripts\python.exe gpu\push.py status

:: 6) 回传 logs/ 和 model_lora_rv/ → <repo>\finetune_timesfm3\remote\
.venv\Scripts\python.exe gpu\push.py fetch
```

`gpu/host.json`（照抄改数，别提交到公开仓库）：

```json
{
  "host": "1.2.3.4",
  "port": 22,
  "user": "root",
  "password": "控制台给的密码",
  "key": null,
  "remote_dir": "/root/tf3"
}
```

也可用环境变量：`TF3_GPU_HOST` `TF3_GPU_PORT` `TF3_GPU_USER` `TF3_GPU_PASSWORD` `TF3_GPU_KEY` `TF3_GPU_DIR`。
（Git-Bash 里 `TF3_GPU_DIR=/root/x` 会被 MSYS 改写成 `C:/Program Files/Git/root/x`，代码已自动还原；
在 cmd/PowerShell 里没有这个问题。）

`sweep` 的默认网格写在 `gpu/push.py` 顶部 `DEFAULT_GRID`，改那里就是改网格：
`rv(r8/lr1e-3)`、`rv(r16)`、`rv(r8/lr3e-3)`、`slope(r8)`。

---

## 2.0 路线 B（推荐）：用桌面端自带的官方 compshare CLI

你装的「优云智算」桌面端 = `cn.compshare.desktop`（内部代号 astraflow，用户数据在
`%APPDATA%\astraflow-desktop`），里面**已经自带官方 CLI**：

```
%APPDATA%\astraflow-desktop\python-environments\managed-c0cb1621a8d58eec\Scripts\compshare.exe   (v0.3.5)
```

它能直接干完我要的全部动作（`instance list/show/start/stop/create/wait/ssh/cp/price/billing/schedule`），
而且 `instance ssh --auto-password` 会自己调 API 拿密码、`instance cp` 直接传文件，
**所以根本不需要你把 SSH 密码给我**。唯一前提：CLI 凭据要配一次。

### 配一次（两选一）
1. 桌面端「设置 → CompShare → Access Key」填公钥/私钥（控制台 `console.compshare.cn/uaccount/api_manage` 生成）→ CLI 自动同步；
2. 或自己跑：`compshare config set --name default --public-key <公钥>`（私钥交互式输入），
   或设环境变量 `COMPSHARE_PUBLIC_KEY` / `COMPSHARE_PRIVATE_KEY`。

> 不要把 key 贴进聊天；写成本地文件或环境变量即可。

### 配好后的命令
```bat
.venv\Scripts\python.exe gpu\cscli.py doctor                 :: 自检（Credentials 应为 OK）
.venv\Scripts\python.exe gpu\cscli.py list                   :: 我的实例
.venv\Scripts\python.exe gpu\cscli.py show <实例名>           :: IP/端口/状态/计费
.venv\Scripts\python.exe gpu\cscli.py run  <实例名> "nvidia-smi"
.venv\Scripts\python.exe gpu\cscli.py put  <实例名> data.parquet :/root/tf3/db/tables/data.parquet
.venv\Scripts\python.exe gpu\cscli.py get  <实例名> :/root/tf3/finetune_timesfm3/model_lora_rv ./model_lora_rv
.venv\Scripts\python.exe gpu\cscli.py stop <实例名>           :: 省钱，跑完必做
```

`gpu/cscli.py` 里的 `CSConn` 与 `remote.py` 的 `Conn` 同接口，
所以 `push.py` 的 `sync/setup/train/status/fetch` 换成 CLI 后端也能直接用。

## 3. GPU 上能多做什么（这才是上云的理由）

本地 CPU：11 s/step，300 步 ≈ 55 分钟，一次只能试一组超参。
云上（4090/3090 级，334M 参数、batch 8、ctx 512，预计 0.1~0.3 s/step）：

| 实验 | CPU 本地 | 云 GPU（估） |
|---|---|---|
| 单次 300 步 LoRA | 55 min | 1~2 min |
| rank×lr×target 12 组网格 | 11 h | 15~25 min |
| 全参数微调（不只 LoRA） | 不可行（显存/时间） | 可行（24GB 起，bf16+梯度检查点） |
| 更长的上下文 / 更多协变量 / 多品种交叉验证 | 太慢 | 一晚跑完 |

所以「自动化的 agent」真正能做的是：**把实验网格丢上去，跑完自动拉回指标表，按 val IC / MAE 排序，再决定下一轮网格**——这一步现在缺的只是机器凭据。

---

## 4. 已知风险 / 要提前决定的事

1. **按量计费**：训练完必须关机。要不要我做 `push.py stop`（调 API 关机）？
2. **镜像**：优先选 `PyTorch 2.x + CUDA 12.4` 的官方镜像，`setup` 就只补 `timesfm`；
   若镜像是纯净 Ubuntu，`setup` 会自己装 torch（约 2.5GB 下载）。
3. **数据合规**：上传的只有 2 张聚合表（期货波动率/收盘），不含 tick、不含账户信息。
4. **权重版本**：`timesfm==3.0.2`（与本地一致），模型 `google/timesfm-3.0-pytorch`。
5. **口径不变**：train ≤2024-12-31 / val 2025 / test ≥2026-01-01，SR 全程留出；
   云端只换算力，不改评估口径，结果与本地可比。

---

## 5. 文件清单

| 文件 | 作用 |
|---|---|
| `gpu/remote.py` | SSH/SFTP 最小遥控层（密码或密钥，含 put/get/run） |
| `gpu/probe.py` | 远端体检：GPU/驱动/显存/torch-cuda/磁盘/镜像源 + 判定 |
| `gpu/push.py` | `sync / setup / train / status / fetch / shell / probe` 七条命令 |
| `gpu/setup_remote.sh` | 远端装 CUDA torch + timesfm + 预拉权重 + bf16 算力自测 |
| `gpu/host.json` | ← 你填连接信息（示例见 `host.example.json`） |
| `gpu/host_dsa.json` | 已验证链路用的另一台机器（无 GPU，仅作冒烟测试） |
| `gpu/cscli.py` | 官方 compshare CLI 包装（list/show/run/put/get/stop + `CSConn` 适配器） |

---

## 6. 实战记录（2026-12-01 深夜，已跑通）

| 步骤 | 结果 |
|---|---|
| `cscli.py doctor` | Credentials OK，API 连上，5 个可用区 |
| `instance search` | 4090 只有 `cn-wlcb-01`（乌兰察布）有货；上海二/华北一当时无库存 |
| `instance create` | 4090×1 / 16C / 64G / 60G SSD，按量 **2.05 元/h**，2 分钟起机 |
| `probe.py` | 4090 24G / 驱动 570.153.02 / 16 核 / 44G 可用 / hf+pypi 都直连 |
| `sync + setup` | 代码+25MB 数据上传；venv 5.8G；权重 hf-mirror 3 秒拉完 1.3G |
| 冒烟 | `--device cuda` 通，**0.3 秒/step**（CPU 11 秒，36×），loss 与本地一致 |
| 网格 | 11 组 × 300 步，共 30 分钟，全部回传 meta |
| 关机 | `cscli.py stop` → State=Stopped，磁盘保留，环境不用重装 |

### 踩过的四个坑（都已在代码里修掉）
1. **Ubuntu 镜像没有 pip/venv** → `setup_remote.sh` 自动 `apt install python3-pip python3-venv`；
2. **清华 PyPI 的 torch 是 cu130**，驱动只到 12.8 → `torch.cuda.is_available()=False`；改用 **`torch==2.8.0`（cu128）** 立即可用；
3. **桌面端 CLI 是 GBK 解码**，远端中文/进度条输出会让它崩、`stdout` 变 `null` → `cscli._env()` 强制 `PYTHONUTF8=1`；
4. **CLI 的 crontab 式长任务会超时**（默认 40 分钟）+ **脚本 CRLF 让 bash 报 `invalid option name`** → 长任务一律 `setsid nohup ... > log`，上传前统一 LF。

### 结论
算力不再是瓶颈（36×），瓶颈是**样本量**：17 个品种、1751 个训练窗，LoRA 在 3e-3/rank8 上出现过一次微弱提升（MAE 0.2645→0.2546），但换 3 个种子后 2/3 不复现 → 与本地结论一致（§11.176）。
下一步真正该做的是「扩品种/扩频把训练窗做到 1 万+」，而不是继续调 LoRA 超参。
