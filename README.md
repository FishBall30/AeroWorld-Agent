# AeroWorld-Agent · v3.15

**Executable world models and predictive slice control for civil aerial networks**
**面向民用低空通信网络的可执行世界模型与预测式切片调度**

AeroNet-TruthBench models air mobility, radio links, per-flow queues and workflow
dependencies in one clock. A rule generator only sees the public task. The
verifier checks an explicitly bounded projection of each rule. The scheduler
then rolls the model forward from its own state, using settled link reports
to update its decisions. The examples exercise a synthetic network offline.

本工程面向应急通信中继和基础设施巡检等民用场景。仿真器逐槽更新机动状态、链路容量、业务队列和任务进度。规则生成器读取公开任务描述，验证器在指定投影域内检查候选函数。调度器依据已结算的链路回执更新预测并分配切片资源。示例只操作合成网络。

## Architecture / 模块分工

| Directory / 目录 | Function | 功能 |
| --- | --- | --- |
| `truth_bench/` | Vectorized environment and YAML scenarios | 向量化环境、传播模型与场景 |
| `agents/` | Task decomposition, rule synthesis, Z3 checks, causal probes, online revision | 任务分解、规则合成、形式化检查、因果探测与在线更新 |
| `agents/v3/` | Compiled execution, delayed feedback and conformal prediction | 编译执行、延迟回执与共形预测 |
| `baselines/` | B1–B7 interfaces, numerical predictors and offline fixtures | 基线接口、数值预测器与离线样例 |
| `downstream_mpc/` | Two-hop forwarding, FIFO accounting, airtime and slice planning | 两跳中继、先进先出核算、空口与切片规划 |
| `llm_backend/` | Response cache, NF4, LoRA, grammar constraints and routing | 响应缓存、本地量化、适配器、语法约束与路由 |
| `rlvr_gvpo/` | AST task generation, reward checks, GRPO and DAPO | 语法树任务生成、奖励核验与训练 |
| `eval_suite/` | Scenario interfaces, service metrics and exact paired tests | 场景接口、业务指标与精确配对检验 |

## Installation / 安装

Use CPython 3.12 from the repository root. The following commands use
PowerShell. The CPU build of PyTorch suffices for the examples and core
unit tests. The first installation downloads dependencies.

在仓库根目录用 PowerShell 创建 Python 3.12 虚拟环境。首次安装需下载依赖。示例和核心单元测试可使用 CPU 版 PyTorch。

```powershell
py -3.12 -m venv .venv
$py = '.\.venv\Scripts\python.exe'
& $py -m pip install torch --index-url https://download.pytorch.org/whl/cpu
& $py -m pip install -r requirements.txt
```

For CUDA training, start with a compatible GPU build of PyTorch. The optional
`configs/constraints-win-py312.txt` records a CUDA environment. Supply model
weights separately. `rlvr_gvpo/model_store.py` defines the expected snapshot
layout and checksums. `& $py -B -m rlvr_gvpo.v3.dapo_train --help` lists the
training entry points. The examples require neither credentials nor weights.
The distribution contains no configuration for a remote provider.

训练前请按本机显卡与驱动版本安装适配的 PyTorch。`configs/constraints-win-py312.txt` 记录可选的 CUDA 依赖版本，模型权重需另行准备。快照目录和文件校验规则见 `rlvr_gvpo/model_store.py`，训练入口可通过上面的帮助命令查看。下列示例无需密钥或模型权重。此发行包不提供任何远程服务配置。

## Desktop Studio / 桌面端

After installing the dependencies, run `Build_AeroWorld_Studio.bat` on Windows x64.
It uses the local .NET Framework compiler and the icon included here. Open
`AeroWorld_Studio.exe` or run `Create_Desktop_Shortcut.bat` to create a shortcut.
`Launch_AeroWorld_Studio.bat --self-test` runs the diagnostic checks. The GUI
requires a graphical desktop with Tcl/Tk. It runs locally without a server.

Studio checks .venv first, then AEROWORLD_PYTHON and the active Python 3.12 x64 environment.
Use an absolute python.exe path. The launch directory stays independent of the interpreter.
Studio starts persistent workers for the physics model, the nominal baseline
and the optional neural model. Loading weights and checking the rule template
take place once. The 50-slot timer includes all forecasts and their transfer
to the UI. During replay only screen coordinates interpolate between slots.
On Windows, a dedicated thread owns the playback window. It submits each
sample in sequence at a target of 120 frames per second. At 4× speed the
full run includes 1,471 samples. Frame times measure completed client draws.
The number of frames visible on a display also depends on its refresh rate.
The overview waits until its first plot has been drawn, then schedules warm-up
after 1.5 seconds of uninterrupted display. Only the rule parameters are
certified in advance. A switch still depends on four settled observations.
On supported hybrid CPUs the neural worker has four dedicated cores. A
private high-resolution timer paces the Windows playback thread.
A 320 dpi snapshot combines the 3D scene, node readings and the full
50-slot error and bandwidth plots. The diagnosis page evaluates data locally.
System checks link to the README, license, requirements, settings and scenarios.
The Windows test environment used Python 3.12.10 x64 and PyTorch 2.14.1+cu130.

在 Windows x64 上安装依赖后，双击 `Build_AeroWorld_Studio.bat` 编译启动器。
构建与运行依次选择项目 .venv、AEROWORLD_PYTHON 指定的解释器、已激活的 Python 3.12 x64 环境。
双击 `AeroWorld_Studio.exe` 启动，或运行 `Create_Desktop_Shortcut.bat` 创建桌面快捷方式。
`Launch_AeroWorld_Studio.bat --self-test` 用于诊断。界面需要图形桌面和 Tcl/Tk。
数字孪生将引擎初始化和 50 槽计算分别计时。缓存命中时显示原计算耗时。
回放只对画面坐标做插值，读数仍取已结算的时隙。Windows 下的专用线程按顺序提交完整画面。
4 倍速从第 1 槽到第 50 槽共 1,471 帧。帧率按客户端完成绘制计，实际显示还受刷新率影响。
首页首图绘制完成后，若连续停留 1.5 秒，程序会加载引擎并预认证静态参数。
规则切换仍取决于连续四帧已结算观测。在支持的混合架构处理器上，神经通道独占四颗计算核心。
Windows 呈现线程使用独立高精度计时器。保存的 320 dpi 快照含三维场景、节点读数、
50 槽误差曲线与带宽系数曲线。诊断与演化页首次打开时在本地计算。
系统自检页可打开项目说明、许可、依赖清单、配置目录与场景目录。
Windows 测试环境使用 Python 3.12.10 x64 和 PyTorch 2.14.1+cu130。

```powershell
& $py -B -m desktop_app
& $py -B -m desktop_app --self-test
```

Use the live benchmark on the first page to generate local data. The other
views provide a 3D simulation, a rule editor with Z3 checks, causal diagnosis
and online updates, paired relay scheduling and runtime diagnostics. The
test renders all six views and checks their window captures. CPU operation requires no
model downloads. Optional neural inference requires separately supplied
compatible weights. The rule editor enables strict token filtering.

在首页使用即时评测生成本机数据。其他页面提供三维推演、规则编辑与 Z3 验证、主动诊断与在线更新、
双体制调度对比和运行环境自检。自检会逐页渲染并核对窗口截图。基础功能可离线使用 CPU 运行。
可选神经模型需要另行提供匹配的本地权重。规则编辑器的本地生成默认启用严格词元过滤。

### Reproduce a decision / 核对一次决策

Choose a seed and scenario before computing a trajectory. Change one setting
at a time, then save the evidence outside the checkout. A forecast is local
to the simulated network. Only a receiver's authorized fields enter its view.

先选定种子与场景，再计算轨迹。每次只变更一个条件，便于追踪差异。
请将导出文件保存在项目目录之外。界面结果只适用于相应的模拟网络，接收方视图受字段授权限制。

| View / 页面 | Action and output | 操作与结果 |
| --- | --- | --- |
| 01 Overview / 总览 | Run a local comparison on a common action sequence. | 选择即时评测，在相同动作下比较预测。 |
| 02 Twin / 孪生 | Rotate, zoom or select a node. Reset the view or save the scene with its readouts as PNG. | 拖动旋转、滚轮缩放、点击选点。重置视角，或把画面与右侧读数存为快照。 |
| 03 Rules / 验证 | Inspect a failed obligation and compare the repaired program. Export the code, checks and witness as Markdown. | 注入故障，核对反例、修补差异与验证耗时，导出 Markdown 报告。 |
| 04 Diagnosis / 诊断 | Compare active and passive probes. Export the vector plot at 320 dpi or inspect the posterior and all 50 slots in CSV. | 对照主动与被动探测，导出 320 dpi 图或含后验权重、预测区间和实测值的 CSV。 |
| 05 Scheduling / 调度 | Hold the route fixed across radio models. Export a 320 dpi chart or per-policy CSV with queue checks and timing. | 固定航线比较两种射频体制，导出 320 dpi 图或含策略、队列核验与决策耗时的 CSV。 |
| 06 Health / 自检 | Inspect local dependencies and scenario availability. | 核对本机依赖、场景文件与可选设备。 |

A successful bounded proof covers its stated projection. Concurrent replay
tests concrete joint loads. Neither check establishes flight safety over
unobserved terrain. Compare policies on the same seed and radio model before
interpreting service rates. The public build computes its own examples locally.

有界证明仅覆盖指定投影，并发重放用于检验具体联合负载。两者均无法对未知地形给出飞行安全保证。
比较服务达标率时请固定种子与射频体制。公开版在本地生成示例数据。

## Offline walkthrough / 离线示例

**1. Simulate a slot / 推进一个时隙**

```python
from truth_bench import AeroNetTruthEnv, SCENARIO_DIR

env = AeroNetTruthEnv.from_yaml(SCENARIO_DIR / "A01_nominal_32uav_lowload.yaml")
env.reset(seed=42)
state, metrics = env.step()
print(state.step_t, metrics.total_throughput_mbps)
```

**2. Check a rule and a faulty variant / 验证规则与错误变体**

```python
from agents.verification_examples import examples
from agents.z3_verifier import verify

for name in ("control", "negative_queue"):
    verdict = verify(examples()[name])
    print(name, verdict.passed, verdict.minimal_cti)
```

A passing check covers the declared local abstraction. A multi-slot network
trajectory still needs evaluation. A timeout gives no certificate.

通过检查仅说明规则在所声明的局部抽象域内满足相应约束。多时隙网络行为仍需通过仿真评价，求解超时不能作为证明。

**3. Schedule traffic / 运行预测式调度**

```python
import yaml
from downstream_mpc.qos import ParetoPlanner, QOS_ARM, TransmitterAirtimeRelayPlant
from eval_suite.panel import start
from scripts.smoke import program
from truth_bench import AeroNetTruthEnv, SCENARIO_DIR

case = yaml.safe_load((SCENARIO_DIR / "A01_nominal_32uav_lowload.yaml").read_bytes())
env = AeroNetTruthEnv(case)
env.reset(seed=42)
initial, cfg = start(case, 42)
planner = ParetoPlanner(QOS_ARM, initial, cfg, program(), airtime=True)
plant = TransmitterAirtimeRelayPlant(env)
action, via, info = planner.decide(None)
state, metrics = plant.step(action, via, visible=planner.visible)
print(info["depth"], metrics.extra["max_theta"])
```

The first decision has no report. `scripts/smoke.py` also exercises the next
decision using the first settled receipt and checks relay accounting.
`Planner` in `downstream_mpc/wm_mpc_controller.py` supports static, B5, B6
and model-based dispatch. `downstream_mpc/qos.py` provides AW-QoS-Pareto and
the DirectFirst ordering for feasible short direct broadband links.
RegimeDirectFirst imposes a shared sender-band budget only when the selected
radio model uses shared airtime. The historical policies remain available.
`UnifiedParetoPlanner` selects separate budgets for parallel links and
shared airtime and allocates residual direct broadband service.

首槽尚无回执。`scripts/smoke.py` 还会用首槽已结算的回执作出第二次决策，并核对中继账目。`Planner` 支持静态、B5、B6 和基于世界模型的调度。`downstream_mpc/qos.py` 提供 AW-QoS-Pareto 策略，以及在紧急业务预留后优先安排可行短距宽带直连的 DirectFirst 策略。RegimeDirectFirst 仅在共享空口模式下施加发送端分频段时分约束。

`UnifiedParetoPlanner` 分别处理并行链路与发送端共享空口约束，并利用剩余切片份额为宽带直连分配服务。

## Verification / 运行检查

```powershell
& $py -B -m scripts.smoke
& $py -B -m pytest -p no:cacheprovider -q
```

The hardware-dependent simulator benchmark is a separate CLI. Run
`& $py -B -m scripts.run_gate1` on an idle machine to write local timing logs.

硬件相关的仿真吞吐测试单独运行。可在机器空闲时执行 `& $py -B -m scripts.run_gate1`，该命令会在本地生成计时日志。

## License / 许可

MIT. Model weights and external dependency licenses are separate.
本工程采用 MIT 许可。模型权重与第三方依赖各自遵循原有许可。
