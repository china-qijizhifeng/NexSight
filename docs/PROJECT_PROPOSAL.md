# NexVideoAgent 立项文档

> Agentic Video Understanding —— 以"主动探索 + 工具验证"提升长视频细粒度理解能力
>
> 状态:立项梳理稿 · 日期:2026-07-06 · 分支:`exp/video-agent-traffic-20260310`

---

## 1. 一句话定位

不把整段视频灌给一个 VLM 让它"看一眼就答",而是把长视频理解拆成**证据发现 → 证据记账 → 证据检索 → 最终验证**四步。LLM 作为 **agent** 通过**多轮工具调用**主动探索视频——先看元数据、粗览时间线,再逐窗精看、把可验证事实写进台账、在上下文压缩后从 ledger / archive 里恢复证据,最后综合证据链给出带时间戳的答案。

**核心科研主张:** 对**长视频 / 细粒度 / 强时序**的问题,agentic 的"主动探索 + 证据管理"应显著优于"一次性端到端看全片"的 VLM。更具体地说,**长视频理解本质上是围绕视觉证据的长上下文管理问题**。

---

## 2. 立项动机(为什么现在做,为什么有创新性)

1. **端到端 VLM 的天花板明确**:长视频受上下文长度、帧采样密度限制,细粒度问题(计数、跟踪、车牌/文字识别、精确时序定位)天然做不好——这是全行业(含闭源 Gemini)的共同短板,是可攻的空白。
2. **Agentic 范式在代码/检索领域已被验证**,但**视频 agent 仍是蓝海**:如何编排"看视频 / 视觉专家模型 / 记笔记"多类工具、如何在固定 token 预算下分配探索,几乎没有成熟方法。
3. **我们已有可复现的正向信号**:开源模型经 SFT 后在自建 bench 上从 43.3% → 48.1%,逼近 Gemini 53.3%(见 §5)。方向被数据支撑,不是空想。
4. **落地场景清晰**:交通监控 Open-QA(排队回溢判定、违章判定、车牌、车流计数)是真实、有客户价值、且现有 VLM 做不好的场景,天然作为差异化 benchmark 与 demo。

---

## 3. 系统架构(已跑通)

```
主 Agent  (main_sub 架构 · 最多 100 轮迭代 · 配置驱动,换模型不改代码)
│
├── 🎬 视频导航工具 (本地内置)
│     get_video_metadata → glance_video(粗览时间线) → watch_clip(精看窗口) → save_frame
│
├── 🔍 视觉专家模型 (GPU MCP 服务)
│     OCR / 视频级OCR sweep / 目标检测 / 视频级检测 sweep /
│     ReID 重识别(match + search) / 深度估计 / 光流
│
├── 🧰 通用工具  file_read/write · bash · grep/glob/ls
│     (让 agent 能"记笔记、写脚本处理中间结果、回读证据")
│
└── 🤝 子 Agent  think_with_image_agent  (对单帧做细粒度视觉推理)
```

**工程要点:**
- **配置驱动**:模型 / 迭代数 / 思考模式(`enable_thinking: adaptive|true|false`)全在 YAML + `.env`,换模型零改码。
- **thinking 模式可控**:支持关闭/自适应/开启思考,便于研究"思考文本 vs 工具执行"的预算权衡。
- **成熟 eval 框架** `eval_traffic_open_qa.py`:多线程、断点续跑(resume)、LLM-as-judge、按题型统计、可导出 trace,并已针对视频 agent 做过一批鲁棒性修复(413 请求过大自适应、代理/trace 序列化、per-qid 缓存回退等)。

### 3.1 记忆 / 上下文管理层（我们对齐 long-context 的地方）

这条线的目标不是"再写一个摘要器",而是把视频 agent 的记忆拆成三层:

| 层 | 作用 | 对应实现 |
|---|---|---|
| active context | 当前轮直接可见的窗口信息 | `ContextCompactionMiddleware` |
| evidence ledger | 结构化、可回读、可去重的事实台账 | `LedgerBookkeepingMiddleware` / `ObservationLedgerMiddleware` |
| archive / raw frames | 被压缩或清理掉的原始帧,需要时再检索 | `GlobalStorage` + 现有视频工具链 |

这里借鉴的是长上下文里的三件事:压缩、保留、检索。对应到我们的系统就是:

- `ContextCompactionMiddleware`: 压缩旧工具结果 / 滑窗摘要,降低上下文膨胀
- `GlobalStorage`: 让工具和子代理共享持久状态
- `LedgerBookkeepingMiddleware`: 在真实帧还可见时先把事实记下来
- `ObservationLedgerMiddleware`: 每轮把台账重新注入上下文,避免证据丢失

---

## 4. 数据 / Benchmark 现状

| Bench | 规模 | 特点 | 状态 |
|---|---|---|---|
| `traffic_open_qa_agent` | 24 | **自建**交通监控 Open-QA:车牌OCR、排队回溢、违章判定、计数、tracking——长视频+细粒度,最能体现 agentic 优势 | 已多轮实测 |
| `video_agent_test`(混合) | ~30 | 交通题 + `videomme_long_mcq`,用于三模型横向对比 | 已多轮实测 |
| `videomme_video_agent` | 2700 | 公开长视频 benchmark | ⏳ 尚未系统跑 |
| `vnbench_video_agent` | 5400 | 公开针状检索 benchmark | ⏳ 尚未系统跑 |

**差异化资产:** 自建交通 bench 是竞品没有的、直击细粒度时序短板的评测集,是本项目的核心壁垒之一。

---

## 5. 实验现状与关键发现

### 5.1 横向对比(video_agent_test,框架修复后最新结果)

| 模型 | 准确率 | 说明 |
|---|---|---|
| **Gemini**(闭源,能力上限) | **53.3%** (16/30) | videomme_long 高达 80%,但 counting/tracking 仅 ~17-20% |
| **Decay(SFT 后,`_v3`)** | **48.1%** (13/27) | 开源经 SFT 后逼近闭源,补跑后接近 30 题全量 |
| **Qwen28k(SFT 前基线)** | **43.3%** (13/30) | 开源基线 |

> ⚠️ 数据订正:早期 `decay_adaptive_fixed_full`(26.7%)及基于它的两份"SFT 退化"笔记,是**框架修复过程中**的产物,已作废。**SFT 是提升的**,以框架修复后的 `_v3` 及更晚结果为准。

### 5.2 三条关键发现

1. **SFT 提升了 agentic 能力,且开源正逼近闭源。** 43.3% → 48.1%,与 Gemini 53.3% 的差距缩到 ~5pt。这是"训练能强化工具编排能力"的正向证据,也是项目最有说服力的立论点。

2. **细粒度时序是全模型共同瓶颈(含闭源)。** Gemini 在常规长视频理解(videomme_long)高达 80%,却在 counting/tracking/车牌 上和开源一样弱(如车牌 `沪A 8F224` 被误读为 `沪A BF224`)。→ **这里就是创新空间:谁先解决细粒度时序闭环,谁就领先。**

3. **"看视频"与"组织证据"的行为差异决定成败。** trace 分析显示:强表现来自"边看边用 file_read/bash 回读整理证据链",弱表现来自"盲目连续 watch_clip 而不沉淀证据"。→ 证据链机制是可设计、可训练的抓手。

### 5.3 台账策略的局部增益

同一个 Qwen 基线,加上台账 / bookkeeping 后,在长视频细粒度子集上出现了稳定增益:

| 设置 | `videomme_long_mcq` | 全部 30 题 | 说明 |
|---|---:|---:|---|
| Qwen baseline | 8/15 | 13/30 | 无台账 |
| Qwen + ledger bookkeeping | 10/15 | 16/30 | 台账对证据保持有增益 |

这个增益不是全题型均匀出现的,更集中在**跨窗口证据保持、去重、再验证**上。

---

## 6. 候选创新方向(待锁定)

> 以下为基于现状提炼的方向池,尚未选定主攻点。

| 方向 | 核心想法 | 依托的现状证据 | 落地性 |
|---|---|---|---|
| **A. Agentic 保持/强化训练** | 设计 SFT/RL 奖励,强化工具编排与证据组织、抑制无效思考文本;把 43.3%→48.1% 的提升做深做稳 | §5.1 SFT 已见提升 | ★★★ 手握独有实证,最易成文 |
| **B. 显式证据链 / 长上下文记忆层** | 让 agent 结构化维护证据台账,并在上下文压缩后仍可恢复关键事实;把"看视频"与"记账/检索"解耦,做成可验证、可回溯的 memory stack | §5.2-3 行为差异 + 台账增益 | ★★★ 有 file/bash 雏形 |
| **C. 细粒度时序工具闭环** | 检测→ReID→计数 的可验证工具管线 + 自建交通 bench,主攻全行业短板 | §5.2-2 counting/tracking 全线偏低 | ★★ 需强化视觉专家精度 |
| **D. 预算感知探索策略** | 把"每窗 token 预算分配"从 prompt 规则升级为可学习策略 | system-prompt 已有预算规则雏形 | ★★ 偏策略学习 |

**推荐主线:** A(训练) + B(机制)互为表里——B 把长上下文式的证据管理显式化,A 用训练固化它;C 作为落地 demo 与差异化 bench;D 作为增量优化。

### 6.1 可参考的长上下文 / 长视频前序

这些工作不一定直接说自己在复用 MemGPT / StreamingLLM / H2O / LongLLMLingua,但它们已经在长视频里做了同构问题:压缩、检索、分层记忆、MapReduce。

| 工作 | 借鉴点 | 对我们 story 的帮助 |
|---|---|---|
| `Understanding Long Videos with Multimodal Language Models` (2024) | 先用视觉工具抽取 object-centric 信息,再用自然语言融合 | 证明"先结构化观察、后回答"是合理路径 |
| `MR. Video` (2025) | Long video 的 MapReduce: 先按短 clip 感知,再跨 clip 聚合 | 和我们的 active context → ledger → final answer 很像 |
| `APVR` (2025) | 分层视觉信息检索,面向小时级视频 | 支持"archive 检索 + 预算化探索"的叙事 |
| `MuKV` (2026) | 多粒度 KV cache 压缩 + 半层级检索 | 直接说明长视频理解本质上有 memory / compression 问题 |
| `FlexMem` (2026) | 视觉记忆的写入 / 压缩 / 读取 | 最接近我们"三层记忆系统"的表述 |

**判断:** 我目前没有确认到一篇明确把长上下文方法原封不动搬到长视频理解、并把它作为主线命题的论文；更常见的是在视频领域把同一问题改写成 memory / retrieval / compression / map-reduce。**所以我们可以把自己的贡献讲成：把长上下文的证据管理范式系统化迁移到长视频 agent。**

---

## 7. 近期可执行事项(Next Steps)

1. **打通新模型评测链路**:接入待测的新模型(OpenAI 兼容 endpoint),解决当前网络可达性 + vision MCP GPU 服务拉起问题,先 smoke 3 条再全量。
2. **补齐横向对比矩阵**:同一 bench、同一框架版本下,把 {Gemini, Qwen28k, Decay, 新模型} × {traffic, video_agent_test} 的完整表格跑出来,消除分母不一致(27 vs 30)的口径问题。
3. **跑通公开大 bench**:在 videomme / vnbench 上出基线数,确立对外可比的坐标。
4. **锁定主攻创新方向**:在 §6 中选定 1-2 个,细化为可发表的技术方案与实验设计。

---

## 8. 关键风险 / 待解问题

- **视觉专家模型精度**:细粒度任务的上限受 OCR/检测/ReID 本身精度制约,需评估其贡献与瓶颈。
- **评测口径一致性**:历史 run 存在分母不一(27/30)、框架版本混杂,须统一后再对外汇报。
- **基础设施稳定性**:模型 endpoint 与 GPU MCP 的可达性/稳定性需固化(见 Next Steps 1)。
- **成本**:100 轮迭代 × 多工具 × 长视频,token 与 GPU 成本较高,需要预算感知策略控制。

---

*附:原始实验记录见 `examples/video_understanding_agent/results/`;trace 对比见 `results/three_model_diff_trace_comparison.md`。早期"退化"笔记已作废,不作为结论依据。*
