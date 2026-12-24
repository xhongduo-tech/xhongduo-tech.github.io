#!/usr/bin/env python3
"""「vLLM 深入」批次一插图：vllm-arch / paged-attention / prefix-caching / scheduler。

用法：python tools/make_figs_llm_inference_vllm1.py
输出：content/projects/topics/llm-inference/figs/<页面 id>-*.svg
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from research_figs import (Fig, arrow, bracket, box, elbow, frame,  # noqa: E402
                           grid, legend, line, lines, rect, text)

OUT = (Path(__file__).resolve().parent.parent / "content" / "projects"
       / "topics" / "llm-inference" / "figs")


# ─────────────────────────── vllm-arch ───────────────────────────

def arch_processes():
    n = "vllm-arch-processes"
    f = Fig(n, 720, 310, "vLLM V1 的三个进程")
    f.add(text(20, 26, "三个进程：API 只做文本与 IO，EngineCore 做调度，Worker 做前向", "tb"))
    f.add(frame(20, 42, 180, 176, "API 进程"))
    f.add(lines(32, 78, ["AsyncLLM", "分词 / 模板渲染", "去分词 + SSE 流式", "不碰 GPU 调度循环"], "ts td", ""))
    f.add(frame(250, 42, 220, 176, "EngineCore 进程"))
    f.add(lines(262, 78, ["EngineCoreProc", "ZMQ 收 / 发两个线程", "run_busy_loop()", "scheduler / 块管理器"], "ts td", ""))
    f.add(frame(520, 42, 180, 176, "Worker 进程"))
    f.add(lines(532, 78, ["GPUWorker", "GPUModelRunner", "execute_model", "sample_tokens"], "ts td", ""))
    f.add(arrow(202, 100, 248, 100, n, "i"))
    f.add(text(225, 90, "add", "ts td", "m"))
    f.add(arrow(248, 160, 202, 160, n, "i"))
    f.add(text(225, 150, "out", "ts td", "m"))
    f.add(text(20, 250, "分开的理由：分词、模板渲染、HTTP/SSE 都是 Python + 网络 IO，会抢 GIL 与 CPU；", "ts td"))
    f.add(text(20, 272, "engine core 的 busy loop 只关心「有没有下一批」，不被前端的长尾请求拖住。", "ts td"))
    f.add(text(20, 296, "源码：vllm/v1/engine/async_llm.py、core.py（EngineCoreProc）、core_client.py。", "ts td"))
    f.save(OUT, anim=False)


def arch_components():
    n = "vllm-arch-components"
    f = Fig(n, 720, 340, "vLLM V1 的部件与职责")
    f.add(text(20, 26, "部件与职责：左侧决定「这一步算什么」，右侧决定「存哪里、怎么算」", "tb"))
    left = [(46, "AsyncLLM（API 进程）", "cb"), (106, "EngineCoreClient", "cb"),
            (166, "EngineCore.step()", "cb"), (226, "Scheduler", "ca")]
    for y, lab, cls in left:
        f.add(box(20, y, 214, 44, lab, cls))
    for i in range(3):
        f.add(arrow(127, 92 + i * 60, 127, 104 + i * 60, n, "i"))
    f.add(box(400, 46, 300, 44, "KVCacheManager", "cb", sub="allocate_slots / free / get_computed_blocks"))
    f.add(box(400, 106, 300, 44, "BlockPool + 哈希表", "cb", sub="KVCacheBlock / FreeKVCacheBlockQueue"))
    f.add(box(400, 166, 300, 44, "Executor → Worker", "cw", sub="按 TP/PP 广播 SchedulerOutput"))
    f.add(box(400, 226, 300, 44, "GPUModelRunner → 注意力后端", "ca", sub="块表 / slot mapping / 内核"))
    f.add(arrow(236, 188, 398, 188, n, "i"))
    f.add(text(317, 180, "一次前向", "ts td", "m"))
    f.add(arrow(236, 248, 398, 248, n, "i"))
    f.add(text(317, 240, "调度结果", "ts td", "m"))
    f.add(text(20, 300, "一步 = Scheduler 决定「哪些 token 要算」→ KVCacheManager 决定「落在哪些物理块」", "ts td"))
    f.add(text(20, 324, "→ Worker 按块表和 slot mapping 执行。部件之间只传 id 和计数，不传文本。", "ts td"))
    f.save(OUT, anim=False)


def arch_step_loop():
    n = "vllm-arch-step-loop"
    f = Fig(n, 720, 300, "EngineCore.step 的一次循环")
    f.add(text(20, 26, "EngineCore.step()：调度一次、前向一次、写回一次，逐步滚动", "tb"))
    boxes = [("schedule()", "组批 / 算预算", "cb"), ("execute_model()", "non_block=True", "cb"),
             ("等待 future", "同时收请求", "cw"), ("update_from_output", "写回 token", "ca"),
             ("ZMQ 回传", "→ API", "ca")]
    xs, ws = [20, 166, 324, 462, 620], [128, 140, 120, 140, 80]
    for i, ((lab, sub, cls), x, w) in enumerate(zip(boxes, xs, ws)):
        f.add(box(x, 66, w, 48, lab, cls, sub=sub))
    for i in range(4):
        f.add(arrow(xs[i] + ws[i] + 2, 90, xs[i + 1] - 2, 90, n, "i"))
    caps = [(84, "① 预算 2048"), (236, "② GPU 在算"), (384, "③ 先处理 abort"), (532, "④ 采样 + 判停"), (660, "⑤ 输出")]
    for x, s in caps:
        f.add(text(x, 138, s, "ts td", "m"))
    f.add(text(20, 178, "overlap：execute_model() 返回 future，等待期间引擎继续收请求、处理 abort。", "ts td"))
    f.add(text(20, 202, "V0 的老 engine 是同步的：add_request 与 step 挤在同一个循环里，前端一慢 GPU 就空。", "ts td"))
    f.add(text(20, 226, "V1 把调度与 GPU 计算拆到两个进程，并允许「调度第 N+1 步」与「算第 N 步」重叠。", "ts td"))
    f.add(text(20, 250, "step 的返回值是 dict[client_index, EngineCoreOutputs]，经 ZMQ 推给 API 进程。", "ts td"))
    f.add(text(20, 276, "源码：vllm/v1/engine/core.py（EngineCore.step / EngineCoreProc.run_busy_loop）。", "ts td"))
    f.save(OUT, anim=False)


# ─────────────────────── paged-attention ───────────────────────

def _cells(y, colors, x=32, cw=28, ch=28, gap=2):
    return grid(x, y, 1, len(colors), cw, ch, cls_fn=lambda r, c: colors[c], gap=gap)


def pa_fragmentation():
    n = "paged-attention-fragmentation"
    f = Fig(n, 720, 344, "连续分配与分块分配的浪费")
    f.add(text(20, 26, "同样的显存，两种分法：按最长序列预留 vs 按 64 token 一块", "tb"))
    f.add(frame(20, 40, 680, 152, "A. 连续分配：每条请求按 max_len 占一整段"))
    f.add(_cells(66, ["cb"] * 5 + ["cw"] * 4 + ["cb"] * 3 + ["cw"] * 6 + ["c0"] * 4))
    f.add(bracket(32, 302, 102, "请求 1：占 9 块", "lnd", up=False))
    f.add(bracket(302, 572, 102, "请求 2：占 9 块", "lnd", up=False))
    f.add(bracket(572, 690, 102, "空闲 4 块", "lnd", up=False))
    f.add(text(32, 152, "灰黄框是「占住了但还没用到」：请求 1 只用 5 块，剩下 4 块要等它生成到第 5 块才用得上。", "ts td"))
    f.add(text(32, 174, "新请求要 4 块连续空闲时，只能等，或者整体重排 —— 这就是外部碎片。", "ts td"))
    f.add(frame(20, 202, 680, 116, "B. 分块分配：只为「这一步要写的 token」拿块"))
    f.add(_cells(228, ["cb"] * 2 + ["cp"] + ["cb"] * 3 + ["cp"] + ["cb"] * 2 + ["cp"] + ["c0"] * 12))
    f.add(bracket(32, 332, 264, "三个请求交错占 10 块，最后一块各有约半块浪费", "lnd", up=False))
    f.add(bracket(332, 690, 264, "空闲 12 块", "lnd", up=False))
    f.add(legend(32, 330, [("cb", "满块"), ("cw", "预留未用"), ("cp", "未满尾块"), ("c0", "空闲")], gap=164))
    f.save(OUT, anim=False)


def pa_block_table():
    n = "paged-attention-block-table"
    f = Fig(n, 720, 330, "块表：逻辑块号到物理块号")
    f.add(text(20, 24, "块表：逻辑块号 → 物理块号，每个请求一张 int 数组", "tb"))
    f.add(text(20, 56, "请求 A 的 8 个逻辑块（每块 64 token）", "ts tb"))
    table = [4, 1, 7, 2, 0, 5, 3, 6]
    occ = {0: 4, 1: 1, 2: 3, 3: 6, 4: 0, 5: 5, 6: 7, 7: 2}
    for i in range(8):
        x = 20 + i * 84
        f.add(box(x, 68, 78, 40, f"L{i}", "ca" if i == 0 else "cb", sub=f"{i * 64}-{i * 64 + 63}"))
        f.add(arrow(x + 39, 110, x + 39, 128, n, "i"))
        f.add(rect(x, 130, 78, 30, "ca" if i == 0 else "cb", 3))
        f.add(text(x + 39, 150, str(table[i]), "tb", "m"))
    f.add(box(20 + 4 * 84, 188, 78, 40, "P4", "ca", sub="A 块 0"))
    for i in range(8):
        if i == 4:
            continue
        x = 20 + i * 84
        f.add(box(x, 188, 78, 40, f"P{i}", "cb", sub=f"A 块 {occ[i]}"))
    f.add(elbow(59, 164, 20 + 4 * 84 + 39, 186, n, "i"))
    f.add(text(20, 262, "查表：位置 t 的逻辑块号 = t // 64；块表给出物理块号；块内槽 = t % 64。", "ts td"))
    f.add(text(20, 286, "写 KV 用 slot mapping 算同一件事：slot = 物理块号 × 64 + 块内偏移。", "ts td"))
    f.add(text(20, 310, "物理块按分配顺序摆放：逻辑上相邻的两块，在显存里可以隔得很远。", "ts td"))
    f.save(OUT, anim=False)


def pa_kernel():
    n = "paged-attention-kernel"
    f = Fig(n, 720, 316, "非连续 KV 上的注意力寻址")
    f.add(text(20, 24, "非连续 KV 上的注意力：内核每扫一个 tile 查一次块表", "tb"))
    rows = [(54, "逻辑块 0", "token 0-63", "表[0] = 5", "物理块 5", "块池里的第 5 块", ["token 0…63 写在", "块的槽 0…63"], "ca"),
            (112, "逻辑块 1", "token 64-127", "表[1] = 1", "物理块 1", "块池里的第 1 块", ["块内偏移不变，", "基址换了一个"], "cb"),
            (170, "逻辑块 2", "token 128-191", "表[2] = 3", "物理块 3", "块池里的第 3 块", ["块池里没有", "「连续」可言"], "cp")]
    for y, l1, s1, l2, l3, s3, note, cls in rows:
        f.add(box(20, y, 150, 44, l1, "cb", sub=s1))
        f.add(arrow(174, y + 22, 206, y + 22, n, "i"))
        f.add(box(210, y, 110, 44, l2, "c0"))
        f.add(arrow(324, y + 22, 356, y + 22, n, "i"))
        f.add(box(360, y, 150, 44, l3, cls, sub=s3))
        f.add(lines(530, y + 18, note, "ts td", ""))
    f.add(text(20, 240, "内核循环：for j in tiles: off = j·TILE + lane; phys = block_table[seq·stride + off // 64]", "ts td"))
    f.add(text(20, 264, "K/V 从 phys 的第 (off % 64) 槽读：一次间接 load 换整块连续访存。", "ts td"))
    f.add(text(20, 288, "代价：每个 tile 一次块表读取（32-bit，多数命 L2）；块大小必须整除 tile，不跨块。", "ts td"))
    f.add(text(20, 310, "源码：vllm/v1/attention/ops/triton_unified_attention.py（block_tables_ptr 循环）。", "ts td"))
    f.save(OUT, anim=False)


def pa_cow():
    n = "paged-attention-cow"
    f = Fig(n, 720, 340, "写时复制")
    f.add(text(20, 26, "写时复制：两条请求共享前缀块，要往共享块里写时才拷出私有副本", "tb"))

    def table_rows(ox, third):
        out = []
        for r, (lab, vals) in enumerate((("A 块表", (7, 2, 4)), ("B 块表", (7, 2, third)))):
            y = 74 + r * 44
            out.append(text(ox + 14, y + 19, lab, "ts tb"))
            for i, v in enumerate(vals):
                x = ox + 76 + i * 44
                cls = "ca" if (r == 1 and i == 2 and third != 4) else "cb"
                out.append(rect(x, y, 40, 28, cls, 3))
                out.append(text(x + 20, y + 19, str(v), "tb", "m"))
        return "".join(out)

    f.add(frame(20, 40, 330, 152, "写之前：第三块共享"))
    f.add(table_rows(20, 4))
    f.add(box(264, 84, 72, 44, "块 4", "ca", sub="ref=2"))
    f.add(elbow(244, 88, 262, 98, n, "i", "ln", "h"))
    f.add(elbow(244, 132, 262, 116, n, "i", "ln", "h"))
    f.add(text(34, 170, "两条请求的第三块都指向块 4（ref_cnt = 2）", "ts td"))
    f.add(frame(370, 40, 330, 152, "写之后：B 拷出一块"))
    f.add(table_rows(370, 9))
    f.add(box(614, 74, 72, 32, "块 4", "cb"))
    f.add(box(614, 116, 72, 34, "块 9", "ca", sub="副本"))
    f.add(arrow(578, 88, 612, 88, n, "i"))
    f.add(arrow(578, 132, 612, 132, n, "i"))
    f.add(text(384, 170, "B 拿私有块 9：拷块 4 的内容，再写", "ts td"))
    f.add(text(20, 216, "谁触发：一条请求要往「还被别的请求或缓存共享」的块里写时，先拷贝、再改自己那份。", "ts td"))
    f.add(text(20, 240, "V1 main：满块才参与哈希共享、新 token 总开新块，常规 decode 不触发 CoW；", "ts td"))
    f.add(text(20, 264, "触发点是块内细粒度前缀命中的尾块：要就地写回共享块，于是分配私有块并排一次 device copy。", "ts td"))
    f.add(text(20, 288, "代价：拷 1 块（64 token 的 KV）+ 1 个额外物理块；源块要等拷贝完成才能被回收。", "ts td"))
    f.add(text(20, 312, "V0 的 CoW 更常见：n>1 / beam 分叉共用块时，任何一次 append 都可能触发（历史行为）。", "ts td"))
    f.save(OUT, anim=False)


# ─────────────────────── prefix-caching ───────────────────────

def pc_chain_hash():
    n = "prefix-caching-chain-hash"
    f = Fig(n, 720, 300, "链式块哈希")
    f.add(text(20, 26, "块哈希是链式的：每一块的哈希都把父哈希一起算进去", "tb"))
    for i in range(4):
        x = 20 + i * 168
        f.add(box(x, 48, 140, 34, f"块 {i}：t{i * 64}-{i * 64 + 63}", "cb"))
        f.add(arrow(x + 70, 84, x + 70, 100, n, "i"))
        f.add(box(x, 104, 140, 34, f"h{i}", "ca"))
        if i < 3:
            f.add(arrow(x + 142, 121, x + 166, 121, n, "i"))
    f.add(text(20, 160, "链接箭头 = 子哈希的输入里含父哈希", "ts td"))
    f.add(text(20, 184, "h0 = H(NONE_HASH, tokens[0:64], extra_keys)", "ts td"))
    f.add(text(20, 208, "h1 = H(h0, tokens[64:128], extra_keys)    ← 父哈希也喂进哈希函数", "ts td"))
    f.add(text(20, 232, "所以 h_i 是「请求从头到第 i 块末尾」的指纹，不只是这一块自己的内容。", "ts td"))
    f.add(text(20, 256, "内容重复但前文不同 → 哈希必须不同，否则会把前文 KV 不一样的块错当成命中。", "ts td"))
    f.add(text(20, 280, "源码：hash_block_tokens()、get_request_block_hasher()（vllm/v1/core/kv_cache_utils.py）。", "ts td"))
    f.save(OUT, anim=False)


def pc_hit_boundary():
    n = "prefix-caching-hit-boundary"
    f = Fig(n, 720, 320, "前缀缓存命中判定")
    f.add(text(20, 22, "命中判定：从第 0 块起逐块查表，遇到第一个 miss 就停", "tb"))
    f.add(bracket(20, 328, 54, "命中 3 块 = 192 token，直接复用", "lnd", up=True))
    cls = ["ca", "ca", "ca", "cw", "c0", "c0"]
    tags = ["命中", "命中", "命中", "未命中", "不查", "不查"]
    for i in range(6):
        x = 20 + i * 112
        f.add(box(x, 62, 104, 36, f"块 {i}", cls[i]))
        f.add(text(x + 52, 114, tags[i], "ts td", "m"))
    f.add(line(352, 50, 352, 128, "lnd"))
    f.add(text(360, 136, "→ 后面的块不再查：链式哈希保证它们的哈希也依赖这一块", "ts td"))
    f.add(text(20, 186, "为什么只能从头查：前缀命中必须连续，第一块 miss 之后更后面的块不能单独用。", "ts td"))
    f.add(text(20, 210, "上限是 prompt_len - 1：整段都命中也要重算最后一个 token 才能拿到 logits。", "ts td"))
    f.add(text(20, 234, "命中块 touch() 一次：ref_cnt + 1，运行期间不会被淘汰，也不需要拷贝。", "ts td"))
    f.add(text(20, 258, "剩下的 token 才需要分配新块并前向；命中 192 token 就是省 192 token 的预填充。", "ts td"))
    f.add(text(20, 282, "粒度：块大小 64 token，小于一块的公共前缀不命中；细粒度命中是另一条路径。", "ts td"))
    f.save(OUT, anim=False)


def pc_evict_queue():
    n = "prefix-caching-evict-queue"
    f = Fig(n, 720, 316, "空闲块队列与惰性淘汰")
    f.add(text(20, 28, "空闲块队列：队头出、哈希块排到队尾，分配即淘汰", "tb"))
    f.add(text(24, 60, "队头：最先被取走", "ts tb"))
    f.add(text(664, 60, "队尾：最后才动", "ts tb", "e"))
    labs = ["未缓存", "未缓存", "未缓存", "H1", "H2", "H3", "H4", "H5", "H6"]
    for i, lab in enumerate(labs):
        x = 24 + i * 72
        f.add(rect(x, 72, 64, 34, "c0" if i < 3 else "cb", 3))
        f.add(text(x + 32, 93, lab, "ts", "m"))
    f.add(arrow(24, 122, 660, 122, n, "i"))
    f.add(text(340, 144, "→ 分配顺序：get_new_blocks() 总是从队头取", "ts td", "m"))
    f.add(text(24, 176, "取到带哈希的块时顺手 _maybe_evict_cached_block：把块从哈希表摘掉，这就是惰性淘汰。", "ts td"))
    f.add(text(24, 202, "有哈希的块（满块、在缓存里）free 时追加到队尾 → 最久没被 touch 的先被取走，即 LRU。", "ts td"))
    f.add(text(24, 226, "没有哈希的块 prepend 到队头 → 下一轮优先复用同一段显存（LIFO，局部性更好）。", "ts td"))
    f.add(text(24, 250, "没有后台淘汰线程，也不需要扫描：淘汰发生在分配返回块的那一刻，O(1)。", "ts td"))
    f.add(text(24, 274, "watermark：等待队列入队时要求还留 watermark × num_blocks 个空块，减少抖动。", "ts td"))
    f.add(text(24, 298, "KV 连接器的块可 deprioritize_blocks() 指定先淘汰：排在未缓存块之后、缓存块之前。", "ts td"))
    f.save(OUT, anim=False)


# ────────────────────────── scheduler ──────────────────────────

def sched_budget():
    n = "scheduler-iteration-budget"
    f = Fig(n, 720, 316, "一步的 token 预算怎么分")
    f.add(text(20, 24, "一步的预算：max_num_scheduled_tokens（默认 = max_num_batched_tokens = 2048）", "tb"))
    f.add(rect(40, 64, 8, 36, "cb", 3))
    f.add(rect(48, 64, 469, 36, "cw", 3))
    f.add(text(282, 88, "新请求 A 的 chunk：1500 token", "ts", "m"))
    f.add(rect(517, 64, 163, 36, "cp", 3))
    f.add(text(598, 88, "B：524", "ts", "m"))
    f.add(text(40, 126, "最左边 24 token 是 24 个解码请求各 1 token（只占预算的 1.2%）", "ts td"))
    f.add(text(40, 150, "解码先排（running），剩下的预算才轮到 waiting 里的长提示词，按块切走。", "ts td"))
    f.add(box(20, 184, 210, 48, "token_budget", "c0", sub="max_num_scheduled_tokens"))
    f.add(box(250, 184, 210, 48, "input_budget", "c0", sub="max_num_batched_tokens"))
    f.add(box(480, 184, 200, 48, "max_model_len 截断", "c0", sub="再减 1 个采样位"))
    f.add(text(20, 258, "两个预算同时递减：token_budget 减 num_new_tokens，input_budget 减它再加草稿槽位。", "ts td"))
    f.add(text(20, 282, "预算用完 → 剩下的 chunk 留给下一步；每步重新组批，这就是迭代级调度（Orca，OSDI'22）。", "ts td"))
    f.add(text(20, 306, "默认值在 vllm/config/scheduler.py：2048 / 128 个请求；水线 watermark 默认 0。", "ts td"))
    f.save(OUT, anim=False)


def sched_chunked():
    n = "scheduler-chunked-prefill"
    f = Fig(n, 720, 354, "分块预填充的时间线")
    f.add(text(20, 24, "分块预填充 vs 预填充独占预算：解码能不能每步都前进", "tb"))
    f.add(frame(20, 36, 680, 118, "A. 预填充独占预算：解码请求在第 1、2 步拿不到 token"))
    for i, (lab, sub) in enumerate([("步1 A 2048", "解码 0 token"), ("步2 A 2048", "解码 0 token"),
                                    ("步3 A 904", "解码 8 token")]):
        f.add(box(32 + i * 216, 66, 204, 38, lab, "cw", sub=sub))
    f.add(text(32, 134, "解码请求连续 2 步拿不到预算：ITL 从 1 步被拉长到 3 步。", "ts td"))
    f.add(frame(20, 164, 680, 120, "B. 分块预填充：每步给 A 一块，余下预算留给解码"))
    for i in range(4):
        lab = ["步1 A 1536", "步2 A 1536", "步3 A 1536", "步4 A 392"][i]
        f.add(box(32 + i * 168, 194, 156, 38, lab, "ca", sub="解码 24 token"))
    f.add(text(32, 262, "A 的 TTFT 从 3 步变成 4 步（多一步），换解码每一步都能前进。", "ts td"))
    f.add(text(20, 310, "代价：chunk 变小，单次前向的算术强度下降；预填充被拆成多次前向，激活与元数据重复。", "ts td"))
    f.add(text(20, 334, "需要内核支持解码与分块预填充混在一个 batch 里：chunked_prefill_paged_decode.py。", "ts td"))
    f.save(OUT, anim=False)


def sched_preempt():
    n = "scheduler-preempt-recompute"
    f = Fig(n, 720, 300, "抢占：重算而不是换出")
    f.add(text(20, 24, "抢占：块不够时，把 running 末尾的请求放回 waiting 队头，丢掉它的进度", "tb"))
    f.add(frame(20, 40, 320, 134, "抢占前"))
    f.add(text(32, 78, "running", "ts tb"))
    for i, lab in enumerate(["R1", "R2", "R3", "R4"]):
        f.add(box(96 + i * 54, 60, 46, 28, lab, "cb"))
    f.add(text(32, 116, "waiting", "ts tb"))
    for i, lab in enumerate(["R5", "R6"]):
        f.add(box(96 + i * 54, 98, 46, 28, lab, "c0"))
    f.add(arrow(344, 106, 366, 106, n, "i"))
    f.add(frame(370, 40, 330, 134, "抢占后"))
    f.add(text(382, 78, "running", "ts tb"))
    for i, lab in enumerate(["R1", "R2", "R3", "R5"]):
        f.add(box(446 + i * 54, 60, 46, 28, lab, "cb"))
    f.add(text(382, 116, "waiting", "ts tb"))
    f.add(box(446, 98, 46, 28, "R4", "ca"))
    f.add(box(500, 98, 46, 28, "R6", "c0"))
    f.add(text(20, 200, "① allocate_slots() 返回 None：从 running 末尾挑牺牲者（FCFS），或最低优先级者。", "ts td"))
    f.add(text(20, 224, "② _preempt_request()：释放块（尾块先淘汰）、num_computed_tokens 归零、放回 waiting 队头。", "ts td"))
    f.add(text(20, 248, "③ 下一步重新预填充；释放的满块若还在空闲队列没被淘汰，重算仍能命中前缀缓存。", "ts td"))
    f.add(text(20, 272, "④ 代价是重算的 token × 每 token 预填充时间；对被抢占请求的 ITL 是一个尖峰。", "ts td"))
    f.save(OUT, anim=False)


def main():
    for fn in (arch_processes, arch_components, arch_step_loop,
               pa_fragmentation, pa_block_table, pa_kernel, pa_cow,
               pc_chain_hash, pc_hit_boundary, pc_evict_queue,
               sched_budget, sched_chunked, sched_preempt):
        fn()
        print("wrote", fn.__name__)


if __name__ == "__main__":
    main()
