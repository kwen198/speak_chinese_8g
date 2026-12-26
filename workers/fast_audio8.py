# -*- coding: utf-8 -*-
"""fast_audio8.py — Audio8-TTS-0.1B（Falcon-H1 hybrid slow 版）的静态帧 + CUDA Graph 快路径。

移植自社区方案 scrappylabsai/audio8-tts-fastpath（gpt-fast 风格，Apache-2.0），
针对本模型的两处结构差异重写：
  1. slow backbone 不是纯 attention，而是 transformers.FalconH1Model —— 每层并联
     (mamba naive recurrent + attention)，本实现直接驱动 stock DecoderLayer
     （复用其权重与算子），只把三个非 graph-safe 点静态化：
       * attention KV cache：DynamicCache.update 的 torch.cat → 预分配缓冲 index_copy_
       * mask：cat 增长 → 恒定 [1,1,1,S] bool 缓冲，按 phys 逐位点亮
       * host 同步：.item() 判停 → 滞后一帧的 pinned 读（graph 内零 sync）
  2. 0.1b 的 semantic 头是紧凑 Linear(dim, 4097)（semantic_output），
     不需要 fastpath 的 band-restricted sem_head 权重拼接。

与 fastpath 相同的采样序（每帧 2 次 semantic rand + 每 codebook 1 次），同 seed
可与 stock generate 对齐输出；不依赖 Triton/inductor，纯手动 CUDA graph 捕获。

用法（worker 内）：
    fast = FastArkttsH1(model, max_frames=512)
    codes = fast.generate(prompt, prompt_mask)        # [1, NC, n]
    wav, lens = model.decode_audio(codes)
失败由调用方捕获回退 stock generate。
"""
from __future__ import annotations

import torch

from transformers.models.falcon_h1.modeling_falcon_h1 import (
    FalconHybridMambaAttentionDynamicCache)


def rotate_half(x):
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


class _StaticKVCache(FalconHybridMambaAttentionDynamicCache):
    """KV 写入预分配缓冲（index_copy_），不再 cat 增长。conv/ssm 状态沿用父类原位更新。"""

    def __init__(self, config, batch_size, dtype, device, max_len):
        super().__init__(config, batch_size, dtype,
                         devices=[device] * config.num_hidden_layers)
        self._sk = {}
        self._sv = {}
        self._max_len = int(max_len)

    def update(self, key_states, value_states, layer_idx, cache_kwargs=None):
        nkv, hd = key_states.shape[1], key_states.shape[3]
        if layer_idx not in self._sk:                # 首个 attention step 懒分配
            dev = key_states.device
            self._sk[layer_idx] = torch.zeros(
                key_states.shape[0], nkv, self._max_len, hd,
                dtype=key_states.dtype, device=dev)
            self._sv[layer_idx] = torch.zeros_like(self._sk[layer_idx])
        ck = (cache_kwargs or {})
        pos = ck.get("cache_position")
        sk, sv = self._sk[layer_idx], self._sv[layer_idx]
        if pos is None:                              # 无位置信息时退化为尾部拼接路径
            pos = torch.arange(sk.shape[2], sk.shape[2] + key_states.shape[2],
                               device=key_states.device)
        sk.index_copy_(2, pos, key_states)
        sv.index_copy_(2, pos, value_states)
        return sk, sv

    def reset(self):
        for t in self._sk.values():
            t.zero_()
        for t in self._sv.values():
            t.zero_()
        for i in list(self.conv_states.keys()):
            self.conv_states[i].zero_()
            self.ssm_states[i].zero_()
        self.has_previous_state = False


class FastArkttsH1:
    """batch-1、静态形状、单帧 CUDA graph 的 ArkttsModel 生成循环（0.1b/hybrid）。"""

    def __init__(self, model, max_frames: int = 512,
                 temperature: float = 0.7, top_p: float = 0.9, top_k: int = 50,
                 max_seq_len: int | None = None):
        self.m = model
        cfg = model.config
        fcfg = model.slow.config                       # FalconH1Config
        dev = model.device
        dt = next(model.parameters()).dtype
        self.dev, self.dt = dev, dt

        # P1：S=2048→1024 可减 KV/CUDA Graph 占用；超长 prompt 由 worker 回退 stock
        self.S = int(max_seq_len or cfg.max_seq_len)
        self.B = 1
        self.NC = int(cfg.num_codebooks)               # 10
        self.CB = int(cfg.codebook_size)               # 4096
        self.MN = int(max_frames)
        self.C_sem = self.CB + 1
        self.eos_col = self.CB                         # band logits 里 EOS 的列号
        self.sem_begin = int(cfg.semantic_begin_id)
        self.eos_id = int(cfg.eos_token_id)
        self.n_fast = int(cfg.n_fast_layer)
        self.fq = int(cfg.fast_n_head) * int(cfg.fast_head_dim)
        self.fkv = int(cfg.fast_n_local_heads) * int(cfg.fast_head_dim)
        self.fhd = int(cfg.fast_head_dim)
        self.fnh = int(cfg.fast_n_head)
        self.fnkv = int(cfg.fast_n_local_heads)
        self.eps = float(cfg.norm_eps)
        self.NH = int(fcfg.num_attention_heads)
        self.NKV = int(fcfg.num_key_value_heads)
        self.HD = int(getattr(fcfg, "head_dim", fcfg.hidden_size // fcfg.num_attention_heads))
        self.ras_win = int(cfg.ras_window_size)

        self.temp = max(float(temperature), 1e-5)
        self.top_p = float(top_p)
        self.top_k = int(top_k)
        self.ras_top_p = float(cfg.ras_top_p)
        self.ras_temp = max(float(cfg.ras_temperature), 1e-5)

        # ---- 持久缓冲 ----
        self.cache = _StaticKVCache(fcfg, self.B, dt, dev, self.S)
        self.mask = torch.zeros(self.B, self.S, dtype=torch.bool, device=dev)
        self.codes_buf = torch.full((self.B, self.NC, self.MN), -1,
                                    dtype=torch.long, device=dev)
        self.prev = torch.full((self.B, self.ras_win), -1,
                               dtype=torch.long, device=dev)
        self.finished = torch.zeros(self.B, dtype=torch.bool, device=dev)
        self.code_len = torch.zeros(self.B, dtype=torch.long, device=dev)
        self.phys = torch.zeros(1, dtype=torch.long, device=dev)
        self.tok = torch.zeros(self.B, 1, dtype=torch.long, device=dev)
        self.step_t = torch.zeros(1, dtype=torch.long, device=dev)
        self.band = torch.zeros(self.B, self.C_sem, dtype=dt, device=dev)
        self.slow_hidden = torch.zeros(self.B, 1, int(cfg.dim), dtype=dt, device=dev)
        # fast-AR KV（每帧重放 10 个固定位置）
        self.fk = torch.zeros(self.n_fast, self.B, self.fnkv, self.NC, self.fhd,
                              dtype=dt, device=dev)
        self.fv = torch.zeros_like(self.fk)
        self.f_rope = [model.fast_freqs_cis[i:i + 1].contiguous()
                       for i in range(self.NC)]
        tril = torch.tril(torch.ones(self.NC, self.NC, dtype=torch.bool, device=dev))
        self.f_mask = [tril[i].view(1, 1, 1, self.NC) for i in range(self.NC)]
        self.cb_offsets = (torch.arange(self.NC, device=dev) * self.CB).view(1, self.NC)
        self.pos_mask_sem = torch.arange(self.C_sem, device=dev) >= self.top_k
        self.pos_mask_cb = torch.arange(self.CB, device=dev) >= self.top_k
        self.top_p_t = torch.tensor(self.top_p, dtype=torch.float32, device=dev)
        self.ras_top_p_t = torch.tensor(self.ras_top_p, dtype=torch.float32, device=dev)
        self.temp_t = torch.tensor(self.temp, dtype=torch.float32, device=dev)
        self.ras_temp_t = torch.tensor(self.ras_temp, dtype=torch.float32, device=dev)

        self.fin_host = torch.zeros(self.B, dtype=torch.bool, pin_memory=True)
        self.fin_host2 = torch.zeros(self.B, dtype=torch.bool, pin_memory=True)
        self.graph = None

        m = self.m
        self._emb = m.embeddings.weight
        self._cb_emb = m.codebook_embeddings.weight
        self._slow = m.slow
        self._layers = list(m.slow.layers)
        self._fast_layers_mod = list(m.fast_layers)
        self._emb_mult = float(m.slow.embedding_multiplier)
        self._sem_head = m.semantic_output

        for t in (self.mask, self.codes_buf, self.prev, self.finished,
                  self.code_len, self.phys, self.tok, self.step_t, self.band,
                  self.slow_hidden, self.fk, self.fv, self.fin_host,
                  *self.f_rope, *self.f_mask, self.cb_offsets,
                  self.pos_mask_sem, self.pos_mask_cb,
                  self.top_p_t, self.ras_top_p_t, self.temp_t, self.ras_temp_t,
                  *self.cache._sk.values(), *self.cache._sv.values()):
            try:
                torch._dynamo.mark_static_address(t)
            except Exception:                         # noqa: BLE001
                pass

    # -------------------------------------------------- 采样（与 stock 同序同数学）
    def _sample(self, scores, pos_mask, top_p_t, temp_t):
        ss, si = torch.sort(scores.float(), descending=True, dim=-1)
        cum = torch.softmax(ss, dim=-1).cumsum(-1)
        remove = (cum > top_p_t) | pos_mask
        remove[:, 0] = False
        kept = ss.masked_fill(remove, float("-inf")) / temp_t
        p = torch.softmax(kept, dim=-1)
        u = torch.rand_like(p)
        pick = torch.argmax(p / (-torch.log(u)), dim=-1)
        return si.gather(1, pick[:, None]).squeeze(1)

    def _sample_semantic(self):
        ni = self._sample(self.band, self.pos_mask_sem, self.top_p_t, self.temp_t)
        hi = self._sample(self.band, self.pos_mask_sem, self.ras_top_p_t, self.ras_temp_t)
        repeated = (self.prev == ni[:, None]).any(dim=1)
        is_sem = ni < self.eos_col
        return torch.where(repeated & is_sem, hi, ni)

    # -------------------------------------------------- fast-AR（同 fastpath）
    def _rms(self, x, weight):
        xf = x.float()
        n = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)
        return n.to(x.dtype) * weight

    def _apply_rope(self, x, rope):
        xf = x.float().reshape(*x.shape[:-1], -1, 2)
        if rope.ndim == 3:
            rope = rope[None, :, None]
        out = torch.stack((
            xf[..., 0] * rope[..., 0] - xf[..., 1] * rope[..., 1],
            xf[..., 1] * rope[..., 0] + xf[..., 0] * rope[..., 1],
        ), dim=-1)
        return out.flatten(3).to(x.dtype)

    def _fast_step(self, x, pos):
        B = x.shape[0]
        rope = self.f_rope[pos]
        mask = self.f_mask[pos]
        for li in range(self.n_fast):
            lyr = self._fast_layers_mod[li]
            att = lyr.attention
            h = self._rms(x, lyr.attention_norm.weight)
            q, k, v = F_linear_split(h, att.wqkv, self.fq, self.fkv, self.fkv)
            q = q.view(B, 1, self.fnh, self.fhd)
            k = k.view(B, 1, self.fnkv, self.fhd)
            v = v.view(B, 1, self.fnkv, self.fhd)
            q = self._apply_rope(q, rope).transpose(1, 2)
            k = self._apply_rope(k, rope).transpose(1, 2)
            v = v.transpose(1, 2)
            self.fk[li][:, :, pos:pos + 1].copy_(k)
            self.fv[li][:, :, pos:pos + 1].copy_(v)
            o = torch.nn.functional.scaled_dot_product_attention(
                q, self.fk[li], self.fv[li], attn_mask=mask, enable_gqa=True)
            o = o.transpose(1, 2).reshape(B, 1, self.fq)
            x = x + att.wo(o)
            h2 = self._rms(x, lyr.ffn_norm.weight)
            ff = lyr.feed_forward
            x = x + ff.w2(torch.nn.functional.silu(ff.w1(h2)) * ff.w3(h2))
        return x

    def _codebook_chain(self, slow_hidden, semantic_col):
        import torch.nn.functional as F
        h = self.m.fast_project_in(slow_hidden)
        self._fast_step(h, 0)                          # prime 位置 0（输出丢弃，同 stock）
        cur = semantic_col.clamp(0, self.CB - 1)
        cols = [cur]
        h = self.m.fast_embeddings(cur)[:, None]
        for pos in range(1, self.NC):
            y = self._fast_step(h, pos)
            yn = self._rms(y[:, -1:], self.m.fast_norm.weight)
            logits = self.m.fast_output(yn)[:, -1]
            cur = self._sample(logits, self.pos_mask_cb, self.top_p_t, self.temp_t)
            cols.append(cur)
            h = self.m.fast_embeddings(cur)[:, None]
        return torch.stack(cols, dim=1)

    # -------------------------------------------------- 帧
    def _embed_frame(self, semantic_col, codebooks):
        import torch.nn.functional as F
        full_id = torch.where(semantic_col == self.eos_col,
                              torch.full_like(semantic_col, self.eos_id),
                              semantic_col + self.sem_begin)
        cb = F.embedding(codebooks + self.cb_offsets, self._cb_emb).sum(dim=1)
        in_band = semantic_col < self.eos_col          # 0..4095 语义区；4096=eos
        cb = torch.where(in_band[:, None], cb, 0.0)
        emb = F.embedding(full_id, self._emb)
        return (emb + cb)[:, None]

    def _slow_step(self, x):
        """单帧 slow 步：手写 hybrid(mamba+attention)+MLP，全部设备算子（无 host bool/sync，
        与 torch_forward 的 use_precomputed_states 分支逐行等价），CUDA graph capture 安全。
        prefill 仍走 stock layer（eager）。"""
        import torch.nn.functional as F
        B = self.B
        mask4 = self.mask.view(B, 1, 1, self.S)
        cos, sin = self._slow.rotary_emb(x, self.tok)
        cos = cos.unsqueeze(1)
        sin = sin.unsqueeze(1)
        for li, lyr in enumerate(self._layers):
            res = x
            h = lyr.input_layernorm(x)

            # ---- mamba（transformers 780-986 precomputed 分支的等价展开）----
            mb = lyr.mamba
            mixed = F.linear(h * mb.ssm_in_multiplier, mb.in_proj.weight,
                             mb.in_proj.bias) * mb.mup_vector
            gate, hbc, dtr = mixed.split(
                [mb.intermediate_size, mb.conv_dim, mb.num_heads], dim=-1)
            cs = self.cache.conv_states[li]
            cs.copy_(cs.roll(shifts=-1, dims=-1))
            cs[:, :, -1] = hbc[:, 0, :]
            hb = torch.sum(cs * mb.conv1d.weight.squeeze(1), dim=-1)
            if mb.use_conv_bias:
                hb = hb + mb.conv1d.bias
            hb = mb.act(hb)
            xin, bg, cg = hb.split(
                [mb.intermediate_size, mb.groups_time_state_size,
                 mb.groups_time_state_size], dim=-1)
            A = -torch.exp(mb.A_log.float())
            dtx = dtr[:, 0, :][:, None, :].transpose(1, 2)
            dtx = dtx.expand(B, dtr.shape[-1], mb.head_dim)
            dt_bias = mb.dt_bias[..., None].expand(mb.num_heads, mb.head_dim)
            dtx = F.softplus(dtx + dt_bias.to(dtx.dtype))
            st = mb.ssm_state_size
            rep = mb.num_heads // mb.n_groups
            A = A[..., None, None].expand(mb.num_heads, mb.head_dim, st).float()
            dA = torch.exp(dtx[..., None] * A)
            bg = bg.reshape(B, mb.n_groups, -1)[..., None, :]
            bg = bg.expand(B, mb.n_groups, rep, st).contiguous().reshape(B, -1, st)
            dB = dtx[..., None] * bg[..., None, :]
            xv = xin.reshape(B, -1, mb.head_dim)
            dBx = dB * xv[..., None]
            ssm = self.cache.ssm_states[li]
            ssm.copy_(ssm * dA + dBx)
            cg = cg.reshape(B, mb.n_groups, -1)[..., None, :]
            cg = cg.expand(B, mb.n_groups, rep, st).contiguous().reshape(B, -1, st)
            y = torch.bmm(ssm.reshape(B * mb.num_heads, mb.head_dim, st)
                          .to(cg.dtype),
                          cg.reshape(B * mb.num_heads, st, 1))
            y = y.view(B, mb.num_heads, mb.head_dim)
            Dp = mb.D[..., None].expand(mb.num_heads, mb.head_dim)
            y = (y + xv * Dp).to(y.dtype)
            scan = y.reshape(B, -1)[:, None, :]
            scan = scan * F.silu(gate)          # mamba_rms_norm=False（本 checkpoint）
            mamba_out = mb.out_proj(scan) * lyr.ssm_out_multiplier

            # ---- attention（q/k/v + rope + 静态 KV + SDPA）----
            att = lyr.self_attn
            ha = h * lyr.attention_in_multiplier
            q = att.q_proj(ha).view(B, 1, self.NH, self.HD).transpose(1, 2)
            k = att.k_proj(ha).view(B, 1, self.NKV, self.HD).transpose(1, 2)
            v = att.v_proj(ha).view(B, 1, self.NKV, self.HD).transpose(1, 2)
            k = k * att.key_multiplier
            q = (q * cos) + (rotate_half(q) * sin)
            k = (k * cos) + (rotate_half(k) * sin)
            sk, sv = self.cache.update(k, v, li, {"cache_position": self.phys})
            o = F.scaled_dot_product_attention(q, sk, sv, attn_mask=mask4,
                                               scale=att.scaling, enable_gqa=True)
            o = o.transpose(1, 2).reshape(B, 1, self.NH * self.HD)
            attn_out = att.o_proj(o) * lyr.attn_out_multiplier

            x = res + mamba_out + attn_out
            x = x + lyr.feed_forward(lyr.pre_ff_layernorm(x))
        return x

    def _frame(self):
        active = ~self.finished
        sem_col = self._sample_semantic()
        codebooks = self._codebook_chain(self.slow_hidden, sem_col)
        emitted = active & sem_col.ne(self.eos_col)
        frame = torch.where(emitted[:, None], codebooks, -1)
        self.codes_buf.index_copy_(2, self.step_t, frame[:, :, None])
        self.code_len += emitted.long()
        prev_r = self.prev.roll(-1, dims=1)
        prev_r[:, -1] = sem_col
        self.prev.copy_(prev_r)
        self.finished |= sem_col.eq(self.eos_col)
        self.mask.index_copy_(1, self.phys, active[:, None])
        # 下一个 slow 步
        x = self._embed_frame(sem_col, codebooks) * self._emb_mult
        h = self._slow_step(x)
        nlast = self._slow.final_layernorm(h[:, -1:, :])
        self.band.copy_(self._sem_head(nlast[:, -1]))
        self.slow_hidden.copy_(nlast)
        self.phys += 1
        self.tok += 1
        self.step_t += 1

    # -------------------------------------------------- prefill
    def prefill(self, prompt, prompt_mask):
        import torch.nn.functional as F
        B, _, W = prompt.shape
        assert B == self.B and W < self.S
        self.cache.reset()
        self.mask.zero_()
        self.mask[:, :W] = prompt_mask[0].bool()
        self.codes_buf.fill_(-1)
        self.prev.fill_(-1)
        self.finished.zero_()
        self.code_len.zero_()
        self.phys.fill_(W)
        self.tok.copy_(prompt_mask.sum(-1, keepdim=True))
        self.step_t.zero_()

        x = self.m._embed(prompt) * self._emb_mult
        pos_ids = prompt_mask.cumsum(-1).sub(1).clamp_min(0)
        cos, sin = self._slow.rotary_emb(x, pos_ids)
        qpos = torch.arange(W, device=self.dev)
        kpos = torch.arange(self.S, device=self.dev)
        causal = (kpos[None, :] <= qpos[:, None])[None, None] \
            & self.mask[:, None, None, :]
        h = x
        for lyr in self._layers:
            out = lyr(h, attention_mask=causal, mamba_attention_mask=None,
                      past_key_values=self.cache, cache_position=qpos,
                      position_embeddings=(cos, sin), use_cache=True)
            h = out[0]
        nlast = self._slow.final_layernorm(h[:, -1:, :])
        self.band.copy_(self._sem_head(nlast[:, -1]))
        self.slow_hidden.copy_(nlast)
        self.cache.has_previous_state = True

    # -------------------------------------------------- graph
    def _dummy_prefill(self, W: int = 16) -> None:
        """供 capture 用的最小合法 prefill（dummy 帧会污染状态，之后必须重新 prefill）。"""
        prompt = torch.zeros(self.B, self.NC + 1, W, dtype=torch.long, device=self.dev)
        prompt[:, 0] = int(self.m.config.pad_token_id)
        mask = torch.ones(self.B, W, dtype=torch.long, device=self.dev)
        self.prefill(prompt, mask)

    def capture(self, warmup: int = 3):
        if self.graph is not None:
            return self
        assert self.cache._sk, "capture 前必须先 prefill（cache 尚未分配）"
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side), torch.no_grad():
            for _ in range(warmup):
                self._frame()
        torch.cuda.current_stream().wait_stream(side)
        g = torch.cuda.CUDAGraph()
        with torch.no_grad(), torch.cuda.graph(g):
            self._frame()
        self.graph = g
        return self

    def capture_once(self) -> bool:
        """独立 dummy 场景下建图（不污染后续真实生成：generate 总会重新 prefill）。"""
        if self.graph is not None:
            return True
        try:
            self._dummy_prefill()
            self.capture()
            return True
        except Exception:                           # noqa: BLE001
            import traceback
            traceback.print_exc()
            self.graph = None
            try:
                torch.cuda.synchronize()
            except Exception:                       # noqa: BLE001
                pass
            return False

    # -------------------------------------------------- generate
    @torch.no_grad()
    def generate(self, prompt, prompt_mask, max_new=None):
        W = prompt.shape[-1]
        limit = min(int(max_new or self.MN), self.MN, self.S - W - 2)
        if self.graph is None:
            self.capture_once()                     # 建一次；失败则永久 eager
        self.prefill(prompt, prompt_mask)           # dummy 帧状态全部重置
        fn = (self.graph.replay if self.graph is not None else self._frame)
        ev = (torch.cuda.Event(), torch.cuda.Event())
        finbuf = (self.fin_host, self.fin_host2)
        for s in range(limit):
            fn()
            buf = finbuf[s % 2]
            buf.copy_(self.finished, non_blocking=True)
            ev[s % 2].record()
            if s >= 1:
                # 滞后一帧判停：同步第 s-1 帧的事件、读第 s-1 帧的双缓冲
                # （单缓冲会被第 s 帧的异步拷贝覆盖 → 竞态漏检 EOS）
                prev = finbuf[(s - 1) % 2]
                ev[(s - 1) % 2].synchronize()
                if bool(prev[0]):
                    break
        torch.cuda.synchronize()
        n = int(self.code_len.max().item())
        return self.codes_buf[:, :, :n].clone()


# ------------------------------------------------------------ helpers
def F_linear_split(x, lin, s1, s2, s3):
    import torch.nn.functional as F
    q, k, v = F.linear(x, lin.weight, lin.bias).split((s1, s2, s3), dim=-1)
    return q, k, v
