"""Streamlit dashboard for inspecting Memory Sparse Attention.

Run with:
    streamlit run msa/viz/app.py
or (after `pip install -e .[viz]`):
    python -m msa.viz
"""

from __future__ import annotations

import time

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
import torch
import torch.nn.functional as F

from msa.attention import MSAConfig, MemorySparseAttention
from msa.benchmarks import SelectiveCopyTask
from msa.layers import MSATransformer
from msa.viz.utils import build_attention, head_average, random_input, to_numpy


st.set_page_config(page_title="MSA-lite — Attention Explorer",
                   page_icon=None, layout="wide")

# ---------- Sidebar: model config ----------
st.sidebar.title("MSA Configuration")
d_model = st.sidebar.select_slider("d_model", options=[32, 64, 128, 256], value=64)
n_heads = st.sidebar.select_slider("n_heads", options=[2, 4, 8], value=4)
seq_len = st.sidebar.select_slider("seq_len (N)",
                                   options=[64, 128, 256, 512, 1024], value=128)
local_window = st.sidebar.select_slider("local_window (W)",
                                        options=[8, 16, 32, 64], value=16)
num_memory_slots = st.sidebar.select_slider("memory_slots (K)",
                                            options=[4, 8, 16, 32, 64], value=16)
seed = st.sidebar.number_input("seed", value=0, step=1)

cfg = MSAConfig(
    d_model=d_model,
    n_heads=n_heads,
    num_memory_slots=num_memory_slots,
    local_window=local_window,
    dropout=0.0,
)

st.title("Memory Sparse Attention — Live Explorer")
st.caption(
    f"O(N · (W + K)) per layer · here that's "
    f"{seq_len} · ({local_window} + {num_memory_slots}) = "
    f"{seq_len * (local_window + num_memory_slots):,} ops "
    f"vs full attention's {seq_len ** 2:,}."
)

tabs = st.tabs(["Attention patterns", "Live training", "Speed benchmark",
                "Memory bank"])


# ---------- Tab 1: attention patterns ----------
with tabs[0]:
    st.subheader("Forward pass on a random input")
    st.caption("Each token routes through both attention paths; the gate "
               "decides how much weight goes to memory vs local context.")
    head_choice = st.selectbox("Show", options=["mean over heads", "head 0",
                                                "head 1", "head 2", "head 3"],
                               index=0)

    attn = build_attention(cfg, seed=seed)
    x = random_input(batch=1, seq_len=seq_len, d_model=d_model, seed=seed)
    with torch.no_grad():
        _, weights = attn(x, return_weights=True)

    if head_choice == "mean over heads":
        local_mat = head_average(weights.local)
        mem_mat = head_average(weights.memory)
    else:
        h = int(head_choice.split()[-1])
        h = min(h, n_heads - 1)
        local_mat = to_numpy(weights.local[0, h])
        mem_mat = to_numpy(weights.memory[0, h])

    col_left, col_right = st.columns(2)

    with col_left:
        st.markdown("**Local-window attention** &nbsp; *(N × N, banded)*")
        st.caption(
            f"Each row = one query token. Bright cells inside the band of "
            f"width ~{local_window} on either side are the keys it attends to."
        )
        # Downsample for very long sequences so the heatmap stays readable.
        max_show = 256
        if local_mat.shape[0] > max_show:
            stride = local_mat.shape[0] // max_show
            local_show = local_mat[::stride, ::stride]
        else:
            local_show = local_mat
        df_local = pd.DataFrame(local_show).reset_index().melt(
            id_vars="index", var_name="key", value_name="weight"
        ).rename(columns={"index": "query"})
        chart_local = alt.Chart(df_local).mark_rect().encode(
            x=alt.X("key:O", title="key position", axis=alt.Axis(labels=False, ticks=False)),
            y=alt.Y("query:O", title="query position", axis=alt.Axis(labels=False, ticks=False)),
            color=alt.Color("weight:Q", scale=alt.Scale(scheme="magma")),
            tooltip=["query", "key", alt.Tooltip("weight:Q", format=".3f")],
        ).properties(height=420)
        st.altair_chart(chart_local, use_container_width=True)

    with col_right:
        st.markdown("**Memory cross-attention** &nbsp; *(N × K)*")
        st.caption(
            "Each row = one query token. Columns are the K learned memory "
            "slots. Bright cells show which slot a token reads from."
        )
        df_mem = pd.DataFrame(mem_mat).reset_index().melt(
            id_vars="index", var_name="slot", value_name="weight"
        ).rename(columns={"index": "query"})
        chart_mem = alt.Chart(df_mem).mark_rect().encode(
            x=alt.X("slot:O", title="memory slot"),
            y=alt.Y("query:O", title="query position",
                    axis=alt.Axis(labels=False, ticks=False)),
            color=alt.Color("weight:Q", scale=alt.Scale(scheme="viridis")),
            tooltip=["query", "slot", alt.Tooltip("weight:Q", format=".3f")],
        ).properties(height=420)
        st.altair_chart(chart_mem, use_container_width=True)

    if weights.gate is not None:
        st.markdown("**Per-token gate** &nbsp; *(0 = local, 1 = memory)*")
        gate_vals = to_numpy(weights.gate[0, :, 0])
        df_gate = pd.DataFrame({"position": np.arange(len(gate_vals)),
                                "gate": gate_vals})
        chart_gate = alt.Chart(df_gate).mark_area(
            line=True, opacity=0.5
        ).encode(
            x="position:Q",
            y=alt.Y("gate:Q", scale=alt.Scale(domain=[0, 1])),
            tooltip=["position", alt.Tooltip("gate:Q", format=".3f")],
        ).properties(height=180)
        st.altair_chart(chart_gate, use_container_width=True)
        st.caption(
            f"Mean gate value: {gate_vals.mean():.3f}. "
            "An untrained model usually sits near 0.5 because both paths "
            "are randomly initialised — train it on the next tab to see "
            "the gate specialise."
        )


# ---------- Tab 2: live training ----------
with tabs[1]:
    st.subheader("Train a tiny MSA Transformer on selective-copy")
    st.caption(
        "Selective-copy: long random sequence with a few mark tokens; the "
        "model must reproduce the value that follows each mark. A clean test "
        "of long-range routing."
    )

    col_a, col_b, col_c, col_d = st.columns(4)
    with col_a:
        train_steps = st.number_input("steps", value=120, min_value=20,
                                      max_value=2000, step=20)
    with col_b:
        train_seq = st.select_slider("train seq_len",
                                     options=[64, 128, 256, 512], value=128)
    with col_c:
        train_layers = st.select_slider("layers",
                                        options=[1, 2, 3, 4], value=2)
    with col_d:
        train_lr = st.select_slider("lr",
                                    options=[1e-4, 3e-4, 1e-3, 3e-3], value=3e-4)

    if "train_log" not in st.session_state:
        st.session_state.train_log = []

    if st.button("Start training", type="primary"):
        torch.manual_seed(int(seed))
        task = SelectiveCopyTask(vocab_size=32, seq_len=int(train_seq),
                                 num_marks=8)
        train_cfg = MSAConfig(d_model=int(d_model), n_heads=int(n_heads),
                              num_memory_slots=int(num_memory_slots),
                              local_window=min(int(local_window),
                                               int(train_seq) // 2))
        model = MSATransformer(vocab_size=32, max_len=int(train_seq),
                               n_layers=int(train_layers), config=train_cfg)
        opt = torch.optim.AdamW(model.parameters(), lr=float(train_lr))

        log_rows: list[dict[str, float]] = []
        chart_slot = st.empty()
        progress = st.progress(0.0)
        t0 = time.time()

        model.train()
        for step in range(1, int(train_steps) + 1):
            inp, tgt = task.sample(batch_size=8)
            logits = model(inp)
            loss = F.cross_entropy(logits.reshape(-1, 32), tgt.reshape(-1))
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

            with torch.no_grad():
                pred = logits.argmax(-1)
                acc = ((pred == tgt) & (tgt != task.blank_token)).float().mean()
            log_rows.append({"step": step,
                             "loss": float(loss.item()),
                             "acc": float(acc.item())})

            if step % max(1, int(train_steps) // 30) == 0 or step == int(train_steps):
                df = pd.DataFrame(log_rows)
                base = alt.Chart(df).encode(x="step:Q")
                loss_line = base.mark_line(color="#e45756").encode(
                    y=alt.Y("loss:Q", title="loss"))
                acc_line = base.mark_line(color="#4c78a8").encode(
                    y=alt.Y("acc:Q", title="non-blank accuracy",
                            scale=alt.Scale(domain=[0, 1])))
                chart_slot.altair_chart(
                    alt.layer(loss_line, acc_line).resolve_scale(y="independent")
                       .properties(height=320),
                    use_container_width=True,
                )
                progress.progress(step / int(train_steps))

        st.session_state.train_log = log_rows
        st.success(
            f"Done. {int(train_steps)} steps in {time.time() - t0:.1f}s. "
            f"Final loss {log_rows[-1]['loss']:.3f}, "
            f"non-blank acc {log_rows[-1]['acc']:.3f}."
        )

    if st.session_state.train_log and not st.session_state.get("training_now"):
        df = pd.DataFrame(st.session_state.train_log)
        st.caption(f"Last run: {len(df)} steps, "
                   f"final acc {df['acc'].iloc[-1]:.3f}.")


# ---------- Tab 3: speed benchmark ----------
with tabs[2]:
    st.subheader("MSA vs full self-attention")
    st.caption("Run a forward pass at increasing sequence lengths and "
               "compare wall-clock against vanilla MultiheadAttention.")

    lengths = st.multiselect(
        "sequence lengths to test",
        options=[128, 256, 512, 1024, 2048, 4096],
        default=[256, 512, 1024, 2048],
    )
    iters = st.slider("iterations per length", min_value=2, max_value=10,
                      value=3)

    if st.button("Run benchmark"):
        full = torch.nn.MultiheadAttention(d_model, n_heads,
                                           batch_first=True).eval()
        msa_mod = build_attention(cfg, seed=seed)
        rows: list[dict[str, float]] = []
        prog = st.progress(0.0)
        with torch.no_grad():
            for i, n in enumerate(sorted(lengths)):
                x = torch.randn(1, n, d_model)

                # warmup
                _ = msa_mod(x)
                _, _ = full(x, x, x, need_weights=False)

                t = time.perf_counter()
                for _ in range(iters):
                    _ = msa_mod(x)
                t_msa = (time.perf_counter() - t) / iters * 1000

                t = time.perf_counter()
                for _ in range(iters):
                    _, _ = full(x, x, x, need_weights=False)
                t_full = (time.perf_counter() - t) / iters * 1000

                rows.append({"seq_len": n, "msa": t_msa, "full": t_full})
                prog.progress((i + 1) / len(lengths))

        df = pd.DataFrame(rows).melt("seq_len", var_name="impl",
                                     value_name="ms")
        chart = alt.Chart(df).mark_line(point=True).encode(
            x=alt.X("seq_len:Q", scale=alt.Scale(type="log"),
                    title="sequence length (log)"),
            y=alt.Y("ms:Q", title="ms / forward",
                    scale=alt.Scale(type="log")),
            color=alt.Color("impl:N", title="implementation",
                            scale=alt.Scale(domain=["msa", "full"],
                                            range=["#54a24b", "#e45756"])),
            tooltip=["seq_len", "impl", alt.Tooltip("ms:Q", format=".2f")],
        ).properties(height=380)
        st.altair_chart(chart, use_container_width=True)

        wide = pd.DataFrame(rows).set_index("seq_len")
        wide["speedup"] = wide["full"] / wide["msa"]
        st.dataframe(wide.style.format({"msa": "{:.2f} ms",
                                         "full": "{:.2f} ms",
                                         "speedup": "{:.2f}x"}))


# ---------- Tab 4: memory bank state ----------
with tabs[3]:
    st.subheader("Memory bank state — what the K slots actually look like")
    st.caption("Each row is one of the K learned memory slots. Columns are "
               "the d_model dimensions. Untrained slots are random; "
               "trained-on-task slots show structure.")

    attn = build_attention(cfg, seed=seed)
    mem = to_numpy(attn.memory)
    df_mem = (pd.DataFrame(mem)
              .reset_index()
              .melt(id_vars="index", var_name="dim", value_name="value")
              .rename(columns={"index": "slot"}))
    chart_mem = alt.Chart(df_mem).mark_rect().encode(
        x=alt.X("dim:O", title="d_model dim",
                axis=alt.Axis(labels=False, ticks=False)),
        y=alt.Y("slot:O", title="memory slot"),
        color=alt.Color("value:Q",
                        scale=alt.Scale(scheme="redblue", domainMid=0)),
        tooltip=["slot", "dim", alt.Tooltip("value:Q", format=".3f")],
    ).properties(height=420)
    st.altair_chart(chart_mem, use_container_width=True)

    norms = np.linalg.norm(mem, axis=1)
    df_norm = pd.DataFrame({"slot": np.arange(len(norms)), "L2 norm": norms})
    bar = alt.Chart(df_norm).mark_bar().encode(
        x=alt.X("slot:O"), y="L2 norm:Q",
        tooltip=["slot", alt.Tooltip("L2 norm:Q", format=".3f")],
    ).properties(height=180,
                 title="Per-slot L2 norm (uneven norms = some slots used more)")
    st.altair_chart(bar, use_container_width=True)
