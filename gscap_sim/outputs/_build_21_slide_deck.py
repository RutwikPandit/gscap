"""
Build the 21-slide + 3 backup G-SCAP presentation deck.

Uses 18742_final_presentation.pptx as a style template (theme/master),
deletes existing slides, and rebuilds the full deck per
docs/FINAL_21_SLIDE_PRESENTATION_PLAN.md.

Run:  python gscap_sim/outputs/_build_21_slide_deck.py
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from copy import deepcopy

from pptx import Presentation
from pptx.util import Inches, Pt, Emu
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[2]
TEMPLATE = ROOT / "18742_final_presentation.pptx"
OUTPUT = ROOT / "18742_final_presentation.pptx"

IMG_PARETO = ROOT / "gscap_sim" / "outputs" / "projections" / "pareto.png"
IMG_LATENCY = ROOT / "gscap_sim" / "outputs" / "sweeps" / "decision_latency.png"
IMG_VALIDATION = ROOT / "gscap_sim" / "outputs" / "validation" / "predicted_vs_measured.png"
IMG_RESIDENCY = ROOT / "gscap_sim" / "outputs" / "validation" / "residency_breakdown.png"

# ---------------------------------------------------------------------------
# Style constants (extracted from existing deck)
# ---------------------------------------------------------------------------
FONT_NAME = "Calibri"
COLOR_BLACK = RGBColor(0x00, 0x00, 0x00)
COLOR_ACCENT = RGBColor(0x1F, 0x4E, 0x79)
COLOR_GRAY = RGBColor(0x66, 0x66, 0x66)

TITLE_SIZE = Pt(25)
SUBTITLE_SIZE = Pt(14)
BODY_SIZE = Pt(11)
BODY_HEADER_SIZE = Pt(14)
SMALL_SIZE = Pt(10)
FOOTER_SIZE = Pt(9)

TITLE_LEFT = Inches(0.50)
TITLE_TOP = Inches(0.18)
TITLE_WIDTH = Inches(9.0)
TITLE_HEIGHT = Inches(0.45)

SUBTITLE_LEFT = Inches(0.50)
SUBTITLE_TOP = Inches(0.61)
SUBTITLE_WIDTH = Inches(9.0)
SUBTITLE_HEIGHT = Inches(0.35)

BODY_LEFT = Inches(0.30)
BODY_TOP = Inches(0.94)
BODY_WIDTH = Inches(4.40)
BODY_HEIGHT = Inches(4.0)

BODY_FULL_WIDTH = Inches(9.2)

RIGHT_COL_LEFT = Inches(5.05)
RIGHT_COL_TOP = Inches(0.94)
RIGHT_COL_WIDTH = Inches(4.40)
RIGHT_COL_HEIGHT = Inches(4.0)

FOOTER_LEFT = Inches(9.22)
FOOTER_TOP = Inches(5.27)
FOOTER_WIDTH = Inches(0.60)
FOOTER_HEIGHT = Inches(0.25)

LAYOUT_BLANK = 6
LAYOUT_TITLE = 0

# ---------------------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------------------

def _set_run(run, text, size=BODY_SIZE, bold=False, color=COLOR_BLACK, font_name=FONT_NAME):
    run.text = text
    run.font.size = size
    run.font.bold = bold
    run.font.color.rgb = color
    run.font.name = font_name


def _add_para(tf, text, size=BODY_SIZE, bold=False, color=COLOR_BLACK, level=0):
    """Add a paragraph with a single run to a text frame."""
    p = tf.add_paragraph()
    p.level = level
    run = p.add_run()
    _set_run(run, text, size=size, bold=bold, color=color)
    return p


def _add_textbox(slide, left, top, width, height):
    txBox = slide.shapes.add_textbox(left, top, width, height)
    tf = txBox.text_frame
    tf.word_wrap = True
    return tf


def _add_title(slide, text):
    tf = _add_textbox(slide, TITLE_LEFT, TITLE_TOP, TITLE_WIDTH, TITLE_HEIGHT)
    tf.paragraphs[0].runs  # clear default
    run = tf.paragraphs[0].add_run()
    _set_run(run, text, size=TITLE_SIZE, bold=True, color=COLOR_BLACK)


def _add_subtitle(slide, text):
    tf = _add_textbox(slide, SUBTITLE_LEFT, SUBTITLE_TOP, SUBTITLE_WIDTH, SUBTITLE_HEIGHT)
    run = tf.paragraphs[0].add_run()
    _set_run(run, text, size=SUBTITLE_SIZE, bold=True, color=COLOR_ACCENT)


def _add_footer(slide, page_num, total):
    tf = _add_textbox(slide, FOOTER_LEFT, FOOTER_TOP, FOOTER_WIDTH, FOOTER_HEIGHT)
    run = tf.paragraphs[0].add_run()
    _set_run(run, f"{page_num}/{total}", size=FOOTER_SIZE, bold=False, color=COLOR_GRAY)


def _body_full(slide, top=None):
    """Full-width body textbox."""
    t = top or BODY_TOP
    return _add_textbox(slide, BODY_LEFT, t, BODY_FULL_WIDTH, BODY_HEIGHT)


def _body_left(slide, top=None):
    t = top or BODY_TOP
    return _add_textbox(slide, BODY_LEFT, t, BODY_WIDTH, BODY_HEIGHT)


def _body_right(slide, top=None):
    t = top or RIGHT_COL_TOP
    return _add_textbox(slide, RIGHT_COL_LEFT, t, RIGHT_COL_WIDTH, RIGHT_COL_HEIGHT)


def _add_image(slide, img_path, left, top, width=None, height=None):
    if not img_path.exists():
        tf = _add_textbox(slide, left, top, Inches(4), Inches(0.3))
        run = tf.paragraphs[0].add_run()
        _set_run(run, f"[Image not found: {img_path.name}]", size=SMALL_SIZE, color=COLOR_GRAY)
        return
    kwargs = {"left": left, "top": top}
    if width:
        kwargs["width"] = width
    if height:
        kwargs["height"] = height
    slide.shapes.add_picture(str(img_path), **kwargs)


def _blank_slide(prs):
    layout = prs.slide_layouts[LAYOUT_BLANK]
    return prs.slides.add_slide(layout)


# ---------------------------------------------------------------------------
# Slide builders
# ---------------------------------------------------------------------------
TOTAL_SLIDES = 25  # 22 main (including 8A) + 3 backup


def slide_01_title(prs):
    """Title slide."""
    layout = prs.slide_layouts[LAYOUT_TITLE]
    slide = prs.slides.add_slide(layout)
    # Title
    tf = _add_textbox(slide, Inches(0.50), Inches(1.20), Inches(9.0), Inches(0.60))
    run = tf.paragraphs[0].add_run()
    _set_run(run, "G-SCAP: Accelerator-Aware CPU Idle Control", size=Pt(32), bold=True)
    # Subtitle line
    tf2 = _add_textbox(slide, Inches(0.50), Inches(1.85), Inches(9.0), Inches(0.40))
    run2 = tf2.paragraphs[0].add_run()
    _set_run(run2, "Workload-Aware CPU Power Management for Heterogeneous ML Systems",
             size=Pt(16), bold=False, color=COLOR_ACCENT)
    # Names
    tf3 = _add_textbox(slide, Inches(0.50), Inches(3.40), Inches(9.0), Inches(0.30))
    run3 = tf3.paragraphs[0].add_run()
    _set_run(run3, "Soren Dupont  \u00b7  Rutwik Pandit  \u00b7  Pradyut Ganesh",
             size=Pt(13), color=COLOR_GRAY)
    # Course
    tf4 = _add_textbox(slide, Inches(0.50), Inches(3.80), Inches(9.0), Inches(0.30))
    run4 = tf4.paragraphs[0].add_run()
    _set_run(run4, "18-742 Computer Architecture  \u00b7  Spring 2026",
             size=Pt(13), color=COLOR_GRAY)
    # Thesis
    tf5 = _add_textbox(slide, Inches(0.50), Inches(4.40), Inches(9.0), Inches(0.30))
    run5 = tf5.paragraphs[0].add_run()
    _set_run(run5, "CPU idle hardware is accelerator-blind.",
             size=Pt(11), bold=True, color=COLOR_ACCENT)
    _add_footer(slide, 1, TOTAL_SLIDES)
    return slide


def slide_02_exec_summary(prs):
    slide = _blank_slide(prs)
    _add_title(slide, "The Project In One Slide")
    _add_subtitle(slide, "Measurements \u2192 Trace-driven simulator \u2192 Accelerator-aware C-state policies")

    tf = _body_full(slide)
    bullets = [
        "Measured: C6 saves CPU package power but can hurt synchronized GPU workloads.",
        "GAN and GNN slow down 3\u20134 % with C6 enabled; vLLM is unaffected (regime-specific).",
        "Built a SimPy-based trace-driven simulator to evaluate accelerator-aware idle policies.",
        "Result: even a minimal GPU-recent hint recovers part of the C6-induced runtime loss.",
        "Full G-SCAP (MAM/EMA/PNW) extends that for tighter synchronization regimes.",
        "Architectural takeaway: accelerator context belongs in CPU idle-control design.",
    ]
    for b in bullets:
        _add_para(tf, f"\u2022  {b}", size=BODY_SIZE)

    _add_footer(slide, 2, TOTAL_SLIDES)
    return slide


def slide_03_original_proposal(prs):
    slide = _blank_slide(prs)
    _add_title(slide, "Where We Started")
    _add_subtitle(slide, "Original proposal: Workload-Aware CPU Power Management for Heterogeneous ML Training")

    tf = _body_full(slide)
    _add_para(tf, "Three original ideas:", size=BODY_HEADER_SIZE, bold=True)
    _add_para(tf, "1.  History-table sleep prediction for CPU idle windows")
    _add_para(tf, "2.  Accelerator completion estimate register")
    _add_para(tf, "3.  Learning-signal QoS for P-states, cache, memory bandwidth, and NoC priority")
    _add_para(tf, "")
    _add_para(tf, "The proposal was intentionally broad \u2014 covering C-states, P-states, accelerator hints,", size=SMALL_SIZE, color=COLOR_GRAY)
    _add_para(tf, "and semantic QoS. Measurements narrowed it to the clearest mechanism.", size=SMALL_SIZE, color=COLOR_GRAY)

    _add_footer(slide, 3, TOTAL_SLIDES)
    return slide


def slide_04_evolution(prs):
    slide = _blank_slide(prs)
    _add_title(slide, "Measurement Narrowed The Scope")

    tf = _body_full(slide)
    _add_para(tf, "Broad workload-aware power management", size=BODY_HEADER_SIZE, bold=True)
    _add_para(tf, "        \u2193")
    _add_para(tf, "Measured C6 performance / power tradeoff", size=BODY_HEADER_SIZE, bold=True)
    _add_para(tf, "        \u2193")
    _add_para(tf, "Accelerator-aware CPU idle control", size=BODY_HEADER_SIZE, bold=True)
    _add_para(tf, "")
    _add_para(tf, "\u2022  P-states and QoS were interesting but too broad for available time.")
    _add_para(tf, "\u2022  The most reproducible architecture-specific effect was C6 wakeup cost.")
    _add_para(tf, "\u2022  Final work is the concrete realization of the original sleep-prediction idea,")
    _add_para(tf, "    with accelerator context folded in.")

    _add_footer(slide, 4, TOTAL_SLIDES)
    return slide


def slide_05_arch_problem(prs):
    slide = _blank_slide(prs)
    _add_title(slide, "The Missing Hardware Signal")
    _add_subtitle(slide, "This is a hardware/software interface problem, not just OS tuning.")

    tf_left = _body_left(slide)
    _add_para(tf_left, "What governors see today:", size=BODY_HEADER_SIZE, bold=True)
    _add_para(tf_left, "\u2022  CPU-local idle history")
    _add_para(tf_left, "\u2022  Next timer event distance")
    _add_para(tf_left, "\u2022  IOwait hints")
    _add_para(tf_left, "\u2022  Performance multiplier")
    _add_para(tf_left, "")
    _add_para(tf_left, "\u2192 All CPU-local. No accelerator context.", size=BODY_SIZE, bold=True, color=COLOR_ACCENT)

    tf_right = _body_right(slide)
    _add_para(tf_right, "What is missing:", size=BODY_HEADER_SIZE, bold=True)
    _add_para(tf_right, "\u2022  GPU progress / completion timing")
    _add_para(tf_right, "\u2022  Host-device handoff pattern")
    _add_para(tf_right, "\u2022  Accelerator queue depth")
    _add_para(tf_right, "\u2022  Sync-edge frequency")
    _add_para(tf_right, "")
    _add_para(tf_right, "G-SCAP adds accelerator context", size=BODY_SIZE, bold=True, color=COLOR_ACCENT)
    _add_para(tf_right, "to the PCU decision loop.", size=BODY_SIZE, bold=True, color=COLOR_ACCENT)

    _add_footer(slide, 5, TOTAL_SLIDES)
    return slide


def slide_06_pcu_complexity(prs):
    slide = _blank_slide(prs)
    _add_title(slide, "C-States Are Not Just Per-Core")
    _add_subtitle(slide, "The real PCU balances latency, leakage, package state, and electrical constraints.")

    tf_left = _body_left(slide)
    _add_para(tf_left, "Per-core states:", size=BODY_HEADER_SIZE, bold=True)
    _add_para(tf_left, "  C1 \u2192 C1E \u2192 C3 \u2192 C6")
    _add_para(tf_left, "")
    _add_para(tf_left, "Package states:", size=BODY_HEADER_SIZE, bold=True)
    _add_para(tf_left, "  PC6: all cores in C6 \u2192 package idle")
    _add_para(tf_left, "")
    _add_para(tf_left, "Shared units that matter:", size=BODY_HEADER_SIZE, bold=True)
    _add_para(tf_left, "  LLC, ring/mesh, memory controllers,")
    _add_para(tf_left, "  PCIe/root complex, interrupt controller")

    tf_right = _body_right(slide)
    _add_para(tf_right, "Power delivery concerns:", size=BODY_HEADER_SIZE, bold=True)
    _add_para(tf_right, "\u2022  Wake current spike")
    _add_para(tf_right, "\u2022  Rail ramp time")
    _add_para(tf_right, "\u2022  Voltage droop")
    _add_para(tf_right, "\u2022  Thermal limits")
    _add_para(tf_right, "")
    _add_para(tf_right, "Our simulator focuses on the", size=SMALL_SIZE, color=COLOR_GRAY)
    _add_para(tf_right, "policy-level consequence of one", size=SMALL_SIZE, color=COLOR_GRAY)
    _add_para(tf_right, "important missing input:", size=SMALL_SIZE, color=COLOR_GRAY)
    _add_para(tf_right, "accelerator activity.", size=BODY_SIZE, bold=True, color=COLOR_ACCENT)

    _add_footer(slide, 6, TOTAL_SLIDES)
    return slide


def slide_07_future_coupling(prs):
    slide = _blank_slide(prs)
    _add_title(slide, "CPU-GPU Coupling Is Getting Tighter")
    _add_subtitle(slide, "If this effect appears on a loosely coupled V100, what about coherent systems?")

    tf = _body_full(slide)
    _add_para(tf, "Current: Discrete PCIe GPU host model", size=BODY_HEADER_SIZE, bold=True)
    _add_para(tf, "  \u2022  PCIe-era GPU systems already show C6 wakeup effects")
    _add_para(tf, "  \u2022  V100-SXM2 with NVLink still goes through CPU dispatch")
    _add_para(tf, "")
    _add_para(tf, "Future: Coherent CPU-GPU complex", size=BODY_HEADER_SIZE, bold=True)
    _add_para(tf, "  \u2022  NVLink-C2C / Grace Hopper / Grace Blackwell")
    _add_para(tf, "  \u2022  Coherent, low-latency CPU-GPU coupling")
    _add_para(tf, "  \u2022  Faster synchronization makes accelerator-blind idle control less appropriate")
    _add_para(tf, "")
    _add_para(tf, "We did not test on C2C hardware \u2014 this is motivation, not measured evidence.",
              size=SMALL_SIZE, color=COLOR_GRAY)

    _add_footer(slide, 7, TOTAL_SLIDES)
    return slide


def slide_08_workloads(prs):
    slide = _blank_slide(prs)
    _add_title(slide, "Workload Regimes")
    _add_subtitle(slide, "Four CPU-GPU synchronization regimes, not a broad ML benchmark suite.")

    tf = _body_full(slide)
    _add_para(tf, "Workload        Regime                     Role", size=BODY_SIZE, bold=True)
    _add_para(tf, "\u2500" * 60, size=Pt(8), color=COLOR_GRAY)
    _add_para(tf, "GAN             frequent host-device       main positive case")
    _add_para(tf, "                handoff")
    _add_para(tf, "GNN             sparse/irregular           noisy positive case")
    _add_para(tf, "                training")
    _add_para(tf, "RL / GRPO       batched orchestration      mixed/noisy case")
    _add_para(tf, "vLLM            GPU-bound serving          regime-specific control")
    _add_para(tf, "")
    _add_para(tf, "vLLM is critical: it shows the policy should not blindly suppress C6 everywhere.",
              size=BODY_SIZE, bold=True, color=COLOR_ACCENT)

    _add_footer(slide, 8, TOTAL_SLIDES)
    return slide


def slide_08a_workloads_explored(prs):
    slide = _blank_slide(prs)
    _add_title(slide, "Broader Workload Exploration")
    _add_subtitle(slide, "Many workloads explored \u2192 stable dataset \u2192 4 final regimes \u2192 simulator")

    tf = _body_full(slide)
    _add_para(tf, "Final validated:", size=BODY_HEADER_SIZE, bold=True)
    _add_para(tf, "  GAN (WGAN-GP)  \u2022  GNN (GraphSAGE)  \u2022  RL (GRPO)  \u2022  vLLM (TinyLlama)")
    _add_para(tf, "")
    _add_para(tf, "Also explored (not final simulator inputs):", size=BODY_HEADER_SIZE, bold=True)
    _add_para(tf, "  \u2022  DLRM-style inference (CPU-heavy embedding, many small GPU interactions)")
    _add_para(tf, "  \u2022  ResNet / augmentation (data-loader CPU pressure)")
    _add_para(tf, "  \u2022  YOLO / Whisper inference (GPU application diversity)")
    _add_para(tf, "  \u2022  Agentic / LangChain (phase changes between CPU reasoning and GPU gen)")
    _add_para(tf, "  \u2022  Memcached / Redis (CPU-only latency-sensitive contrast)")
    _add_para(tf, "  \u2022  CPU stress / synthetic controls (isolate CPU package behavior)")
    _add_para(tf, "")
    _add_para(tf, "The final set is where we had clean, repeatable C6-on/off measurements.",
              size=SMALL_SIZE, color=COLOR_GRAY)

    _add_footer(slide, 9, TOTAL_SLIDES)
    return slide


def slide_09_methodology(prs):
    slide = _blank_slide(prs)
    _add_title(slide, "What We Measured")
    _add_subtitle(slide, "The simulator is only useful because it is anchored to real traces.")

    tf = _body_full(slide)
    _add_para(tf, "Experimental design:", size=BODY_HEADER_SIZE, bold=True)
    _add_para(tf, "  \u2022  C6 enabled vs C6 disabled  \u2022  3 trials per condition")
    _add_para(tf, "  \u2022  Warmup phase before timing  \u2022  No CPU pinning (default scheduler)")
    _add_para(tf, "")
    _add_para(tf, "Measurements collected:", size=BODY_HEADER_SIZE, bold=True)
    _add_para(tf, "  \u2022  Runtime / latency")
    _add_para(tf, "  \u2022  Per-core C-state residency (C1, C1E, C3, C6)")
    _add_para(tf, "  \u2022  GPU utilization and power (nvidia-smi)")
    _add_para(tf, "  \u2022  CPU package power via RAPL (both sockets)")
    _add_para(tf, "  \u2022  Top-down microarchitectural analysis (perf/TMA Level 1)")
    _add_para(tf, "")
    _add_para(tf, "Platform: 2\u00d7 Xeon E5-2667 v4 (32 CPUs) \u2022 4\u00d7 V100-SXM2 \u2022 Linux 6.8 \u2022 menu governor",
              size=SMALL_SIZE, color=COLOR_GRAY)

    _add_footer(slide, 10, TOTAL_SLIDES)
    return slide


def slide_10_key_measurement(prs):
    slide = _blank_slide(prs)
    _add_title(slide, "C6 Saves Power, But Not Always Time")
    _add_subtitle(slide, "C6 is not simply good or bad \u2014 it is a tradeoff whose value depends on synchronization.")

    tf = _body_full(slide)
    _add_para(tf, "Workload     C6-on effect        CPU Pkg Power Saved    C6 Residency", size=BODY_SIZE, bold=True)
    _add_para(tf, "\u2500" * 70, size=Pt(8), color=COLOR_GRAY)
    _add_para(tf, "GAN          ~3.7% slower        12.1 W (13.6%)         92%")
    _add_para(tf, "GNN          ~3.4% slower        13.7 W (13.4%)         95%")
    _add_para(tf, "RL           ~neutral            N/A (RAPL issue)       99.5%")
    _add_para(tf, "vLLM         ~neutral            5.7 W (5.9%)           97%")
    _add_para(tf, "")
    _add_para(tf, "Key: GAN and GNN have frequent CPU-GPU synchronization \u2014 C6 exit latency", size=BODY_SIZE, bold=True)
    _add_para(tf, "hurts short CPU bursts between GPU work submissions.", size=BODY_SIZE, bold=True)

    _add_footer(slide, 11, TOTAL_SLIDES)
    return slide


def slide_11_mechanism(prs):
    slide = _blank_slide(prs)
    _add_title(slide, "Why GAN/GNN Slow Down")
    _add_subtitle(slide, "Mechanism consistent with C6 wakeup cost hurting short CPU bursts.")

    tf_left = _body_left(slide)
    _add_para(tf_left, "TMA Level 1 (GAN):", size=BODY_HEADER_SIZE, bold=True)
    _add_para(tf_left, "")
    _add_para(tf_left, "Metric          C6 off   C6 on", size=BODY_SIZE, bold=True)
    _add_para(tf_left, "\u2500" * 35, size=Pt(8), color=COLOR_GRAY)
    _add_para(tf_left, "IPC             0.81     0.71  (\u221212%)")
    _add_para(tf_left, "Retiring        22.4%    20.3%")
    _add_para(tf_left, "Frontend Bd     42.7%    40.8%")
    _add_para(tf_left, "Backend Bd      29.4%    33.1% (+3.7pp)")

    tf_right = _body_right(slide)
    _add_para(tf_right, "Interpretation:", size=BODY_HEADER_SIZE, bold=True)
    _add_para(tf_right, "")
    _add_para(tf_right, "\u2022  IPC drops 12% with C6 enabled")
    _add_para(tf_right, "\u2022  Backend Bound increases \u2192")
    _add_para(tf_right, "   more memory/execution stalls")
    _add_para(tf_right, "\u2022  Consistent with cold-start/wakeup")
    _add_para(tf_right, "   cost on CPU-side dispatch")
    _add_para(tf_right, "")
    _add_para(tf_right, "\u2022  GPU is not the limiting factor:", size=BODY_SIZE, bold=True)
    _add_para(tf_right, "   GPU util only 13%, thermal identical")

    _add_footer(slide, 12, TOTAL_SLIDES)
    return slide


def slide_12_design_goal(prs):
    slide = _blank_slide(prs)
    _add_title(slide, "What Should The PCU Know?")
    _add_subtitle(slide, "The architectural question is minimality: complex predictor or simple hint?")

    tf = _body_full(slide)
    _add_para(tf, "Decision input today:", size=BODY_HEADER_SIZE, bold=True)
    _add_para(tf, "  CPU idle history + timer hint  \u2192  deepest residency-legal state")
    _add_para(tf, "")
    _add_para(tf, "What G-SCAP adds:", size=BODY_HEADER_SIZE, bold=True)
    _add_para(tf, "  CPU idle history + timer hint + accelerator-recent signal  \u2192  C-state decision")
    _add_para(tf, "")
    _add_para(tf, "Two design levels:", size=BODY_HEADER_SIZE, bold=True)
    _add_para(tf, "  Conservative:  avoid C6 near risky GPU handoff periods")
    _add_para(tf, "  Predictive:    learn post-sync idle durations, choose deepest safe state")
    _add_para(tf, "")
    _add_para(tf, "Key question: is the predictor necessary, or is a simple accelerator-recent bit enough?",
              size=BODY_SIZE, bold=True, color=COLOR_ACCENT)

    _add_footer(slide, 13, TOTAL_SLIDES)
    return slide


def slide_13_gscap_arch(prs):
    slide = _blank_slide(prs)
    _add_title(slide, "G-SCAP: Accelerator-Aware Idle Control")
    _add_subtitle(slide, "Small hardware addition at the PCU; existing menu governor as fallback.")

    tf_left = _body_left(slide)
    _add_para(tf_left, "Hardware additions:", size=BODY_HEADER_SIZE, bold=True)
    _add_para(tf_left, "MAM \u2014 Memory-mapped Activity Monitor", size=BODY_SIZE, bold=True)
    _add_para(tf_left, "  16-entry per-CPU SRAM (~32 B / core)")
    _add_para(tf_left, "  captures idle durations after GPU sync")
    _add_para(tf_left, "EMA \u2014 leaky integrator over MAM", size=BODY_SIZE, bold=True)
    _add_para(tf_left, "  tracks typical post-sync idle length")
    _add_para(tf_left, "PNW \u2014 Predicted Next Wakeup", size=BODY_SIZE, bold=True)
    _add_para(tf_left, "  state-selection override when confident")
    _add_para(tf_left, "Clamp path: GPU recent + low confidence", size=BODY_SIZE, bold=True)
    _add_para(tf_left, "  \u2192 avoid C6, clamp to C3")

    tf_right = _body_right(slide)
    _add_para(tf_right, "Information flow:", size=BODY_HEADER_SIZE, bold=True)
    _add_para(tf_right, "")
    _add_para(tf_right, "Accelerator activity edge")
    _add_para(tf_right, "    \u2193  (low-latency, hardware)", size=SMALL_SIZE, color=COLOR_GRAY)
    _add_para(tf_right, "MAM observation per core")
    _add_para(tf_right, "    \u2193  (tens of cycles)", size=SMALL_SIZE, color=COLOR_GRAY)
    _add_para(tf_right, "EMA integration")
    _add_para(tf_right, "    \u2193  (register read)", size=SMALL_SIZE, color=COLOR_GRAY)
    _add_para(tf_right, "PNW comparison")
    _add_para(tf_right, "    \u2193  (gated by confidence)", size=SMALL_SIZE, color=COLOR_GRAY)
    _add_para(tf_right, "C-state FSM decision")

    _add_footer(slide, 14, TOTAL_SLIDES)
    return slide


def slide_14_policy_hierarchy(prs):
    slide = _blank_slide(prs)
    _add_title(slide, "Falsifiable Mechanism Hierarchy")
    _add_subtitle(slide, "Minimal hint works today; richer prediction targets tighter future regimes.")

    tf = _body_full(slide)
    _add_para(tf, "Tier    Mechanism               Meaning", size=BODY_SIZE, bold=True)
    _add_para(tf, "\u2500" * 65, size=Pt(8), color=COLOR_GRAY)
    _add_para(tf, " 0      menu / teo              accelerator-blind baseline")
    _add_para(tf, " 1      gpu_recent_c3           minimal recent-GPU hint, no predictor")
    _add_para(tf, " 2      gscap_clamp_only        G-SCAP guardrail without PNW override")
    _add_para(tf, " 3      gscap_full              MAM/EMA/PNW predictive refinement")
    _add_para(tf, " 4      Smart Exit              speculative accelerator-triggered pre-wake")
    _add_para(tf, "")
    _add_para(tf, "Pre-committed falsifiability criteria:", size=BODY_HEADER_SIZE, bold=True)
    _add_para(tf, "  \u2022  If Tier 1 captures \u226580% of Tier 3\u2019s runtime improvement \u2192 MAM/PNW not yet justified")
    _add_para(tf, "  \u2022  If 100 ms polling preserves gain \u2192 hardware signal path not yet required")
    _add_para(tf, "")
    _add_para(tf, "These are the floor conditions for current workloads. Tighter regimes change the answer.",
              size=SMALL_SIZE, color=COLOR_GRAY)

    _add_footer(slide, 15, TOTAL_SLIDES)
    return slide


def slide_15_simulator_overview(prs):
    slide = _blank_slide(prs)
    _add_title(slide, "Trace-Driven Policy Simulator")
    _add_subtitle(slide, "Built on SimPy discrete-event framework; anchored to measured traces.")

    tf_left = _body_left(slide)
    _add_para(tf_left, "Architecture:", size=BODY_HEADER_SIZE, bold=True)
    _add_para(tf_left, "\u2022  SimPy Environment + virtual clock")
    _add_para(tf_left, "\u2022  Generator-based replay process")
    _add_para(tf_left, "\u2022  Ports of Linux 6.8 menu and teo")
    _add_para(tf_left, "\u2022  4 G-SCAP policy variants")
    _add_para(tf_left, "")
    _add_para(tf_left, "Inputs:", size=BODY_HEADER_SIZE, bold=True)
    _add_para(tf_left, "\u2022  Measured runtime, C-state counters")
    _add_para(tf_left, "\u2022  GPU trace, RAPL, perf/TMA")
    _add_para(tf_left, "\u2022  Synthesized per-CPU event timeline")

    tf_right = _body_right(slide)
    _add_para(tf_right, "Pipeline:", size=BODY_HEADER_SIZE, bold=True)
    _add_para(tf_right, "")
    _add_para(tf_right, "Measured trials")
    _add_para(tf_right, "    \u2193  loader", size=SMALL_SIZE, color=COLOR_GRAY)
    _add_para(tf_right, "Synthesized events")
    _add_para(tf_right, "    \u2193  SimPy replay", size=SMALL_SIZE, color=COLOR_GRAY)
    _add_para(tf_right, "Policy decisions")
    _add_para(tf_right, "    \u2193  cost model", size=SMALL_SIZE, color=COLOR_GRAY)
    _add_para(tf_right, "Metrics accumulation")
    _add_para(tf_right, "")
    _add_para(tf_right, "~3,900 lines of Python", size=SMALL_SIZE, color=COLOR_GRAY)
    _add_para(tf_right, "(47 source files)", size=SMALL_SIZE, color=COLOR_GRAY)

    _add_footer(slide, 16, TOTAL_SLIDES)
    return slide


def slide_16_sim_details(prs):
    slide = _blank_slide(prs)
    _add_title(slide, "Events, Policies, Metrics")
    _add_subtitle(slide, "The simulator changes only the idle-policy decision; timing stays grounded in traces.")

    tf_left = _body_left(slide)
    _add_para(tf_left, "Event types:", size=BODY_HEADER_SIZE, bold=True)
    _add_para(tf_left, "  IDLE_START, IDLE_END")
    _add_para(tf_left, "  GPU_BUSY_START, GPU_BUSY_END")
    _add_para(tf_left, "  GPU_SYNC")
    _add_para(tf_left, "")
    _add_para(tf_left, "On IDLE_START:", size=BODY_HEADER_SIZE, bold=True)
    _add_para(tf_left, "  Policy chooses a C-state")
    _add_para(tf_left, "On IDLE_END:", size=BODY_HEADER_SIZE, bold=True)
    _add_para(tf_left, "  Credit residency, charge wakeup penalty")

    tf_right = _body_right(slide)
    _add_para(tf_right, "Cost model:", size=BODY_HEADER_SIZE, bold=True)
    _add_para(tf_right, "  penalty = \u03b1 \u00b7 exit_latency \u00b7 sat(busy/\u03c4)")
    _add_para(tf_right, "  \u03b1, \u03c4 fitted per-workload")
    _add_para(tf_right, "")
    _add_para(tf_right, "Key metrics:", size=BODY_HEADER_SIZE, bold=True)
    _add_para(tf_right, "  \u2022  Runtime (predicted vs measured)")
    _add_para(tf_right, "  \u2022  C-state residency breakdown")
    _add_para(tf_right, "  \u2022  Idle energy (state \u00d7 power \u00d7 time)")
    _add_para(tf_right, "  \u2022  PC6 opportunity")
    _add_para(tf_right, "  \u2022  bad_c6_rate (C6 entries where")
    _add_para(tf_right, "    actual idle < target residency)")

    _add_footer(slide, 17, TOTAL_SLIDES)
    return slide


def slide_17_validation(prs):
    slide = _blank_slide(prs)
    _add_title(slide, "Simulator Validation")
    _add_subtitle(slide, "Runtime \u03b1 is fitted; C6 residency is the structural check.")

    tf_left = _body_left(slide, top=Inches(0.94))
    _add_para(tf_left, "Workload   Runtime MAPE  C6 Res. MAPE", size=BODY_SIZE, bold=True)
    _add_para(tf_left, "\u2500" * 40, size=Pt(8), color=COLOR_GRAY)
    _add_para(tf_left, "GAN c6on      0.8%         9.5%")
    _add_para(tf_left, "GNN c6on      2.2%        11.0%")
    _add_para(tf_left, "RL  c6on      5.7%         2.5%")
    _add_para(tf_left, "vLLM c6on     0.4%         2.6%")
    _add_para(tf_left, "")
    _add_para(tf_left, "Runtime MAPE is low because \u03b1 is", size=SMALL_SIZE, color=COLOR_GRAY)
    _add_para(tf_left, "fitted. C6 residency MAPE is the", size=SMALL_SIZE, color=COLOR_GRAY)
    _add_para(tf_left, "independent structural check.", size=SMALL_SIZE, color=COLOR_GRAY)

    # Add validation image on right
    _add_image(slide, IMG_VALIDATION,
               left=RIGHT_COL_LEFT, top=Inches(0.94),
               width=Inches(4.3))

    _add_footer(slide, 18, TOTAL_SLIDES)
    return slide


def slide_18_pareto(prs):
    slide = _blank_slide(prs)
    _add_title(slide, "Pareto Frontier: Accelerator Hint Captures The Gain")
    _add_subtitle(slide, "Pre-committed: if Tier 1 \u2265 80% of Tier 3, MAM/PNW not yet justified on these workloads.")

    # Image
    _add_image(slide, IMG_PARETO,
               left=Inches(0.30), top=Inches(1.05),
               width=Inches(9.2))

    # Bottom text
    tf = _add_textbox(slide, Inches(0.30), Inches(3.90), Inches(9.2), Inches(1.3))
    _add_para(tf, "Result on these workloads:", size=BODY_SIZE, bold=True)
    _add_para(tf, "\u2022  Tier 1 (gpu_recent_c3) \u2265 100% of Tier 3 (gscap_full) on the runtime axis")
    _add_para(tf, "\u2022  vLLM negative control holds (all tiers \u2248 0%) \u2014 falsifiable and regime-specific")
    _add_para(tf, "\u2022  The accelerator-to-PCU path is the key; mechanism complexity depends on workload timing",
              size=BODY_SIZE, bold=True, color=COLOR_ACCENT)

    _add_footer(slide, 19, TOTAL_SLIDES)
    return slide


def slide_19_latency(prs):
    slide = _blank_slide(prs)
    _add_title(slide, "Decision Latency: Current Workloads Are The Easy Regime")
    _add_subtitle(slide, "V100/PCIe traces are the floor, not the ceiling. Hardware extends this to tighter regimes.")

    # Image
    _add_image(slide, IMG_LATENCY,
               left=Inches(0.20), top=Inches(1.05),
               width=Inches(5.5))

    # Right-side text
    tf = _add_textbox(slide, Inches(5.85), Inches(1.05), Inches(3.8), Inches(3.8))
    _add_para(tf, "Sweep: 0 \u2192 100 ms polling", size=BODY_HEADER_SIZE, bold=True)
    _add_para(tf, "")
    _add_para(tf, "\u2022  Gain is flat through 100 ms")
    _add_para(tf, "\u2022  200 ms GPU-recent window")
    _add_para(tf, "   absorbs coarse polling")
    _add_para(tf, "")
    _add_para(tf, "Architectural reading:", size=BODY_SIZE, bold=True, color=COLOR_ACCENT)
    _add_para(tf, "Current traces sit in the")
    _add_para(tf, "coarse-phase regime.")
    _add_para(tf, "")
    _add_para(tf, "Hardware signal path extends")
    _add_para(tf, "to sub-ms CPU-GPU handoffs,")
    _add_para(tf, "shorter idle windows, and")
    _add_para(tf, "deeper C-states where the PCU")
    _add_para(tf, "must act during the idle", size=BODY_SIZE)
    _add_para(tf, "decision itself.", size=BODY_SIZE)

    _add_footer(slide, 20, TOTAL_SLIDES)
    return slide


def slide_20_limitations(prs):
    slide = _blank_slide(prs)
    _add_title(slide, "What The Ablations Teach Us")
    _add_subtitle(slide, "The ablations separate the useful signal from mechanism complexity.")

    tf = _body_full(slide)
    _add_para(tf, "Ablation 1: simple GPU-recent clamp captures most benefit", size=BODY_HEADER_SIZE, bold=True)
    _add_para(tf, "  \u2192 Accelerator context is the load-bearing signal")
    _add_para(tf, "")
    _add_para(tf, "Ablation 2: 10\u2013100 ms polling preserves benefit (200 ms window)", size=BODY_HEADER_SIZE, bold=True)
    _add_para(tf, "  \u2192 Current workloads need coarse accelerator phase info, not exact completion timing")
    _add_para(tf, "")
    _add_para(tf, "Hardware interpretation:", size=BODY_HEADER_SIZE, bold=True)
    _add_para(tf, "  V100/PCIe traces are the floor. Future sub-ms regimes motivate direct PCU signaling.")
    _add_para(tf, "  Conceptually, accelerator writing directly into the PCU is always better than polling.")
    _add_para(tf, "")
    _add_para(tf, "Design takeaway:", size=BODY_SIZE, bold=True, color=COLOR_ACCENT)
    _add_para(tf, "  Use the simple hint as the base PCU interface. Keep MAM/PNW and Smart Exit")
    _add_para(tf, "  as the scalable mechanism for tighter synchronization regimes.")

    _add_footer(slide, 21, TOTAL_SLIDES)
    return slide


def slide_21_next_steps(prs):
    slide = _blank_slide(prs)
    _add_title(slide, "How To Build On This")
    _add_subtitle(slide, "Find the boundary where prediction and early wakeup become necessary.")

    tf = _body_full(slide)
    _add_para(tf, "Immediate extensions:", size=BODY_HEADER_SIZE, bold=True)
    _add_para(tf, "  \u2022  CUDA sync microbenchmark to find hardware-latency boundary")
    _add_para(tf, "  \u2022  2D sweep: polling period \u00d7 recent-GPU window (500 \u03bcs \u2013 200 ms)")
    _add_para(tf, "  \u2022  Stricter baselines (software daemon, global C3/C6) in Pareto plot")
    _add_para(tf, "  \u2022  Conditional idle distributions (GPU-recent vs not)")
    _add_para(tf, "")
    _add_para(tf, "Deeper architecture questions:", size=BODY_HEADER_SIZE, bold=True)
    _add_para(tf, "  \u2022  Test on coherent CPU-GPU (C2C/Grace Hopper) if available")
    _add_para(tf, "  \u2022  Multi-GPU / multi-accelerator: each device exposes progress to PCU")
    _add_para(tf, "  \u2022  Topology-aware partial-package wakeup (cores + LLC + memory domain)")
    _add_para(tf, "  \u2022  Wake staggering to avoid current spikes and voltage droop")
    _add_para(tf, "")
    _add_para(tf, "The next version should find boundary conditions where prediction becomes necessary.",
              size=BODY_SIZE, bold=True, color=COLOR_ACCENT)

    _add_footer(slide, 22, TOTAL_SLIDES)
    return slide


def backup_a_simpy(prs):
    slide = _blank_slide(prs)
    _add_title(slide, "Backup: Why SimPy, Not gem5?")
    _add_subtitle(slide, "The right abstraction level for a policy-level question.")

    tf = _body_full(slide)
    _add_para(tf, "\u2022  Not gem5: full-system CPU/GPU/OS/driver/PCU modeling is infeasible here.")
    _add_para(tf, "\u2022  Not McPAT: analytical power model, not an idle-policy replay simulator.")
    _add_para(tf, "\u2022  SimPy: standard discrete-event scheduling without forcing cycle-accurate modeling.")
    _add_para(tf, "")
    _add_para(tf, "\u2022  We keep a legacy flat-loop engine as an equivalence-check fallback.")
    _add_para(tf, "\u2022  McPAT inspiration is conceptual only: state residency \u00d7 per-state power.")
    _add_para(tf, "")
    _add_para(tf, "SimPy gives a standard DES substrate; measured traces provide workload fidelity.",
              size=BODY_SIZE, bold=True, color=COLOR_ACCENT)

    _add_footer(slide, 23, TOTAL_SLIDES)
    return slide


def backup_b_claims(prs):
    slide = _blank_slide(prs)
    _add_title(slide, "Backup: Keep The Claims Precise")

    tf = _body_full(slide)
    _add_para(tf, "What we claim:", size=BODY_HEADER_SIZE, bold=True)
    _add_para(tf, "  \u2022  Accelerator context is a useful signal for CPU idle control")
    _add_para(tf, "  \u2022  The right amount of mechanism depends on workload timing")
    _add_para(tf, "  \u2022  Current V100 traces show the simple hint is sufficient")
    _add_para(tf, "  \u2022  Richer prediction targets tighter future regimes")
    _add_para(tf, "")
    _add_para(tf, "What we do NOT claim:", size=BODY_HEADER_SIZE, bold=True)
    _add_para(tf, "  \u2022  G-SCAP universally improves both performance and energy")
    _add_para(tf, "  \u2022  Full MAM/EMA/PNW complexity is already necessary on every workload")
    _add_para(tf, "  \u2022  The simulator is a physical PCU or power-grid model")
    _add_para(tf, "  \u2022  These four workloads represent all modern ML")
    _add_para(tf, "")
    _add_para(tf, "Claim boundaries make the project stronger: they show exactly what was measured,",
              size=SMALL_SIZE, color=COLOR_GRAY)
    _add_para(tf, "what was simulated, and how the architecture extends.",
              size=SMALL_SIZE, color=COLOR_GRAY)

    _add_footer(slide, 24, TOTAL_SLIDES)
    return slide


def backup_c_future(prs):
    slide = _blank_slide(prs)
    _add_title(slide, "Backup: Beyond One GPU Hint")
    _add_subtitle(slide, "G-SCAP is the simplest form of a larger idea.")

    tf = _body_full(slide)
    _add_para(tf, "Multi-accelerator PCU interface:", size=BODY_HEADER_SIZE, bold=True)
    _add_para(tf, "  \u2022  Each GPU, NIC, DPU, or accelerator tile writes progress into PCU-visible table")
    _add_para(tf, "")
    _add_para(tf, "Topology-aware wakeup:", size=BODY_HEADER_SIZE, bold=True)
    _add_para(tf, "  \u2022  Associate hints with CPU cores, NUMA node, LLC slices, memory controllers")
    _add_para(tf, "  \u2022  Wake only the necessary subset; preserve deep idle elsewhere")
    _add_para(tf, "")
    _add_para(tf, "Power-domain partitioning:", size=BODY_HEADER_SIZE, bold=True)
    _add_para(tf, "  \u2022  Avoid waking unrelated cores/sockets")
    _add_para(tf, "  \u2022  Wake staggering to reduce current spikes and voltage droop")
    _add_para(tf, "")
    _add_para(tf, "Policy question: per-core, per-socket, per-accelerator, or per-power-domain hints?",
              size=BODY_SIZE, bold=True, color=COLOR_ACCENT)

    _add_footer(slide, 25, TOTAL_SLIDES)
    return slide


# ---------------------------------------------------------------------------
# Main: build the deck
# ---------------------------------------------------------------------------

def main():
    prs = Presentation(str(TEMPLATE))

    # Delete all existing slides
    while len(prs.slides) > 0:
        rId = prs.slides._sldIdLst[0].rId
        prs.part.drop_rel(rId)
        del prs.slides._sldIdLst[0]

    # Build all slides in order
    slide_01_title(prs)
    slide_02_exec_summary(prs)
    slide_03_original_proposal(prs)
    slide_04_evolution(prs)
    slide_05_arch_problem(prs)
    slide_06_pcu_complexity(prs)
    slide_07_future_coupling(prs)
    slide_08_workloads(prs)
    slide_08a_workloads_explored(prs)
    slide_09_methodology(prs)
    slide_10_key_measurement(prs)
    slide_11_mechanism(prs)
    slide_12_design_goal(prs)
    slide_13_gscap_arch(prs)
    slide_14_policy_hierarchy(prs)
    slide_15_simulator_overview(prs)
    slide_16_sim_details(prs)
    slide_17_validation(prs)
    slide_18_pareto(prs)
    slide_19_latency(prs)
    slide_20_limitations(prs)
    slide_21_next_steps(prs)
    backup_a_simpy(prs)
    backup_b_claims(prs)
    backup_c_future(prs)

    prs.save(str(OUTPUT))
    print(f"Saved {len(prs.slides)}-slide deck to {OUTPUT}")


if __name__ == "__main__":
    main()
