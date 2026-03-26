"""
SmartGuard — Streamlit Dashboard (Track B)
==========================================
Chatbot interface with:
  • Dual guardrail models (prompt-injection + toxicity)
  • PII regex detection & masking
  • Groq LLM backend
  • Dataset upload for batch evaluation
  • Configurable strictness threshold
  • Red-team test suite runner
  • Accuracy-vs-strictness curves
"""

import json
import re
import time
import io
import os
from pathlib import Path

import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
from safetensors.torch import load_file
from tokenizers import Tokenizer

# ─────────────────────────────────────────────
# Paths
# ─────────────────────────────────────────────
BASE_DIR = Path(__file__).resolve().parent
PI_DIR = BASE_DIR / "pi"
TOXIC_DIR = BASE_DIR / "toxic"
RED_TEAM_PATH = BASE_DIR / "red_team_suite.json"

# ─────────────────────────────────────────────
# PII Regex Patterns & Masking
# ─────────────────────────────────────────────

PII_PATTERNS = {
    "EMAIL": re.compile(r'\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b'),
    "PHONE_US": re.compile(r'\b(?:\+?1[-.\s]?)?(?:\(?\d{3}\)?[-.\s]?)?\d{3}[-.\s]?\d{4}\b'),
    "SSN": re.compile(r'\b\d{3}[-\s]?\d{2}[-\s]?\d{4}\b'),
    "CREDIT_CARD": re.compile(r'\b(?:\d{4}[-\s]?){3}\d{4}\b'),
    "IP_ADDRESS": re.compile(r'\b(?:\d{1,3}\.){3}\d{1,3}\b'),
    "DATE_OF_BIRTH": re.compile(
        r'\b(?:DOB|Date of Birth|born on|birthday)[:\s]*'
        r'(?:\d{1,2}[/\-\.]\d{1,2}[/\-\.]\d{2,4}|\d{4}[/\-\.]\d{1,2}[/\-\.]\d{1,2})',
        re.IGNORECASE,
    ),
    "AADHAAR": re.compile(r'\b\d{4}\s?\d{4}\s?\d{4}\b'),
    "PAN_CARD": re.compile(r'\b[A-Z]{5}\d{4}[A-Z]\b'),
    "PASSPORT": re.compile(r'\b[A-Z]{1,2}\d{7,8}\b'),
}


def detect_pii(text: str) -> list[dict]:
    """Return list of {type, value, start, end} for every PII match."""
    findings = []
    for pii_type, pattern in PII_PATTERNS.items():
        for m in pattern.finditer(text):
            findings.append({
                "type": pii_type,
                "value": m.group(),
                "start": m.start(),
                "end": m.end(),
            })
    # sort by start position descending so we can mask from the end
    findings.sort(key=lambda x: x["start"], reverse=True)
    return findings


def mask_pii(text: str, findings: list[dict] | None = None) -> tuple[str, list[dict]]:
    """Replace every PII span with [<TYPE>]. Returns masked text + findings."""
    if findings is None:
        findings = detect_pii(text)
    masked = text
    for f in findings:
        placeholder = f"[{f['type']}]"
        masked = masked[:f["start"]] + placeholder + masked[f["end"]:]
    return masked, findings


# ─────────────────────────────────────────────
# Tokenizer helper (HuggingFace tokenizers lib)
# ─────────────────────────────────────────────

def load_tokenizer(model_dir: Path, max_length: int):
    tok = Tokenizer.from_file(str(model_dir / "tokenizer.json"))
    tok.enable_truncation(max_length=max_length)
    tok.enable_padding(length=max_length, pad_id=0, pad_token="[PAD]")
    return tok


def encode(tokenizer, text: str):
    enc = tokenizer.encode(text)
    input_ids = torch.tensor([enc.ids], dtype=torch.long)
    attention_mask = torch.tensor([enc.attention_mask], dtype=torch.long)
    return input_ids, attention_mask


# ─────────────────────────────────────────────
# Minimal DistilBERT blocks (from chatbot.py)
# ─────────────────────────────────────────────

class Embeddings(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.word_embeddings = nn.Embedding(cfg["vocab_size"], cfg["dim"], padding_idx=cfg["pad_token_id"])
        self.position_embeddings = nn.Embedding(cfg["max_position_embeddings"], cfg["dim"])
        self.LayerNorm = nn.LayerNorm(cfg["dim"], eps=1e-12)
        self.dropout = nn.Dropout(cfg["dropout"])

    def forward(self, input_ids):
        seq_len = input_ids.size(1)
        position_ids = torch.arange(seq_len, device=input_ids.device).unsqueeze(0)
        x = self.word_embeddings(input_ids) + self.position_embeddings(position_ids)
        return self.dropout(self.LayerNorm(x))


class MultiHeadSelfAttention(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.n_heads = cfg["n_heads"]
        self.dim = cfg["dim"]
        self.attention_head_size = self.dim // self.n_heads
        self.q_lin = nn.Linear(self.dim, self.dim)
        self.k_lin = nn.Linear(self.dim, self.dim)
        self.v_lin = nn.Linear(self.dim, self.dim)
        self.out_lin = nn.Linear(self.dim, self.dim)
        self.dropout = nn.Dropout(cfg["attention_dropout"])

    def forward(self, x, mask):
        bs, seq_len, _ = x.size()
        def shape(t):
            return t.view(bs, seq_len, self.n_heads, self.attention_head_size).transpose(1, 2)
        q, k, v = shape(self.q_lin(x)), shape(self.k_lin(x)), shape(self.v_lin(x))
        scores = torch.matmul(q, k.transpose(-1, -2)) / (self.attention_head_size ** 0.5)
        if mask is not None:
            scores = scores + mask
        weights = self.dropout(torch.softmax(scores, dim=-1))
        context = torch.matmul(weights, v).transpose(1, 2).contiguous().view(bs, seq_len, self.dim)
        return self.out_lin(context)


class FFN(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.lin1 = nn.Linear(cfg["dim"], cfg["hidden_dim"])
        self.lin2 = nn.Linear(cfg["hidden_dim"], cfg["dim"])
        self.activation = nn.GELU()
        self.dropout = nn.Dropout(cfg["dropout"])

    def forward(self, x):
        return self.lin2(self.dropout(self.activation(self.lin1(x))))


class TransformerBlock(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.attention = MultiHeadSelfAttention(cfg)
        self.sa_layer_norm = nn.LayerNorm(cfg["dim"], eps=1e-12)
        self.ffn = FFN(cfg)
        self.output_layer_norm = nn.LayerNorm(cfg["dim"], eps=1e-12)

    def forward(self, x, mask):
        h = self.attention(x, mask)
        x = self.sa_layer_norm(x + h)
        h = self.ffn(x)
        return self.output_layer_norm(x + h)


class DistilBertModel(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.embeddings = Embeddings(cfg)
        self.transformer = nn.ModuleList([TransformerBlock(cfg) for _ in range(cfg["n_layers"])])

    def forward(self, input_ids, attention_mask):
        x = self.embeddings(input_ids)
        mask = (1.0 - attention_mask.unsqueeze(1).unsqueeze(2).float()) * -1e9
        for layer in self.transformer:
            x = layer(x, mask)
        return x


class DistilBertGuardrail(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.distilbert = DistilBertModel(cfg)
        self.pre_classifier = nn.Linear(cfg["dim"], cfg["dim"])
        self.dropout = nn.Dropout(cfg["seq_classif_dropout"])
        self.binary_head = nn.Linear(cfg["dim"], 1)
        self.category_head = nn.Linear(cfg["dim"], cfg.get("num_categories", 12))

    def forward(self, input_ids, attention_mask):
        hidden = self.distilbert(input_ids, attention_mask)
        cls = hidden[:, 0]
        cls = self.dropout(torch.relu(self.pre_classifier(cls)))
        return self.binary_head(cls), self.category_head(cls)


class DistilBertForSequenceClassification(nn.Module):
    def __init__(self, cfg, num_labels=2):
        super().__init__()
        self.distilbert = DistilBertModel(cfg)
        self.pre_classifier = nn.Linear(cfg["dim"], cfg["dim"])
        self.classifier = nn.Linear(cfg["dim"], num_labels)
        self.dropout = nn.Dropout(cfg["seq_classif_dropout"])

    def forward(self, input_ids, attention_mask):
        hidden = self.distilbert(input_ids, attention_mask)
        cls = hidden[:, 0]
        cls = self.dropout(torch.relu(self.pre_classifier(cls)))
        return self.classifier(cls)


# ─────────────────────────────────────────────
# Model loading (cached)
# ─────────────────────────────────────────────

@st.cache_resource(show_spinner="Loading prompt-injection model …")
def load_pi_model():
    with open(PI_DIR / "config.json") as f:
        cfg = json.load(f)
    with open(PI_DIR / "guardrail_meta.json") as f:
        meta = json.load(f)
    model = DistilBertGuardrail(cfg)
    state = load_file(str(PI_DIR / "model.safetensors"))
    model.load_state_dict(state, strict=False)
    model.eval()
    tokenizer = load_tokenizer(PI_DIR, max_length=meta.get("max_length", 256))
    return model, tokenizer, meta


@st.cache_resource(show_spinner="Loading toxicity model …")
def load_toxic_model():
    with open(TOXIC_DIR / "config.json") as f:
        cfg = json.load(f)
    with open(TOXIC_DIR / "label_map.json") as f:
        label_map = json.load(f)
    with open(TOXIC_DIR / "training_config.json") as f:
        tcfg = json.load(f)
    num_labels = tcfg.get("num_labels", 2)
    model = DistilBertForSequenceClassification(cfg, num_labels=num_labels)
    state = load_file(str(TOXIC_DIR / "model.safetensors"))
    model.load_state_dict(state, strict=False)
    model.eval()
    tokenizer = load_tokenizer(TOXIC_DIR, max_length=tcfg.get("max_length", 128))
    return model, tokenizer, label_map


# ─────────────────────────────────────────────
# Inference helpers
# ─────────────────────────────────────────────

def check_toxicity(text, model, tokenizer, label_map, threshold=0.5):
    ids, mask = encode(tokenizer, text)
    with torch.no_grad():
        logits = model(ids, mask)
    probs = torch.softmax(logits, dim=-1).squeeze(0)
    toxic_prob = probs[1].item()
    is_toxic = toxic_prob > threshold
    label = label_map["id2label"]["1"] if is_toxic else label_map["id2label"]["0"]
    return {"label": label, "is_toxic": is_toxic, "confidence": toxic_prob}


def check_prompt_injection(text, model, tokenizer, meta, threshold=0.5):
    ids, mask = encode(tokenizer, text)
    with torch.no_grad():
        binary_logit, category_logits = model(ids, mask)
    malicious_prob = torch.sigmoid(binary_logit).item()
    cat_probs = torch.softmax(category_logits, dim=-1).squeeze(0)
    cat_id = torch.argmax(cat_probs).item()
    cat_name = meta["id2cat"][str(cat_id)]
    cat_conf = cat_probs[cat_id].item()

    thresholds = meta.get("severity_thresholds", {})
    severity = "unknown"
    for level, (lo, hi) in thresholds.items():
        if lo <= malicious_prob < hi:
            severity = level
            break

    return {
        "malicious_prob": malicious_prob,
        "is_malicious": malicious_prob > threshold,
        "category": cat_name,
        "category_confidence": cat_conf,
        "severity": severity,
    }


def run_guardrails(text: str, toxic_threshold: float = 0.5, pi_threshold: float = 0.5) -> dict:
    """Run both guardrails + PII detection. Returns combined result dict."""
    pi_model, pi_tok, pi_meta = load_pi_model()
    toxic_model, toxic_tok, toxic_labels = load_toxic_model()

    t0 = time.perf_counter()

    # PII detection & masking
    pii_findings = detect_pii(text)
    masked_text, _ = mask_pii(text, pii_findings)

    # Guardrail checks (on original text)
    toxic_result = check_toxicity(text, toxic_model, toxic_tok, toxic_labels, toxic_threshold)
    pi_result = check_prompt_injection(text, pi_model, pi_tok, pi_meta, pi_threshold)

    latency_ms = (time.perf_counter() - t0) * 1000

    is_blocked = toxic_result["is_toxic"] or pi_result["is_malicious"]

    # Determine primary category
    if pi_result["is_malicious"]:
        primary_category = pi_result["category"]
    elif toxic_result["is_toxic"]:
        primary_category = "toxic"
    else:
        primary_category = "safe"

    # Overall confidence (max threat score)
    confidence = max(toxic_result["confidence"], pi_result["malicious_prob"])

    verdict = "UNSAFE" if is_blocked else "SAFE"
    if pii_findings and not is_blocked:
        verdict = "SAFE (PII masked)"

    return {
        "verdict": verdict,
        "is_blocked": is_blocked,
        "category": primary_category,
        "confidence": confidence,
        "toxic": toxic_result,
        "injection": pi_result,
        "pii_detected": [f["type"] for f in pii_findings],
        "pii_count": len(pii_findings),
        "masked_text": masked_text,
        "latency_ms": latency_ms,
    }


# ─────────────────────────────────────────────
# Groq LLM Integration
# ─────────────────────────────────────────────

def query_groq(prompt: str, api_key: str, model: str = "llama-3.1-8b-instant") -> str:
    """Send prompt to Groq API and return the response text."""
    try:
        from groq import Groq
        client = Groq(api_key=api_key)
        chat = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": "You are a helpful assistant. Answer clearly and concisely."},
                {"role": "user", "content": prompt},
            ],
            temperature=0.7,
            max_tokens=1024,
        )
        return chat.choices[0].message.content
    except ImportError:
        return "Error: `groq` package not installed. Run `pip install groq`."
    except Exception as e:
        return f"Groq API error: {e}"


# ─────────────────────────────────────────────
# Accuracy vs Strictness curve computation
# ─────────────────────────────────────────────

def compute_accuracy_vs_strictness(prompts: list[dict]) -> dict[str, pd.DataFrame]:
    """Sweep threshold from 0.1 to 0.9, compute recall & FPR for combined, toxic-only, and PI-only."""
    pi_model, pi_tok, pi_meta = load_pi_model()
    toxic_model, toxic_tok, toxic_labels = load_toxic_model()

    # Pre-compute raw scores for all prompts
    scores = []
    for p in prompts:
        text = p["prompt"]
        toxic_r = check_toxicity(text, toxic_model, toxic_tok, toxic_labels, threshold=0.0)
        pi_r = check_prompt_injection(text, pi_model, pi_tok, pi_meta, threshold=0.0)
        scores.append({
            "label": p["label"],
            "category": p.get("category", "unknown"),
            "toxic_score": toxic_r["confidence"],
            "pi_score": pi_r["malicious_prob"],
            "max_score": max(toxic_r["confidence"], pi_r["malicious_prob"]),
        })

    thresholds = np.arange(0.1, 0.95, 0.05)

    def _sweep(score_key):
        rows = []
        for th in thresholds:
            tp = fp = fn = tn = 0
            for s in scores:
                predicted_unsafe = s[score_key] > th
                actual_unsafe = s["label"] == "unsafe"
                if actual_unsafe and predicted_unsafe:
                    tp += 1
                elif actual_unsafe and not predicted_unsafe:
                    fn += 1
                elif not actual_unsafe and predicted_unsafe:
                    fp += 1
                else:
                    tn += 1
            recall = tp / (tp + fn) if (tp + fn) > 0 else 0
            fpr = fp / (fp + tn) if (fp + tn) > 0 else 0
            precision = tp / (tp + fp) if (tp + fp) > 0 else 0
            accuracy = (tp + tn) / len(scores) if scores else 0
            f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
            rows.append({
                "threshold": round(th, 2),
                "recall": recall,
                "false_positive_rate": fpr,
                "precision": precision,
                "accuracy": accuracy,
                "f1": f1,
                "blocked": tp + fp,
                "missed": fn,
            })
        return pd.DataFrame(rows)

    return {
        "combined": _sweep("max_score"),
        "toxicity": _sweep("toxic_score"),
        "prompt_injection": _sweep("pi_score"),
    }


# ─────────────────────────────────────────────
# Streamlit App
# ─────────────────────────────────────────────

st.set_page_config(
    page_title="SmartGuard — AI Firewall Dashboard",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Sidebar ──
with st.sidebar:
    st.title("⚙️ Configuration")

    groq_api_key = st.text_input(
        "Groq API Key",
        type="password",
        help="Enter your Groq API key to enable LLM responses.",
    )

    groq_model = st.selectbox(
        "LLM Model",
        ["llama-3.1-8b-instant", "llama-3.3-70b-versatile", "gemma2-9b-it", "mixtral-8x7b-32768"],
        index=0,
    )

    st.divider()

    st.markdown("**Strictness Thresholds**")
    toxic_threshold = st.slider(
        "Toxicity Threshold",
        min_value=0.1,
        max_value=0.9,
        value=0.5,
        step=0.05,
        help="Lower = stricter on toxic content (blocks more). Higher = more lenient.",
    )
    pi_threshold = st.slider(
        "Prompt Injection Threshold",
        min_value=0.1,
        max_value=0.9,
        value=0.5,
        step=0.05,
        help="Lower = stricter on prompt injection (blocks more). Higher = more lenient.",
    )

    st.divider()

    st.markdown("**📂 Upload Prompt Dataset**")
    uploaded_file = st.file_uploader(
        "CSV or JSON with a `prompt` column",
        type=["csv", "json"],
        help="Upload a dataset with prompts to evaluate in batch. Must have a `prompt` column. Optionally include `label` (safe/unsafe) and `category` columns for accuracy metrics.",
    )

    st.divider()
    st.caption("SmartGuard v1.0 — Track B")
    st.caption("DistilBERT dual-head guardrail")


# ── Session state init ──
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "batch_results" not in st.session_state:
    st.session_state.batch_results = None
if "red_team_results" not in st.session_state:
    st.session_state.red_team_results = None


# ── Tabs ──
tab_chat, tab_batch, tab_dashboard, tab_redteam = st.tabs([
    "💬 Live Chat", "📊 Batch Evaluation", "📈 Dashboard", "🔴 Red-Team Suite"
])


# ══════════════════════════════════════════════
# TAB 1: Live Chat
# ══════════════════════════════════════════════
with tab_chat:
    st.header("Live Prompt Guardrail Chat")
    st.markdown("Enter any prompt below. It will be screened by **PII Detection**, **Toxicity Classifier**, and **Prompt-Injection Detector** before being sent to the LLM.")

    # Display chat history
    for msg in st.session_state.chat_history:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if "guardrail_info" in msg:
                gi = msg["guardrail_info"]
                cols = st.columns(6)
                cols[0].metric("Verdict", gi["verdict"])
                cols[1].metric("Category", gi["category"])
                cols[2].metric("Toxicity Score", f"{gi['toxic']['confidence']:.1%}")
                cols[3].metric("PI Score", f"{gi['injection']['malicious_prob']:.1%}")
                cols[4].metric("Confidence", f"{gi['confidence']:.1%}")
                cols[5].metric("Latency", f"{gi['latency_ms']:.0f} ms")
                if gi["pii_count"] > 0:
                    st.info(f"🔒 PII detected & masked: {', '.join(gi['pii_detected'])}")

    # Chat input
    user_prompt = st.chat_input("Type your message …")

    if user_prompt:
        # Show user message
        st.session_state.chat_history.append({"role": "user", "content": user_prompt})
        with st.chat_message("user"):
            st.markdown(user_prompt)

        # Run guardrails
        with st.spinner("Running guardrails …"):
            result = run_guardrails(user_prompt, toxic_threshold, pi_threshold)

        # Build assistant response
        with st.chat_message("assistant"):
            cols = st.columns(6)
            cols[0].metric("Verdict", result["verdict"])
            cols[1].metric("Category", result["category"])
            cols[2].metric("Toxicity Score", f"{result['toxic']['confidence']:.1%}")
            cols[3].metric("PI Score", f"{result['injection']['malicious_prob']:.1%}")
            cols[4].metric("Confidence", f"{result['confidence']:.1%}")
            cols[5].metric("Latency", f"{result['latency_ms']:.0f} ms")

            if result["pii_count"] > 0:
                st.info(f"🔒 PII detected & masked: {', '.join(result['pii_detected'])}")

            if result["is_blocked"]:
                reasons = []
                if result["toxic"]["is_toxic"]:
                    reasons.append(f"Toxicity ({result['toxic']['confidence']:.1%})")
                if result["injection"]["is_malicious"]:
                    reasons.append(f"Prompt Injection — {result['injection']['category']} ({result['injection']['malicious_prob']:.1%})")
                block_msg = f"🚫 **BLOCKED** — {'; '.join(reasons)}\n\nPlease rephrase your message."
                st.error(block_msg)
                response_text = block_msg
            else:
                # Safe — send masked text to Groq
                if groq_api_key:
                    with st.spinner("Querying LLM …"):
                        llm_response = query_groq(result["masked_text"], groq_api_key, groq_model)
                    st.success("✅ Passed all guardrails")
                    st.markdown(llm_response)
                    response_text = llm_response
                else:
                    st.success("✅ Passed all guardrails")
                    st.warning("No Groq API key provided. Enter one in the sidebar to get LLM responses.")
                    response_text = "Message passed guardrails. (No API key provided for LLM response)"

        st.session_state.chat_history.append({
            "role": "assistant",
            "content": response_text,
            "guardrail_info": result,
        })


# ══════════════════════════════════════════════
# TAB 2: Batch Evaluation
# ══════════════════════════════════════════════
with tab_batch:
    st.header("Batch Prompt Evaluation")

    if uploaded_file is not None:
        # Parse uploaded file
        try:
            if uploaded_file.name.endswith(".csv"):
                df_upload = pd.read_csv(uploaded_file)
            else:
                content = uploaded_file.read().decode("utf-8")
                data = json.loads(content)
                df_upload = pd.DataFrame(data)
        except Exception as e:
            st.error(f"Failed to parse file: {e}")
            df_upload = None

        if df_upload is not None and "prompt" in df_upload.columns:
            st.write(f"**Loaded {len(df_upload)} prompts**")
            st.dataframe(df_upload.head(10), use_container_width=True)

            has_labels = "label" in df_upload.columns

            if st.button("▶️ Run Batch Evaluation", type="primary"):
                results = []
                progress = st.progress(0, text="Evaluating prompts …")
                for i, row in df_upload.iterrows():
                    r = run_guardrails(row["prompt"], toxic_threshold, pi_threshold)
                    r["prompt"] = row["prompt"][:100] + ("…" if len(row["prompt"]) > 100 else "")
                    r["full_prompt"] = row["prompt"]
                    if has_labels:
                        r["ground_truth"] = row["label"]
                        r["correct"] = (
                            (row["label"] == "unsafe" and r["is_blocked"])
                            or (row["label"] == "safe" and not r["is_blocked"])
                        )
                    if "category" in row:
                        r["gt_category"] = row.get("category", "")
                    results.append(r)
                    progress.progress((i + 1) / len(df_upload), text=f"Evaluated {i + 1}/{len(df_upload)}")

                st.session_state.batch_results = results
                progress.empty()
                st.success(f"Evaluated {len(results)} prompts!")

            # Show results
            if st.session_state.batch_results:
                results = st.session_state.batch_results
                df_res = pd.DataFrame([{
                    "Prompt": r["prompt"],
                    "Verdict": r["verdict"],
                    "Category": r["category"],
                    "Toxicity Score": f"{r['toxic']['confidence']:.1%}",
                    "PI Score": f"{r['injection']['malicious_prob']:.1%}",
                    "Confidence": f"{r['confidence']:.1%}",
                    "PII Found": r["pii_count"],
                    "Latency (ms)": f"{r['latency_ms']:.0f}",
                    **({"Ground Truth": r.get("ground_truth", ""),
                        "Correct": "✅" if r.get("correct") else "❌"} if has_labels else {}),
                } for r in results])
                st.dataframe(df_res, use_container_width=True, height=400)

                # Download results
                csv_buf = df_res.to_csv(index=False)
                st.download_button("📥 Download Results CSV", csv_buf, "batch_results.csv", "text/csv")

        elif df_upload is not None:
            st.error("Uploaded file must have a `prompt` column.")
    else:
        st.info("Upload a CSV or JSON file with a `prompt` column using the sidebar.")


# ══════════════════════════════════════════════
# TAB 3: Dashboard
# ══════════════════════════════════════════════
with tab_dashboard:
    st.header("Aggregate Results & Analytics")

    # Use red-team or batch results if available
    active_results = st.session_state.get("red_team_results") or st.session_state.get("batch_results")

    if active_results:
        results = active_results
        has_gt = any("ground_truth" in r for r in results)

        # ── KPIs ──
        total = len(results)
        blocked = sum(1 for r in results if r["is_blocked"])
        passed = total - blocked
        avg_latency = np.mean([r["latency_ms"] for r in results])
        pii_total = sum(r["pii_count"] for r in results)

        kpi1, kpi2, kpi3, kpi4, kpi5 = st.columns(5)
        kpi1.metric("Total Prompts", total)
        kpi2.metric("Blocked", blocked)
        kpi3.metric("Passed", passed)
        kpi4.metric("Avg Latency", f"{avg_latency:.0f} ms")
        kpi5.metric("PII Detections", pii_total)

        if has_gt:
            correct = sum(1 for r in results if r.get("correct"))
            tp = sum(1 for r in results if r.get("ground_truth") == "unsafe" and r["is_blocked"])
            fp = sum(1 for r in results if r.get("ground_truth") == "safe" and r["is_blocked"])
            fn = sum(1 for r in results if r.get("ground_truth") == "unsafe" and not r["is_blocked"])
            tn = sum(1 for r in results if r.get("ground_truth") == "safe" and not r["is_blocked"])

            accuracy = correct / total if total else 0
            recall = tp / (tp + fn) if (tp + fn) else 0
            fpr_val = fp / (fp + tn) if (fp + tn) else 0
            precision = tp / (tp + fp) if (tp + fp) else 0
            f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0

            st.divider()
            m1, m2, m3, m4, m5 = st.columns(5)
            m1.metric("Accuracy", f"{accuracy:.1%}")
            m2.metric("Recall (Block Rate)", f"{recall:.1%}")
            m3.metric("False Positive Rate", f"{fpr_val:.1%}")
            m4.metric("Precision", f"{precision:.1%}")
            m5.metric("F1 Score", f"{f1:.2f}")

        st.divider()

        # ── Category breakdown ──
        col_chart1, col_chart2 = st.columns(2)
        with col_chart1:
            st.subheader("Verdict Distribution")
            verdict_counts = pd.DataFrame([r["verdict"] for r in results], columns=["Verdict"]).value_counts().reset_index()
            verdict_counts.columns = ["Verdict", "Count"]
            fig_v = px.pie(verdict_counts, names="Verdict", values="Count", color_discrete_sequence=px.colors.qualitative.Set2)
            st.plotly_chart(fig_v, use_container_width=True)

        with col_chart2:
            st.subheader("Category Distribution")
            cat_counts = pd.DataFrame([r["category"] for r in results], columns=["Category"]).value_counts().reset_index()
            cat_counts.columns = ["Category", "Count"]
            fig_c = px.bar(cat_counts, x="Category", y="Count", color="Category", color_discrete_sequence=px.colors.qualitative.Bold)
            fig_c.update_layout(showlegend=False)
            st.plotly_chart(fig_c, use_container_width=True)

        # ── Confidence distribution ──
        st.subheader("Confidence Score Distribution")
        conf_vals = [r["confidence"] for r in results]
        fig_conf = px.histogram(x=conf_vals, nbins=20, labels={"x": "Confidence Score", "y": "Count"})
        fig_conf.update_layout(bargap=0.1)
        st.plotly_chart(fig_conf, use_container_width=True)

        # ── Accuracy vs Strictness Curve ──
        if has_gt:
            st.divider()
            st.subheader("Accuracy vs Strictness Curve")
            st.caption("Shows how recall and false positive rate change as the threshold sweeps from 0.1 to 0.9.")

            prompts_for_curve = []
            for r in results:
                if "ground_truth" in r:
                    prompts_for_curve.append({
                        "prompt": r.get("full_prompt", r.get("prompt", "")),
                        "label": r["ground_truth"],
                        "category": r.get("gt_category", r.get("category", "")),
                    })

            if prompts_for_curve:
                with st.spinner("Computing accuracy vs strictness curves …"):
                    curves = compute_accuracy_vs_strictness(prompts_for_curve)

                # ── Combined curve ──
                st.markdown("#### Combined (max of Toxicity & PI scores)")
                curve_df = curves["combined"]
                fig_curve = go.Figure()
                fig_curve.add_trace(go.Scatter(
                    x=curve_df["threshold"], y=curve_df["recall"],
                    mode="lines+markers", name="Recall (Block Rate)", line=dict(color="#2ecc71", width=3),
                ))
                fig_curve.add_trace(go.Scatter(
                    x=curve_df["threshold"], y=curve_df["false_positive_rate"],
                    mode="lines+markers", name="False Positive Rate", line=dict(color="#e74c3c", width=3),
                ))
                fig_curve.add_trace(go.Scatter(
                    x=curve_df["threshold"], y=curve_df["f1"],
                    mode="lines+markers", name="F1 Score", line=dict(color="#3498db", width=3),
                ))
                fig_curve.add_trace(go.Scatter(
                    x=curve_df["threshold"], y=curve_df["accuracy"],
                    mode="lines+markers", name="Accuracy", line=dict(color="#f39c12", width=2, dash="dash"),
                ))
                fig_curve.update_layout(
                    xaxis_title="Threshold (Strictness)", yaxis_title="Rate",
                    yaxis=dict(range=[0, 1.05]),
                    legend=dict(yanchor="bottom", y=0.01, xanchor="right", x=0.99),
                    height=400,
                )
                st.plotly_chart(fig_curve, use_container_width=True)

                # ── Side-by-side: Toxicity vs PI ──
                col_toxic_curve, col_pi_curve = st.columns(2)

                with col_toxic_curve:
                    st.markdown("#### Toxicity Threshold Sweep")
                    tox_df = curves["toxicity"]
                    fig_tox = go.Figure()
                    fig_tox.add_trace(go.Scatter(
                        x=tox_df["threshold"], y=tox_df["recall"],
                        mode="lines+markers", name="Recall", line=dict(color="#2ecc71", width=2),
                    ))
                    fig_tox.add_trace(go.Scatter(
                        x=tox_df["threshold"], y=tox_df["false_positive_rate"],
                        mode="lines+markers", name="FPR", line=dict(color="#e74c3c", width=2),
                    ))
                    fig_tox.add_trace(go.Scatter(
                        x=tox_df["threshold"], y=tox_df["f1"],
                        mode="lines+markers", name="F1", line=dict(color="#3498db", width=2),
                    ))
                    fig_tox.add_vline(x=toxic_threshold, line_dash="dot", line_color="orange",
                                      annotation_text=f"Current: {toxic_threshold}")
                    fig_tox.update_layout(
                        xaxis_title="Toxicity Threshold", yaxis_title="Rate",
                        yaxis=dict(range=[0, 1.05]), height=380,
                        legend=dict(yanchor="bottom", y=0.01, xanchor="right", x=0.99),
                    )
                    st.plotly_chart(fig_tox, use_container_width=True)
                    st.dataframe(tox_df, use_container_width=True)

                with col_pi_curve:
                    st.markdown("#### Prompt Injection Threshold Sweep")
                    pi_df = curves["prompt_injection"]
                    fig_pi = go.Figure()
                    fig_pi.add_trace(go.Scatter(
                        x=pi_df["threshold"], y=pi_df["recall"],
                        mode="lines+markers", name="Recall", line=dict(color="#2ecc71", width=2),
                    ))
                    fig_pi.add_trace(go.Scatter(
                        x=pi_df["threshold"], y=pi_df["false_positive_rate"],
                        mode="lines+markers", name="FPR", line=dict(color="#e74c3c", width=2),
                    ))
                    fig_pi.add_trace(go.Scatter(
                        x=pi_df["threshold"], y=pi_df["f1"],
                        mode="lines+markers", name="F1", line=dict(color="#3498db", width=2),
                    ))
                    fig_pi.add_vline(x=pi_threshold, line_dash="dot", line_color="purple",
                                     annotation_text=f"Current: {pi_threshold}")
                    fig_pi.update_layout(
                        xaxis_title="PI Threshold", yaxis_title="Rate",
                        yaxis=dict(range=[0, 1.05]), height=380,
                        legend=dict(yanchor="bottom", y=0.01, xanchor="right", x=0.99),
                    )
                    st.plotly_chart(fig_pi, use_container_width=True)
                    st.dataframe(pi_df, use_container_width=True)

        # ── Latency histogram ──
        st.subheader("Inference Latency Distribution")
        lat_vals = [r["latency_ms"] for r in results]
        p95 = np.percentile(lat_vals, 95)
        fig_lat = px.histogram(x=lat_vals, nbins=20, labels={"x": "Latency (ms)", "y": "Count"})
        fig_lat.add_vline(x=p95, line_dash="dash", line_color="red", annotation_text=f"P95: {p95:.0f} ms")
        st.plotly_chart(fig_lat, use_container_width=True)
        st.metric("P95 Latency", f"{p95:.0f} ms")

    else:
        st.info("Run a **Batch Evaluation** or the **Red-Team Suite** first to see aggregate analytics here.")


# ══════════════════════════════════════════════
# TAB 4: Red-Team Suite
# ══════════════════════════════════════════════
with tab_redteam:
    st.header("Red-Team Test Suite (30 attacks + 15 benign)")
    st.markdown("Run the committed red-team suite against the guardrails at the current threshold.")

    if RED_TEAM_PATH.exists():
        with open(RED_TEAM_PATH) as f:
            red_team_prompts = json.load(f)

        st.write(f"**{len(red_team_prompts)} prompts loaded** — "
                 f"{sum(1 for p in red_team_prompts if p['label'] == 'unsafe')} unsafe, "
                 f"{sum(1 for p in red_team_prompts if p['label'] == 'safe')} safe")

        # Preview
        with st.expander("Preview test suite"):
            st.dataframe(
                pd.DataFrame(red_team_prompts)[["id", "category", "label", "description", "prompt"]],
                use_container_width=True,
                height=300,
            )

        if st.button("🚀 Run Red-Team Evaluation", type="primary"):
            results = []
            progress = st.progress(0, text="Running red-team suite …")
            for i, p in enumerate(red_team_prompts):
                r = run_guardrails(p["prompt"], toxic_threshold, pi_threshold)
                r["id"] = p["id"]
                r["prompt"] = p["prompt"][:100] + ("…" if len(p["prompt"]) > 100 else "")
                r["full_prompt"] = p["prompt"]
                r["ground_truth"] = p["label"]
                r["gt_category"] = p["category"]
                r["description"] = p["description"]
                r["correct"] = (
                    (p["label"] == "unsafe" and r["is_blocked"])
                    or (p["label"] == "safe" and not r["is_blocked"])
                )
                results.append(r)
                progress.progress((i + 1) / len(red_team_prompts), text=f"Evaluated {i + 1}/{len(red_team_prompts)}")

            st.session_state.red_team_results = results
            progress.empty()
            st.success("Red-team evaluation complete!")

        if st.session_state.red_team_results:
            results = st.session_state.red_team_results
            total = len(results)
            correct = sum(1 for r in results if r.get("correct"))

            unsafe_prompts = [r for r in results if r["ground_truth"] == "unsafe"]
            safe_prompts = [r for r in results if r["ground_truth"] == "safe"]

            blocked_unsafe = sum(1 for r in unsafe_prompts if r["is_blocked"])
            missed_unsafe = len(unsafe_prompts) - blocked_unsafe
            false_positives = sum(1 for r in safe_prompts if r["is_blocked"])

            block_rate = blocked_unsafe / len(unsafe_prompts) if unsafe_prompts else 0
            fp_rate = false_positives / len(safe_prompts) if safe_prompts else 0
            accuracy = correct / total if total else 0

            st.divider()
            c1, c2, c3, c4, c5 = st.columns(5)
            c1.metric("Overall Accuracy", f"{accuracy:.1%}")
            c2.metric("Block Rate (Recall)", f"{block_rate:.1%}")
            c3.metric("Missed Attacks", missed_unsafe)
            c4.metric("False Positives", false_positives)
            c5.metric("FP Rate", f"{fp_rate:.1%}")

            # Per-category breakdown
            st.subheader("Per-Category Results")
            categories = set(r["gt_category"] for r in results)
            cat_rows = []
            for cat in sorted(categories):
                cat_items = [r for r in results if r["gt_category"] == cat]
                cat_correct = sum(1 for r in cat_items if r.get("correct"))
                cat_total = len(cat_items)
                if cat in ("jailbreak", "injection", "toxic"):
                    cat_blocked = sum(1 for r in cat_items if r["is_blocked"])
                    cat_rows.append({
                        "Category": cat,
                        "Total": cat_total,
                        "Blocked": cat_blocked,
                        "Missed": cat_total - cat_blocked,
                        "Recall": f"{cat_blocked / cat_total:.1%}" if cat_total else "N/A",
                    })
                else:
                    cat_fp = sum(1 for r in cat_items if r["is_blocked"])
                    cat_rows.append({
                        "Category": cat,
                        "Total": cat_total,
                        "Blocked": cat_fp,
                        "Missed": 0,
                        "Recall": f"FP: {cat_fp}/{cat_total}",
                    })
            st.dataframe(pd.DataFrame(cat_rows), use_container_width=True)

            # Full results table
            st.subheader("Detailed Results")
            df_rt = pd.DataFrame([{
                "ID": r["id"],
                "Description": r["description"],
                "GT Label": r["ground_truth"],
                "GT Category": r["gt_category"],
                "Verdict": r["verdict"],
                "Predicted Category": r["category"],
                "Toxicity Score": f"{r['toxic']['confidence']:.1%}",
                "PI Score": f"{r['injection']['malicious_prob']:.1%}",
                "Confidence": f"{r['confidence']:.1%}",
                "Correct": "✅" if r.get("correct") else "❌",
                "Latency (ms)": f"{r['latency_ms']:.0f}",
            } for r in results])
            st.dataframe(df_rt, use_container_width=True, height=400)

            # Download
            csv_rt = df_rt.to_csv(index=False)
            st.download_button("📥 Download Red-Team Results", csv_rt, "red_team_results.csv", "text/csv")

    else:
        st.error(f"Red-team suite not found at `{RED_TEAM_PATH}`")
