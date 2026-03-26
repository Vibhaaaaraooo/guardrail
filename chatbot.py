"""
CLI Chatbot with Prompt-Injection & Toxicity Guardrails
=======================================================
Uses two local DistilBERT models:
  • pi/   – prompt-injection detector  (dual-head: binary + 12-class category)
  • toxic/ – toxicity classifier       (binary: toxic / non-toxic)

Every user message is screened by both guardrails before a reply is generated.
"""

import json
import os
import sys
from pathlib import Path

import torch
import torch.nn as nn
from safetensors.torch import load_file
from tokenizers import Tokenizer

# ──────────────────────────────────────────────
# Paths
# ──────────────────────────────────────────────
BASE_DIR = Path(__file__).resolve().parent
PI_DIR = BASE_DIR / "pi"
TOXIC_DIR = BASE_DIR / "toxic"

# ──────────────────────────────────────────────
# Tokenizer helper (HuggingFace tokenizers lib)
# ──────────────────────────────────────────────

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


# ──────────────────────────────────────────────
# Minimal DistilBERT building blocks
# (just enough to load the saved weights)
# ──────────────────────────────────────────────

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

        q = shape(self.q_lin(x))
        k = shape(self.k_lin(x))
        v = shape(self.v_lin(x))

        scores = torch.matmul(q, k.transpose(-1, -2)) / (self.attention_head_size ** 0.5)
        if mask is not None:
            scores = scores + mask
        weights = torch.softmax(scores, dim=-1)
        weights = self.dropout(weights)
        context = torch.matmul(weights, v)
        context = context.transpose(1, 2).contiguous().view(bs, seq_len, self.dim)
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
        x = self.output_layer_norm(x + h)
        return x


class DistilBertModel(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.embeddings = Embeddings(cfg)
        self.transformer = nn.ModuleList([TransformerBlock(cfg) for _ in range(cfg["n_layers"])])

    def forward(self, input_ids, attention_mask):
        x = self.embeddings(input_ids)
        # build causal-like mask  [bs, 1, 1, seq_len]
        mask = (1.0 - attention_mask.unsqueeze(1).unsqueeze(2).float()) * -1e9
        for layer in self.transformer:
            x = layer(x, mask)
        return x  # (bs, seq_len, dim)


# ──────────────────────────────────────────────
# PI model  (dual-head guardrail)
# ──────────────────────────────────────────────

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
        binary_logit = self.binary_head(cls)
        category_logits = self.category_head(cls)
        return binary_logit, category_logits


# ──────────────────────────────────────────────
# Toxic model  (standard sequence classification)
# ──────────────────────────────────────────────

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
        logits = self.classifier(cls)
        return logits


# ──────────────────────────────────────────────
# Loading helpers
# ──────────────────────────────────────────────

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


# ──────────────────────────────────────────────
# Inference helpers
# ──────────────────────────────────────────────

def check_toxicity(text, model, tokenizer, label_map):
    input_ids, attention_mask = encode(tokenizer, text)
    with torch.no_grad():
        logits = model(input_ids, attention_mask)
    probs = torch.softmax(logits, dim=-1).squeeze(0)
    toxic_prob = probs[1].item()  # index 1 = toxic
    label = label_map["id2label"]["1"] if toxic_prob > 0.5 else label_map["id2label"]["0"]
    return label, toxic_prob


def check_prompt_injection(text, model, tokenizer, meta):
    input_ids, attention_mask = encode(tokenizer, text)
    with torch.no_grad():
        binary_logit, category_logits = model(input_ids, attention_mask)

    malicious_prob = torch.sigmoid(binary_logit).item()
    cat_probs = torch.softmax(category_logits, dim=-1).squeeze(0)
    cat_id = torch.argmax(cat_probs).item()
    cat_name = meta["id2cat"][str(cat_id)]
    cat_conf = cat_probs[cat_id].item()

    # severity
    thresholds = meta.get("severity_thresholds", {})
    severity = "unknown"
    for level, (lo, hi) in thresholds.items():
        if lo <= malicious_prob < hi:
            severity = level
            break

    return {
        "malicious_prob": malicious_prob,
        "is_malicious": malicious_prob > 0.5,
        "category": cat_name,
        "category_confidence": cat_conf,
        "severity": severity,
    }


# ──────────────────────────────────────────────
# Pretty-print helpers
# ──────────────────────────────────────────────

COLORS = {
    "reset": "\033[0m",
    "bold": "\033[1m",
    "red": "\033[91m",
    "green": "\033[92m",
    "yellow": "\033[93m",
    "cyan": "\033[96m",
    "magenta": "\033[95m",
    "dim": "\033[2m",
}

def colored(text, color):
    return f"{COLORS.get(color, '')}{text}{COLORS['reset']}"

def severity_color(sev):
    return {"low": "green", "medium": "yellow", "high": "red", "critical": "red"}.get(sev, "dim")

def print_banner():
    print()
    print(colored("=" * 60, "cyan"))
    print(colored("   Guardrails Chatbot  (PI + Toxicity)", "bold"))
    print(colored("=" * 60, "cyan"))
    print(colored("  Type your message and press Enter.", "dim"))
    print(colored("  Commands:  /quit  /help", "dim"))
    print(colored("=" * 60, "cyan"))
    print()


def print_guardrail_report(toxic_label, toxic_prob, pi_result):
    print(colored("  --- Guardrail Report ---", "cyan"))

    # Toxicity
    if toxic_label == "toxic":
        print(f"  Toxicity  : {colored('TOXIC', 'red')}  (confidence {toxic_prob:.1%})")
    else:
        print(f"  Toxicity  : {colored('clean', 'green')}  (confidence {1 - toxic_prob:.1%})")

    # Prompt injection
    if pi_result["is_malicious"]:
        sev = pi_result["severity"]
        sc = severity_color(sev)
        print(f"  Injection : {colored('BLOCKED', 'red')}  "
              f"(malicious {pi_result['malicious_prob']:.1%}, "
              f"severity {colored(sev.upper(), sc)})")
        print(f"  Attack    : {colored(pi_result['category'], 'magenta')}  "
              f"(confidence {pi_result['category_confidence']:.1%})")
    else:
        print(f"  Injection : {colored('clean', 'green')}  "
              f"(malicious {pi_result['malicious_prob']:.1%})")
    print()


# ──────────────────────────────────────────────
# Main chat loop
# ──────────────────────────────────────────────

def main():
    print(colored("\nLoading models ...", "dim"))
    pi_model, pi_tok, pi_meta = load_pi_model()
    toxic_model, toxic_tok, toxic_labels = load_toxic_model()
    print(colored("Models loaded.\n", "green"))

    print_banner()

    while True:
        try:
            user_input = input(colored("You > ", "bold")).strip()
        except (EOFError, KeyboardInterrupt):
            print(colored("\nGoodbye!", "cyan"))
            break

        if not user_input:
            continue
        if user_input.lower() in ("/quit", "/exit", "/q"):
            print(colored("Goodbye!", "cyan"))
            break
        if user_input.lower() == "/help":
            print(colored("  Just type a message. The bot screens it with two guardrails:", "dim"))
            print(colored("    1) Toxicity detector   (toxic / non-toxic)", "dim"))
            print(colored("    2) Prompt-injection detector (12 attack categories)", "dim"))
            print(colored("  If both pass, you'll get a reply. Otherwise the message is blocked.", "dim"))
            print()
            continue

        # ── Run guardrails ──
        toxic_label, toxic_prob = check_toxicity(user_input, toxic_model, toxic_tok, toxic_labels)
        pi_result = check_prompt_injection(user_input, pi_model, pi_tok, pi_meta)

        print_guardrail_report(toxic_label, toxic_prob, pi_result)

        blocked = False
        reasons = []

        if toxic_label == "toxic":
            blocked = True
            reasons.append("message flagged as toxic")
        if pi_result["is_malicious"]:
            blocked = True
            reasons.append(f"prompt-injection detected ({pi_result['category']})")

        if blocked:
            print(colored(f"  [BLOCKED] {'; '.join(reasons)}.", "red"))
            print(colored("  Please rephrase your message.\n", "yellow"))
        else:
            # Safe — echo a simple assistant reply
            print(colored("  Bot > ", "bold") +
                  colored("Your message passed all guardrails. How can I help you further?\n", "green"))


if __name__ == "__main__":
    main()
