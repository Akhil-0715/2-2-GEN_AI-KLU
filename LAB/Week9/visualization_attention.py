
import torch
import numpy as np
import matplotlib.pyplot as plt
from transformers import AutoTokenizer, AutoModel


def extract_attention(model_id: str, sentence: str):
    tokenizer = AutoTokenizer.from_pretrained(model_id)

    model = AutoModel.from_pretrained(
        model_id,
        output_attentions=True,
        attn_implementation="eager"
    )

    model.eval()

    inputs = tokenizer(sentence, return_tensors="pt")

    with torch.no_grad():
        outputs = model(**inputs)

    attentions = outputs.attentions

    raw_tokens = tokenizer.convert_ids_to_tokens(inputs["input_ids"][0])

    clean_tokens = [tok.replace("Ġ", "·") for tok in raw_tokens]

    return attentions, clean_tokens


# Sentence designed to highlight pronoun resolution
sentence = "The animal didn't cross the street because it was too tired."

bert_attn, bert_tokens = extract_attention("bert-base-uncased", sentence)
gpt2_attn, gpt2_tokens = extract_attention("gpt2", sentence)

print(f"BERT layers: {len(bert_attn)}, tensor shape per layer: {tuple(bert_attn[0].shape)}")
print(f"GPT-2 layers: {len(gpt2_attn)}, tensor shape per layer: {tuple(gpt2_attn[0].shape)}")


# ---------------------------------------------------------
# Visualization 1: BERT vs GPT-2 Attention Comparison
# ---------------------------------------------------------

layer_idx = 5
head_idx = 3

bert_matrix = bert_attn[layer_idx][0, head_idx].numpy()
gpt2_matrix = gpt2_attn[layer_idx][0, head_idx].numpy()

fig, axes = plt.subplots(1, 2, figsize=(16, 6.5))

# BERT Heatmap
im1 = axes[0].imshow(
    bert_matrix,
    cmap="Blues",
    vmin=0,
    vmax=1,
    aspect="auto"
)

axes[0].set_xticks(range(len(bert_tokens)))
axes[0].set_yticks(range(len(bert_tokens)))
axes[0].set_xticklabels(bert_tokens, rotation=45, ha="right")
axes[0].set_yticklabels(bert_tokens)

axes[0].set_title(
    f"BERT (Encoder-Only) — Layer {layer_idx+1}, Head {head_idx+1}\nBidirectional (Full Matrix)",
    fontsize=12,
    fontweight="bold"
)

axes[0].set_xlabel("Key Tokens (Attended To)")
axes[0].set_ylabel("Query Tokens (Attending From)")

plt.colorbar(im1, ax=axes[0], label="Attention Weight")


# GPT-2 Heatmap
im2 = axes[1].imshow(
    gpt2_matrix,
    cmap="Oranges",
    vmin=0,
    vmax=1,
    aspect="auto"
)

axes[1].set_xticks(range(len(gpt2_tokens)))
axes[1].set_yticks(range(len(gpt2_tokens)))
axes[1].set_xticklabels(gpt2_tokens, rotation=45, ha="right")
axes[1].set_yticklabels(gpt2_tokens)

axes[1].set_title(
    f"GPT-2 (Decoder-Only) — Layer {layer_idx+1}, Head {head_idx+1}\nCausal Masked (Lower-Triangular Matrix)",
    fontsize=12,
    fontweight="bold"
)

axes[1].set_xlabel("Key Tokens (Attended To)")
axes[1].set_ylabel("Query Tokens (Attending From)")

plt.colorbar(im2, ax=axes[1], label="Attention Weight")

plt.tight_layout()
plt.savefig("bert_vs_gpt2_attention.png", dpi=300)
plt.show()


# ---------------------------------------------------------
# Visualization 2: Multi-Head Attention Grid
# First 4 Heads of Layer 1 in BERT
# ---------------------------------------------------------

fig, axes = plt.subplots(2, 2, figsize=(14, 11))

for h in range(4):

    ax = axes[h // 2, h % 2]

    matrix = bert_attn[0][0, h].numpy()

    im = ax.imshow(
        matrix,
        cmap="YlGnBu",
        aspect="auto"
    )

    ax.set_xticks(range(len(bert_tokens)))
    ax.set_yticks(range(len(bert_tokens)))

    ax.set_xticklabels(bert_tokens, rotation=45, ha="right")
    ax.set_yticklabels(bert_tokens)

    ax.set_title(
        f"BERT Layer 1 — Head {h+1}",
        fontweight="bold"
    )

    plt.colorbar(im, ax=ax, label="Attention Weight")


plt.tight_layout()
plt.savefig("bert_multihead_grid.png", dpi=300)
plt.show()

print("\nVisualizations generated successfully!")
