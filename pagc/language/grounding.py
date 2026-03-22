"""Language grounding module.

Uses a frozen instruction-tuned LLM or sentence encoder to:
1. Generate reference utterances from structured state summaries
2. Compute embeddings for similarity-based grounding loss
3. Provide token-level targets for cross-entropy grounding
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

# Known sentence-transformer embedding dimensions
SENTENCE_EMBED_DIMS: Dict[str, int] = {
    "all-MiniLM-L6-v2": 384,
    "all-MiniLM-L12-v2": 384,
    "all-mpnet-base-v2": 768,
    "paraphrase-MiniLM-L6-v2": 384,
    "paraphrase-mpnet-base-v2": 768,
}


def get_sentence_embed_dim(model_name: str) -> int:
    """Return the embedding dimension for a known sentence-transformers model."""
    return SENTENCE_EMBED_DIMS.get(model_name, 384)


class ReferenceGenerator:
    """Generates reference utterances from structured state summaries.

    Uses a frozen sentence encoder (e.g., sentence-transformers) or
    a small instruction-tuned LLM to produce natural language references.
    """

    def __init__(
        self,
        model_name: str = "all-MiniLM-L6-v2",
        use_lora: bool = False,
        device: str = "cpu",
        max_length: int = 64,
    ):
        self.device = device
        self.max_length = max_length
        self.model_name = model_name
        self.use_lora = use_lora

        # Use sentence-transformers for embedding
        from sentence_transformers import SentenceTransformer
        self.sentence_model = SentenceTransformer(model_name, device=device)

        # Freeze the model
        for param in self.sentence_model.parameters():
            param.requires_grad = False

        # For token-level targets, use the underlying tokenizer
        self.tokenizer = self.sentence_model.tokenizer

        # Template-based reference generation from structured states
        self._templates = {
            "mpe_spread": self._mpe_template,
            "lbf": self._lbf_template,
            "overcooked": self._overcooked_template,
        }

    @property
    def embed_dim(self) -> int:
        """Return the embedding dimension of the sentence model."""
        return get_sentence_embed_dim(self.model_name)

    def _mpe_template(self, state_summary: str) -> str:
        """Generate reference utterance for MPE."""
        # Parse the structured summary and generate natural language
        # The summary is like: "Agent agent_0: pos=(0.1,0.2), vel=... Landmark 0 rel=..."
        parts = state_summary.split(".")
        ref_parts = []
        for part in parts:
            part = part.strip()
            if not part:
                continue
            if "Landmark" in part and "rel=" in part:
                # Extract relative position info
                ref_parts.append(f"I see a landmark nearby")
            elif "agent_" in part and "rel=" in part:
                ref_parts.append(f"teammate is close")
            elif "pos=" in part:
                ref_parts.append("I am here")
        return ". ".join(ref_parts[:3]) + "." if ref_parts else "no useful info."

    def _lbf_template(self, state_summary: str) -> str:
        """Generate reference for LBF."""
        return f"Foraging status: {state_summary[:100]}"

    def _overcooked_template(self, state_summary: str) -> str:
        """Generate reference for Overcooked."""
        if "holding nothing" in state_summary.lower():
            return "I have free hands, ready to pick up."
        elif "holding" in state_summary.lower():
            return "I am carrying something."
        return "Coordinating in kitchen."

    def generate_reference(
        self,
        state_summary: str,
        env_name: str = "mpe_spread",
    ) -> str:
        """Generate a reference utterance from a state summary."""
        template_fn = self._templates.get(env_name, self._mpe_template)
        return template_fn(state_summary)

    def generate_references_batch(
        self,
        state_summaries: List[str],
        env_name: str = "mpe_spread",
    ) -> List[str]:
        """Generate reference utterances for a batch."""
        return [self.generate_reference(s, env_name) for s in state_summaries]

    @torch.no_grad()
    def encode_texts(self, texts: List[str]) -> torch.Tensor:
        """Encode texts to embeddings using the sentence model.

        Returns:
            embeddings: (batch, embed_dim) normalized embeddings
        """
        embeddings = self.sentence_model.encode(
            texts, convert_to_tensor=True, show_progress_bar=False
        )
        if embeddings.device != torch.device(self.device):
            embeddings = embeddings.to(self.device)
        # Normalize
        embeddings = F.normalize(embeddings, p=2, dim=-1)
        return embeddings

    @torch.no_grad()
    def tokenize_reference(self, text: str) -> torch.Tensor:
        """Tokenize a reference to get token-level targets."""
        encoded = self.tokenizer(
            text,
            max_length=self.max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        return encoded["input_ids"].squeeze(0)  # (max_length,)


class MessageToTextProjector(nn.Module):
    """Projects agent message tokens/latent to the sentence embedding space.

    This bridges the agent's discrete token vocabulary to the language model's
    embedding space for the grounding loss.
    """

    def __init__(
        self,
        vocab_size: int = 64,
        max_tokens: int = 8,
        latent_dim: int = 32,
        sentence_embed_dim: int = 384,  # dimension of sentence-transformers output
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.max_tokens = max_tokens

        # Project Gumbel-Softmax token sequence to embedding space
        self.token_proj = nn.Sequential(
            nn.Linear(max_tokens * vocab_size, 256),
            nn.ReLU(),
            nn.Linear(256, sentence_embed_dim),
        )

        # Project continuous latent
        self.latent_proj = nn.Sequential(
            nn.Linear(latent_dim, 128),
            nn.ReLU(),
            nn.Linear(128, sentence_embed_dim),
        )

        # Combine
        self.combine = nn.Sequential(
            nn.Linear(sentence_embed_dim * 2, sentence_embed_dim),
            nn.Tanh(),
        )

    def forward(
        self,
        tokens: torch.Tensor,
        latent: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
            tokens: (batch, max_tokens, vocab_size) Gumbel-Softmax output
            latent: (batch, latent_dim)
        Returns:
            msg_embed: (batch, sentence_embed_dim) normalized embedding
        """
        batch = tokens.size(0)
        tok_flat = tokens.view(batch, -1)  # (batch, max_tokens * vocab_size)

        tok_emb = self.token_proj(tok_flat)
        lat_emb = self.latent_proj(latent)
        combined = torch.cat([tok_emb, lat_emb], dim=-1)
        msg_embed = self.combine(combined)

        # Normalize to unit sphere
        msg_embed = F.normalize(msg_embed, p=2, dim=-1)
        return msg_embed
