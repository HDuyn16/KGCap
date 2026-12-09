# =========================================================
# KGCap: VisualTokenMapper + MultimodalPromptBuilder
# CLIP feature -> visual tokens
# visual tokens + text prompt -> inputs_embeds
# =========================================================

import torch
import torch.nn as nn


class VisualTokenMapper(nn.Module):
    """
    Map a CLIP image feature to a sequence of visual prefix tokens.

    Input:
        clip_feat: (B, clip_dim)
    Output:
        visual_tokens: (B, num_visual_tokens, llm_dim)
    """

    def __init__(
        self,
        clip_dim: int,
        llm_dim: int,
        num_visual_tokens: int = 4
    ):
        super().__init__()

        self.num_visual_tokens = num_visual_tokens

        self.mapper = nn.Sequential(
            nn.Linear(clip_dim, llm_dim * num_visual_tokens),
            nn.Tanh()
        )

    def forward(self, clip_feat: torch.Tensor) -> torch.Tensor:
        batch_size = clip_feat.size(0)
        x = self.mapper(clip_feat)
        x = x.view(batch_size, self.num_visual_tokens, -1)
        return x


class MultimodalPromptBuilder:
    """
    Concatenate visual prefix tokens and text prompt embeddings.

    Input:
        visual_tokens: (B, N, D)
        prompt_text: list[str] or str

    Output:
        inputs_embeds: (B, N+T, D)
        attention_mask: (B, N+T)
    """

    def __init__(self, tokenizer, llm_embedding):
        self.tokenizer = tokenizer
        self.llm_embedding = llm_embedding

        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

    def build(self, visual_tokens: torch.Tensor, prompt_text):
        if isinstance(prompt_text, str):
            prompt_text = [prompt_text] * visual_tokens.size(0)

        device = visual_tokens.device
        batch_size, num_visual_tokens, hidden_dim = visual_tokens.size()

        if len(prompt_text) != batch_size:
            raise ValueError(
                f"Batch mismatch: got {batch_size} visual examples "
                f"but {len(prompt_text)} prompts."
            )

        tokenized = self.tokenizer(
            prompt_text,
            return_tensors="pt",
            padding=True,
            truncation=True
        ).to(device)

        text_embeds = self.llm_embedding(tokenized.input_ids)

        # Match visual prefix and text embeddings to the LLM embedding dtype.
        visual_tokens = visual_tokens.to(
            device=text_embeds.device,
            dtype=text_embeds.dtype
        )

        inputs_embeds = torch.cat(
            [visual_tokens, text_embeds],
            dim=1
        )

        visual_mask = torch.ones(
            (batch_size, num_visual_tokens),
            device=tokenized.attention_mask.device,
            dtype=tokenized.attention_mask.dtype
        )

        attention_mask = torch.cat(
            [visual_mask, tokenized.attention_mask],
            dim=1
        )

        return inputs_embeds, attention_mask
