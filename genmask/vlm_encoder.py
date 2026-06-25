"""Qwen2.5-VL-7B encoder for GenMask instruction conditioning.

The VLM is kept frozen and extracts final-layer hidden states
from both image and text inputs. These hidden states serve as
the conditional input for the DiT diffusion backbone.
"""

import torch
import torch.nn as nn
from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor
from PIL import Image
from typing import List, Union


class VLMEncoder(nn.Module):
    """Frozen Qwen2.5-VL-7B that extracts last hidden states as conditions.

    The model processes paired (image, text) inputs and returns the
    final-layer hidden states for use as DiT cross-attention context.
    """

    def __init__(self, model_path: str, device_map: str = "auto"):
        super().__init__()

        print(f"Loading Qwen2.5-VL-7B from {model_path}...")
        self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            model_path,
            torch_dtype=torch.bfloat16,
            device_map=device_map,
        )
        self.processor = AutoProcessor.from_pretrained(model_path)

        # Freeze all parameters
        for param in self.model.parameters():
            param.requires_grad = False
        self.model.eval()

        self.hidden_size = self.model.config.text_config.hidden_size  # 3584

        print(f"VLMEncoder ready. hidden_size={self.hidden_size}, "
              f"device={self.model.device}")

    def _format_segmentation_prompt(self, target: str) -> str:
        """Build the official Qwen-VL chat prompt with the paper instruction."""
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image"},
                    {"type": "text", "text": f"Please segment the {target} in the image."},
                ],
            }
        ]
        return self.processor.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=False,
        )

    def _format_text_prompt(self, prompt: str) -> str:
        """Build a Qwen chat prompt for text-only generation conditioning."""
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                ],
            }
        ]
        return self.processor.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=False,
        )

    @staticmethod
    def _mask_padding(hidden_states: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        """Zero padded token states before using them as DiT cross-attention context."""
        return hidden_states * attention_mask.to(device=hidden_states.device, dtype=hidden_states.dtype).unsqueeze(-1)

    @torch.no_grad()
    def encode(
        self,
        images: List[Union[Image.Image, str]],
        targets: List[str],
    ) -> torch.Tensor:
        """Encode images + target descriptions into hidden states.

        Args:
            images: List of PIL Images or image file paths.
            targets: List of target descriptions, e.g. "a red car".

        Returns:
            Tensor of shape (B, seq_len, 3584) containing final-layer
            hidden states from the VLM.
        """
        # Load images if paths are given
        pil_images = []
        for img in images:
            if isinstance(img, str):
                pil_images.append(Image.open(img).convert("RGB"))
            else:
                pil_images.append(img)

        # Paper instruction, formatted through Qwen2.5-VL's official chat template.
        prompts = [self._format_segmentation_prompt(target) for target in targets]

        # Process inputs
        inputs = self.processor(
            text=prompts,
            images=pil_images,
            padding=True,
            return_tensors="pt",
        ).to(self.model.device)

        # Forward through the VLM, extract last_hidden_state
        outputs = self.model.model(**inputs)
        hidden_states = outputs.last_hidden_state  # (B, seq_len, 3584)
        hidden_states = self._mask_padding(hidden_states, inputs["attention_mask"])

        return hidden_states

    @torch.no_grad()
    def encode_text(
        self,
        prompts: List[str],
    ) -> torch.Tensor:
        """Encode text-only prompts (for generation task, no image).

        Args:
            prompts: List of text captions/prompts.

        Returns:
            Tensor of shape (B, seq_len, 3584).
        """
        formatted_prompts = [self._format_text_prompt(prompt) for prompt in prompts]
        inputs = self.processor(
            text=formatted_prompts,
            padding=True,
            return_tensors="pt",
        ).to(self.model.device)

        outputs = self.model.model(**inputs)
        hidden_states = outputs.last_hidden_state
        hidden_states = self._mask_padding(hidden_states, inputs["attention_mask"])
        return hidden_states

    def get_vlm_device(self) -> torch.device:
        """Get the primary device of the VLM model."""
        return self.model.device
