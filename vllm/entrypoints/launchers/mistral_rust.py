# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Mistral chat template bridge for the Rust frontend."""

from __future__ import annotations

import tempfile
from pathlib import Path

from vllm.logger import init_logger

logger = init_logger(__name__)


def _resolve_tekken_file(
    model_path: str,
    revision: str | None,
    token: bool | str | None,
) -> Path:
    model_dir = Path(model_path)
    if model_dir.is_dir():
        tekken = model_dir / "tekken.json"
        if not tekken.is_file():
            raise FileNotFoundError(f"tekken.json not found in {model_path}")
        return tekken

    from huggingface_hub import hf_hub_download

    downloaded = hf_hub_download(
        repo_id=model_path,
        filename="tekken.json",
        revision=revision,
        token=token,
    )
    return Path(downloaded)


class MistralRustChatTemplate:
    """Write the Hugging Face chat template generated from a Mistral tokenizer.

    The Rust frontend has no native Mistral renderer, but its HF renderer can
    use the template mistral_common generates from tekken.json. Keep the file
    in a temporary directory for the lifetime of the frontend process.
    """

    def __init__(
        self,
        model_path: str,
        revision: str | None = None,
        token: bool | str | None = None,
    ) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="vllm-rust-mistral-")
        try:
            tekken = _resolve_tekken_file(model_path, revision, token)
            from mistral_common.integrations.chat_templates.chat_templates import (
                convert_tokenizer_to_chat_template,
            )

            template = convert_tokenizer_to_chat_template(
                tekken,
                use_special_token_variables=False,
                use_generation_blocks=False,
            )
            self.path = Path(self._tmp.name) / "chat_template.jinja"
            self.path.write_text(template)
        except BaseException:
            self._tmp.cleanup()
            raise

    def cleanup(self) -> None:
        self._tmp.cleanup()
