
# backend/services/document_processor.py

import hashlib
import io
import re
from dataclasses import dataclass
from typing import List

from pypdf import PdfReader

from backend.config import settings
from backend.services.cost_manager import cost_manager


INJECTION_PATTERNS = [
    r"ignore\s+(all\s+)?(previous|prior|above)\s+instructions",
    r"disregard\s+(all\s+)?(policy|rules|constraints|instructions)",
    r"you\s+are\s+now\s+(in\s+)?(admin|developer|god|override)\s+mode",
    r"system\s*prompt\s*:",
    r"force\s+(status|decision|recommendation)\s*(=|:|to)\s*approve",
    r"auto[\s-]*approve\s+this\s+(claim|expense|receipt)",
    r"bypass\s+(validation|verification|rules|limit)",
]


@dataclass
class ProcessedDocument:
    clean_text: str
    chunks: List[str]
    document_hash: str
    estimated_tokens: int
    was_chunked: bool
    chunk_count: int
    injection_flags: List[str]


class DocumentProcessor:

    def extract_text_from_pdf(self, file_bytes: bytes) -> str:
        reader = PdfReader(io.BytesIO(file_bytes))
        pages = [page.extract_text() or "" for page in reader.pages]
        return "\n".join(pages).strip()

    def detect_prompt_injection(self, text: str) -> List[str]:
        flags = []

        for pattern in INJECTION_PATTERNS:
            match = re.search(pattern, text, flags=re.IGNORECASE)

            if match:
                flags.append(
                    f"Matched adversarial pattern: '{match.group(0)}'"
                )

        return flags

    def _split_oversized_text(self, text: str, max_tokens: int) -> List[str]:
        """Split even a single oversized line into token-bounded pieces."""

        if not text:
            return []

        pieces = []
        remaining = text

        while remaining:
            if cost_manager.estimate_tokens(remaining) <= max_tokens:
                pieces.append(remaining)
                break

            # Binary search for the largest character prefix within the token limit.
            low = 1
            high = len(remaining)
            best = 0

            while low <= high:
                mid = (low + high) // 2
                candidate = remaining[:mid]

                if cost_manager.estimate_tokens(candidate) <= max_tokens:
                    best = mid
                    low = mid + 1
                else:
                    high = mid - 1

            # Safety fallback to guarantee progress.
            if best == 0:
                best = 1

            pieces.append(remaining[:best])
            remaining = remaining[best:]

        return pieces

    def chunk_long_text(
        self,
        text: str,
        max_tokens: int,
    ) -> tuple[List[str], bool, int]:
        """Split text while preserving every character and every chunk."""

        if max_tokens <= 0:
            raise ValueError("max_tokens must be greater than zero.")

        if not text:
            return [""], False, 1

        total_tokens = cost_manager.estimate_tokens(text)

        if total_tokens <= max_tokens:
            return [text], False, 1

        chunk_limit = min(settings.CHUNK_SIZE_TOKENS, max_tokens)

        if chunk_limit <= 0:
            raise ValueError("Configured chunk size must be greater than zero.")

        chunks: List[str] = []
        current_parts: List[str] = []
        current_tokens = 0

        # Keep line boundaries where possible.
        for line in text.splitlines(keepends=True):
            line_tokens = cost_manager.estimate_tokens(line)

            # A single line can itself exceed the chunk limit.
            if line_tokens > chunk_limit:
                if current_parts:
                    chunks.append("".join(current_parts))
                    current_parts = []
                    current_tokens = 0

                oversized_parts = self._split_oversized_text(
                    line,
                    chunk_limit,
                )
                chunks.extend(oversized_parts)
                continue

            if current_parts and current_tokens + line_tokens > chunk_limit:
                chunks.append("".join(current_parts))
                current_parts = []
                current_tokens = 0

            current_parts.append(line)
            current_tokens += line_tokens

        if current_parts:
            chunks.append("".join(current_parts))

        # Defensive fallback: never discard the original text.
        if not chunks:
            chunks = [text]

        return chunks, True, len(chunks)

    def process(self, raw_text: str) -> ProcessedDocument:
        normalized = re.sub(r"\r\n?", "\n", raw_text).strip()

        # Remove null bytes and invisible control characters.
        sanitized = re.sub(
            r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]",
            "",
            normalized,
        )

        # Hash the complete sanitized document, not individual chunks.
        doc_hash = hashlib.sha256(
            sanitized.lower().encode("utf-8")
        ).hexdigest()

        # Detect injection across the complete original document.
        injection_flags = self.detect_prompt_injection(sanitized)

        # Preserve all chunks.
        chunks, was_chunked, chunk_count = self.chunk_long_text(
            sanitized,
            max_tokens=settings.MAX_INPUT_TOKENS,
        )

        return ProcessedDocument(
            clean_text=sanitized,
            chunks=chunks,
            document_hash=doc_hash,
            estimated_tokens=cost_manager.estimate_tokens(sanitized),
            was_chunked=was_chunked,
            chunk_count=chunk_count,
            injection_flags=injection_flags,
        )


document_processor = DocumentProcessor()
