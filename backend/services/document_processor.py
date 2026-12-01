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
                flags.append(f"Matched adversarial pattern: '{match.group(0)}'")
        return flags

    def chunk_long_text(self, text: str, max_tokens: int) -> tuple[str, bool, int]:
        total_tokens = cost_manager.estimate_tokens(text)
        if total_tokens <= max_tokens:
            return text, False, 1

        # Token-aware line/paragraph chunking with head + tail preservation
        lines = [line.strip() for line in text.splitlines() if line.strip()]
        chunks: List[str] = []
        current_chunk: List[str] = []
        current_tokens = 0

        for line in lines:
            line_toks = cost_manager.estimate_tokens(line)
            if current_tokens + line_toks > settings.CHUNK_SIZE_TOKENS and current_chunk:
                chunks.append("\n".join(current_chunk))
                current_chunk = [line]
                current_tokens = line_toks
            else:
                current_chunk.append(line)
                current_tokens += line_toks

        if current_chunk:
            chunks.append("\n".join(current_chunk))

        # Keep first chunk (header/vendor/date) + condensed middle + final chunk (totals/taxes)
        if len(chunks) <= 2:
            condensed = "\n\n--- [CHUNK BOUNDARY] ---\n\n".join(chunks)
        else:
            condensed = (
                f"[CHUNK 1/{len(chunks)} - HEADER & LINE ITEMS]\n{chunks[0]}\n\n"
                f"[... {len(chunks) - 2} INTERMEDIATE CHUNKS CONDENSED FOR CONTEXT BUDGET ...]\n\n"
                f"[CHUNK {len(chunks)}/{len(chunks)} - SUMMARY & TOTALS]\n{chunks[-1]}"
            )

        return condensed, True, len(chunks)

    def process(self, raw_text: str) -> ProcessedDocument:
        normalized = re.sub(r"\r\n?", "\n", raw_text).strip()
        # Strip null bytes or invisible control chars used to hide prompt injections
        sanitized = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", "", normalized)

        doc_hash = hashlib.sha256(sanitized.lower().encode("utf-8")).hexdigest()
        injection_flags = self.detect_prompt_injection(sanitized)
        bounded_text, was_chunked, chunk_count = self.chunk_long_text(
            sanitized, max_tokens=settings.MAX_INPUT_TOKENS
        )
        est_tokens = cost_manager.estimate_tokens(bounded_text)

        return ProcessedDocument(
            clean_text=bounded_text,
            document_hash=doc_hash,
            estimated_tokens=est_tokens,
            was_chunked=was_chunked,
            chunk_count=chunk_count,
            injection_flags=injection_flags,
        )


document_processor = DocumentProcessor()