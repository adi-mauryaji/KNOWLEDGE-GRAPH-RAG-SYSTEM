import asyncio
from typing import Any, Iterator
import google.generativeai as genai
from utils.config import get_settings
from utils.logger import get_logger


logger = get_logger(__name__)
settings = get_settings()

def _next_chunk(iterator: Iterator[Any]) -> list[Any]:
    """One step of a synchronous iterator, as a list so emptiness means "finished".

    StopIteration cannot cross a thread boundary - asyncio turns one raised inside
    `to_thread` into a RuntimeError - so it is caught here and reported as an empty list
    rather than allowed to escape.
    """
    try:
        return [next(iterator)]
    except StopIteration:
        return []


class GeminiLLM:
    def __init__(self):
        genai.configure(api_key = settings.GEMINI_API_KEY)
        self.model = genai.GenerativeModel(
            model_name = settings.GEMINI_CHAT_MODEL,
            generation_config = genai.types.GenerationConfig(
                temperature = 0.1,
                max_output_tokens = 1500,
            ),
            safety_settings = {
                "HARM_CATEGORY_HARASSMENT": "BLOCK_NONE",
                "HARM_CATEGORY_HATE_SPEECH": "BLOCK_NONE",
            },
        )
        logger.info(f"Bole to bidu Gemini LLM khidmat me hazir hai ! 🕵️‍♂️ :{settings.GEMINI_CHAT_MODEL} ")

    async def complete(self, system: str, user: str, temperature: float = 0.1, max_tokens: int = 1000) -> str:
        combined_propmt = f"{system}\n{user}"

        response = await asyncio.to_thread(self.model.generate_content, combined_propmt)

        if not response.candidates:
            raise RuntimeError("Gemini LLM returned no candidates. Please check the model configuration and input prompts.")

        return response.text.strip()
    
    async def stream(self, system: str, user: str, temperature: float = 0.1,
                     max_tokens: int = 1000):
        """google-generativeai's streaming iterator is SYNCHRONOUS, so each step is pulled
        in a thread rather than iterated inline - a `for` loop over it here would block the
        event loop for the whole generation and stall every other request on the process.

        `chunk.text` raises when a chunk carries no text part (a safety verdict or a
        metadata-only chunk), so it is read defensively: a stream that dies on the last
        bookkeeping chunk would throw away an answer the model had already finished.
        """
        combined_prompt = f"{system}\n{user}"
        stream = await asyncio.to_thread(self.model.generate_content, combined_prompt,
                                         stream=True)
        iterator = iter(stream)
        while True:
            got = await asyncio.to_thread(_next_chunk, iterator)
            if not got:
                return
            try:
                piece = got[0].text
            except (ValueError, IndexError, AttributeError):
                continue
            if piece:
                yield piece
