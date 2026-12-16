"""Prompted-LLM system: Gemini through the Gemini API."""
import os
import time

DEFAULT_MODEL = "gemini-3.8-flash"

# "basic" asks only for the task, matching what the fine-tuned models learn
# from the journalist summaries. "guided" also asks for the qualities the
# evaluation measures (explained jargon, calibrated claims). Running both
# shows how much of Gemini's score comes from being told what is measured.
PROMPTS = {
    "basic": (
        "You are a science journalist. Write a short news summary (about 150-200 words, "
        "one paragraph) of the research below for a general audience.\n\n"
        "Research text:\n{source}"
    ),
    "guided": (
        "You are a science journalist. Write a short news summary (about 150-200 words, "
        "one paragraph) of the research below for a general reader with no background "
        "in the field.\n\n"
        "Rules:\n"
        "- Use plain, everyday words and short sentences.\n"
        "- The first time you use a technical term or acronym, explain it in plain words.\n"
        "- Describe the findings exactly as strongly as the authors do. Keep their hedges "
        "(\"may\", \"suggests\") and do not add hype such as \"breakthrough\" or \"revolutionary\".\n"
        "- Only state facts and numbers that appear in the research text.\n\n"
        "Research text:\n{source}"
    ),
}


class QuotaExhausted(RuntimeError):
    """Raised when the API keeps refusing requests, e.g. the free-tier daily cap."""


class GeminiSummarizer:
    def __init__(self, model: str = DEFAULT_MODEL, prompt: str = "basic", api_key: str = None,
                 requests_per_minute: float = 8, max_retries: int = 5):
        from google import genai

        api_key = api_key or os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
        if not api_key:
            raise RuntimeError("Set GEMINI_API_KEY (see .env.example).")
        self.client = genai.Client(api_key=api_key)
        self.model = model
        self.template = PROMPTS[prompt]
        self.min_interval = 60.0 / requests_per_minute
        self.max_retries = max_retries
        self._last_call = 0.0
        self.last_usage = (0, 0)  # (input, output) tokens of the latest call

    def _wait_for_rate_limit(self):
        delay = self.min_interval - (time.monotonic() - self._last_call)
        if delay > 0:
            time.sleep(delay)
        self._last_call = time.monotonic()

    def summarize(self, source: str) -> str:
        from google.genai import errors

        # Temperature stays at the API default: Google advises against
        # lowering it for Gemini 3 models, which can loop at low temperature.
        for attempt in range(self.max_retries):
            self._wait_for_rate_limit()
            try:
                response = self.client.models.generate_content(
                    model=self.model, contents=self.template.format(source=source))
                usage = response.usage_metadata
                # thinking tokens are billed as output
                self.last_usage = (usage.prompt_token_count or 0,
                                   (usage.candidates_token_count or 0) + (usage.thoughts_token_count or 0))
                return (response.text or "").strip()
            except errors.APIError as e:
                if e.code == 429 or (e.code and e.code >= 500):
                    time.sleep(min(30 * 2 ** attempt, 300))
                    continue
                raise
        raise QuotaExhausted(f"Gemini kept refusing after {self.max_retries} retries (rate limit or daily quota).")
