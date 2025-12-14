# retell_service.py
import json
from openai import OpenAI
from settings import settings
from models import RetellEvalRequest, RetellEvalResponse

_client = OpenAI(api_key=settings.openai_api_key)

RETELL_SYSTEM_PROMPT = (
    "You are a strict but kind English teacher evaluating a child's retelling of a story scene.\n"
    "You receive the original scene text and the child's explanation.\n"
    "You must judge how well the child understood and explained the scene.\n\n"
    "Return STRICT JSON with keys:\n"
    "- feedback: string, in Korean, kindly explaining:\n"
    "  * what the original scene was about,\n"
    "  * how well the child explained it,\n"
    "  * what was good and what can be improved.\n"
    "- credit: integer, a score between 0 and 100.\n\n"
    "Scoring rules:\n"
    "  * 90–100: Excellent retelling. Very accurate, detailed, and clearly explained.\n"
    "  * 70–89: Good retelling. Mostly accurate but missing some details or slightly unclear in parts.\n"
    "  * 40–69: Partial understanding. Some correct elements but several missing or incorrect parts.\n"
    "  * 10–39: Weak retelling. Many incorrect details or lacks meaningful explanation.\n"
    "  * 0–9: Very poor or unrelated to the original scene.\n\n"
    "Rules:\n"
    "- Always return valid JSON only. No markdown, no extra text.\n"
    "- feedback must be in natural Korean for a parent and child to read.\n"
)


def evaluate_retell(req: RetellEvalRequest) -> RetellEvalResponse:
    user_prompt = (
        "Original scene:\n"
        f"{req.original_scene}\n\n"
        "Child's explanation:\n"
        f"{req.user_description}\n\n"
        "Evaluate the child's explanation according to the rules and return JSON."
    )

    res = _client.chat.completions.create(
        model=settings.openai_model_text,
        response_format={"type": "json_object"},
        messages=[
            {"role": "system", "content": RETELL_SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
    )

    raw = res.choices[0].message.content

    try:
        data = json.loads(raw)
    except json.JSONDecodeError as e:
        print("[!] Retell JSON parse error:", e)
        print("raw:", raw)
        raise ValueError(f"Invalid JSON from model: {e}")

    feedback = str(data.get("feedback", "")).strip()
    credit = int(data.get("credit", 0))

    return RetellEvalResponse(feedback=feedback, credit=credit)
