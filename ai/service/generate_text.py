import json
from openai import OpenAI
from models import TextGenerateRequestDto, TextGenerateResponseDto
from settings import settings

_client = OpenAI(api_key=settings.openai_api_key)

MIN_PASS_SCORE = 80
MAX_RETRY = 3

SYSTEM_PROMPT = (
    "You are an English children's story writer. "
    "Always output STRICT JSON with keys: "
    "title (string), contents (array of 4 strings), reason (string). "
    "Each contents[i] is ONE page of the story. "
    "Each page MUST be exactly two sentences in English, age-appropriate, concise, and vivid. "
    "The `reason` field MUST be 2–3 sentences in Korean, explaining clearly "
    "how the given Subject, Tone, Age group (and Art style if provided) were reflected "
    "when creating this story. Mention the option values explicitly. "
    "NO additional keys. NO explanations. NO markdown. JSON only."
)


EVAL_SYSTEM_PROMPT = (
    "You are a strict evaluator for English children's stories.\n"
    "Your job is to score the story ONLY.\n"
    "Always output STRICT JSON with a single key: score (integer 0–100).\n"
    "JSON schema:\n"
    "{\n"
    '  "score": number\n'
    "}\n"
    "Scoring rules (each item 0–25 points):\n"
    "1. Understandability: Are sentence length, vocabulary, and structure appropriate for the child's age?\n"
    "2. Educational value: Does the story convey positive values (e.g., friendship, honesty, cooperation, kindness)?\n"
    "3. Emotional safety: Does the story avoid excessive fear, violence, or anxiety-inducing elements?\n"
    "4. Creativity & imagination: Does the story stimulate curiosity, imagination, and problem-solving?\n"
    "Return ONLY valid JSON. No extra keys, no explanations, no markdown."
)


def _build_user_prompt(req: TextGenerateRequestDto) -> str:
    return (
        f"Subject: {req.subject}\n"
        f"Tone: {req.tone}\n"
        f"Age group: {req.ageGroup}\n"
        f"Page count: 4 (two sentences per page)\n"
        "Requirements:\n"
        "- Each page must contain exactly 2 sentences. Avoid emojis or special symbols.\n"
        "- Keep the protagonist's name, items, and background consistent across all pages.\n"
        "- Avoid advanced or difficult words; use expressions suitable for children.\n"
        "- Return ONLY JSON — no explanations or markdown."
    )

def _build_eval_user_prompt(req: TextGenerateRequestDto,
                            story: TextGenerateResponseDto) -> str:
    story_text = "\n\n".join(
        f"Page {i+1}: {page}"
        for i, page in enumerate(story.contents)
    )
    return (
        "Evaluate the following children's story and return a single integer score (0–100).\n\n"
        f"Subject: {req.subject}\n"
        f"Tone: {req.tone}\n"
        f"Age group: {req.ageGroup}\n\n"
        "Story:\n"
        f"{story_text}\n\n"
        "Scoring criteria (each item 0–25 points):\n"
        "1. Understandability: sentence length, vocabulary level, and structure are appropriate for the child's age.\n"
        "2. Educational value: conveys positive values (friendship, honesty, cooperation, kindness, etc.).\n"
        "3. Emotional safety: no excessive fear, violence, or anxiety-inducing elements.\n"
        "4. Creativity & imagination: stimulates curiosity, imagination, and problem-solving.\n\n"
        "Return JSON ONLY in the exact format:\n"
        '{\"score\": number}\n'
    )

def generate_story(req: TextGenerateRequestDto) -> TextGenerateResponseDto:
    for attempt in range(1, MAX_RETRY + 1):
        # 1) 동화 생성
        story = _generate_raw_story(req)

        # 2) 동화 평가
        score = _evaluate_story(req, story)

        # 3) 통과 여부 판정
        if score >= MIN_PASS_SCORE:
            story.score = score
            return story

    # MAX_RETRY 번 다 실패한 상황
    raise ValueError(
        f"Failed to generate a story that meets the score threshold "
        f"after {MAX_RETRY} attempts. "
    )


def _generate_raw_story(req: TextGenerateRequestDto) -> TextGenerateResponseDto:
    # 사용자 프롬프트 생성
    user_prompt = _build_user_prompt(req)

    # OpenAI API 호출
    res = _client.chat.completions.create(
        model=settings.openai_model_text,
        response_format={"type": "json_object"},
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
    )
    raw_content = res.choices[0].message.content

    # JSON 파싱
    try:
        data = json.loads(raw_content)
    except json.JSONDecodeError as e:
        print("\n[!] JSON 파싱 실패:", e)
        print("응답 원본:", raw_content)
        raise ValueError(f"Invalid JSON from model: {e}")

    # 필드 검증
    if "title" not in data or "contents" not in data:
        print("[!] 필수 키(title, contents) 누락:", data.keys())
        raise ValueError("Missing required keys 'title' or 'contents' in model response.")

    contents = data["contents"]
    if not isinstance(contents, list):
        print("[!] contents 타입:", type(contents))
        raise ValueError("'contents' must be a list.")

    # 최종 반환
    return TextGenerateResponseDto(
        title=str(data.get("title", "")).strip(),
        contents=contents,
        score=0,
        reason=str(data.get("reason", "")).strip()
    )

def _evaluate_story(req: TextGenerateRequestDto,
                    story: TextGenerateResponseDto) -> int:
    user_prompt = _build_eval_user_prompt(req, story)

    res = _client.chat.completions.create(
        model=settings.openai_model_text,
        response_format={"type": "json_object"},
        messages=[
            {"role": "system", "content": EVAL_SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
    )
    raw = res.choices[0].message.content

    try:
        data = json.loads(raw)
    except json.JSONDecodeError as e:
        print("\n[!] 평가 JSON 파싱 실패:", e)
        print("응답 원본:", raw)
        raise ValueError(f"Invalid JSON from eval model: {e}")

    # 최소 필드 체크
    if {"score"} - data.keys():
        print("[!] 평가 필수 키 누락:", data.keys())
        raise ValueError("Missing required keys in evaluation response.")

    return int(data["score"])
