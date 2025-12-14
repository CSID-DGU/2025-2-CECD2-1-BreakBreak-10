import json
from typing import List
from openai import OpenAI
from settings import settings
from models import VocabRequestDto, WordMeaningDto

_client = OpenAI(api_key=settings.openai_api_key)

VOCAB_SYSTEM_PROMPT = (
    "You are an English–Korean dictionary specialized for children's stories.\n"
    "Given a list of English words, you MUST return STRICT JSON.\n"
    "JSON format: an array of objects like:\n"
    '[{"word": "shiny", "pos": "adjective", '
    '"meaning_en": "bright because it reflects light", '
    '"meaning_ko": "빛을 반사해서 반짝이는, 윤이 나는", '
    '"example": "Liam picked up a shiny stone from the riverbank."}, ...]\n'
    "- `word`: the original English word (lowercase).\n"
    "- `pos`: part of speech, one of: noun, verb, adjective, adverb, pronoun, preposition, conjunction, interjection.\n"
    "- `meaning_en`: very short and simple English explanation for children.\n"
    "- `meaning_ko`: short Korean meaning, easy enough for elementary school kids.\n"
    "- `example`: one short, simple English sentence that naturally uses the word.\n"
    "- Do NOT include any word that was not in the input list.\n"
    "- Do NOT explain anything, do NOT add comments or markdown. JSON ONLY."
)

def _build_vocab_user_prompt(words: List[str]) -> str:
    lines = "\n".join(words)
    return (
        "Here is the list of English words extracted from a children's story.\n"
        "For each word, return its part of speech, a simple English meaning, a simple Korean meaning, "
        "and one example sentence, in STRICT JSON as specified.\n\n"
        "Words:\n"
        f"{lines}"
    )

def _normalize_words(words: List[str]) -> List[str]:
    normed = []
    seen = set()
    for w in words:
        w_clean = w.strip().lower()
        if not w_clean:
            continue
        if w_clean in seen:
            continue
        seen.add(w_clean)
        normed.append(w_clean)
    return normed


def generate_vocab_meanings(req: VocabRequestDto) -> List[WordMeaningDto]:
    # 1) 동화 텍스트에서 단어 추출 + 전처리
    words = _normalize_words(req.words)

    if not words:
        # 입력 단어가 없으면 굳이 모델 호출 안 함
        return []

    # 2) 프롬프트 구성
    user_prompt = _build_vocab_user_prompt(words)

    # 3) OpenAI 호출
    res = _client.chat.completions.create(
        model=settings.openai_model_text,
        messages=[
            {"role": "system", "content": VOCAB_SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
    )

    raw = res.choices[0].message.content or ""

    try:
        data = json.loads(raw)
    except json.JSONDecodeError as e:
        print("\n[!] Vocab JSON 파싱 실패:", e)
        print("응답 원본:", raw)
        raise ValueError(f"Invalid JSON from vocab model: {e}")

    if not isinstance(data, list):
        print("[!] Vocab 응답이 리스트가 아님:", type(data))
        raise ValueError("Vocab response must be a JSON array.")

    result: List[WordMeaningDto] = []
    valid_words = set(words)
    for item in data:
        if not isinstance(item, dict):
            continue

        word = str(item.get("word", "")).strip().lower()
        meaning_en = str(item.get("meaning_en", "")).strip()
        meaning_ko = str(item.get("meaning_ko", "")).strip()

        # 필수 필드 없는 건 버림
        if not word or not meaning_en or not meaning_ko:
            continue

        # 프롬프트에서 이미 막았지만, 한 번 더 방어
        if word not in valid_words:
            continue

        result.append(
            WordMeaningDto(
                word=word,
                pos=str(item.get("pos", "")).strip(),
                meaningEn=meaning_en,
                meaningKo=meaning_ko,
                example=str(item.get("example", "")).strip(),
            )
        )

    return result
