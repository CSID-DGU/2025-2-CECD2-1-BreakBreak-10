from typing import List
from pydantic import BaseModel, Field

class ImageRequest(BaseModel):
    prompts: List[str] = Field(min_items=1, description="프롬프트 리스트")
    refImgUrl: str
    artStyle: str

class ImageResponse(BaseModel):
    urls: List[str] = Field(default_factory=list, description="생성된 이미지 URL 목록")

class TextGenerateRequestDto(BaseModel):
    subject: str = Field(..., description="FRIENDSHIP|FAMILY|ADVENTURE|GROWTH 등")
    tone: str = Field(..., description="WARM|MYSTERIOUS|CHEERFUL|TOUCHING 등")
    artStyle: str = Field(..., description="WATERCOLOR|EAST_ASIAN|ILLUSTRATION|HANDDRAWN 등")
    ageGroup: str = Field(..., description="TODDLER_3_5|KIDS_6_8|KIDS_9_11 등")

class TextGenerateResponseDto(BaseModel):
    title: str
    contents: List[str]
    score: int
    reason: str | None = None

class VocabRequestDto(BaseModel):
    words: List[str]  # 영단어 리스트

class WordMeaningDto(BaseModel):
    word: str          # 영단어 (소문자)
    pos: str           # 품사 (noun, verb, adjective, adverb, etc.)
    meaningEn: str    # 쉬운 영어 설명
    meaningKo: str    # 어린이용 한국어 뜻
    example: str       # 예문 (간단한 영어 문장)

class RetellEvalRequest(BaseModel):
    original_scene: str      # 원래 장면 텍스트
    user_description: str    # 아이가 쓴 설명 텍스트

class RetellEvalResponse(BaseModel):
    feedback: str            # 설명 피드백 (아이에게 보여줄 설명)
    credit: int              # 지급할 크레딧 (최대 100)