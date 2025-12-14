from typing import List
from fastapi import HTTPException
from settings import settings
import replicate

class ImageService:
    def __init__(self):
        self.model = settings.model
        
        self._replicate = None
        try:
            self._replicate = replicate.Client(api_token=settings.replicate_api_token)
            if not settings.replicate_api_token:
                raise RuntimeError("REPLICATE_API_TOKEN이 설정되지 않았습니다.")
        except Exception as e:
            raise RuntimeError(f"Replicate 초기화 실패: {e}")
    
    def _build_prompt(self, scene_prompt: str, i: int, art_style: str) -> str:
        base_instruction = (
            "You are an expert illustrator for children's storybooks.\n"
            f"The drawing style is: **{art_style}**.\n"
            "Draw a detailed illustration for a children's storybook based on the following references:\n"
            "1️. The first reference image shows the main character. "
            "Always keep this character's face, body, and outfit identical to it.\n"
        )

        if i >= 2:
            base_instruction += (
                "2. The second reference image is the previous scene. "
                "Maintain visual continuity (lighting, mood, environment). "
                "Vary the composition slightly; do not copy the exact camera angle.\n"
            )

        base_instruction += (
            "Full-bleed image with no borders or white space.\n"
            "Do not include any text, captions, or symbols.\n\n"
            "Avoid speech bubbles, UI elements, or watermarks.\n"
            "Now illustrate the following scene in detail:\n"
            f'"{scene_prompt.strip()}"'
        )

        return base_instruction
    
    async def generate_images(self, prompts: List[str], ref_img_url: str, art_style: str) -> List[str]:
        urls: List[str] = []

        max_attempts = 5

        character_image = "https://owlearn.owlsleep.me" + ref_img_url

        for i, p in enumerate(prompts, 1):
            final_p = self._build_prompt(p, i, art_style)

            attempt = 0
            out = None

            # 1장면: 캐릭터이미지만 / 2장면~: 기준 + 직전결과
            image_inputs = [character_image] if i == 1 else [character_image, urls[i-2]]

            while attempt < max_attempts:
                attempt += 1

                try:
                    out = self._replicate.run(
                        self.model,
                        input={
                            "prompt": final_p,
                            "image_input": image_inputs,
                            "aspect_ratio": "16:9",
                        }
                    )
                    break

                except Exception as e:
                    if attempt >= max_attempts:
                        # 마지막 시도면 즉시 에러 반환
                        raise HTTPException(status_code=502, detail=f"Replicate 호출 실패: {e}")
                
            generated_url = out.url
            
            if not generated_url:
                raise HTTPException(status_code=502, detail="모델이 유효한 이미지 URL을 반환하지 않았습니다.")
            urls.append(generated_url)

        if not urls:
            raise HTTPException(status_code=502, detail="모델이 유효한 이미지 URL을 반환하지 않았습니다.")

        return urls