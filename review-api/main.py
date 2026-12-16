from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from openai import OpenAI
from pydantic import BaseModel, Field

load_dotenv()

app = FastAPI()
client = OpenAI()


# 리뷰 등록 요청 구조 (빈 문자열은 허용하지 않음 -> 위반 시 FastAPI가 422 반환)
class ReviewRequest(BaseModel):
    content: str = Field(min_length=1, description="리뷰 텍스트")


# 리뷰 등록 응답 구조
class ReviewResponse(BaseModel):
    id: int
    content: str


# LLM이 이 구조로 응답하도록 강제하는 structured output 모델
class SummaryResponse(BaseModel):
    summary: str = Field(description="전체 리뷰를 종합한 한두 문장 요약")
    pros: list[str] = Field(description="리뷰에서 반복적으로 언급되는 장점 목록 (짧은 문장)")
    cons: list[str] = Field(description="리뷰에서 반복적으로 언급되는 단점 목록 (짧은 문장)")


# 요약 조회 응답 구조 (review_count는 LLM이 아니라 서버가 직접 채움)
class ReviewSummaryResponse(BaseModel):
    review_count: int = Field(description="요약에 사용된 리뷰 개수")
    summary: str
    pros: list[str]
    cons: list[str]


# 인메모리 저장소 {id: {"id": ..., "content": ...}}
reviews: dict[int, dict] = {}
next_id: int = 1


# status_code=201: 리소스 생성 성공 시 반환하는 상태 코드
@app.post("/reviews", status_code=201, response_model=ReviewResponse)
async def create_review(request: ReviewRequest):
    global next_id

    reviews[next_id] = {"id": next_id, "content": request.content}
    new_review = reviews[next_id]
    next_id += 1

    return new_review


@app.get("/reviews/summary", response_model=ReviewSummaryResponse)
async def summarize_reviews():
    # LLM 호출 전에 먼저 검사해서 불필요한 API 비용 방지
    if not reviews:
        raise HTTPException(status_code=400, detail="저장된 리뷰가 없습니다.")

    # 저장된 리뷰 전체를 하나의 텍스트로 합침
    review_text = "\n".join(
        f"[리뷰 {i + 1}] {review['content']}"
        for i, review in enumerate(reviews.values())
    )

    completion = client.chat.completions.parse(
        model="gpt-4o-mini",
        messages=[
            {
                "role": "system",
                "content": (
                    "너는 온라인 쇼핑몰의 상품 리뷰를 분석하는 어시스턴트야.\n"
                    "주어진 리뷰들을 종합하여 다음을 작성해:\n"
                    "- 전체 리뷰를 요약하는 한두 문장\n"
                    "- 반복적으로 언급되는 장점 목록\n"
                    "- 반복적으로 언급되는 단점 목록\n"
                    "모든 내용은 한국어로 작성해."
                ),
            },
            {"role": "user", "content": review_text},
        ],
        response_format=SummaryResponse,
    )

    result = completion.choices[0].message.parsed

    # LLM 결과에 서버가 계산한 review_count를 합쳐서 반환
    return {
        "review_count": len(reviews),
        "summary": result.summary,
        "pros": result.pros,
        "cons": result.cons,
    }