from typing import TypedDict
from dotenv import load_dotenv
from pydantic import BaseModel, Field
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import StateGraph, START, END

load_dotenv()

llm_mini = ChatOpenAI(model="gpt-4o-mini")  # 분류용 — 저렴하고 빠른 모델
llm = ChatOpenAI(model="gpt-4o")            # 대응 생성용 — 품질이 중요한 노드에 사용

# 공용 State
class CustomerState(TypedDict):
    message: str    # 고객 입력 메시지
    category: str   # 분류 결과: threat / complaint / other
    response: str   # 최종 대응 메시지

# 구조화된 출력을 위한 분류 결과 스키마
class ClassifyResult(BaseModel):
    category: str = Field(description=(
        "고객 메시지 분류 결과. "
        "'threat': 생명, 신체, 재산에 대한 위협이나 협박이 담긴 경우. "
        "'complaint': 서비스/제품에 대한 불만이나 문제 제기. "
        "'other': 그 외 인사, 잡담 등 처리 대상이 아닌 경우."
    ))

# with_structured_output으로 분류 결과가 항상 정해진 형식으로만 나오도록 강제
structured_model = llm_mini.with_structured_output(ClassifyResult)

def classify(state: CustomerState):
    result = structured_model.invoke([
        SystemMessage(content="고객 메시지를 분류하는 역할을 수행해."),
        HumanMessage(content=state["message"]),
    ])
    # result는 ClassifyResult 객체 — result.category로 접근
    return {"category": result.category}

def handle_threat(state: CustomerState):
    # LLM 없이 고정 문자열 반환
    return {"response": "112에 신고하였습니다. 추가적인 위협 행위는 법적 조치의 대상이 될 수 있습니다."}

def handle_complaint(state: CustomerState):
    # 상위 모델(gpt-4o)로 공감하며 응대하는 메시지 생성
    result = llm.invoke([
        SystemMessage(content="너는 친절한 고객 응대 담당자야. 고객 민원에 공감하며 적절한 응대 메시지를 작성해."),
        HumanMessage(content=state["message"]),
    ])
    return {"response": result.content}

def handle_other(state: CustomerState):
    # LLM 없이 고정 문자열 반환
    return {"response": "부적절한 문의로 판단되어 접수가 어렵습니다. 문의 내용을 다시 확인해주세요."}

def output(state: CustomerState):
    print(f"[분류: {state['category']}]")
    print(f"대응: {state['response']}")
    # 노드 함수는 업데이트 없어도 반드시 dict를 반환해야 함
    return {}

def route_by_category(state: CustomerState) -> str:
    # category 값을 그대로 반환
    return state["category"]

# 그래프 조립
graph = StateGraph(CustomerState)

graph.add_node("classify", classify)
graph.add_node("handle_threat", handle_threat)
graph.add_node("handle_complaint", handle_complaint)
graph.add_node("handle_other", handle_other)
graph.add_node("output", output)

graph.add_edge(START, "classify")
graph.add_conditional_edges("classify", route_by_category, {
    "threat": "handle_threat",
    "complaint": "handle_complaint",
    "other": "handle_other",
})
graph.add_edge("handle_threat", "output")
graph.add_edge("handle_complaint", "output")
graph.add_edge("handle_other", "output")
graph.add_edge("output", END)

app = graph.compile()

with open("customer_agent_graph.png", "wb") as f:
    f.write(app.get_graph().draw_mermaid_png())

# 민원 케이스
result = app.invoke({"message": "에어컨이 고장났는데 3일째 AS 연락이 없어요. 너무 불편합니다."})

# 협박 케이스
# result = app.invoke({"message": "담당자 집 알아냈으니까 바로 찾아간다, 절대 가만 안 둘 거야."})

# 기타 케이스
# result = app.invoke({"message": "안녕하세요, 오늘 날씨가 참 좋네요."})