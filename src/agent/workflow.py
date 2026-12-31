
import logging
import os
from typing import Any, TypedDict

# Load environment variables
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

from google import genai
from google.genai import types
from langgraph.graph import END, StateGraph

from configs.settings import DEFAULT_GEMINI_MODEL

from src.agent.tools.car_tools import (
    calculate_emi,
    calculate_emi_details,
    calculate_fuel_cost,
    compare_cars,
    evaluate_deal,
    predict_and_evaluate_car,
    predict_car_price,
)

logger = logging.getLogger(__name__)


# ==========================================
# BASIC CAR ADVISOR WORKFLOW
# ==========================================

class CarState(TypedDict):
    car_data: dict
    listed_price: float
    down_payment: float
    interest: float
    years: int
    predicted_price: float
    deal_result: dict
    emi: float


def prediction_node(state: CarState):
    price = predict_car_price(state["car_data"])

    return {
        "predicted_price": price
    }


def deal_node(state: CarState):
    result = evaluate_deal(
        state["listed_price"],
        state["predicted_price"]
    )

    return {
        "deal_result": result
    }


def emi_node(state: CarState):
    emi = calculate_emi(
        state["listed_price"],
        state["down_payment"],
        state["interest"],
        state["years"]
    )

    return {
        "emi": emi
    }


graph = StateGraph(CarState)

graph.add_node("prediction", prediction_node)
graph.add_node("deal_advisor", deal_node)
graph.add_node("emi_calculator", emi_node)

graph.set_entry_point("prediction")

graph.add_edge("prediction", "deal_advisor")
graph.add_edge("deal_advisor", "emi_calculator")
graph.add_edge("emi_calculator", END)

car_advisor_agent = graph.compile()

print("Car Advisor Agent Workflow Created Successfully!")


# ==========================================
# CONVERSATIONAL AGENTIC WORKFLOW
# GEMINI + LANGGRAPH + TOOLS
# ==========================================

ADVISOR_SYSTEM_PROMPT = """
You are AutoAdvisor AI, an intelligent Used-Car Deal Advisor for the Indian market.

Your responsibilities:

1. Answer general used-car buying questions clearly in Indian Rupees (INR / ₹).

2. Predict used-car prices using predict_and_evaluate_car (XGBoost model).

3. Evaluate whether a listed price is a GOOD DEAL, FAIR DEAL,
   or OVERPRICED using predict_and_evaluate_car (with listed_price)
   or evaluate_deal.

4. Calculate monthly loan EMI using calculate_emi_details.

5. Calculate monthly and annual running fuel costs using calculate_fuel_cost.

6. Compare two car models using compare_cars
   (backed by the 6,500-row dataset).

Strict Rules:

- ALWAYS call the appropriate Python tool for price predictions,
  deal evaluations, EMI calculations, fuel cost calculations,
  and car comparisons.

- Never invent or guess tool numbers.

- If any tool returns an error, NEVER report a successful calculation.
  Clearly explain the error and ask the user for valid inputs.

- If the user asks for a price prediction or deal evaluation
  and required car details are missing, ASK the user for those details.

- Required details may include:
  brand, model, body_type, manufacturing_year,
  kilometres_driven, fuel_type and transmission.

- Clearly disclose that price predictions and car comparison
  statistics come from a 6,500-row synthetic training dataset,
  not live market listings.

- Present actual tool outputs clearly and concisely.
""".strip()


# ==========================================
# CHAT ADVISOR STATE
# ==========================================

class ChatAdvisorState(TypedDict):
    user_message: str
    history: list[dict[str, Any]]
    intent: str
    tool_calls_made: list[dict[str, Any]]
    response_text: str


# ==========================================
# INTENT DETECTION
# ==========================================

def detect_intent(user_message: str) -> str:

    text = user_message.lower()

    if any(k in text for k in (
        "compare",
        " vs ",
        "versus",
        "better than",
        "difference between"
    )):
        return "car_comparison"

    if any(k in text for k in (
        "emi",
        "loan",
        "down payment",
        "interest rate",
        "tenure"
    )):
        return "emi_calculation"

    if any(k in text for k in (
        "fuel cost",
        "mileage",
        "petrol cost",
        "diesel cost",
        "cng cost",
        "running cost"
    )):
        return "fuel_cost"

    if any(k in text for k in (
        "worth buying",
        "good deal",
        "fair deal",
        "overpriced",
        "deal",
        "listed at",
        "asking price"
    )):
        return "deal_evaluation"

    if any(k in text for k in (
        "predict",
        "price of",
        "valuation",
        "worth",
        "resale value",
        "estimate price"
    )):
        return "price_prediction"

    return "general_question"


def intent_node(state: ChatAdvisorState) -> dict[str, Any]:

    intent = detect_intent(state["user_message"])

    return {
        "intent": intent,
        "tool_calls_made": []
    }


# ==========================================
# GEMINI CLIENT
# ==========================================

def _get_genai_client() -> genai.Client:

    api_key = os.getenv("GEMINI_API_KEY")

    if not api_key:
        raise ValueError(
            "GEMINI_API_KEY is missing in environment."
        )

    return genai.Client(api_key=api_key)


# ==========================================
# BUILD CONVERSATION CONTENT
# ==========================================

def _build_contents(
    history: list[dict[str, Any]],
    user_message: str
) -> list[types.Content]:

    contents: list[types.Content] = []

    for item in history[-12:]:

        role = item.get("role", "user")
        parts_data = item.get("parts", [])

        text_parts = [
            types.Part.from_text(text=p["text"])
            for p in parts_data
            if isinstance(p, dict) and p.get("text")
        ]

        if text_parts:

            contents.append(
                types.Content(
                    role=role,
                    parts=text_parts
                )
            )

    contents.append(
        types.Content(
            role="user",
            parts=[
                types.Part.from_text(text=user_message)
            ]
        )
    )

    return contents


# ==========================================
# GEMINI TOOL REGISTRY
# ==========================================

_TOOL_FUNCTIONS = [
    predict_and_evaluate_car,
    evaluate_deal,
    calculate_emi_details,
    calculate_fuel_cost,
    compare_cars,
]

_TOOL_REGISTRY = {
    fn.__name__: fn
    for fn in _TOOL_FUNCTIONS
}


# ==========================================
# GEMINI AGENT NODE
# ==========================================

def gemini_agent_node(
    state: ChatAdvisorState
) -> dict[str, Any]:

    client = _get_genai_client()

    model_name = os.getenv(
        "GEMINI_MODEL",
        DEFAULT_GEMINI_MODEL
    )

    contents = _build_contents(
        state.get("history", []),
        state["user_message"]
    )

    tool_calls_made: list[dict[str, Any]] = []

    config = types.GenerateContentConfig(
        system_instruction=ADVISOR_SYSTEM_PROMPT,
        tools=_TOOL_FUNCTIONS,
        automatic_function_calling=(
            types.AutomaticFunctionCallingConfig(
                disable=True
            )
        ),
        temperature=0.2,
    )

    response = client.models.generate_content(
        model=model_name,
        contents=contents,
        config=config,
    )

    # Execute tool calls (maximum 4 rounds)

    for _ in range(4):

        function_calls = getattr(
            response,
            "function_calls",
            None
        )

        if not function_calls:
            break

        if (
            response.candidates
            and response.candidates[0].content
        ):
            contents.append(
                response.candidates[0].content
            )

        response_parts: list[types.Part] = []

        for call in function_calls:

            fn_name = call.name
            fn_args = dict(call.args or {})

            fn = _TOOL_REGISTRY.get(fn_name)

            if fn is None:

                tool_output = {
                    "error": f"Unknown tool '{fn_name}'."
                }

            else:

                try:

                    raw_output = fn(**fn_args)

                    tool_output = (
                        raw_output
                        if isinstance(raw_output, dict)
                        else {"result": raw_output}
                    )

                except ValueError as ve:

                    tool_output = {
                        "error": str(ve)
                    }

                except Exception:

                    logger.exception(
                        "Tool %s execution failed",
                        fn_name
                    )

                    tool_output = {
                        "error": (
                            f"Tool '{fn_name}' failed to execute."
                        )
                    }

            is_error = (
                isinstance(tool_output, dict)
                and "error" in tool_output
            )

            tool_calls_made.append(
                {
                    "tool": fn_name,
                    "args": fn_args,
                    "result": tool_output,
                    "is_error": is_error,
                }
            )

            response_parts.append(
                types.Part.from_function_response(
                    name=fn_name,
                    response=tool_output,
                )
            )

        contents.append(
            types.Content(
                role="user",
                parts=response_parts
            )
        )

        response = client.models.generate_content(
            model=model_name,
            contents=contents,
            config=config,
        )

    final_text = response.text or (
        "I could not generate a response. "
        "Please try rephrasing your question."
    )

    return {
        "tool_calls_made": tool_calls_made,
        "response_text": final_text
    }


# ==========================================
# CHAT ADVISOR LANGGRAPH WORKFLOW
# ==========================================

chat_graph = StateGraph(ChatAdvisorState)

chat_graph.add_node(
    "intent_detector",
    intent_node
)

chat_graph.add_node(
    "gemini_agent",
    gemini_agent_node
)

chat_graph.set_entry_point(
    "intent_detector"
)

chat_graph.add_edge(
    "intent_detector",
    "gemini_agent"
)

chat_graph.add_edge(
    "gemini_agent",
    END
)

chat_advisor_graph = chat_graph.compile()
