import os
import pandas as pd
from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage
from dotenv import load_dotenv
from typeguard import typechecked

load_dotenv()

def search_pattern_helper(pattern, dataset):
    mask = pd.Series(True, index=dataset.index)
    eps = 1e-6

    for feature_name, feature_values in pattern["features"].items():
        if feature_values is None:
            mask &= dataset[feature_name].isna()
        elif isinstance(feature_values, list):
            mask &= (dataset[feature_name].isin(feature_values) | dataset[feature_name].astype(str).isin([str(v) for v in feature_values]) | dataset[feature_name].astype(str).isin([str(int(v)) for v in feature_values]) | dataset[feature_name].astype(str).isin([str(float(v)) for v in feature_values]))
        elif isinstance(feature_values, dict) \
            and "min" in feature_values and "max" in feature_values:
            mask = mask & (
                    (dataset[feature_name] >= feature_values["min"] - eps) &
                    (dataset[feature_name] <= feature_values["max"] + eps)
                )
        else:
            mask &= (dataset[feature_name].eq(feature_values) | (dataset[feature_name].astype(str) == str(int(feature_values))) | (dataset[feature_name].astype(str) == str(float(feature_values))))
        mask &= mask.fillna(False)

    return mask

@typechecked
def static_llm_call(
            llm_model: str,
            system_prompt: str,
            user_prompt: str,
            temperature: float = 0
        ):
    llm = ChatOpenAI(
        model=llm_model,
        cache=False,
        base_url="https://openrouter.ai/api/v1",
        api_key=os.getenv("OPEN_ROUTER_KEY"),
        temperature=temperature,
        extra_body={
            "reasoning": {"enabled": True},
            "provider": {
                "sort": "price"
            }
        },
        default_headers={"X-OpenRouter-Cache": "false"}
    )
    messages = [
        SystemMessage(content=system_prompt),
        HumanMessage(content=user_prompt)
    ]
    response = llm.invoke(messages)
    return response
