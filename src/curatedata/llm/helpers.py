"""
Module containing helper functions for interacting with LLMs.
"""
import streamlit as st
import pandas as pd
from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage
from dotenv import load_dotenv
from typeguard import typechecked

load_dotenv()

def _safe_str_variants(v):
    variants = {str(v)}
    try:
        variants.add(str(int(v)))
    except (ValueError, TypeError):
        pass
    try:
        variants.add(str(float(v)))
    except (ValueError, TypeError):
        pass
    return variants

@typechecked
def search_pattern_helper(pattern: dict, dataset: pd.DataFrame) -> pd.Series:
    """
    Finds a pattern in a dataset based on the provided features and their values.

    Args:
        pattern (dict): A dictionary containing the features and their \
                        corresponding values to search for.
        dataset (pd.DataFrame): The dataset in which to search for the pattern.
    Returns:
        pd.Series: A boolean Series indicating which rows in the dataset match \
                   the specified pattern.
    """
    mask = pd.Series(True, index=dataset.index)
    eps = 1e-6

    for feature_name, feature_values in pattern["features"].items():
        if feature_values is None:
            mask &= dataset[feature_name].isna()
        elif isinstance(feature_values, list):
            str_variants = set()
            for v in feature_values:
                str_variants |= _safe_str_variants(v)
            mask &= (
                dataset[feature_name].isin(feature_values)
                | dataset[feature_name].astype(str).isin(str_variants)
            )
        elif isinstance(feature_values, dict) \
            and "min" in feature_values and "max" in feature_values:
            mask = mask & (
                    (dataset[feature_name] >= feature_values["min"] - eps) &
                    (dataset[feature_name] <= feature_values["max"] + eps)
                )
        else:
            str_variants = _safe_str_variants(feature_values)
            mask &= (
                dataset[feature_name].eq(feature_values)
                | dataset[feature_name].astype(str).isin(str_variants)
            )
        mask &= mask.fillna(False)

    return mask

@typechecked
def static_llm_call(
            llm_model: str,
            system_prompt: str,
            user_prompt: str,
            temperature: float = 0
        ):
    """
    Calls the LLM with the provided system and user prompts, returning the response.

    Args:
        llm_model (str): The LLM model to use.
        system_prompt (str): The system prompt to provide to the LLM.
        user_prompt (str): The user prompt to provide to the LLM.
        temperature (float, optional): The temperature setting for the LLM. Defaults to 0.
    Returns:
        The response from the LLM.
    """
    llm = ChatOpenAI(
        model=llm_model,
        cache=False,
        base_url="https://openrouter.ai/api/v1",
        api_key=st.secrets["OPEN_ROUTER_KEY"],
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
