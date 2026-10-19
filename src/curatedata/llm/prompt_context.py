"""
Module for prompting LLMs to identify context patterns in datasets based on provided 
context and features.
"""
import json
import json5
import re
import time
from jinja2 import Template
from pathlib import Path
from jsonschema import validate, ValidationError
from typeguard import typechecked

from src.curatedata.loggers.loggers import RunLogger
from src.curatedata.utils.helpers import load_config
from src.curatedata.llm.helpers import static_llm_call

config = load_config()

def _parse_feature(s):
    pattern = re.compile(
        r"^\s*(?P<name>.+?)\s*->\s*"
        r"(?P<type>[^(]+?)\s*"
        r"\((?P<description>.*?)"
        r"(?:\s*\{(?P<categories>[^}]*)\})?\)\s*$"
    )
    m = pattern.match(s)
    if not m:
        raise ValueError(f"Unrecognised format: {s!r}")
    cats = m.group("categories")
    categories = [c.strip() for c in cats.split(",")] if cats else None
    return {
        "name": m.group("name"),
        "type": m.group("type"),
        "description": m.group("description").strip(),
        "categories": categories,
        "clean_categories": [c.split("-", 1)[0].strip() for c in categories] if categories else None,
    }

@typechecked
def get_context_patterns(
          llm_model: str,
          dataset_name: str,
          context: dict,
          logger: RunLogger,
          temperature = 0,
          verbose: bool = False,
          path: str | None = None,
          max_retries: int = 5
    ) -> dict:
    """
    Prompts the LLM to return context patterns the data may contain, \
    given the context and features.
    The LLM is expected to return a JSON object that adheres to the schema \
    defined in the pattern schema file.

    Args:
        llm_model (str): The LLM model to use for generating context patterns.
        dataset_name (str): The name of the dataset for which context patterns are being generated.
        context (dict): A dictionary containing the context and features of the dataset.
        logger (RunLogger): An instance of RunLogger for logging the process.
        temperature (float, optional): The temperature setting for the LLM. Defaults to 0.
        verbose (bool, optional): If True, prints detailed information about the process. \
                                  Defaults to False.
        path (str | None, optional): An optional path to save the log report. Defaults to None.
        max_retries (int, optional): The maximum number of retries if the LLM response \
                                     is invalid. Defaults to 5.
    Returns:
        dict: A dictionary containing the context patterns identified by the LLM, adhering to the \
              specified schema.
    """

    system_prompt_template_path = config["paths"]["prompts"]["context_system"]
    user_prompt_template_path = config["paths"]["prompts"]["context_user"]

    user_prompt_template = Path(user_prompt_template_path).read_text(encoding="utf-8")
    system_prompt_template = Path(system_prompt_template_path).read_text(encoding="utf-8")
    user_prompt = Template(user_prompt_template)
    system_prompt = Template(system_prompt_template).render()

    user_prompt = user_prompt.render(
        context=context["Context"],
        features=context["Features"]
    )

    pattern_schema_path = config["paths"]["schemas"]["pattern"]
    with open(pattern_schema_path, "r", encoding="utf-8") as f:
        schema = json.load(f)

    valid = False
    attempt = 0
    while not valid:
        if attempt >= max_retries:
                raise Exception(
                    f"Failed to get valid response from model {llm_model} after {max_retries} attempts"
                )

        try:
            start = time.perf_counter()
            response = static_llm_call(llm_model, system_prompt, user_prompt, temperature)
            latency_ms = (time.perf_counter() - start) * 1000
        except Exception as e:
            print(f"Error getting response from model {llm_model}: {e}")
            print("Waiting 30s and trying again...")
            attempt += 1
            time.sleep(30)
            continue

        content = response.content

        if verbose:
            print("=" * 50)
            print(f"{llm_model} response:")
            print(content)

        json_string_without_think = re.sub(
            r"<think>.*?</think>",
            "",
            content,
            flags=re.DOTALL
        ).strip()

        start = json_string_without_think.find("{")
        end = json_string_without_think.rfind("}")

        if start != -1 and end != -1:
            json_text = json_string_without_think[start:end+1]
        else:
            print("No JSON object found in response")
            attempt += 1
            continue

        data_dict = json5.loads(json_text)

        if verbose:
            print(f"{llm_model} parsed response:")
            print(data_dict)

        try:
            validate(instance=data_dict, schema=schema)
            feature_info = context["Features"].split(";")
            parsed_features = {
                feature["name"]: feature for feature in [_parse_feature(feature) for feature in feature_info]
            }
            for pattern in data_dict.get("patterns", []):
                for feature, values in pattern.get("features", {}).items():
                    if feature not in parsed_features:
                        raise ValidationError(
                            f"Feature '{feature}' is not in the provided context features."
                        )
                    if parsed_features[feature]["type"] in ["Categorical", "Binary"]:
                        categories = {str(c).strip() for c in parsed_features[feature]["clean_categories"]}
                        value_list = values if isinstance(values, list) else [values]
                        for value in value_list:
                            if str(value).strip() not in categories:
                                raise ValidationError(
                                    f"Value {value!r} for feature '{feature}' is not in the expected values: {sorted(categories)}"
                                )
                    else:
                        if not isinstance(values, dict) and not isinstance(values, int) and not isinstance(values, float):
                            raise ValidationError(
                                f"Value for feature '{feature}' should be a number or a dictionary, got {type(values).__name__}"
                            )
                        else:
                            if isinstance(values, dict):
                                if "min" not in values.keys() or "max" not in values.keys():
                                    raise ValidationError(
                                        f"Value for feature '{feature}' should be a dictionary with 'min' and 'max' keys, got {list(values.keys())}"
                                    )
            valid = True
        except ValidationError as e:
            print(f"Validation error for model {llm_model}: {e}")
            print("Trying again...")
            attempt += 1
            continue

    usage = response.response_metadata.get("token_usage", {})

    log = {
        "llm_info": {
                "model": llm_model,
                "tokens": {
                        "input": usage.get("prompt_tokens", 0),
                        "output": usage.get("completion_tokens", 0),
                        "total": usage.get("total_tokens", 0)
                    },
                "latency (ms)": latency_ms,
                "params": {
                    "temperature": temperature
                },
                "generation_id": response.id
            },
        "content":{
            "prompts": {
                "system": system_prompt,
                "user": user_prompt
            },
            "response": data_dict
        },
        "dataset": dataset_name,
        "id": f"{dataset_name}_initial_context_patterns",
        "type": "initial"
    }

    logger.log_step_json_report(step="patterns", path=path, report=log)

    return data_dict
