"""
Module for prompting LLMs to identify problems in datasets based on provided context, features, \
and optionally a data report.
"""
import json
import time
import json5
import re
from pathlib import Path
from jinja2 import Template
from dotenv import load_dotenv
from jsonschema import validate, ValidationError
from typeguard import typechecked

from src.curatedata.loggers.loggers import RunLogger
from src.curatedata.utils.helpers import load_config
from src.curatedata.llm.helpers import static_llm_call

load_dotenv()

config = load_config()

@typechecked
def get_data_problems(
          llm_model: str,
          dataset_name: str,
          context: dict,
          logger: RunLogger,
          temperature: float = 0,
          report: str | None = None,
          verbose: bool = False,
          max_retries: int = 5
    ) -> dict:
    """
    Prompts the LLM to return problems the data may contain, given the context and features.
    The LLM is expected to return a JSON object that adheres 
    to the schema defined in the problem schema file.

    Args:
        llm_model (str): The LLM model to use for generating problems.
        dataset_name (str): The name of the dataset for which problems are being generated.
        context (dict): A dictionary containing the context and features of the dataset.
        logger (RunLogger): An instance of RunLogger for logging the process.
        temperature (float, optional): The temperature setting for the LLM. Defaults to 0.
        report (str | None, optional): An optional report string to include in the prompt. \
                                       Defaults to None.
        verbose (bool, optional): If True, prints detailed information about the process. \
                                  Defaults to False.
        max_retries (int, optional): The maximum number of retries if the LLM response \
                                     is invalid. Defaults to 5.
    Returns:
        dict: A dictionary containing the problems identified by the LLM, adhering to the \
              specified schema.
    """

    system_prompt_template_path = config["paths"]["prompts"]["problems_system"]
    user_prompt_template_path = config["paths"]["prompts"]["problems_user"]

    user_prompt_template = Path(user_prompt_template_path).read_text(encoding="utf-8")
    system_prompt_template = Path(system_prompt_template_path).read_text(encoding="utf-8")
    user_prompt = Template(user_prompt_template)
    system_prompt = Template(system_prompt_template).render()

    if report is not None:
        user_prompt = user_prompt.render(
            context=context["Context"],
            features=context["Features"],
            report=report
        )
    else:
        user_prompt = user_prompt.render(
            context=context["Context"],
            features=context["Features"]
        )

    problem_schema_path = config["paths"]["schemas"]["problem"]
    with open(problem_schema_path, "r", encoding="utf-8") as f:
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
            attempt+=1
            time.sleep(30)
            continue

        if verbose:
            print("=" * 50)
            print(f"{llm_model} response:")
            print(response.content)

        json_string_without_think = re.sub(
            r"<think>.*?</think>",
            "",
            response.content,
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

        logger.log_step_json_report(step="problems", report=log)

    return data_dict
