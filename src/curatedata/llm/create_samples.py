"""
Module for creating samples from datasets using LLMs based on specified patterns and context.
"""
import json5
import re
import time
import pandas as pd
from jinja2 import Template
from pathlib import Path
from datetime import datetime
from typeguard import typechecked

from src.curatedata.loggers.loggers import RunLogger
from src.curatedata.utils.helpers import load_config
from src.curatedata.llm.helpers import static_llm_call, search_pattern_helper

config = load_config()

@typechecked
def create_samples(
        llm_model: str,
        dataset_name: str,
        pattern: dict,
        context: dict,
        report: str,
        columns: list[str],
        num_samples: int,
        logger: RunLogger,
        temperature = 1,
        verbose: bool = False,
        max_retries: int = 5,
        fed_mode: bool = False,
    ) -> pd.DataFrame:
    """
    Prompts the LLM to generate new samples from a dataset based on 
    a specified pattern and context.
    The LLM is expected to return a JSON object containing the generated samples.

    Args:
        llm_model (str): The LLM model to use for generating samples.
        dataset_name (str): The name of the dataset for which samples are being generated.
        pattern (dict): A dictionary containing the features and their corresponding \
                        values to generate according to.
        context (dict): A dictionary containing the context and features of the dataset.
        report (str): A string representing the report or description of the task.
        columns (list[str]): A list of column names for the generated samples.
        num_samples (int): The number of samples to generate.
        logger (RunLogger): An instance of RunLogger for logging the process.
        temperature (float, optional): The temperature setting for the LLM. Defaults to 1.
        verbose (bool, optional): If True, prints detailed information about the process. \
                                  Defaults to False.
        max_retries (int, optional): The maximum number of retries if the LLM response \
                                     is invalid. Defaults to 5.
        fed_mode (bool, optional): If True, logs will be saved in a federated mode. \
                                   Defaults to False.
    Returns:
        pd.DataFrame: A DataFrame containing the generated samples that match the \
                      specified pattern.
    """

    system_prompt_template_path = config["paths"]["prompts"]["create_samples_system"]
    user_prompt_template_path = config["paths"]["prompts"]["create_samples_user"]

    user_prompt_template = Path(user_prompt_template_path).read_text(encoding="utf-8")
    system_prompt_template = Path(system_prompt_template_path).read_text(encoding="utf-8")
    user_prompt = Template(user_prompt_template)
    system_prompt = Template(system_prompt_template).render()

    user_prompt = user_prompt.render(
        context=context["Context"],
        features=context["Features"],
        report=report,
        constraints=pattern["features"],
        all_columns=columns,
        num_samples=num_samples
    )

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
            attempt+=1
            continue

        data_dict = json5.loads(json_text)

        if verbose:
            print(f"{llm_model} parsed response:")
            print(data_dict)

        try:
            new_data = pd.DataFrame(data_dict["data"], columns=data_dict["cols"])
            mask = search_pattern_helper(pattern, new_data)
        except Exception as e:
            print(f"Error parsing response or searching for pattern: {e}")
            print("Waiting 30s and trying again...")
            attempt += 1
            time.sleep(30)
            continue
        if mask.sum() != num_samples:
            if mask.sum() > num_samples:
                print(
                    f"More than {num_samples} valid samples found in response, expected {num_samples}. "
                    f"Using first {num_samples} valid samples."
                )
                new_data = new_data[mask].head(num_samples)
            else:
                print(
                    f"Only {mask.sum()} valid samples found in response, expected {num_samples}. Trying again..."
                )
                attempt += 1
                continue
        valid = True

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
        "pattern": pattern,
        "dataset": dataset_name,
        "id": f"{dataset_name}_pattern_new_samples",
        "type": "initial"
    }

    if not fed_mode:
        logger.log_step_json_report(step="create_samples", report=log)
    else:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        logger.log_step_json_report(
            step="create_samples",
            path=f"create_samples_{timestamp}.json",
            report=log
        )

    return new_data
