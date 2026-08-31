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

        new_data = pd.DataFrame(data_dict["data"], columns=data_dict["cols"])
        mask = search_pattern_helper(pattern, new_data)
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
