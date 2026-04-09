
import json
import time
import json5
import re
import os
import pandas as pd
from pathlib import Path
from jinja2 import Template
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage
from jsonschema import validate, ValidationError
from typeguard import typechecked

from src.curatedata.loggers.loggers import RunLogger
from src.curatedata.utils.load_data import load_dataset
from src.curatedata.profiling.overview import get_ydataprofiling_report_summary
from src.curatedata.utils.helpers import load_config
from src.curatedata.utils.preprocessing import preprocess_data
from src.curatedata.utils.missing_data_generation import multivariate_md_generation
from src.curatedata.llm.helpers import static_llm_call

load_dotenv()

config = load_config()

@typechecked
def get_data_problems(
          llm_model: str,
          dataset_name: str,
          context: dict,
          logger: RunLogger,
          temperature: float = 0.1,
          report: str | None = None,
          verbose: bool = False,
          max_retries: int = 5
    ) -> dict:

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

        try:
            start = time.perf_counter()
            response = static_llm_call(llm_model, system_prompt, user_prompt, temperature)
            latency_ms = (time.perf_counter() - start) * 1000
        except Exception as e:
            print(f"Error getting response from model {llm_model}: {e}")
            print("Waiting 30s and trying again...")
            if attempt >= max_retries:
                raise Exception(f"Failed to get valid response from model {llm_model} after {max_retries} attempts")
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

if __name__ == "__main__":
    dataset = load_dataset("datasets\\bccoimbra.csv")
    x, y = preprocess_data(dataset)
    x,_ = multivariate_md_generation(x, y, method="MCAR", missing_rate=40)
    y = dataset["Classification"]
    df = pd.concat([x, y], axis=1)
    df.columns = dataset.columns
    _, report = get_ydataprofiling_report_summary(df)
    prompt_dataset_info_path = os.path.join(
        config["paths"]["prompts"]["dataset_info"],
        "bccoimbra.json"
    )
    dataset_info = json.load(open(prompt_dataset_info_path, encoding="utf-8"))
    logger = RunLogger(run_id="test_problems")
    get_data_problems(
        llm_model="openai/gpt-oss-120b:free",
        dataset_name="bccoimbra",
        context=dataset_info,
        logger=logger,
        temperature=0.1,
        report=report,
        verbose=True
    )
