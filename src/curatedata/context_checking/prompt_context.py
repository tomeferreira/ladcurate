import os
import json
import json5
import re
import time
import ydata_profiling as yd
import pandas as pd
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage
from jinja2 import Template
from pathlib import Path
from datetime import datetime
from jsonschema import validate, ValidationError
from typeguard import typechecked

from src.curatedata.loggers.loggers import RunLogger
from src.curatedata.profiling.overview import get_ydataprofiling_report_summary
from src.curatedata.utils.helpers import load_config

load_dotenv()
config = load_config()

def _static_llm_call(
            llm_model: str,
            system_prompt: str,
            user_prompt: str,
            temperature: float = 0.1
        ) -> str:
    llm = ChatOpenAI(
        model=llm_model,
        base_url="https://openrouter.ai/api/v1",
        api_key=os.getenv("OPEN_ROUTER_KEY"),
        temperature=temperature,
        extra_body={"reasoning": {"enabled": True}}
    )
    messages = [
        SystemMessage(content=system_prompt),
        HumanMessage(content=user_prompt)
    ]
    response = llm.invoke(messages)
    return response.content

@typechecked
def get_context_patterns(
          llm_model: str,
          dataset_name: str,
          logger: RunLogger,
          temperature = 0.1,
          report: str = None,
          verbose = False
    ) -> dict:

    system_prompt_template_path = config["paths"]["prompts"]["context_system"]
    user_prompt_template_path = config["paths"]["prompts"]["context_user"]
    prompt_dataset_info_path = os.path.join(config["paths"]["prompts"]["dataset_info"], f"{dataset_name}.json")

    user_prompt_template = Path(user_prompt_template_path).read_text(encoding="utf-8")
    system_prompt_template = Path(system_prompt_template_path).read_text(encoding="utf-8")
    dataset_info = json.load(open(prompt_dataset_info_path, encoding="utf-8"))
    user_prompt = Template(user_prompt_template)
    system_prompt = Template(system_prompt_template).render()

    if report is not None:
        user_prompt = user_prompt.render(
            context=dataset_info["Context"],
            features=dataset_info["Features"],
            labels=dataset_info["Labels"],
            report=report
        )
    else:
        user_prompt = user_prompt.render(
            context=dataset_info["Context"],
            features=dataset_info["Features"],
            labels=dataset_info["Labels"],
        )

    pattern_schema_path = config["paths"]["schemas"]["pattern"]
    with open(pattern_schema_path, "r", encoding="utf-8") as f:
        schema = json.load(f)

    valid = False
    while not valid:
        
        try:
            response = _static_llm_call(llm_model, system_prompt, user_prompt, temperature)
        except Exception as e:
            print(f"Error getting response from model {llm_model}: {e}")
            print("Waiting 30s and trying again...")
            time.sleep(30)
            continue

        content = response

        if verbose:
            print("=" * 50)
            print(f"{llm_model} response:")
            print(content)

        json_string_without_think = re.sub(r"<think>.*?</think>","",content, flags=re.DOTALL).strip()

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

    log = {
        "model": llm_model,
        "temp": temperature,
        "top-k": None,
        "system_prompt": system_prompt,
        "user_prompt": user_prompt,
        "response": data_dict
    }

    logger.log_step_json_report(step="patterns", report=log)

    return data_dict

if __name__ == "__main__":
    df = pd.read_csv("datasets/bccoimbra.csv")
    log_dir = config["paths"]["logs"]
    logger = RunLogger(run_id="test_context",base_log_dir=log_dir)
    report = get_ydataprofiling_report_summary(df)
    get_context_patterns("openai/gpt-oss-120b:free","bccoimbra",logger,report=report,verbose=True)
