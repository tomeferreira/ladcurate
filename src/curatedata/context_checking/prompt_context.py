import os
import json
import json5
import re
import time
import ydata_profiling as yd
import pandas as pd
from dotenv import load_dotenv
from openai import OpenAI
from jinja2 import Template
from pathlib import Path
from datetime import datetime
from jsonschema import validate, ValidationError
from typeguard import typechecked

load_dotenv()

client = OpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key=os.getenv("OPEN_ROUTER_KEY"),
)

@typechecked
def _simplify_report(report_descriptor: yd.model.description.BaseDescription) -> dict:
    simplified_report = {
        "variables": report_descriptor.variables,
        "correlations": report_descriptor.correlations
    }
    return simplified_report

@typechecked
def get_context_patterns_single_llm(
          df: pd.DataFrame,
          llm_model: str,
          temperature = 0.1,
          system_prompt_template_path = "src\\curatedata\\resources\\prompts\\context\\system_prompt.txt",
          user_prompt_template_path = "src\\curatedata\\resources\\prompts\\context\\user_prompt.txt",
          prompt_dataset_info_path = "src\\curatedata\\resources\\prompts\\dataset_info\\bccoimbra.json",
          logs_path = "src\\curatedata\\logs",
          with_report = False,
          verbose = False
    ) -> dict:

    user_prompt_template = Path(user_prompt_template_path).read_text(encoding="utf-8")
    system_prompt_template = Path(system_prompt_template_path).read_text(encoding="utf-8")
    dataset_info = json.load(open(prompt_dataset_info_path, encoding="utf-8"))
    user_prompt = Template(user_prompt_template)
    system_prompt = Template(system_prompt_template).render()

    if with_report:

        report = yd.ProfileReport(
            df,
            title="Dataset Profiling Report",
            sensitive=True
        )
        report_descriptor = report.get_description()
        report_send = _simplify_report(report_descriptor)
        final_json_string = str(report_send)

        user_prompt = user_prompt.render(
            context=dataset_info["Context"],
            features=dataset_info["Features"],
            labels=dataset_info["Labels"],
            report=final_json_string
        )
    else:
        user_prompt = user_prompt.render(
            context=dataset_info["Context"],
            features=dataset_info["Features"],
            labels=dataset_info["Labels"],
        )


    with open("src\\curatedata\\resources\\schemas\\pattern.json", "r", encoding="utf-8") as f:
        schema = json.load(f)

    valid = False
    while not valid:
        
        try:
            response = client.responses.create(
                model=llm_model,
                input=[
                        {
                            "role": "system",
                            "content": system_prompt
                        },
                        {
                            "role": "user",
                            "content": [
                                {"type": "input_text", "text": f"{user_prompt}"},
                            ]
                        }
                        ],
                temperature=temperature,
                extra_body={"reasoning": {"enabled": True}},
                # response_format={ "type": "json_object" }
            )
            response = response.output_text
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
            raise ValueError("No JSON object found in response")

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

    log_path_time = datetime.now().strftime("%H_%M_%S_%d_%m_%Y")

    log_dir = Path(logs_path)
    log_file = log_dir / f"{log_path_time}.json"

    log_dir.mkdir(parents=True, exist_ok=True)

    with open(log_file, "a", encoding="utf-8") as f:
        json.dump(log, f, indent=4, ensure_ascii=False)

    return data_dict

@typechecked
def get_context_patterns_multiple_llms(
          df: pd.DataFrame,
          temperature = 0.1,
          system_prompt_template_path = "src\\curatedata\\resources\\prompts\\context\\system_prompt.txt",
          user_prompt_template_path = "src\\curatedata\\resources\\prompts\\context\\user_prompt_report.txt",
          prompt_dataset_info_path = "src\\curatedata\\resources\\prompts\\dataset_info\\bccoimbra.json",
          llm_models_path = "src\\curatedata\\resources\\prompts\\llm_list.json",
          logs_path = "src\\curatedata\\logs",
          with_report = False,
          verbose = False
    ) -> list[dict]:

    user_prompt_template = Path(user_prompt_template_path).read_text(encoding="utf-8")
    system_prompt_template = Path(system_prompt_template_path).read_text(encoding="utf-8")
    dataset_info = json.load(open(prompt_dataset_info_path, encoding="utf-8"))
    user_prompt = Template(user_prompt_template)
    system_prompt = Template(system_prompt_template).render()

    if with_report:

        report = yd.ProfileReport(
            df,
            title="Dataset Profiling Report",
            sensitive=True
        )
        report_descriptor = report.get_description()
        report_send = _simplify_report(report_descriptor)
        final_json_string = str(report_send)

        user_prompt = user_prompt.render(
            context=dataset_info["Context"],
            features=dataset_info["Features"],
            labels=dataset_info["Labels"],
            report=final_json_string
        )
    else:
        user_prompt = user_prompt.render(
            context=dataset_info["Context"],
            features=dataset_info["Features"],
            labels=dataset_info["Labels"],
        )

    with open(llm_models_path, "r", encoding="utf-8") as f:
        models = json.load(f)["models"]

    with open("src\\curatedata\\resources\\schemas\\pattern.json", "r", encoding="utf-8") as f:
        schema = json.load(f)

    data_dict_list = []

    for model in models:
        valid = False
        while not valid:
            
            response = client.responses.create(
                model=model,
                input=[
                        {
                            "role": "system",
                            "content": system_prompt
                        },
                        {
                            "role": "user",
                            "content": [
                                {"type": "input_text", "text": f"{user_prompt}"},
                            ]
                        }
                        ],
                temperature=temperature,
                extra_body={"reasoning": {"enabled": True}},
                # response_format={ "type": "json_object" }
                )
            try:
                response = response.output_text
            except Exception as e:
                print(f"Error getting response from model {model}: {e}")
                print("Trying again...")
                continue

            content = response

            if verbose:
                print("=" * 50)
                print(f"{model} response:")
                print(content)

            json_string_without_think = re.sub(r"<think>.*?</think>","",content, flags=re.DOTALL).strip()

            start = json_string_without_think.find("{")
            end = json_string_without_think.rfind("}")

            if start != -1 and end != -1:
                json_text = json_string_without_think[start:end+1]
            else:
                raise ValueError("No JSON object found in response")

            data_dict = json5.loads(json_text)

            if verbose:
                print(f"{model} parsed response:")
                print(data_dict)

            try:
                validate(instance=data_dict, schema=schema)
                valid = True
            except ValidationError as e:
                print(f"Validation error for model {model}: {e}")
                print("Trying again...")
                continue

        log = {
            "model": model,
            "temp": temperature,
            "top-k": None,
            "system_prompt": system_prompt,
            "user_prompt": user_prompt,
            "response": data_dict
        }

        log_path_time = datetime.now().strftime("%H_%M_%S_%d_%m_%Y")

        log_dir = Path(logs_path)
        log_file = log_dir / f"{log_path_time}.json"

        log_dir.mkdir(parents=True, exist_ok=True)

        with open(log_file, "a", encoding="utf-8") as f:
            json.dump(log, f, indent=4, ensure_ascii=False)

        data_dict_list.append(data_dict)

    return data_dict_list

if __name__ == "__main__":
    df = pd.read_csv("datasets/bccoimbra.csv")
    get_context_patterns_single_llm(df,"openai/gpt-oss-120b:free",verbose=True)
