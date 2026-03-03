import os
import json
import json5
import re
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
def get_context_patterns(
          temperature = 0.1,
          system_prompt_template_path = "src\\curatedata\\resources\\prompts\\context\\system_prompt.txt",
          user_prompt_template_path = "src\\curatedata\\resources\\prompts\\context\\user_prompt.txt",
          prompt_dataset_info_path = "src\\curatedata\\resources\\prompts\\dataset_info\\bccoimbra.json",
          llm_models_path = "src\\curatedata\\resources\\prompts\\llm_list.json",
          logs_path = "src\\curatedata\\logs",
          verbose = False
    ) -> dict:

    user_prompt_template = Path(user_prompt_template_path).read_text(encoding="utf-8")
    system_prompt_template = Path(system_prompt_template_path).read_text(encoding="utf-8")
    dataset_info = json.load(open(prompt_dataset_info_path, encoding="utf-8"))
    user_prompt = Template(user_prompt_template)
    system_prompt = Template(system_prompt_template).render()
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
            response = client.chat.completions.create(
            model=model,
                messages=[
                        {
                            "role": "system",
                            "content": system_prompt
                        },
                        {
                            "role": "user",
                            "content": user_prompt
                        }
                        ],
                temperature=temperature,
                extra_body={"reasoning": {"enabled": True}},
                response_format={ "type": "json_object" }
                )
            try:
                response = response.choices[0].message
            except Exception as e:
                print(f"Error getting response from model {model}: {e}")
                print("Trying again...")
                continue

            content = response.content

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
    get_context_patterns()
