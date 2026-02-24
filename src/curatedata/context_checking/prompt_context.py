import os
from dotenv import load_dotenv
from openai import OpenAI
import json
import json5
from jinja2 import Template
from pathlib import Path
from datetime import datetime
import re

load_dotenv()

client = OpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key=os.getenv("OPEN_ROUTER_KEY"),
)

def get_context_patterns(
          temperature = 0.1,
          prompt_template_path = "src\\curatedata\\resources\\prompts\\current_prompt.txt",
          prompt_dataset_info_path = "src\\curatedata\\resources\\prompts\\dataset_info\\bccoimbra.json",
          llm_models_path = "src\\curatedata\\resources\\prompts\\llm_list.json",
          logs_path = "src\\curatedata\\logs"
    ) -> dict:

    prompt_template = Path(prompt_template_path).read_text(encoding="utf-8")
    dataset_info = json.load(open(prompt_dataset_info_path, encoding="utf-8"))
    prompt = Template(prompt_template)
    prompt = prompt.render(
        context=dataset_info["Context"],
        features=dataset_info["Features"],
        labels=dataset_info["Labels"],
    )

    with open(llm_models_path, "r", encoding="utf-8") as f:
        models = json.load(f)["models"]

    for model in models:
        response = client.chat.completions.create(
          model=model,
            messages=[
                    {
                        "role": "user",
                        "content": prompt
                    }
                    ],
            temperature=temperature,
            # extra_body={"reasoning": {"enabled": True}},
            response_format={ "type": "json_object" }
            )
        response = response.choices[0].message

        print(response.content)

        match = re.search(r"```json\s*(.*?)\s*```", response.content, flags=re.DOTALL)

        if not match:
            raise ValueError("No ```json``` block found in response")

        cleaned_json_string = match.group(1).strip()

        print(cleaned_json_string)

        data_dict = json5.loads(cleaned_json_string)

        log = {
            "model": model,
            "temp": temperature,
            "top-k": None,
            "prompt": prompt,
            "response": data_dict
        }

        log_path_time = datetime.now().strftime("%H_%M_%S_%d_%m_%Y")

        log_dir = Path(logs_path)
        log_file = log_dir / f"{log_path_time}.json"

        log_dir.mkdir(parents=True, exist_ok=True)

        with open(log_file, "a", encoding="utf-8") as f:
            json.dump(log, f, indent=4, ensure_ascii=False)

    return data_dict

if __name__ == "__main__":
    get_context_patterns()
