from openai import OpenAI
import json
from jinja2 import Template
from pathlib import Path

client = OpenAI(
  base_url="https://openrouter.ai/api/v1",
  api_key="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",
)

prompt_template = Path("prompts/current_prompt.txt").read_text(encoding="utf-8")
dataset_info = json.load(open("prompts/dataset_info/german.json", encoding="utf-8"))
prompt = Template(prompt_template)
prompt = prompt.render(
    context=dataset_info["Context"],
    features=dataset_info["Features"],
    labels=dataset_info["Labels"],
    example_instances=dataset_info["example_instances"]
)

print(prompt)

# First API call with reasoning
response = client.chat.completions.create(
  model="stepfun/step-3.5-flash:free",
  messages=[
          {
            "role": "user",
            "content": prompt
          }
        ],
  temperature=0.1,
  extra_body={"reasoning": {"enabled": True}}
)

# Extract the assistant message with reasoning_details
response = response.choices[0].message

print(response.content)
