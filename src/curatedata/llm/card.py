import json
import time
from jinja2 import Template
from pathlib import Path
from typeguard import typechecked

from src.curatedata.loggers.loggers import RunLogger
from src.curatedata.llm.helpers import static_llm_call
from src.curatedata.utils.helpers import load_config

config = load_config()

@typechecked
def compare_cards(
          llm_model: str,
          card_received: dict,
          card_auto_filled: dict,
          logger: RunLogger,
          temperature = 0.1,
          verbose = False
    ):

    system_prompt_template_path = config["paths"]["prompts"]["compare_cards_system"]
    user_prompt_template_path = config["paths"]["prompts"]["compare_cards_user"]

    user_prompt_template = Path(user_prompt_template_path).read_text(encoding="utf-8")
    system_prompt_template = Path(system_prompt_template_path).read_text(encoding="utf-8")
    user_prompt = Template(user_prompt_template).render(
        card_received=json.dumps(card_received, indent=2),
        card_auto_filled=json.dumps(card_auto_filled, indent=2)
    )
    system_prompt = Template(system_prompt_template).render()

    valid = False
    while not valid:

        try:
            response = static_llm_call(llm_model, system_prompt, user_prompt, temperature)
            valid = True
        except Exception as e:
            print(f"Error getting response from model {llm_model}: {e}")
            print("Waiting 30s and trying again...")
            time.sleep(30)
            continue

    print(response)


@typechecked
def check_data_card(
          llm_model: str,
          card: dict,
          logger: RunLogger,
          temperature = 0.1,
          verbose = False
    ):

    system_prompt_template_path = config["paths"]["prompts"]["check_card_system"]
    user_prompt_template_path = config["paths"]["prompts"]["check_card_user"]

    user_prompt_template = Path(user_prompt_template_path).read_text(encoding="utf-8")
    system_prompt_template = Path(system_prompt_template_path).read_text(encoding="utf-8")
    user_prompt = Template(user_prompt_template).render(
        card=json.dumps(card, indent=2)
    )
    system_prompt = Template(system_prompt_template).render()

    valid = False
    while not valid:

        try:
            response = static_llm_call(llm_model, system_prompt, user_prompt, temperature)
            valid = True
        except Exception as e:
            print(f"Error getting response from model {llm_model}: {e}")
            print("Waiting 30s and trying again...")
            time.sleep(30)
            continue

    print(response)

if __name__ == "__main__":
    with open("src\\curatedata\\logs\\run_2026-03-29_20-48-18\\card_filler\\data_card\\bccoimbra.json", encoding="utf-8") as f:
        card = json.load(f)
    check_data_card("arcee-ai/trinity-large-preview:free", card, RunLogger("test_check_card"))
