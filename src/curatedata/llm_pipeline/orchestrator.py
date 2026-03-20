import json
import os
from src.curatedata.loggers.loggers import RunLogger
from src.curatedata.context_checking.prompt_context import get_context_patterns
from src.curatedata.llm_pipeline.prompt_problems import get_data_problems
from src.curatedata.utils.load_data import load_dataset
from src.curatedata.llm_pipeline.advisor_agent import make_advisor_tools, AdvisorAgent
from src.curatedata.utils.missing_data_generation import multivariate_md_generation
from src.curatedata.profiling.overview import get_ydataprofiling_report_summary
from src.curatedata.utils.helpers import load_config

config = load_config()

def run_pipeline():
    logs_dir = config["paths"]["logs"]
    loggger = RunLogger(base_log_dir=logs_dir)

    dataset = load_dataset("datasets/bccoimbra.csv")

    x = dataset.iloc[:, :-1]
    y  = dataset.iloc[:, -1]
    x_miss = multivariate_md_generation(x,y, method="MNAR", missing_rate=20)
    dataset = x_miss.copy()
    dataset["target"] = y

    report = get_ydataprofiling_report_summary(dataset)

    prompt_dataset_info_path = os.path.join(config["paths"]["prompts"]["dataset_info"], "bccoimbra.json")
    dataset_info = json.load(open(prompt_dataset_info_path, encoding="utf-8"))

    context_data = get_context_patterns("openai/gpt-oss-120b:free",
                                        "bccoimbra",
                                        dataset_info,
                                        loggger,
                                        temperature=0.1,
                                        report=report)
    context_string = json.dumps(context_data, separators=(",", ":"))


    problems_data = get_data_problems("openai/gpt-oss-120b:free",
                                      "bccoimbra",
                                      dataset_info,
                                      loggger,
                                      temperature=0.1,
                                      report=report)
    problems_string = json.dumps(problems_data, separators=(",", ":"))

    ## Suggestions agent
    agent = AdvisorAgent(
        original_report=report,
        problems_report=problems_string,
        llm_model="openai/gpt-oss-120b:free",
        dataset_name="bccoimbra",
        tools=make_advisor_tools(dataset),
        logger=loggger,
        temperature=0.1
    )

    suggestions = agent.run()
    print(suggestions)

    return

if __name__ == "__main__":
    run_pipeline()
