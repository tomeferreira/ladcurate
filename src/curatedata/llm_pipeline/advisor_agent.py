import json

import pandas as pd
from pathlib import Path
import os
import time
from dotenv import load_dotenv
from langgraph.graph import MessagesState, StateGraph, START, END
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage
from langchain_core.messages import SystemMessage
from langgraph.prebuilt import ToolNode, tools_condition
from jinja2 import Template
from sklearn.experimental import enable_iterative_imputer
from sklearn.impute import IterativeImputer, KNNImputer, SimpleImputer
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from jsonschema import validate, ValidationError

from src.curatedata.data_issues.missing_data.imputation_techniques.gain_wrapper import WrapperGAIN
from src.curatedata.loggers.loggers import RunLogger, AgentLoggerCallback
from src.curatedata.profiling.overview import get_ydataprofiling_report_summary
from src.curatedata.utils.helpers import load_config

N_JOBS = 10

load_dotenv()

def make_advisor_tools(df: pd.DataFrame):

    x = df.iloc[:, :-1]
    y  = df.iloc[:, -1]
    x_train, x_test, _, _ = train_test_split(x, y, test_size=0.2, random_state=42)

    def try_imputation(tool: str) -> str:
        """
        Tool that tries to impute missing values using a specified method 
        and returns a report of the resulting test split.
        """
        #### NOT GOOD YET ####
        if tool == "MICE":
            imputer = IterativeImputer()
        elif tool == "GAIN":
            imputer = WrapperGAIN()
        elif tool == "missForest":
            imputer = IterativeImputer(estimator=RandomForestRegressor(n_jobs=N_JOBS))
        elif tool == "kNN":
            imputer = KNNImputer()
        elif tool == "Mean Imputation":
            imputer = SimpleImputer(strategy="mean")
        elif tool == "Deletion":
            dropped = x.dropna()
            y_dropped = y[dropped.index]
            df = pd.concat([dropped, y_dropped], axis=1)
            return get_ydataprofiling_report_summary(df)
        else:
            raise ValueError(f"Unknown imputation method: {tool}")

        imputed_array = imputer.fit(x_train).transform(x_test)
        imputed_df = pd.concat([pd.DataFrame(imputed_array, columns=x.columns), y], axis=1)

        return get_ydataprofiling_report_summary(imputed_df)

    return [try_imputation]


class AdvisorAgent:
    """
    Agent responsible for providing suggestions on how to address identified data issues.
    Logs all interactions and suggestions in a structured format.

    Log structure:
    advisor/
    ├── tool_calls_x.jsonl  # Logs of tool calls with inputs and outputs
    ├── suggestions_x.json   # Logs of suggestions made by the agent
    ├── human_feedback_x.jsonl  # Logs of any human feedback received
    └── suggestions_final.json  # Final suggestions after any iterations
    """

    def __init__(
            self,
            original_report: str,
            problems_report: str,
            llm_model: str,
            dataset_name: str,
            tools,
            logger: RunLogger,
            temperature: float = 0.1,
        ):
        config = load_config()
        system_prompt_template_path = config["paths"]["prompts"]["advisor_system"]
        user_prompt_template_path = config["paths"]["prompts"]["advisor_user"]
        prompt_dataset_info_path = os.path.join(config["paths"]["prompts"]["dataset_info"],
                                                f"{dataset_name}.json")
        
        schema_path = config["paths"]["schemas"]["advisor"]
        with open(schema_path, "r", encoding="utf-8") as f:
            self.schema = json.load(f)

        llm = ChatOpenAI(
            model = llm_model,
            base_url="https://openrouter.ai/api/v1",
            api_key=os.getenv("OPEN_ROUTER_KEY"),
            temperature=temperature
        )
        self.llm = llm.bind_tools(tools)
        self.system_prompt = Path(system_prompt_template_path).read_text(encoding="utf-8")
        self.dataset_info = json.load(open(prompt_dataset_info_path, encoding="utf-8"))
        user_prompt = Path(user_prompt_template_path).read_text(encoding="utf-8")
        self.user_prompt_template = Template(user_prompt).render(
            context=self.dataset_info["Context"],
            features=self.dataset_info["Features"],
            labels=self.dataset_info["Labels"],
            report=original_report,
            problem=problems_report
        )
        self.logger = logger
        self.callback = AgentLoggerCallback(logger, agent="advisor")

        builder = StateGraph(MessagesState)
        builder.add_node("llm_step", self._llm_step)
        builder.add_node("tools", ToolNode(tools))

        builder.add_edge(START, "llm_step")
        builder.add_conditional_edges("llm_step", tools_condition)
        builder.add_edge("tools", "llm_step")

        builder.add_edge("llm_step", END)

        self.graph = builder.compile()

    def _llm_step(self, state: MessagesState) -> MessagesState:
        messages = state["messages"]
        if not any(isinstance(m, SystemMessage) for m in messages):
            messages = [SystemMessage(content=self.system_prompt)] + messages

        step_done = False
        while not step_done:
            try:
                response = self.llm.invoke(messages)
                if not response.tool_calls:
                    try:
                        validate(instance=json.loads(response.content), schema=self.schema)
                    except (ValidationError, json.JSONDecodeError) as e:
                        print(f"[AdvisorAgent] Invalid response format: {e}")
                        print("[AdvisorAgent] Retrying LLM call...")
                        time.sleep(10)
                        continue

                step_done = True
                return {"messages": [response]}
            except Exception as e:
                print(f"[AdvisorAgent] Rate limited or error: {e}")
                print("[AdvisorAgent] Retrying in 30 seconds...")
                time.sleep(30)

    def run(self):
        self.user_prompt = Template(self.user_prompt_template).render()
        suggestions = self.graph.invoke({"messages": [HumanMessage(content=self.user_prompt_template)]},
                                        config={"callbacks": [self.callback]})

        final_suggestion = suggestions["messages"][-1]
        self.logger.log_step_json_report("advisor", {"report": final_suggestion.content})

        return final_suggestion.content
