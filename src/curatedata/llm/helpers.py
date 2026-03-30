import os
from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage
from dotenv import load_dotenv

load_dotenv()

def static_llm_call(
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
