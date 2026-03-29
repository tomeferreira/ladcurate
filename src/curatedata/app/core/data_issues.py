import json
import streamlit as st
import pandas as pd
# from src.curatedata.data_issues.imputation.imputation import impute_missing_values

from src.curatedata.llm.advisor_agent import AdvisorAgent, make_advisor_tools
from src.curatedata.utils.helpers import load_config

config = load_config()

def handle_missing_data(df, method, session_state):

    # session_state.df = impute_missing_values(df, method)

    print(df.head(10))

    with st.spinner(f"Applying {method} to handle missing data..."):
        session_state.df = pd.DataFrame(
            st.session_state.missing_data_options[method].fit_transform(df),
            columns=df.columns,
            index=df.index
        )

    print(session_state.df.head(10))

    print(f"Applied {method} to handle missing data.")

def show_agent_advice(session_state, issue_type="Missing Data"):

    if "advisor_recommendations" not in session_state:
        agent = AdvisorAgent(
            original_report=session_state.report_str,
            problems_report=session_state.problems_report,
            llm_model=config["llm_agents"]["advisor"],
            context={
                        "Context": st.session_state.card_json["summary"]["dataset_description"],
                        "Features": st.session_state.context_features
                    },
            logger=session_state.logger,
            tools=make_advisor_tools(st.session_state.df),
        )

        with st.spinner("Generating suggestions from the Advisor Agent..."):
            recommendations = agent.run()
        st.session_state.advisor_recommendations = json.loads(recommendations)

    print("Advisor Agent Recommendations:", session_state.advisor_recommendations)

    ### TEMP ###
    recommendations = session_state.advisor_recommendations["issues"][0]

    st.subheader(f"Advisor Agent suggests: {recommendations["technique"]}")

    st.markdown(f"**Explanation:** {recommendations['explanation']}")

    st.markdown(f"**Additional Notes / Warnings:** {recommendations['Additional Notes / Warnings']}%")
