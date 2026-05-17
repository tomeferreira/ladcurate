import json
import logging
import streamlit as st


from src.curatedata.llm.card_filler_agent.agent import make_agent, run_session_streamlit
import src.curatedata.llm.card_filler_agent.tools as t
from src.curatedata.utils.helpers import load_config

config = load_config()
log = logging.getLogger("streamlit_app")

def _on_dialog_dismiss():
    st.session_state.agent_dialog_just_closed = True
    st.rerun()

def _reset_card_widget_keys():
    keys_to_clear = [k for k in st.session_state if k.startswith("data_editor_")]
    for k in keys_to_clear:
        st.session_state.pop(k, None)

def get_dataset_snapshot(state):
    desc = state.report.table
    variables_desc = state.report.variables
    return {
        "size_of_dataset": f"{desc["memory_size"]} Bytes",
        "number_of_rows": str(desc["n"]),
        "number_of_features": str(desc["n_var"]),
        "number_of_classes": 
            str(variables_desc[st.session_state.df.columns[-1]]["n_distinct"]) \
            if variables_desc[st.session_state.df.columns[-1]]["type"] in ["Categorical", "Binary"]\
            else "N/A",
        "missing_values_count": str(desc["n_cells_missing"]),
        "missing_values_percentage": str(round(desc["p_cells_missing"] * 100, 3)),
        "duplicate_rows_count": str(desc["n_duplicates"]),
        "duplicate_rows_percentage": str(round(desc["p_duplicates"], 3)),
        "caption": state.card_json["dataset_overview"]["dataset_snapshot"]["caption"],
        "notes": state.card_json["dataset_overview"]["dataset_snapshot"]["notes"]
    }

def get_description_statistics(state):
    desc = state.report.table
    variables_desc = state.report.variables
    return {
            feature: {
                "count":
                    str(desc["n"] - stats["n_missing"]),
                "mean":
                    str(round(stats["mean"], 3)) if stats["type"].lower() == "numeric" else "N/A",
                "std":
                    str(round(stats["std"], 3)) if stats["type"].lower() == "numeric" else "N/A",
                "min":
                    str(round(stats["min"], 3)) if stats["type"].lower() == "numeric" else "N/A",
                "25%":
                    str(round(stats["25%"], 3)) if stats["type"].lower() == "numeric" else "N/A",
                "50%":
                    str(round(stats["50%"], 3)) if stats["type"].lower() == "numeric" else "N/A",
                "75%":
                    str(round(stats["75%"], 3)) if stats["type"].lower() == "numeric" else "N/A",
                "max":
                    str(round(stats["max"], 3)) if stats["type"].lower() == "numeric" else "N/A",
                "mode": 
                    str(stats["value_counts_without_nan"].idxmax()) if stats["type"].lower() in ["categorical", "binary"] \
                    else "N/A",
            }
            for feature, stats in variables_desc.items()
    }

def get_data_fields(state):
    return [
        {
            "field_name": feature,
            "field_type": vals.get("type", ""),
            "field_description": (
                vals.get("description", "") + \
                (f" Categories: {vals.get('categories', '')}" if vals.get("categories") else "")
            ),
        }
        for feature, vals in state.columns.items()
    ]

def _recreate_card_filler_agent():
    st.session_state.card_filler_agent = make_agent(
        card_path=st.session_state.card.get_json_path(),
        report=st.session_state.report_str,
        logger=st.session_state.logger,
        mode= st.session_state.card_filler_mode,
        verbose=True
    )

@st.dialog("Card Filler Agent", width='large', on_dismiss=_on_dialog_dismiss)
def card_filler_agent_dialog():

    # --- Load JSON Card Schema ---
    with open(
        config["paths"]["schemas"]["card"],
        "r",
        encoding="utf-8"
    ) as f:
        schema = json.load(f)

    # --- Logic start ---

    if "card_filler_mode" not in st.session_state:
        st.session_state.card_filler_mode = "strict"

    st.session_state.card.save_json(st.session_state.card_json)
    if "card_filler_agent" not in st.session_state:
        with st.spinner("Initializing agent..."):
            st.session_state.card_filler_agent = make_agent(
                card_path=st.session_state.card.get_json_path(),
                report=st.session_state.report_str,
                logger=st.session_state.logger,
                mode=st.session_state.card_filler_mode,
                verbose=True
            )

    if "agent_message_count" not in st.session_state:
        st.session_state.agent_message_count = 0

    if "agent_session_history" not in st.session_state:
        st.session_state.agent_session_history = []

    if "agent_session_ended" not in st.session_state:
        st.session_state.agent_session_ended = False

    if "agent_messages" not in st.session_state:
        st.session_state.agent_messages = []

    st.warning(
        "This agent may change the contents of your Data Card. Please save it "
        "before proceeding (in the Data Card page) and review any changes made "
        "by the agent."
    )

    # st.write("This agent will attempt to fill in missing fields in the Data Card "
    #         "based on the current contents of the card and the dataset statistics.")

    if st.session_state.card_filler_mode == "strict":
        st.info(
            "Strict mode: The agent will only fill in fields for which it has high confidence "
            "based on the current card content. It will leave other fields blank."
        )
    else:
        st.info(
            "Liberty mode: The agent will attempt to fill in more missing fields, even if it has "
            "low confidence. It will make its best guess based on the current card content."
        )

    st.selectbox(
        "Select agent mode:",
        options=["strict", "liberty"],
        help=(
            "**Strict mode**: The agent will only fill in fields for which it has high confidence "
            "based on the current card content. It will leave other fields blank.\n\n"
            "**Liberty mode**: The agent will attempt to fill in more missing fields, even if it has "
            "low confidence. It will make its best guess based on the current card content."
        ),
        key="card_filler_mode",
        on_change=_recreate_card_filler_agent
    )

    for turn in st.session_state.agent_session_history:
        with st.chat_message("user"):
            st.write(turn["user"])
        with st.chat_message("assistant"):
            st.info(turn["agent"])

    if not st.session_state.agent_session_ended:
        user_input = st.chat_input(
            "Message the agent…" if st.session_state.agent_message_count !=0
            else "Fill in all missing fields in the Data Card based on the current information.",
            key="agent_chat_input",
        )

        if user_input:
            st.session_state.agent_message_count += 1
            with st.chat_message("user"):
                st.write(user_input)

            with st.chat_message("assistant"):
                with st.spinner("Working on it..."):
                    response, updated_messages = run_session_streamlit(
                        agent=st.session_state.card_filler_agent,
                        task=user_input,
                        schema=schema,
                        card_path=st.session_state.card.get_json_path(),
                        messages=st.session_state.agent_messages,
                    )
                    st.session_state.agent_messages = updated_messages

                    with open(st.session_state.card.get_json_path(), "r", encoding="utf-8") as f:
                        st.session_state.card_json = json.load(f)

                st.info(response)

            st.session_state.agent_session_history.append(
                {"user": user_input, "agent": response}
            )

        if st.session_state.agent_session_history:
            if st.button("End session", key="end_agent_session"):
                st.session_state.agent_session_ended = True
    else:
        st.divider()
        st.markdown("**Session complete.** Optional feedback:")
        feedback = st.text_area(
            "Feedback (press Enter or leave blank to skip)",
            key="agent_feedback",
        )
        if st.button("Submit feedback", key="submit_agent_feedback", width='stretch'):
            if feedback.strip():
                t.add_feedback.invoke({
                    "feedback": feedback.strip(),
                    "affected_paths": [],
                    "action_taken": "User provided end-of-session feedback.",
                })
                st.success("✓ Feedback saved to the Data Card.")
            for key in ("card_filler_agent", "agent_session_history",
                        "agent_session_ended", "agent_message_count",
                        "agent_messages"):
                st.session_state.pop(key, None)
            st.session_state.agent_dialog_just_closed = True
            _reset_card_widget_keys()
            st.rerun()
