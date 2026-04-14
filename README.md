## Project Structure overview

```
.
└── src/
    └── curatedata/
        ├── app/                            ← Streamlit interface code
        │   ├── components                  ← Streamlit components
        │   ├── core                        ← Logic of streamlit app
        │   └── ui                          ← UI of streamlit app
        ├── data_issues/                    ← Code to deal with data issues
        │   └── imputation/                 ← Imputation related code
        │       └── custom_techniques       ← Custom Techniques (only GAIN by default)
        ├── documentation/                  ← Documentation related code
        │   └── card-builder                ← Data Cards Playbook Markdown to HTML compiler
        ├── llm                             ← LLM related code
        ├── loggers                         ← Loggers
        ├── logs                            ← Run logs
        ├── plotting                        ← Plotting functions
        ├── profiling                       ← Data profiling
        ├── resources/
        │   ├── card_templates              ← JSON Data card template(s)
        │   ├── dataset_info                ← JSON files with dataset information (description/features) (not used in app)
        │   ├── prompts                     ← All LLM user/system prompts
        │   └── schemas                     ← All JSON schemas
        └── utils                           ← Helper functions
```