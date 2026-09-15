# LADCurate

![](figures/Diagrama_geral.png)

![](figures/DiagramaWorkflow.png)


## How to run the platform

Follow the following steps to run the platform:
1. Create a ```.streamlit\secrets.toml``` file in the root directory of this repository;
2. Add your OpenRouter key as ```OPEN_ROUTER_KEY="sk-..."```;
3. Create a Python virtual enviroment. The platform was implemented and tested using version 3.12.10, therefore this version is recommended;
4. Install the requirements with ```pip install -r requirements.txt```;
5. Go to the Data Card Playbook's card builder folder with ```cd  src\curatedata\documentation\card-builder```;
6. Install ```rimraf``` with ```npm i rimraf```;
7. Run ```npm run build```;
8. Change the LLM models to be used in ```src\curatedata\resources\config.yaml```
9. The setup is complete! Run the platform using ```python -m streamlit run src\curatedata\app\app.py```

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
        │       └── custom_techniques       ← Custom Techniques (only GAIN so far)
        ├── documentation/                  ← Documentation related code
        │   └── card-builder                ← Data Cards Playbook Markdown to HTML compiler
        ├── llm                             ← LLM related code
        ├── loggers                         ← Loggers
        ├── logs                            ← Run logs
        ├── plotting                        ← Plotting functions
        ├── profiling                       ← Data profiling
        ├── resources/
        │   ├── card_templates              ← JSON Data card template(s)
        │   ├── prompts                     ← All LLM user/system prompts
        │   └── schemas                     ← All JSON schemas
        └── utils                           ← Helper functions
```