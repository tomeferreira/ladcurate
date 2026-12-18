# LADCurate

A data curation framework that leverages LLMs to aid some steps of this process. Currently, it simulates a federated scenario to illustrate how it could work in the real world.

A version of this framework is currently available [here](https://ladcurate-1031905850403.europe-west1.run.app/).

![Python3](https://img.shields.io/badge/Language-Python3-steelblue)
[![License](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

## Features

The framework presents the following capabilities:
- Data Profiling
- Visualisation
- Data Quality Issues Detection
- Pattern Management and Identification (addressing representativeness)
- Data Generation
- Missing and Imbalanced Data Handling
- Data Documentation (based on the [Data Cards Playbook](https://sites.research.google/datacardsplaybook/) template)

An overview of its architecture can be found in the following figure:

![](figures/Diagrama_geral.png)

### Data Flow

The following figure illustrates the simplified flow of information within the framework:

![](figures/DiagramaWorkflow.png)


## How to run the framework

### Prerequisites

- Python 3.12 (developed and tested on 3.12.10)
- Node.js and npm, to build the Data Card builder
- An OpenRouter API key

The commands below use Windows paths and are run from the repository root.

### Setup

1. Create the file `.streamlit\secrets.toml` and add your OpenRouter key:

```toml
   OPEN_ROUTER_KEY = "sk-..."
```

2. Create and activate a Python virtual environment:

```
   python -m venv .venv
   .venv\Scripts\activate
```

3. Install the Python requirements:

```
   pip install -r requirements.txt
```

4. Build the Data Card builder, then return to the repository root:

```
   cd src\curatedata\documentation\card-builder
   npm install
   npm run build
   cd ..\..\..\..
```

5. **Optional**: choose which LLM models to use in `src\curatedata\resources\config.yaml`.

### Run

```
python -m streamlit run src\curatedata\app\app.py
```

### Run with Docker

Only step 1 of the setup is needed. Then build and start the image:

```
docker build -t curatedata .
docker run -p 8501:8501 curatedata
```

## Project Structure overview

```
.
└── src/
    └── curatedata/
        ├── app/                            ← Streamlit interface code
        │   ├── components                  ← Streamlit components
        │   ├── core                        ← Logic of Streamlit app
        │   └── ui                          ← UI of Streamlit app
        ├── data_issues/                    ← Code to deal with data issues
        │   └── imputation/                 ← Imputation-related code
        │       └── custom_techniques       ← Custom Techniques (only GAIN so far)
        ├── documentation/                  ← Documentation-related code
        │   └── card-builder                ← Data Cards Playbook Markdown to HTML compiler
        ├── llm                             ← LLM related code
        ├── loggers                         ← Loggers
        ├── logs                            ← Run logs
        ├── plotting                        ← Plotting functions
        ├── profiling                       ← Data profiling
        ├── resources/
        │   ├── card_templates              ← JSON Data card template(s)
        │   ├── prompts                     ← All prompts
        │   └── schemas                     ← All JSON schemas
        └── utils                           ← Helper functions
```

## Contributions

Contributions are welcome!

- **Found a bug?** Open an issue describing what happened, what you expected, and the steps to reproduce it.
- **Have a suggestion?** Open an issue describing it!
- **Want to contribute to the code?** Submit a pull request where the changes are explained.

## Citation

This work has not been published yet, so there is no formal citation. Citation details will be added here once they are available. In the meantime, if you use this framework, please link to this repository.
