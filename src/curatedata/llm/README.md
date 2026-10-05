This folder contains the code used for the various LLM calls / agents used in the platform.

All the prompts used are present in 'src\curatedata\resources\prompts'.

It is structured as follows:
```
.
├── card_filler_agent/
│   ├── agent.py							← Card Filler agent code
│   ├── documentation_explanations.py		← Documentation Fields explanations (from https://github.com/PAIR-code/datacardsplaybook/blob/main/templates/DataCardsExtendedTemplate.md)
│   └── tools.py							← Tools for the card filler agent
├── report_agent/
│   ├── agent.py							← Report agent code
│   └── tools.py							← Tools for the report agent
├── compare_patterns.py						← Code for pattern comparison (used for LLM-generated pattern evaluation)
├── create_samples.py						← LLM call, parsing and logging for sample creation
├── helpers.py								← Helper functions used in across the codebase
├── prompt_context.py						← LLM call, parsing and logging for pattern detection
├── prompt_problems.py						← LLM call, parsing and logging for problem detection
├── search_patterns.py						← Code for finding not detected patterns (through clustering) and for searching patterns presence in a dataset
└── __init__.py
```