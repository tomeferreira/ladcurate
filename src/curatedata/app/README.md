### This folder is structured as follows:

```
README.md					← You are here!
app.py						← Main file, responsibel for main structure - calls other files
helpers.py					← Contains functions used across the app
__init__.py
components					← Folder containing components (modals, other functions)
├── caption_notes.py		← Caption and notes functions to simplify code
├── comment_save_modal.py	← Comment save modal (NOT COMPLETE)
├── create_samples_modal.py	← Create samples synthetically modal
├── patterns.py				← Display patterns
├── upload_modal.py			← Upload modal
└───__init__.py
core						← Folder containing logic code
├── data_card.py			← Logic for Data Card page (NOT COMPLETE)
├── data_card_editor.py		← Logic for Data Card Editor page (NOT COMPLETE)
├── data_issues.py			← Logic for Data Issues page (NOT COMPLETE)
├── profiling.py			← Logic for Profiling page (NOT COMPLETE)
├── visualisation.py		← Logic for Visualisation page (NOT COMPLETE)
└───__init__.py
ui							← Folder containing UI code
├── data_card.py			← UI for Data Card page (NOT COMPLETE)
├── data_card_editor.py		← UI for Data Card Editor page (NOT COMPLETE)
├── data_issues.py			← UI for Data Issues page (NOT COMPLETE)
├── profilling.py			← UI for Profiling page (NOT COMPLETE)
├── visualisation.py		← UI for Visualisation page (NOT COMPLETE)
└───__init__.py
```

### The app's session_state is organised as follows (ignoring field keys):
```
page 						← Indicates the current page

card_json					← Information for the data card in JSON format

dataset						← Current dataset dataframe

report						← Description part of ydataprofiling report
report_str					← String to be used by LLMs/Agents that profiles the dataset

context_features			← Feature information

llm_patterns				← Patterns returned by the LLM
context_report				← Patterns with their count (nº of samples that satisfy them) and some example samples (up to 5)
undetected_patterns			← Possible patterns not detected by the LLM
undetected_selections		← Selected patterns helper

problems_report				← Report of issues that might be present in the data

method_chosen_and_params	← Methods (and respective parameters) to detect unidentified patterns

logger						← Logger object
card						← DataCard object

data_modality_options		← Options for data modalities (saved to keep custom entries)
data_subjects_options		← Options for data subjects (saved to keep custom entries)
```
