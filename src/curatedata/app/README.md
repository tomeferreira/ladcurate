This folder contains the code used for LADCurate app.

It is structured as follows:

```
README.md					        ← You are here!
app.py						        ← Main entry point for the Streamlit application.
helpers.py					        ← Contains functions used across the app
__init__.py
components					        ← Folder containing components (modals, other functions)
├── caption_notes.py		        ← Caption and notes functions to simplify code
├── create_samples_modal.py	        ← Create samples synthetically modal
├── patterns.py				        ← Display patterns
├── setup_simulated_federated.py	← Code for the setup of the simulated federated scenario
├── upload_extra_data.py	        ← Modal to upload extra data (on local nodes)
└───__init__.py
core						        ← Folder containing logic code
├── central_node                    ← Logic for the Central Node
│   ├── central_node.py             ← Central Node class
│   └── data_patterns.py            ← Logic for the Data Patterns component (of the central node)
├── local_node                      ← Logic for the Local Node
│   ├── local_node.py               ← Local Node class
│   ├── data_card_editor.py         ← Logic for the Data Card Editor component
│   ├── data_issues.py              ← Logic for the Data Issues component
│   ├── profiling.py                ← Logic for the Profiling component
│   └── visualisation.py            ← Logic for the Visualisation component
├── regional_node                   ← Logic for the Regional Node
│   └── regional_node.py            ← Regional Node class
├── helpers.py                      ← Contains helper functions
└───__init__.py
ui							        ← Folder containing UI code
├── central_node                    ← Folder containing UI code for the Central Node
│   ├── central_node.py             ← Core Central Node UI code. Calls individual components
│   ├── insights_and_monitoring.py  ← UI code for the Insights and Monitoring page
│   ├── patterns.py                 ← UI code for the Pattern Management and Identification page
│   └── report_agent.py             ← UI code for the Report Agent page
├── local_node                      ← Folder containing UI code for the Local Node
│   ├── local_node.py               ← Core Local Node UI code. Calls individual components
│   ├── data_card_editor.py         ← UI code for the Data Card Editor page
│   ├── data_card.py                ← UI code for the Data Card page
│   ├── data_issues.py              ← UI code for the Data Issues page
│   ├── profiling.py                ← UI code for the Data Profiling page
│   └── visualisation.py            ← UI code for the Visualisation page
├── shared                          ← Folder containing UI code used for both node types
│   └── notifications.py            ← UI code for the displaying of notifications
├── federated_sim.py                ← Code that chooses between inital page, local node or central node depending on the current state and calls the corresponding functions
└───__init__.py
```
