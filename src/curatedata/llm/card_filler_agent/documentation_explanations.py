"""
Data Card Field Explanations
Based on the Google Data Cards Playbook
"""

FIELD_EXPLANATIONS = {

    # ── Summary ──

    "summary.dataset_description": (
		"Write a short summary describing your dataset (limit "
        "200 words). Include information about the content "
        "and topic of the data, sources and motivations for the "
        "dataset, benefits and the problems or use cases it is "
        "suitable for."
    ),
	"summary.dataset_link": (
		"Provide a link to the dataset"
    ),
	"summary.datacard_authors": (
        "Format: {'name': '', 'team': '', 'role': ''}"
		"Select **one role per** Data Card Author: "
        "(Usage Note: Select the most appropriate choice to describe the author's role "
        "in creating the Data Card.)"
		"Options: Owner; Contributor; Manager"
    ),

    # ── Authorship ──

    "authorship.publishers.publishing_organizations": (
		"Provide the names of the institution or organization responsible"
        "for publishing the dataset"
    ),
    "authorship.publishers.industry_types": (
		"Select **all applicable** industry types to which the publishing "
        "organizations belong"
		"Options: Corporate - Tech; Corporate - Non-Tech (please specify); Academic - Tech; "
        "Academic - Non-Tech (please specify); Not-for-profit - Tech; "
        "Not-for-profit - Non-Tech (please specify); "
        "Individual (please specify); Others (please specify)"
    ),
	"authorship.publishers.contact_details.publishing_poc": (
		"Provide the name for a POC for this dataset's publishers"
    ),
	"authorship.publishers.contact_details.affiliation": (
		"Provide the POC's institutional affiliation"
    ),
	"authorship.publishers.contact_details.contact": (
		"Provide the POC's contact details"
    ),
	"authorship.publishers.contact_details.mailing_list": (
		"Provide a mailing list if available"
    ),
	"authorship.publishers.contact_details.website": (
		"Provide a website for the dataset if available"
    ),
    "authorship.dataset_owners.teams": (
		"Provide the names of the groups or team(s) that own the dataset"
    ),
	"authorship.dataset_owners.contact_detail": (
		"Provide pathways to contact dataset owners"
    ),
	"authorship.dataset_owners.contact_details.dataset_owners": (
		"Provide the names of the dataset owners"
    ),
    "authorship.dataset_owners.contact_details.affiliation": (
		"Provide the affiliation of the dataset owners"
    ),
	"authorship.dataset_owners.contact_details.contact": (
		"Provide the email of the dataset owner"
    ),
	"authorship.dataset_owners.contact_details.group_email": (
		"Provide a link to the mailing-list@server.com for the dataset owner team"
    ),
	"authorship.dataset_owners.contact_details.website": (
		"Provide a link to the website for the dataset owner team"
    ),
	"authorship.dataset_owners.authors": (
		"Provide the details of all authors associated with the dataset"
		"Format it as {'name': '', 'title': '', 'affiliation': '', 'year': int}"
    ),
    "authorship.funding_sources.institutions": (
		"Provide the names of the funding institution(s)"
    ),
    "authorship.funding_sources.funding_or_grant_summaries": (
		"Provide a short summary of programs or projects that may have funded "
        "the creation, collection, or curation of the dataset."
    ),

    # ── Dataset Overview ──

    "dataset_overview.data_subjects": (
		"Select ***all applicable**** subjects contained the dataset"
		"Options: Sensitive Data about people, Non-Sensitive Data about people, "
        "Data about natural phenomena, Data about places and objects, "
        "Synthetically generated data, Data about systems or products and their behaviors, "
        "Unknown, Others (Please specify)"
    ),
    "dataset_overview.dataset_statistics": (
		"Provide a snapshot of the dataset"
		"DO NOT CHANGE THIS FIELD - This is a system-generated field"
    ),
	"dataset_overview.content_description.description": (
		"Provide a short description of the content in a data point"
    ),
	"dataset_overview.patterns": (
		"DO NOT CHANGE THIS FIELD - This is a system-generated field that "
        "captures patterns that should be present in the dataset"
    ),
	"dataset_overview.description_statistics": (
		"Provide basic descriptive statistics for each field. "
		"DO NOT CHANGE THIS FIELD - This is a system-generated field"
    ),
	"dataset_overview.sensitivity_of_data.sensitivity_types": (
		"Select ***all applicable*** data types present in the dataset"
		"Options: User Content, User Metadata, User Activity Data, Identifiable Data, "
        "S/PII, Business Data, Employee Data, Pseudonymous Data, Anonymous Data, "
        "Health Data, Children's Data, None, Others (Please specify)"
    ),
	"dataset_overview.sensitivity_of_data.fields_with_sensitive_data": (
		"List fields in the dataset that contain S/PII, and specify if their "
        "collection was intentional or unintentional."
    ),
	"dataset_overview.sensitivity_of_data.fields_with_sensitive_data.intentionally_collected": (
		"S/PII were collected as a part of the dataset creation process."
		"Format: {'field_name': '', 'description': ''}"
    ),
	"dataset_overview.sensitivity_of_data.fields_with_sensitive_data.unintentionally_collected": (
        "S/PII were not explicitly collected as a part of the dataset creation process but "
        "can be inferred using additional methods."
    ),
	"dataset_overview.sensitivity_of_data.security_and_privacy_handling.summary_methods": (
		"Summarize the measures or steps to handle sensitive data in this dataset."
    ),
	"dataset_overview.sensitivity_of_data.risk_types": (
		"Select **all applicable** risk types presenting from the dataset"
		"Options: Direct Risk, Indirect Risk, Residual Risk, No Known Risks, "
        "Others (Please Specify)"
    ),
	"dataset_overview.sensitivity_of_data.supplemental_links": (
		"Provide link(s) for documentation pertaining to sensitive data in the dataset"
		"Format: {'name': '', 'link': ''}"
    ),
	"dataset_overview.sensitivity_of_data.risks_and_mitigations.summary": (
		"Summarize the steps taken to identify and mitigate risks from PII or sensitive information."
    ),
	"dataset_overview.sensitivity_of_data.risks_and_mitigations.risk_entries": (
		"Format: {'type': '', 'description_mitigations': ''}"
    ),
	"dataset_overview.dataset_version_and_maintenance.maintenance_status": (
        "Select **one:**"
		"**Regularly Updated** - New versions of the dataset "
        "have been or will continue to be made available.; "
		"**Actively Maintained** - No new versions will be made "
        "available, but this dataset will be actively maintained, "
        "including but not limited to updates to the data;"
		"**Limited Maintenance** - The data will not be updated, "
        "but any technical issues will be addressed;"
		"**Deprecated** - This dataset is obsolete or is "
        "no longer being maintained."
	),
	"dataset_overview.dataset_version_and_maintenance.version_details": (
		"Provide details about **this** version of the dataset"
    ),
	"dataset_overview.dataset_version_and_maintenance.maintenance_plan": (
		"Summarize the maintenance plan for the dataset"
    ),
	"dataset_overview.dataset_version_and_maintenance.maintenance_plan.summary": (
		"Summarize here. Include links and metrics where applicable."
    ),
	"dataset_overview.dataset_version_and_maintenance.maintenance_plan.versioning": (
		"Summarize here. Include information about criteria for "
        "versioning the dataset."
    ),
	"dataset_overview.dataset_version_and_maintenance.maintenance_plan.updates": (
		"Summarize here. Include information about criteria for refreshing "
        "or updating the dataset."
    ),
	"dataset_overview.dataset_version_and_maintenance.maintenance_plan.errors": (
		"Summarize here. Include information about criteria for refreshing "
        "or updating the dataset."
    ),
	"dataset_overview.dataset_version_and_maintenance.maintenance_plan.feedback": (
		"Summarize here. Include information about criteria for refreshing "
        "or updating the dataset."
    ),
	"dataset_overview.dataset_version_and_maintenance.next_planned_updates": (
		"Provide details about the next planned update"
    ),
	"dataset_overview.dataset_version_and_maintenance.expected_changes": (
		"Summarize the updates to the dataset and/or data that are expected on the next update."
    ),
	"dataset_overview.dataset_version_and_maintenance.expected_changes.updates_to_data": (
		"Summarize here. Include links, charts, and visualizations as appropriate."
    ),
	"dataset_overview.dataset_version_and_maintenance.expected_changes.updates_to_dataset": (
		"Summarize here. Include links, charts, and visualizations as appropriate."
    ),

    # ── Example of Data points ──

    "example_of_data_points.primary_data_modality": (
		"Select **one**. Options: Image Data, Text Data, Tabular Data, Audio Data, "
        "Video Data, Time Series, Graph Data, Geospatial Data, Multimodel (please specify), "
        "Unknown, Others (please specify)"
    ),
	"example_of_data_points.sampling_of_data_points": (
		"Provide link(s) to data points or exploratory demos"
		"Label options: Demo Link, Typical Data Point Link, Outlier Data Point Link, "
		"Other Data Point Link, Other Data Point Link"
    ),
	"example_of_data_points.data_fields": (
		"List the fields in data points and their descriptions."
    ),
	"example_of_data_points.data_fields.fields": (
		"Format: {'field_name': '', 'field_type': '', 'field_description': ''}"
    ),
	"example_of_data_points.typical_data_point": (
		"Provide an example of a typical data point and describe what makes it typical."
    ),
	"example_of_data_points.typical_data_point.summary": (
		"Summarize here. Include any criteria for typicality of data point."
    ),
	"example_of_data_points.atypical_data_point": (
		"Provide an example of an outlier data point and describe what makes it atypical."
    ),
	"example_of_data_points.atypical_data_point.summary": (
		"Summarize here. Include any criteria for atypicality of data point."
    ),

    # ── Motivations & Intentions ──

    "motivations_intentions.motivations.purposes": (
		"Select **one**. Options: Monitoring, Research, Production, Others (please specify)"
    ),
	"motivations_intentions.motivations.domains_of_application": (
		"Provide a list of key domains of application that the dataset has been designed for:"
        "Example: `Machine Learning`, `Computer Vision`, `Object Detection`"
		"Format: [keyword, keyword, keyword, ...]"
    ),
    "motivations_intentions.motivations.motivating_factors": (
		"List the primary motivations for creating or curating this dataset"
    ),
	"motivations_intentions.intended_use.dataset_uses": (
		"Select **one**. Options: Safe for production use, Safe for research use, "
        "Conditional use - some unsafe applications, Only approved use, "
        "Others (please specify)"
    ),
	"motivations_intentions.intended_use.suitable_use_cases": (
		"Summarize known suitable and intended use cases of this dataset."
    ),
	"motivations_intentions.intended_use.suitable_use_cases.cases": (
		"Format: {'name': '', 'summary': ''}"
    ),
	"motivations_intentions.intended_use.unsuitable_use_cases": (
		"Summarize known unsuitable and unintended use cases of this dataset."
    ),
	"motivations_intentions.intended_use.unsuitable_use_cases.cases": (
		"Format: {'name': '', 'summary': ''}"
    ),
	"motivations_intentions.intended_use.research_and_problem_spaces": (
		"Provide a description of the specific problem space that this "
        "dataset intends to address."
    ),
	"motivations_intentions.intended_use.citation_guidelines.description": (
		"Provide guidelines and steps for citing this dataset in research and/or production."
    ),

    # ── Access, Retention & Wipeout ──

    "access_retention_wipeout.access.access_type": (
		"Select **one**. Options: Internal - Unrestricted, Internal - Restricted, "
        "External - Open Acess, Others (please specify)"
    ),
	"access_retention_wipeout.access.documentation_links": (
		"Provide links that describe documentation to access this dataset"
    ),
	"access_retention_wipeout.access.prerequisites": (
		"Please describe any required training or prerequisites to access this dataset"
    ),
	"access_retention_wipeout.access.policy_links": (
		"Provide a link to the access policy"
    ),
	"access_retention_wipeout.access.access_control_lists": (
		"List and summarize any access control lists associated with this "
        "dataset. Include links where necessary."
    ),
	"access_retention_wipeout.access.access_control_lists.lists": (
		"Format: {'name': '', 'description': ''}"
    ),
	"access_retention_wipeout.retention.duration": (
		"Specify the duration for which this dataset can be retained"
    ),
	"access_retention_wipeout.retention.policy_summary": (
		"Summarize the retention policy for this dataset"
    ),
	"access_retention_wipeout.retention.process_guide.text": (
		"Summarize any requirements and related steps to retain the dataset."
    ),
	"access_retention_wipeout.retention.exceptions_and_exemptions": (
		"Summarize any exceptions and related steps to retain the dataset. "
        "Include links where necessary."
    ),
	"access_retention_wipeout.retention.exceptions_and_exemptions.exceptions": (
		"Format: {'exemption_code': '', 'summary': ''}"
    ),
	"access_retention_wipeout.wipeout_and_deletion.duration": (
		"Specify the duration after which this dataset should be deleted or wiped out"
    ),
	"access_retention_wipeout.wipeout_and_deletion.deletion_event_summary": (
		"Summarize the sequence of events and allowable processing for data deletion."
    ),
	"access_retention_wipeout.wipeout_and_deletion.deletion_event_summary.sequence_of_events": (
		"List of events that occur during the deletion process"
    ),
	"access_retention_wipeout.wipeout_and_deletion.acceptable_means_of_deletion":(
		"List the acceptable means of deletion"
    ),
	"access_retention_wipeout.wipeout_and_deletion.post_deletion_obligations": (
		"Summarize the sequence of obligations after a deletion event"
    ),
	"access_retention_wipeout.wipeout_and_deletion.post_deletion_obligations.sequence_of_obligations": (
        "List of obligations that occur after a deletion event"
    ),
	"access_retention_wipeout.wipeout_and_deletion.operational_requirements": (
		"List any wipeout integration operational requirements"
    ),
	"access_retention_wipeout.wipeout_and_deletion.exceptions_and_exemptions": (
		"Summarize any exceptions and related steps to a deletion event."
    ),
	"access_retention_wipeout.wipeout_and_deletion.exceptions_and_exemptions.exemptions": (
        "Format: {'policy_exception_bug': '', 'summary': ''}"
    ),

    # ── Provenance ──

    "provenance.collection.methods_used": (
		"Select **all applicable** methods used to collect data."
		"Options: API; Artificially Generated; Crowdsourced - Paid; "
		"Crowdsourced - Volunteer; Vendor Collection Efforts; Scraped or Crawled; "
        "Survey, forms, or polls; Taken from other existing datasets; Unknown; "
        "To be determined; Others (please specify)"
    ),
	"provenance.collection.methodologies": (
		"Provide a description of each collection method used"
		"Format: {'collection_type': '','source': '','platform': '',"
        "'is_sensitive': 'No','dates_of_collection': '','primary_modality': '',"
        "'primary_modality_other': '','update_frequency': '','update_frequency_other': '',"
        "'links': {'access_policy': '','wipeout_policy': '','retention_policy': ''},"
        "'notes': ''}"
    ),
	"provenance.collection.source_descriptions": (
		"Provide a description of each upstream source of data"
		"Format: {'name': '','source': '', 'notes': ''}"
    ),
	"provenance.collection.cadence": (
		"Select **all applicable**"
		"Options: '**Static:** Data was collected once from single or multiple sources.';"
		"'**Streamed:** Data is continuously acquired from single or multiple sources.';"
		"'**Dynamic:** Data is updated regularly from single or multiple sources.';"
		"'**Others:** Please specify'"
    ),
	"provenance.collection.data_integrations": (
		"List all fields collected from different sources, and specify if "
        "they were included or excluded from the dataset."
		"Format: {'source': '','included_fields': [{'name': '', 'description': ''}],"
        "'included_notes': '','excluded_fields': [{'name': '', 'description': ''}],"
        "'excluded_notes':''}"
    ),
	"provenance.collection.data_processings":(
		"Summarize how data from different sources or methods aggregated, "
        "processed, or connected."
		"Format: {'collection_method_or_source': '','description': '',"
        "'methods': '','tools': '','notes': ''}"
    ),
	"provenance.collection_criteria.data_selection": (
		"Summarize the data selection criteria."
		"Format: {'method_or_source': '', 'summary': ''}"
    ),
	"provenance.collection_criteria.data_inclusion": (
		"Summarize the data inclusion criteria."
		"Format: {'method_or_source': '', 'summary': ''}"
    ),
	"provenance.collection_criteria.data_exclusion": (
		"Summarize the data exclusion criteria."
		"Format: {'method_or_source': '', 'summary': ''}"
    ),
	"provenance.relationship_to_source.use_utilities": (
		"Describe how the resulting dataset is aligned with the purposes, "
        "motivations, or intended use of the upstream source(s)."
		"Format: {'source_type': '', 'summary': ''}"
    ),
	"provenance.relationship_to_source.benefits": (
		"Summarize the benefits of the resulting dataset to its consumers, "
        "compared to the upstream source(s)."
		"Format: {'source_type': '', 'summary': ''}"
    ),
	"provenance.relationship_to_source.limitations": (
		"What are the limitations of the resulting dataset to its consumers, "
        "compared to the upstream source(s)?"
		"Format: {'source_type': '', 'summary': ''}"
    ),
	"provenance.version_maintenance": (
		"Fill this next row if this is not the first version of the dataset, "
        "and there is no data card available for the first version"
    ),
	"provenance.version_maintenance.first_version": (
		" Provide a **basic description of the first version** of this dataset"
    ),
	"provenance.version_maintenance.first_version.link": (
		"[Dataset Name + Version]"
    ),
	"provenance.version_maintenance.first_version.status": (
		"[Select one: Actively Maintained/Limited Maintenance/Deprecated]"
    ),
    "provenance.version_maintenance.notes_and_caveats.text": (
		"Summarize the caveats or nuances of the first version of this "
        "dataset that may affect the use of the current version."
    ),
	"provenance.version_maintenance.cadence": (
		"Select **one**. Options: Yearly, Quarterly, Monthly, Biweekly, "
        "Weekly, Daily, Hourly, Static, Others (please specify)"
    ),
	"provenance.last_update": "Date of last update DD/MM/YYYY",
	"provenance.total_affected": "Total data points affected",
	"provenance.points_updated": "Data points updated",
	"provenance.points_added": "Data points added",
	"provenance.points_removed": "Data points removed",
	"provenance.next_update": "Date of next update",
	"provenance.changes_on_update": (
		"Summarize the changes that occur when the dataset is refreshed."
		"Format: {'source_type': '', 'summary': ''}"
    ),

    # ── Human and Other Sensitive Attributes ──

    "human_and_other_sensitive_attributes.sensitive_human_attributes": (
		"Select **all attributes** that are represented (directly or "
        "indirectly) in the dataset."
		"Options: Gender, Socio-economic status, Geography, Language, Age, "
        "Culture, Experience or Seniority, Others (please specify)"
    ),
	"human_and_other_sensitive_attributes.intentionality": (
		"List fields in the dataset that contain human attributes, and "
        "specify if their collection was intentional or unintentional."
    ),
	"human_and_other_sensitive_attributes.intentionality.intentionally_collected": (
		"Human attributes were labeled or collected as a part of the dataset creation "
        "process."
		"Format: {'field_name': '', 'description': ''}"
    ),
	"human_and_other_sensitive_attributes.intentionality.unintentionally_collected": (
		"Human attributes were not explicitly collected as a part of the dataset "
        "creation process but can be inferred using additional methods."
		"Format: {'field_name': '', 'description': ''}"
    ),
	"human_and_other_sensitive_attributes.rationale": (
		"Describe the motivation, rationale, considerations or approaches "
        "that caused this dataset to include the indicated human attributes."
    ),
	"human_and_other_sensitive_attributes.sources.list": (
		"List the sources of the human attributes."
		"Format: {'attribute': '', 'source': ''}"
    ),
	"human_and_other_sensitive_attributes.methodology_details": (
		"Describe the methods used to collect human attributes in the dataset."
		"Format: {'human_attribute': '','collection_method': '','collection_task': '',"
        "'platforms_tools_or_libraries': [],'notes': ''}"
    ),
	"human_and_other_sensitive_attributes.distributions": (
		"Provide basic descriptive statistics for each human attribute, "
        "noting key takeaways in the caption."
		"Format: {'human_attribute': '','labels': [''],'statistics': ["
        "{'name': 'Count', 'values': ['']}],'caption': '','notes': ''}"
    ),
	"human_and_other_sensitive_attributes.known_correlations": (
		"Describe any known correlations with the indicated sensitive "
        "attributes in this dataset."
		"Format: {'fields': ['', ''], 'description': '', 'impact_on_dataset_use': '', 'notes': ''}"
    ),
	"human_and_other_sensitive_attributes.risks_and_mitigations": (
		"Summarize systemic or residual risks, performance expectations, "
        "trade-offs and caveats because of human attributes in this dataset."
		"Format: {'human_attribute': '','summary': '','risk_entries': [],"
        "'tradeoffs_caveats_and_considerations': '','notes': ''}"
    ),

    # ── Extended Use ──

	"extended_use.use_with_other_data.safety_level": (
		"Select **one**. Options: Safe to use with other data, "
		"Conditionally safe to use with other data, Should not be used with other data, "
		"Unknown, Others (please specify)"
	),
	"extended_use.use_with_other_data.known_safe_datasets_or_types": (
		"List the known datasets or data types and corresponding "
		"transformations that **are safe to join or aggregate** this dataset with."
		"Format: {'dataset_or_type': '', 'summary': ''}"
	),
	"extended_use.use_with_other_data.best_practices.text": (
		"Summarize best practices for using this dataset with other datasets "
		"or data types."
	),
	"extended_use.use_with_other_data.known_unsafe_datasets_or_types": (
		"Fill this out if you selected 'Conditionally safe to use with other "
		"datasets' or 'Should not be used with other datasets': "
		"List the known datasets or data types and corresponding transformations that "
		"are **unsafe to join or aggregate** with this dataset."
		"Format: {'dataset_or_type': '', 'summary': ''}"
	),
	"extended_use.use_with_other_data.limitations_and_recommendations": (
		"Fill this out if you selected 'Conditionally safe to use with "
		"other datasets' or 'Should not be used with other datasets': "
		"Summarize limitations of the dataset that introduce foreseeable risks when the "
		"dataset is conjoined with other datasets."
	),
	"extended_use.use_with_other_data.limitations_and_recommendations.list": (
		"Format: {'limitation': '', 'summary_recommendation': ''}"
	),
	"extended_use.forking_and_sampling.safety_level": (
		"Select **one**. Options: Safe to form and/or sample, "
		"Conditionally safe to fork and/or sample, Should not be forked and/or sampled, "
		"Unknown, Others (please specify)"
	),
	"extended_use.forking_and_sampling.acceptable_sampling_methods": (
		"Select **all applicable** acceptable methods to sample this dataset."
		"Options: Cluster Sampling, Haphazard Sampling, Multi-stage sampling, "
		"Random Sampling, Retrospective Sampling, Stratified Sampling, "
		"Systematic Sampling, Weighted Sampling, Unknown, Unsampled, Others (please specify)"
	),
	"extended_use.forking_and_sampling.best_practices.text": (
		"Summarize the best practices for forking or sampling this dataset."
	),
	"extended_use.forking_and_sampling.risks_and_mitigations": (
		"Fill this out if you selected 'Conditionally safe to fork and/or "
		"sample' or 'Should not be forked and/or sampled': "
		"Summarize known or residual risks associated with forking and sampling methods "
		"when applied to the dataset."
	),
	"extended_use.forking_and_sampling.risks_and_mitigations.list": (
		"Format: {'risk': '', 'summary_mitigation': ''}"
	),
	"extended_use.forking_and_sampling.limitations_and_recommendations": (
		"Fill this out if you selected 'Conditionally safe to fork and/or "
		"sample' or 'Should not be forked and/or sample': "
		"Summarize the limitations that the dataset introduces when forking "
		"or sampling the dataset and corresponding recommendations."
	),
	"extended_use.forking_and_sampling.limitations_and_recommendations.list": (
		"Format: {'limitation': '', 'summary_recommendation': ''}"
	),
	"extended_use.use_in_ml_or_ai_systems.dataset_use_cases": (
		"Select **all applicable**. Options: Training, Testing, Validation, "
		"Development or Production Use, Fine Tuning, Others (please specify)"
	),
	"extended_use.use_in_ml_or_ai_systems.notable_feature_sets": (
		"Describe any notable feature distributions or relationships between "
		"individual instances made explicit. "
		"Include links to servers where readers can explore the data on their own."
	),
	"extended_use.use_in_ml_or_ai_systems.notable_feature_sets.exploration_demo": (
		"Link to server or demo."
	),
	"extended_use.use_in_ml_or_ai_systems.notable_feature_sets.notable_fields": (
		"Describe here. Include links, data examples, metrics, "
		"visualizations where relevant."
		"Format: {'name': '', 'description': ''}"
	),
	"extended_use.use_in_ml_or_ai_systems.usage_guidelines": (
		"Summarize usage guidelines or policies that consumers should be aware of."
	),
	"extended_use.use_in_ml_or_ai_systems.usage_guidelines.guidelines": (
		"Summarize here. Include links where necessary."
	),
	"extended_use.use_in_ml_or_ai_systems.usage_guidelines.approval_steps": (
		"Summarize here. Include links where necessary."
	),
	"extended_use.use_in_ml_or_ai_systems.usage_guidelines.reviewer": (
		"Provide the name of a reviewer for publications referencing this dataset."
	),
	"extended_use.use_in_ml_or_ai_systems.distributions": (
		" Describe the recommended splits and corresponding criteria."
	),
	"extended_use.use_in_ml_or_ai_systems.known_correlations": (
		"Summarize any known correlations with the indicated features in this dataset."
		"Format: {'fields': ['', ''], 'description': '', 'impact_on_dataset_use': '', "
        "'risks_from_correlation':'', 'notes': ''}"
	),
	"extended_use.use_in_ml_or_ai_systems.split_statistics": (
		"Provide the sizes of each split. As appropriate, provide any "
		"descriptive statistics for features"
	),
    # ── Transformations ──

	"transformations": (
		"Fill this section if any transformations were applied in the "
		"creation of your dataset."
	),
	"transformations.synopsis.types_applied": (
		"Select **all applicable** transformations that were applied to the dataset."
		"Options: Anomaly Detection, Cleaning Mismatched Values, Cleaning Missing Values, "
		"Converting Data Types, Data Aggregation, Dimensionality Reduction, "
		"Joining Input Sources, Redaction or Anonymization, Others (Please specify)"
	),
	"transformations.synopsis.fields_transformed": (
		"Provide the fields in the dataset that were transformed."
		"Format: {'transformation_type': '',"
		"'fields': [{'name': '', 'source': '', 'target': ''}],'notes': ''}"
	),
	"transformations.synopsis.libraries_methods": (
		"Provide  a description of the methods used to transform or "
		"process the dataset."
		"Format: {'transformation_type': '','method': '',"
		"'platforms': [],'results': '','notes': ''}"
	),
	"transformations.breakdown": (
		"Fill out relevant rows"
	),
	"transform.breakdown.summary": (
		"What was done? Which features or fields were affected?"
	),
	"transformations.breakdown.fields": (
		"Format: {'name': '', 'count': ''}"
	),
	"transformations.breakdown.methods": (
		"What method were used?"
	),
	"transformations.breakdown.methods.summary": (
		"Summarize here. Include links where necessary."
	),
	"transformations.breakdown.methods.platforms": (
		"Format: {'name': '', 'description': ''}"
	),
	"transformations.breakdown.comparative": (
		"Why was this method used over others? Provide comparative charts "
		"showing before and after this transformation."
	),
	"transformations.breakdown.risks.summary": (
		"What risks were introduced because of this transformation? "
		"Which risks were mitigated?"
	),
	"transformations.breakdown.risks.list": (
		"Format: {'type': '', 'description': ''}"
	),
	"transformations.breakdown.human_oversight": (
		"What human oversight measures, including additional testing, "
		"investigations and approvals were taken due to this transformation?"
	),
	"transformations.breakdown.additional_considerations": (
		"What additional considerations were made?"
	),

    # ── Annotations & Labeling ──

	"annotations_labeling": (
		"Fill this section if any human or algorithmic annotation tasks were "
        "performed in the creation of your dataset"
    ),
	"annotations_labeling.workforce_types": (
		"Select **all applicable** annotation workforce types "
		"or methods used to annotate the datase."
		"Options: Annotation Target in Data, Machine-Generated, Annotations, "
		"Human Annotations (Expert), Human Annotations (Non-Expert), "
		"Human Annotations (Employees), Human Annotations (Contractors), "
		"Human Annotations (Crowdsourcing), Human Annotations (Outsourced / Managed), "
		"Teams, Unlabeled, Others (Please specify)"
	),
	"annotations_labeling.characteristics": (
		"Describe relevant characteristics of annotations "
		"as indicated. For quality metrics, consider "
		"including accuracy, consensus accuracy, IRR, "
		"XRR at the appropriate granularity (e.g. across "
		"dataset, by annotator, by annotation, etc.)."
		"Format:{'annotation_type': '','table': [ "
		"{'metric': 'Number of unique annotations', 'number': None},"
		"{'metric': 'Total number of annotations', 'number': None},"
		"{'metric': 'Average annotations per example', 'number': None},"
		"{'metric': 'Number of annotators per example', 'number': None}, ],"
        "'caption': '', 'notes': ''}"
	),
	"annotations_labeling.descriptions": (
		"Provide descriptions of the annotations applied to "
		"the dataset. Include links and indicate platforms, tools "
		"or libraries used wherever possible."
		"Format: {'annotation_type': '','description': '',"
		"'link': '','platforms': [],'notes': ''}"
	),
	"annotations_labeling.distributions": (
		"Provide a distribution of annotations for each annotation "
		"or class of annotations using the format below."
		"Format: {'annotation_type': '','items': "
		"[{'annotations': '', 'number': 0, 'percentage': 0.0}],"
		"'caption': '','notes': ''}"
	),
	"annotations_labeling.tasks": (
		"Summarize each task type associated with annotations in the dataset."
		"Format: {'task_type': '','description': '','instructions': '',"
		"'methods': '','adjudication_policy': '','golden_questions': '',"
		"'notes': ''}"
	),
	"annotations_labeling.human_annotators": "Fill this section if human annotators were used",
	"annotations_labeling.human_annotators.descriptions": (
		"Provide a brief description for each annotator "
		"pool performing the human annotation task."
		"Format: {'annotation_type': '','task_type': '','num_annotators': '',"
		"'expertise': '','description': '','language_distribution': '',"
		"'geographic_distribution': '','annotation_instructions': '',"
		"'gold_questions': '','platforms': '','notes': ''}"
	),
	"annotations_labeling.human_annotators.tasks": (
		"Provide a brief description for each annotator pool performing the human "
		"annotation task."
		"Format: {'task_type': '','description': '','instructions': '',"
		"'methods': '','adjudication_policy': '','golden_questions': '',"
		"'notes': ''}"
	),
	"annotations_labeling.human_annotators.languages": (
		"Provide annotator distributions for each annotation type."
		"Format: {'validation_type': '','items': [{'name': '', 'percentage': 0.0}],"
		"'caption': '','notes': ''}"
	),
	"annotations_labeling.human_annotators.locations": (
		"Provide annotator distributions for each annotation type."
		"Format: {'validation_type': '','items': [{'name': '', 'percentage': 0.0}],"
		"'caption': '','notes': ''}"
	),
	"annotations_labeling.human_annotators.genders": (
		"Provide annotator distributions for each annotation type."
		"Format: {'validation_type': '','items': [{'name': '', 'percentage': 0.0}],"
		"'caption': '','notes': ''}"
	),

    # ── Validation Types ──

    "validation_types": (
		"Fill this section if the data in the dataset was validated during "
		"or after the creation of your dataset"
	),
	"validation_types.methods": (
		"Select **all applicable**. Options: Data Type Validation, Range and Constraint Validation, "
		"Code/cross-reference Validation, Structured Validation, Consistency Validation, "
		"Not Validated, Others (Please Specify)"
	),
	"validation_types.breakdowns": (
		"Provide a description of the fields and data points that were validated."
		"Format: {'validation_type': '', 'n_data_points_validated': '', "
        "'fields_validated': [], 'caption': '' }"
	),
	"validation_types.description": (
		"Provide a description of the methods used to validate the dataset."
		"Format: {'validation_type': '','method': '','platforms': [],"
		"'validation_results': '','notes': ''}"
	),
	"validation_types.description_of_human_validators": (
		"Fill this section if the dataset was validated using human validators"
	),
	"validation_types.description_of_human_validators.characteristics": (
		"Provide characteristics of the validator pool(s)."
		"Format: {'validation_type': '','unique_validators': '','n_per_validator': '',"
		"'average_cost': '','training_provided': '','expertise_required': ''}"
	),
	"validation_types.description_of_human_validators.descriptions": (
		"Provide a brief description of the validator pool(s)"
		"Format: {'validation_type': '','validator_description': '',"
		"'training_provided': '','validator_selection_criteria': '',"
		"'notes': ''}"
	),
	"validation_types.description_of_human_validators.languages": (
		"Provide validator distributions."
		"Format: {'validation_type': '','items': [],'caption': '',"
		"'notes': ''}"
	),
	"validation_types.description_of_human_validators.locations": (
		"Provide validator distributions."
		"Format: {'validation_type': '','items': [],'caption': '',"
		"'notes': ''}"
	),
	"validation_types.description_of_human_validators.genders": (
		"Provide validator distributions."
		"Format: {'validation_type': '','items': [],'caption': '',"
		"'notes': ''}"
	),

    # ── Sampling Methods ──

    "sampling_methods": (
        "Fill out the following block if your dataset employs any sampling methods."
    ),
	"sampling_methods.method_used": (
		"Select **all applicable** methods used in the creation of this dataset"
		"Options: Cluster Sampling, Haphazard Sampling, Multi-stage Sampling, "
        "Random Sampling, Retrospective Sampling, Stratified Sampling, "
        "Systematic Sampling, Weighted Sampling, Unknown, Unsampled, Others (Please specify)"
    ),
	"sampling_methods.characteristics": (
		"Provide characteristics of each sampling method used."
		"Format: {'sampling_type':'','upstream_source':'','total_data_sampled':'',"
        "'sample_size':'','threshold_applied':'','sampling_rate':'','sample_mean':'',"
        "'sample_std':'','sampling_distribution':'','sampling_variation':'',"
        "'sample_statistic':'','caption':'','notes':''}"
    ),
	"sampling_methods.sampling_criteria": (
		"Describe the criteria used to sample data from "
        "upstream sources."
		"Format: {'sampling_method': '', 'summary': ''}"
    ),

    # ── Known Applications & Benchmarks ──

    "known_applications_benchmarks.ml_applications": (
		"Provide a list of key ML tasks that the dataset has been used for."
    ),
	"known_applications_benchmarks.evaluation_results": (
		"Provide the evaluation results from models that this dataset has been used in.",
		"Format: {'model_name':'','model_card_link':'','evaluation_results':'','caption':'',"
        "'notes':''}"
    ),
	"known_applications_benchmarks.evaluation_processes": (
		" Provide a description of the evaluation process for "
        "the model's overall performance or the "
        "determination of how the dataset contributes to "
        "the model's performance."
		"Format: {'model_name':'','method_used':'','process':'',"
        "'factors':'','considerations':'','results':'','notes':''}"
    ),
	"known_applications_benchmarks.descriptions_and_statistics": (
		"Provide a description of the model(s) and "
        "task(s) that this dataset has been used in."
		"Format: {'model_name':'','model_card_link':'','model_description':'',"
        "'notes':''}"
    ),
	"known_applications_benchmarks.expected_performance_and_caveats": (
		"Provide a description of the expected performance "
        "and known caveats of the models for this dataset."
		"Format: {'model_name':'','excepected_performance':'',"
        "'known_caveats':'','notes':''}"
    ),

    # ── Terms of Art ──

    "terms_of_art": (
		"Use this space to include the expansions and definitions of any "
        "acronyms, concepts, or terms of art used across the Data Card. "
        "Use standard definitions where possible. Include the source of the definition "
        "where indicated. If you are using an interpretation, "
        "adaptation, or modification of the standard definition for the purposes of your "
        "Data Card or dataset, include your interpretation as well."
		"Format: {'term': '', 'definition': '', 'source': '', 'interpretation': ''}"
    ),

    # ── Reflections on Data ──

    "reflections_on_data": (
		"Use this space to include any additional information about the "
        "dataset that has not been captured by the Data Card. For example, "
        "does the dataset contain data that might be offensive, insulting, threatening, "
        "or might otherwise cause anxiety? If so, please contact the appropriate parties "
        "to mitigate any risks."
		"Format: {'title': '', 'notes': ''}"
    )

}
