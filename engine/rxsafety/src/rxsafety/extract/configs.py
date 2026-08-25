"""Shipped FieldExtractor configs. The healer versions and hot-swaps these."""

from __future__ import annotations

from rxsafety.models import ContractSpec, FieldExtractorConfig
from rxsafety.extract.field import FieldExtractor

RECALL_CLASSES = ["Class I", "Class II", "Class III"]


def default_configs() -> list[FieldExtractorConfig]:
    return [
        FieldExtractorConfig(
            field_name="rxcui",
            source="rxnorm",
            locator_kind="json_path",
            locator="idGroup.rxnormId.0",
            version=1,
            semantic_signature=["rxcui", "rxnormId"],
            contract=ContractSpec(value_type="text", required=True, min_chars=1),
            document_root="",
        ),
        FieldExtractorConfig(
            field_name="boxed_warning",
            source="openfda_label",
            locator_kind="json_key",
            locator="boxed_warning",
            version=1,
            semantic_signature=["boxed warning", "warning:", "boxed"],
            contract=ContractSpec(value_type="text_list", required=False, min_chars=0),
            known_good_preview="WARNING: BLEEDING RISK Warfarin sodium can cause major or fatal bleeding",
        ),
        FieldExtractorConfig(
            field_name="contraindications",
            source="openfda_label",
            locator_kind="json_key",
            locator="contraindications",
            version=1,
            semantic_signature=["contraindication", "do not use", "should not be used"],
            contract=ContractSpec(value_type="text_list", required=False),
        ),
        FieldExtractorConfig(
            field_name="drug_interactions",
            source="openfda_label",
            locator_kind="json_key",
            locator="drug_interactions",
            version=1,
            semantic_signature=[
                "drug interactions",
                "concomitant",
                "coadministration",
                "drug interaction",
            ],
            contract=ContractSpec(value_type="text_list", required=False, min_chars=0),
            known_good_preview=(
                "7 DRUG INTERACTIONS Concomitant use of drugs that increase bleeding risk, "
                "antibiotics, antifungals"
            ),
        ),
        FieldExtractorConfig(
            field_name="warnings",
            source="openfda_label",
            locator_kind="json_key",
            locator="warnings",
            aliases=["warnings_and_cautions"],
            version=1,
            semantic_signature=["warnings", "precautions", "cautions"],
            contract=ContractSpec(value_type="text_list", required=False),
        ),
        FieldExtractorConfig(
            field_name="dosage_and_administration",
            source="openfda_label",
            locator_kind="json_key",
            locator="dosage_and_administration",
            version=1,
            semantic_signature=["dosage", "administration", "infusion", "take"],
            contract=ContractSpec(value_type="text_list", required=False),
        ),
        FieldExtractorConfig(
            field_name="route",
            source="openfda_label",
            locator_kind="json_path",
            locator="openfda.route",
            version=1,
            semantic_signature=["route", "oral", "intravenous", "subcutaneous"],
            contract=ContractSpec(value_type="text_list", required=False),
        ),
        FieldExtractorConfig(
            field_name="generic_name",
            source="openfda_label",
            locator_kind="json_path",
            locator="openfda.generic_name",
            version=1,
            semantic_signature=["generic_name"],
            contract=ContractSpec(value_type="text_list", required=False),
        ),
        FieldExtractorConfig(
            field_name="classification",
            source="openfda_enforcement",
            locator_kind="json_key",
            locator="classification",
            version=1,
            semantic_signature=["class i", "class ii", "class iii", "classification"],
            contract=ContractSpec(
                value_type="enum",
                required=True,
                allowed_values=RECALL_CLASSES,
            ),
            document_root="results.0",
        ),
        FieldExtractorConfig(
            field_name="status",
            source="openfda_enforcement",
            locator_kind="json_key",
            locator="status",
            version=1,
            semantic_signature=["ongoing", "terminated", "completed", "status"],
            contract=ContractSpec(value_type="text", required=True, min_chars=1),
            document_root="results.0",
        ),
        FieldExtractorConfig(
            field_name="reason_for_recall",
            source="openfda_enforcement",
            locator_kind="json_key",
            locator="reason_for_recall",
            version=1,
            semantic_signature=["recall", "contamination", "labeling", "sterility"],
            contract=ContractSpec(value_type="text", required=True, min_chars=5),
            document_root="results.0",
        ),
    ]


def default_extractors() -> dict[str, FieldExtractor]:
    return {cfg.field_name: FieldExtractor(cfg) for cfg in default_configs()}


def extractors_for_source(source: str, table: dict[str, FieldExtractor] | None = None) -> list[FieldExtractor]:
    table = table if table is not None else default_extractors()
    return [ext for ext in table.values() if ext.config.source == source]
