"""Phase 2 unit tests: 30 realistic radiology sentences testing negation, uncertainty,
list scope, contrast words, template normals, past mentions, laterality, and spans.
"""

from __future__ import annotations

import pytest

from src.extract import (
    EXTRACTOR_VERSION,
    aggregate_study_finding_status,
    aggregate_study_findings,
    extract_findings_from_sentence,
)


def _extract_map(sentence: str) -> dict[str, tuple[str, str]]:
    """Helper returning {finding: (status, laterality)} for a sentence."""
    mentions = extract_findings_from_sentence(sentence, sentence_start=0, uid=1)
    return {m["finding"]: (m["status"], m["laterality"]) for m in mentions}


# --- 1–6: Affirmative present findings & synonyms ---

def test_01_simple_present_right_pleural_effusion() -> None:
    res = _extract_map("Small right pleural effusion.")
    assert res["pleural_effusion"] == ("present", "right")


def test_02_bilateral_pleural_fluid_synonym() -> None:
    res = _extract_map("Bilateral pleural fluid collections are present.")
    assert res["pleural_effusion"] == ("present", "bilateral")


def test_03_costophrenic_angle_blunting_synonym() -> None:
    res = _extract_map("Blunting of the left costophrenic angle.")
    assert res["pleural_effusion"] == ("present", "left")


def test_04_present_pneumothorax_left() -> None:
    res = _extract_map("Moderate left-sided pneumothorax is noted.")
    assert res["pneumothorax"] == ("present", "left")


def test_05_present_cardiomegaly() -> None:
    res = _extract_map("Moderate cardiomegaly is present.")
    assert res["cardiomegaly"] == ("present", "unspecified")


def test_06_present_consolidation_and_atelectasis() -> None:
    res = _extract_map("Right lower lobe consolidation and bibasilar atelectasis.")
    assert res["consolidation_or_pneumonia"] == ("present", "right")
    assert res["atelectasis"] == ("present", "bilateral")


# --- 7–13: Negation cues (pre- and post-negation) ---

def test_07_pre_negation_no() -> None:
    res = _extract_map("No pneumothorax.")
    assert res["pneumothorax"] == ("absent", "unspecified")


def test_08_pre_negation_without() -> None:
    res = _extract_map("Lungs are expanded without pleural effusion.")
    assert res["pleural_effusion"] == ("absent", "unspecified")


def test_09_pre_negation_negative_for() -> None:
    res = _extract_map("Negative for focal consolidation.")
    assert res["consolidation_or_pneumonia"] == ("absent", "unspecified")


def test_10_pre_negation_absence_of_and_free_of() -> None:
    res1 = _extract_map("Absence of pneumothorax.")
    res2 = _extract_map("Pleural spaces are free of effusion.")
    assert res1["pneumothorax"][0] == "absent"
    assert res2["pleural_effusion"][0] == "absent"


def test_11_pre_negation_no_evidence_of_and_clear_of() -> None:
    res1 = _extract_map("There is no evidence of pneumonia.")
    res2 = _extract_map("Lungs are clear of infiltrate.")
    assert res1["consolidation_or_pneumonia"][0] == "absent"
    assert res2["consolidation_or_pneumonia"][0] == "absent"


def test_12_post_negation_not_seen() -> None:
    res = _extract_map("Pleural effusion is not seen.")
    assert res["pleural_effusion"][0] == "absent"


def test_13_post_negation_resolved() -> None:
    res = _extract_map("Left pleural effusion has resolved.")
    assert res["pleural_effusion"] == ("absent", "left")


# --- 14–18: List scope & contrast boundaries ---

def test_14_list_negation_covers_all_three_items() -> None:
    res = _extract_map("No focal consolidation, pleural effusion, or pneumothorax.")
    assert res["consolidation_or_pneumonia"][0] == "absent"
    assert res["pleural_effusion"][0] == "absent"
    assert res["pneumothorax"][0] == "absent"


def test_15_list_negation_stops_at_but() -> None:
    res = _extract_map(
        "No pneumothorax or pleural effusion, but there is right lower lobe consolidation."
    )
    assert res["pneumothorax"][0] == "absent"
    assert res["pleural_effusion"][0] == "absent"
    assert res["consolidation_or_pneumonia"] == ("present", "right")


def test_16_list_negation_stops_at_however() -> None:
    res = _extract_map(
        "No focal pneumonia; however, mild left pleural effusion is present."
    )
    assert res["consolidation_or_pneumonia"][0] == "absent"
    assert res["pleural_effusion"] == ("present", "left")


def test_17_list_negation_stops_at_except() -> None:
    res = _extract_map("No acute pulmonary findings except mild basilar atelectasis.")
    assert res["atelectasis"][0] == "present"


def test_18_no_suspicious_nodules_is_absent_not_uncertain() -> None:
    res = _extract_map("No suspicious nodules, pneumonia, or effusions.")
    assert res["pulmonary_nodule_or_mass"][0] == "absent"
    assert res["consolidation_or_pneumonia"][0] == "absent"
    assert res["pleural_effusion"][0] == "absent"


# --- 19–24: Uncertainty cues & pseudo-negations ---

def test_19_uncertainty_cannot_exclude() -> None:
    res = _extract_map("Cannot exclude early right lower lobe pneumonia.")
    assert res["consolidation_or_pneumonia"] == ("uncertain", "right")


def test_20_uncertainty_possible() -> None:
    res = _extract_map("Possible small left pleural effusion.")
    assert res["pleural_effusion"] == ("uncertain", "left")


def test_21_uncertainty_may_represent() -> None:
    res = _extract_map("Opacity in the left apex may represent a pulmonary nodule.")
    assert res["pulmonary_nodule_or_mass"] == ("uncertain", "left")


def test_22_uncertainty_versus_and_questionable() -> None:
    res = _extract_map("Questionable bibasilar atelectasis versus early infiltrate.")
    assert res["atelectasis"] == ("uncertain", "bilateral")
    assert res["consolidation_or_pneumonia"][0] == "uncertain"


def test_23_uncertainty_borderline_cardiomegaly() -> None:
    res = _extract_map("Borderline cardiomegaly.")
    assert res["cardiomegaly"] == ("uncertain", "unspecified")


def test_24_uncertainty_probable_and_suggest() -> None:
    res1 = _extract_map("Findings suggest left lower lobe pneumonia.")
    res2 = _extract_map("Probable right upper lobe mass.")
    assert res1["consolidation_or_pneumonia"] == ("uncertain", "left")
    assert res2["pulmonary_nodule_or_mass"] == ("uncertain", "right")


# --- 25–27: Template normal phrases ---

def test_25_template_normal_lungs_are_clear() -> None:
    mentions = extract_findings_from_sentence("The lungs are clear bilaterally.", uid=1)
    assert len(mentions) == 1
    assert mentions[0]["finding"] == "consolidation_or_pneumonia"
    assert mentions[0]["status"] == "absent"
    assert mentions[0]["is_template_normal"] is True


def test_26_template_normal_heart_size() -> None:
    mentions = extract_findings_from_sentence(
        "Heart size is within normal limits.", uid=1
    )
    assert any(
        m["finding"] == "cardiomegaly"
        and m["status"] == "absent"
        and m["is_template_normal"] is True
        for m in mentions
    )


def test_27_template_normal_cardiomediastinal_unremarkable() -> None:
    res = _extract_map("Cardio mediastinal silhouette is unremarkable.")
    assert res["cardiomegaly"] == ("absent", "unspecified")


# --- 28–31: Past mentions, false-positive guards, and character spans ---

def test_28_past_mention_previously_seen_marked_uncertain_with_flag() -> None:
    mentions = extract_findings_from_sentence(
        "Previously seen right pleural effusion.", uid=1
    )
    assert len(mentions) == 1
    assert mentions[0]["status"] == "uncertain"
    assert mentions[0]["is_past_mention"] is True
    assert mentions[0]["laterality"] == "right"


def test_29_past_mention_resolved_is_absent_with_past_flag() -> None:
    mentions = extract_findings_from_sentence(
        "Previously seen left pneumothorax has resolved.", uid=1
    )
    assert len(mentions) == 1
    assert mentions[0]["status"] == "absent"
    assert mentions[0]["is_past_mention"] is True
    assert mentions[0]["laterality"] == "left"


def test_30_pericardial_effusion_and_mass_effect_not_falsely_matched() -> None:
    res1 = _extract_map("Small pericardial effusion noted.")
    res2 = _extract_map("No midline shift or mass effect.")
    assert "pleural_effusion" not in res1
    assert "pulmonary_nodule_or_mass" not in res2


def test_31_character_span_offsets_and_version_recorded() -> None:
    full_text = "Findings: Small right pleural effusion."
    sent = "Small right pleural effusion."
    mentions = extract_findings_from_sentence(sent, sentence_start=10, section="findings", uid=99)
    assert len(mentions) == 1
    m = mentions[0]
    assert m["uid"] == 99
    assert m["extractor_version"] == EXTRACTOR_VERSION == "rules_v1.2"
    assert full_text[m["span_start"] : m["span_end"]] == m["matched_term"]


# --- 32–33: rules_v1.1 immediate 'clear ' negation cue & safety guard ---

def test_32_immediate_clear_before_finding_negates() -> None:
    res = _extract_map("Lungs are expanded and clear airspace disease.")
    assert res["consolidation_or_pneumonia"] == ("absent", "unspecified")


def test_33_clear_earlier_in_sentence_does_not_negate_later_finding() -> None:
    res = _extract_map("The lungs are clear, moderate cardiomegaly.")
    assert res["consolidation_or_pneumonia"][0] == "absent"
    assert res["cardiomegaly"] == ("present", "unspecified")


# --- 34–38: Study-level aggregation rule ---

def test_34_aggregate_not_mentioned_and_all_absent() -> None:
    assert aggregate_study_finding_status([]) == "not_mentioned"
    mentions = [
        {"finding": "pleural_effusion", "status": "absent", "is_past_mention": False},
        {"finding": "pleural_effusion", "status": "absent", "is_past_mention": False},
    ]
    assert aggregate_study_finding_status(mentions) == "absent"


def test_35_aggregate_any_non_past_present_wins() -> None:
    # Present + absent (e.g. 'Right lung is clear' + 'Left basilar airspace disease') -> present
    mentions = [
        {"finding": "consolidation_or_pneumonia", "status": "absent", "is_past_mention": False},
        {"finding": "consolidation_or_pneumonia", "status": "present", "is_past_mention": False},
    ]
    assert aggregate_study_finding_status(mentions) == "present"

    # Present + uncertain -> present
    mentions2 = [
        {"finding": "pleural_effusion", "status": "uncertain", "is_past_mention": False},
        {"finding": "pleural_effusion", "status": "present", "is_past_mention": False},
    ]
    assert aggregate_study_finding_status(mentions2) == "present"


def test_36_aggregate_all_uncertain_stays_uncertain() -> None:
    mentions = [
        {"finding": "atelectasis", "status": "uncertain", "is_past_mention": False},
        {"finding": "atelectasis", "status": "uncertain", "is_past_mention": True},
    ]
    assert aggregate_study_finding_status(mentions) == "uncertain"


def test_37_aggregate_absent_plus_uncertain_is_conflict() -> None:
    mentions = [
        {"finding": "pleural_effusion", "status": "absent", "is_past_mention": False},
        {"finding": "pleural_effusion", "status": "uncertain", "is_past_mention": False},
    ]
    assert aggregate_study_finding_status(mentions) == "conflict"


def test_38_aggregate_study_findings_tracks_contradictory_absent_and_laterality() -> None:
    mentions = [
        {
            "finding": "pleural_effusion",
            "status": "absent",
            "laterality": "right",
            "is_past_mention": False,
            "extractor_version": EXTRACTOR_VERSION,
        },
        {
            "finding": "pleural_effusion",
            "status": "present",
            "laterality": "left",
            "is_past_mention": False,
            "extractor_version": EXTRACTOR_VERSION,
        },
    ]
    agg = aggregate_study_findings(mentions)
    assert agg["pleural_effusion"]["status"] == "present"
    assert agg["pleural_effusion"]["laterality"] == "left"
    assert agg["pleural_effusion"]["has_contradictory_absent"] is True


# --- 39–47: rules_v1.2 fixes tested on real reviewed Open-I sentences ---

def test_39_cleared_resolved_no_longer_in_same_sentence_uid1909() -> None:
    # uid=1909: long list before 'have cleared'
    res = _extract_map(
        "Consolidation, atelectasis, and costophrenic XXXX blunting in the left lower lobe have cleared in the interval."
    )
    assert res["consolidation_or_pneumonia"][0] == "absent"
    assert res["atelectasis"][0] == "absent"
    # 'no longer' in same sentence
    res2 = _extract_map("Right pleural effusion is no longer seen.")
    assert res2["pleural_effusion"][0] == "absent"


def test_40_unchanged_again_noted_stable_present_vs_prior_past_uncertain() -> None:
    # uid=2477: unchanged -> present
    res_unchanged = _extract_map(
        "Relatively unchanged appearance of prominent interstitial markings with patchy bibasilar atelectasis."
    )
    assert res_unchanged["atelectasis"] == ("present", "bilateral")

    # uid=1715: again noted -> present (and post 'suggesting' is etiology, not uncertainty)
    res_again = _extract_map(
        "Dense nodule again noted in the right lower lobe suggesting a previous granulomatous process."
    )
    assert res_again["pulmonary_nodule_or_mass"] == ("present", "right")

    # uid=2071: prior -> past-uncertain
    mentions_prior = extract_findings_from_sentence(
        "XXXX nodules were identified on the prior chest CT.", uid=2071
    )
    assert len(mentions_prior) == 1
    assert mentions_prior[0]["status"] == "uncertain"
    assert mentions_prior[0]["is_past_mention"] is True


def test_41_post_finding_etiology_cues_do_not_make_finding_uncertain() -> None:
    # uid=2615: 'suggest' describes cause after nodule
    res1 = _extract_map(
        "Dense right lower lobe nodule and right hilar calcifications suggest a previous granulomatous process."
    )
    assert res1["pulmonary_nodule_or_mass"] == ("present", "right")

    # uid=498: 'concerning for' describes cancer etiology after mass
    res2 = _extract_map(
        "Large medial right upper lobe mass highly concerning for primary lung cancer."
    )
    assert res2["pulmonary_nodule_or_mass"] == ("present", "right")

    # uid=1631: 'suggestive of' after nodules
    res3 = _extract_map(
        "These small nodules are relatively dense, suggestive of chronic granulomatous disease."
    )
    assert res3["pulmonary_nodule_or_mass"][0] == "present"

    # uid=3666: 'suggestive of' after atelectasis
    res4 = _extract_map(
        "XXXX onset right basal atelectasis with airspace disease and effusion suggestive of the chest infection."
    )
    assert res4["atelectasis"] == ("present", "right")


def test_42_post_versus_still_makes_finding_uncertain_uid1088() -> None:
    # uid=1088: 'versus' after atelectasis still marks uncertain
    res = _extract_map("Mild streaky opacity lateral right lung, atelectasis versus scarring.")
    assert res["atelectasis"][0] == "uncertain"


def test_43_difficult_to_completely_exclude_uid2414() -> None:
    # uid=2414
    res = _extract_map("It would be difficult to completely exclude a superimposed pneumonia.")
    assert res["consolidation_or_pneumonia"][0] == "uncertain"


def test_44_does_not_appear_to_be_and_unlikely_absent_uid2616() -> None:
    # uid=2616
    res1 = _extract_map("Does not appear to be a hydropneumothorax or empyema.")
    assert res1["pneumothorax"][0] == "absent"

    res2 = _extract_map("Pneumonia is unlikely.")
    assert res2["consolidation_or_pneumonia"][0] == "absent"


def test_45_evaluation_limited_is_not_determinable_uid1570() -> None:
    # uid=1570
    res = _extract_map(
        "Evaluation for pneumothorax is limited due to exclusion of the superior-most pulmonary apices."
    )
    assert "pneumothorax" not in res


def test_46_non_pulmonary_mass_guards_uid9_uid533() -> None:
    # uid=9: pericardial mass, pleural mass
    res1 = _extract_map(
        "Primary differential considerations include increased size of prominent epicardial fat, pericardial mass, pleural mass or cardiac aneurysm."
    )
    assert "pulmonary_nodule_or_mass" not in res1

    # uid=533: thyroid mass
    res2 = _extract_map(
        "There is prominence of the superior mediastinum which may be partially due to patient's known thyroid mass."
    )
    assert "pulmonary_nodule_or_mass" not in res2

    # chest wall / soft tissue / breast / mediastinal mass
    res3 = _extract_map("Known breast mass and soft-tissue mass along the chest wall mass.")
    assert "pulmonary_nodule_or_mass" not in res3


def test_47_evaluation_for_nodules_desired_guard_uid1329() -> None:
    # uid=1329
    res = _extract_map(
        "However, if a full evaluation for lung nodules is desired consider XXXX for further evaluation."
    )
    assert "pulmonary_nodule_or_mass" not in res


