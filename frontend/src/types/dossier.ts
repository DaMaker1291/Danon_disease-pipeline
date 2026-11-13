/**
 * Types for the candidate-dossier artifact (`artifacts/dossier.json`).
 *
 * A dossier is a design hypothesis for one molecularly-defined cancer. The
 * shape enforces two things the screen must not blur:
 *
 * 1. `readiness` is a record with `clinical_trial_eligibility: false` on every
 *    candidate, not a score that could be read as progress.
 * 2. There is no dose field, by design. `danon.cancer_dossier` fails its own
 *    build if one is added, so a view cannot render one even if a future edit
 *    tried to supply it.
 */

import type { AppArtifact } from './artifacts';

export interface DossierIndication {
  id: string;
  label: string;
  histology: string;
  driver: string;
  cns_involvement: boolean;
  cns_note: string;
  standard_of_care_note: string;
  target_expression_is_per_patient: string;
  resistance_map_complete: boolean;
  resistance_map_note: string;
}

export interface DossierTarget {
  symbol: string;
  rationale: string;
  surface: boolean;
  evidence: string;
  evidence_source: string;
  prevalence_note: string;
  prevalence_status: string;
  assay_that_would_settle_it: string;
}

export interface DossierResistanceMechanism {
  name: string;
  frequency_note: string;
  evidence: string;
  detected_by: string;
  countermeasure: string;
}

export interface DossierExperiment {
  tier: string;
  name: string;
  assay: string;
  establishes: string;
}

export interface DossierGate {
  tier: string;
  name: string;
  assay: string;
  verified: boolean;
  status: string;
}

export interface DossierReadiness {
  stage: string;
  clinical_trial_eligibility: boolean;
  verified_gates: number;
  total_gates: number;
  completion: number;
  why_not_higher: string;
  gates: DossierGate[];
}

export interface DossierCandidate {
  id: string;
  modality: string;
  name: string;
  payload: string;
  payload_kb: number;
  capacity_kb: number;
  fits_vector_capacity: boolean;
  capacity_note: string;
  promoter: string;
  delivery_route: string;
  cns_coverage: string;
  targets: string[];
  mechanism: string;
  addresses_resistance: string[];
  evidence: string;
  evidence_source: string;
  safety_flags: string[];
  personalisation_flags: string[];
  usable_under_these_constraints: boolean;
  readiness: DossierReadiness;
  required_experiments: DossierExperiment[];
  next_experiment: DossierExperiment;
}

export interface DossierSequenceLine {
  line: number;
  agent_or_design: string;
  mechanism: string;
  meets: string;
  anticipates: string;
  evidence: string;
  source: string;
}

export interface DossierPersonalisation {
  inputs_used: {
    hla_alleles: string[];
    prior_lines: string[];
    cns_lesions: number;
    hepatic_impairment: boolean;
    hsv_seropositive: boolean | null;
    prior_aav_exposure: boolean | null;
  };
  what_changed: string[];
  what_these_inputs_cannot_do: string[];
  note: string;
}

export type TriageStatus = 'detected' | 'tested_negative' | 'not_assessed';

export interface TriageAction {
  mechanism: string;
  status: TriageStatus;
  urgency: string;
  why_it_matters: string;
  evidence: string;
  next_test: string;
  what_it_changes: string;
}

export interface TriageFlag {
  flag: string;
  why: string;
  action: string;
  urgency: string;
}

export interface DossierTriage {
  profile_is_declared_example: boolean;
  profile_note: string;
  supplied: boolean;
  actions: TriageAction[];
  decisive_gaps: TriageAction[];
  urgent_flags: TriageFlag[];
  decision_summary: string;
  trial_matching: {
    status: string;
    why: string;
    what_to_do_instead: string;
    genotypes_that_are_trial_addressable: string[];
  };
  cannot: string[];
  note: string;
}

/**
 * The response of POST /api/dossier/triage: a pasted report read by the local
 * API. `status` here is the PARSER's reading, which is the same three-state
 * vocabulary the triage uses, so `not_assessed` means the text never settled
 * the mechanism -- not that it was excluded.
 *
 * `unread_lines` and `warnings` are part of the contract, not diagnostics: a
 * parser that silently dropped a line it could not read would look identical to
 * one that read everything.
 */
export interface ReportReading {
  mechanism: string;
  status: TriageStatus;
  /** The source segment the reading came from, verbatim; "" if never mentioned. */
  evidence: string;
  /** Why this status was assigned, in the parser's own words. */
  reason: string;
}

/**
 * One verdict and the bytes that produced it.
 *
 * `line_number` is 1-based into the pasted text; a gap that no line mentions
 * carries 0 and `matched_text: ''` rather than a line borrowed from elsewhere.
 * `rule` is the parser's own rule name, and for a gap it is the BASIS (an
 * insufficiency phrase, a panel listing, or nothing said at all).
 */
export interface ReportAuditEntry {
  mechanism: string;
  status: TriageStatus;
  rule: string;
  line_number: number;
  source_line: string;
  source_segment: string;
  matched_text: string;
  reason: string;
  prev: string;
  digest: string;
}

/** The sealed trail for one pasted report (see danon/audit_trail.py). */
export interface ReportAudit {
  report_sha256: string;
  n_lines: number;
  recognized: boolean;
  head: string;
  entries: ReportAuditEntry[];
  unread_lines: string[];
  warnings: string[];
  seal_algorithm: string;
  cannot_prove: string[];
  summary: {
    report_sha256: string;
    recognized: boolean;
    n_lines: number;
    n_mechanisms: number;
    n_detected: number;
    n_tested_negative: number;
    n_gaps: number;
    gap_bases: Record<string, number>;
    n_unread_lines: number;
    n_warnings: number;
    every_settled_verdict_is_traced: boolean;
    every_gap_states_its_basis: boolean;
  };
}

export interface ReportTriageResponse {
  recognized: boolean;
  refusal: string;
  note: string;
  driver_mentions: string[];
  assayed_but_unreported: string[];
  unread_lines: string[];
  warnings: string[];
  readings: ReportReading[];
  profile: {
    tested: string[];
    detected: string[];
    prior_lines: string[];
    histology_note: string;
    note: string;
  };
  triage: DossierTriage;
  /** The sealed per-verdict trail. Absent from a build that talks to no API. */
  audit?: ReportAudit;
  cannot: string[];
}

export interface CohortResult {
  study_id: string;
  label: string;
  n_samples: number;
  n_egfr_mutant_samples: number;
  resistance_variants: Record<string, { samples: number }>;
  bypass_events_among_egfr_mutant: Record<string, number>;
  map_coverage_fraction: number | null;
}

/** One row of the coverage join: what the cohorts showed, what the literature
 *  says, and whether the map names the mechanism at all. The three columns are
 *  three different questions and the table never merges them. */
export interface CohortMechanismRow {
  mechanism: string;
  named_by_map: boolean;
  cohort_samples_observed: number;
  observed_by: string[];
  evidence: string;
  detected_by: string;
  countermeasure: string;
  note: string;
}

/** One digested response behind the coverage numbers. */
export interface CohortPipelineRequest {
  url: string;
  source: string;
  payload_sha256: string;
  n_records: number | null;
}

/** Which bytes the numbers came from: the run, the source of each answer, and
 *  whether it reproduces the committed record rather than replacing it. */
export interface CohortPipelineRecord {
  status: string;
  why?: string;
  generated_utc?: string;
  offline?: boolean;
  source?: string;
  n_requests?: number;
  n_from_network?: number;
  n_from_cache?: number;
  n_cache_fallback?: number;
  requests?: CohortPipelineRequest[];
  reproduces_committed_record?: boolean | null;
  disagreements?: string[];
}

export interface DossierExternalCohort {
  status: string;
  why?: string;
  source?: string;
  generated_utc?: string;
  n_samples?: number;
  n_egfr_mutant_samples?: number;
  resistance_variants?: Record<string, number>;
  map_named_events?: number;
  map_unnamed_events?: number;
  map_coverage_fraction?: number | null;
  unnamed_by_gene?: Record<string, number>;
  reading?: string;
  cohorts?: CohortResult[];
  limits?: string[];
  mechanism_rows?: CohortMechanismRow[];
  pipeline?: CohortPipelineRecord;
  cannot_show?: string[];
  coverage_is_a_measurement: boolean;
  coverage_is_a_prevalence: boolean;
}

export interface DossierRefusal {
  field: string;
  why_refused: string;
  would_come_from: string;
  what_is_recorded_instead: string;
}

export interface DossierData {
  indication: DossierIndication;
  targets: DossierTarget[];
  resistance: DossierResistanceMechanism[];
  design_candidates: DossierCandidate[];
  sequencing: DossierSequenceLine[];
  sequencing_note: string;
  triage: DossierTriage;
  external_cohort: DossierExternalCohort;
  personalisation: DossierPersonalisation;
  readiness_summary: {
    stage: string;
    clinical_trial_eligibility: boolean;
    verified_gates: number;
    total_gates: number;
    gate_inventory_note: string;
    reason: string;
  };
  refusals: DossierRefusal[];
  cannot_establish: string[];
  cannot_be_used_for: string[];
}

export type DossierArtifact = AppArtifact<DossierData>;
