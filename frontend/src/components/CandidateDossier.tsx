/**
 * CandidateDossier — the design dossier for one molecularly-defined cancer.
 *
 * WHAT THIS SCREEN IS. A research dossier: for each construct direction, the
 * payload, the delivery route, whether that payload physically fits the vector,
 * the resistance mechanism it is aimed at, the safety flags that fire, and the
 * one assay that would turn the design into a measurement. Beside it, the
 * resistance-aware sequence of mechanism classes, the targets with the evidence
 * behind each, and every field this repository refuses to fill.
 *
 * WHAT IT IS NOT. A protocol. There is no dose on this screen because the
 * artifact has no dose field — `danon.cancer_dossier.forbidden_output_audit`
 * fails the build if one is ever added. The readiness row is not a progress bar:
 * every candidate sits at the same in-silico baseline with zero verified gates,
 * because nothing here has been dosed in a cell, an animal or a human.
 *
 * WHY THE CANDIDATES ARE NOT RANKED. They differ in class, manufacturing route
 * and regulatory path, so a ranking would invent a common scale. The screen
 * shows what each one is for, what blocks it for these constraints, and what it
 * would take to find out — and lets the reader compare on those terms.
 */
import React, { useMemo, useState } from 'react';
import { artifactStamp, useArtifact } from '../utils/artifacts';
import { tierInfo } from '../utils/evidenceTier';
import { DataTable, Panel } from './ui';
import type {
  DossierCandidate,
  DossierData,
  DossierExperiment,
  DossierExternalCohort,
  DossierRefusal,
  CohortPipelineRecord,
  DossierTriage,
  ReportAudit,
  ReportTriageResponse,
  TriageStatus,
} from '../types/dossier';

/** Evidence tier as a chip. The tone comes from the shared vocabulary, never
 *  from the value being good news — `unknown` is not painted green. */
function TierChip({ tier }: { tier: string }) {
  const info = tierInfo(tier);
  return (
    <span className={`chip chip-tier-${info.tone}`} title={info.source}>
      {info.label}
    </span>
  );
}

function isBlocking(flag: string): boolean {
  return flag.startsWith('BLOCKING');
}

/** The payload-versus-capacity meter. A non-vector reports no capacity at all,
 *  so it gets a sentence instead of a bar — an empty bar would read as "fits". */
function FitMeter({ c }: { c: DossierCandidate }) {
  if (c.capacity_kb <= 0) {
    return <div className="dossier-note">{c.capacity_note}</div>;
  }
  const pct = Math.min(100, (c.payload_kb / c.capacity_kb) * 100);
  return (
    <div>
      <div className="dossier-fit">
        <span
          className={`dossier-fit-bar${c.fits_vector_capacity ? '' : ' dossier-fit-over'}`}
          style={{ width: `${pct}%` }}
        />
      </div>
      <div className="dossier-note">
        {c.payload_kb.toFixed(1)} kb of {c.capacity_kb.toFixed(1)} kb capacity ·{' '}
        {c.fits_vector_capacity ? 'fits' : 'EXCEEDS — needs a dual-vector strategy'}
      </div>
    </div>
  );
}

function FlagList({ flags, empty }: { flags: string[]; empty: string }) {
  if (!flags.length) return <div className="dossier-note">{empty}</div>;
  return (
    <ul className="dossier-flags">
      {flags.map((f) => (
        <li key={f} className={isBlocking(f) ? 'dossier-flag-blocking' : undefined}>
          {f}
        </li>
      ))}
    </ul>
  );
}

function ExperimentRow({ e }: { e: DossierExperiment }) {
  return (
    <tr>
      <td style={{ color: 'var(--text3)', fontSize: 11, whiteSpace: 'nowrap' }}>{e.tier}</td>
      <td style={{ textAlign: 'left' }}>{e.name}</td>
      <td style={{ textAlign: 'left', color: 'var(--text2)' }}>{e.assay}</td>
      <td style={{ textAlign: 'left', color: 'var(--text2)' }}>{e.establishes}</td>
    </tr>
  );
}

/** The three states a mechanism can be in. `not tested` is painted in the
 *  warning colour and `tested, negative` is not: a report that never looked for
 *  C797S is not a C797S-negative tumour, and the difference decides the next
 *  line. */
const TRIAGE_STATUS: Record<TriageStatus, { label: string; cls: string }> = {
  detected: { label: 'detected — act on it', cls: 'dossier-status-act' },
  not_assessed: { label: 'not tested — the gap', cls: 'dossier-status-gap' },
  tested_negative: { label: 'tested, negative', cls: 'dossier-status-clear' },
};

function TriagePanel({ t, live }: { t: DossierTriage; live?: boolean }) {
  return (
    <Panel
      title={
        live
          ? 'Escape triage — live, from the report you supplied'
          : 'Escape triage — what the report does and does not settle'
      }
      sub={
        live
          ? 'Computed by the local API from the text in the box above. Same rule as the example: a mechanism the report never tested is a gap, not a negative.'
          : t.note
      }
    >
      {t.profile_is_declared_example && (
        <div className="dossier-example">
          <strong>Declared example, not this patient.</strong> {t.profile_note}
        </div>
      )}

      <div className="dossier-triage-summary">{t.decision_summary}</div>

      {t.urgent_flags.length > 0 && (
        <div className="dossier-urgent">
          <div className="dossier-kicker">time-critical</div>
          {t.urgent_flags.map((f) => (
            <div key={f.flag} className="dossier-urgent-item">
              <div className="dossier-urgent-head">
                <span className="chip chip-warn">{f.urgency}</span>
                <span className="dossier-urgent-flag">{f.flag}</span>
              </div>
              <div className="dossier-urgent-why">{f.why}</div>
              <div className="dossier-urgent-action">{f.action}</div>
            </div>
          ))}
        </div>
      )}

      <DataTable
        minWidth={880}
        head={['mechanism', 'in this report', 'urgency', 'the test that answers it', 'what it changes']}
        rows={t.actions.map((a) => [
          <div key={a.mechanism}>
            <div>{a.mechanism}</div>
            <div style={{ color: 'var(--text3)', fontSize: 11 }}>{a.why_it_matters}</div>
          </div>,
          <span key={`s-${a.mechanism}`} className={`dossier-status ${TRIAGE_STATUS[a.status].cls}`}>
            {TRIAGE_STATUS[a.status].label}
          </span>,
          a.urgency,
          <span key={`t-${a.mechanism}`} style={{ textAlign: 'right' }}>{a.next_test}</span>,
          <span key={`c-${a.mechanism}`} style={{ textAlign: 'right' }}>{a.what_it_changes}</span>,
        ])}
      />

      <div className="dossier-trial">
        <div className="dossier-kicker">trial matching — {t.trial_matching.status}</div>
        <div className="dossier-note">{t.trial_matching.why}</div>
        <div className="dossier-note" style={{ marginTop: 4 }}>
          instead: {t.trial_matching.what_to_do_instead}
        </div>
        {t.trial_matching.genotypes_that_are_trial_addressable.length > 0 && (
          <div className="dossier-chips" style={{ marginTop: 8 }}>
            {t.trial_matching.genotypes_that_are_trial_addressable.map((g) => (
              <span key={g} className="chip chip-tier-neutral">{g}</span>
            ))}
          </div>
        )}
      </div>

      <ul className="dossier-flags" style={{ marginTop: 14 }}>
        {t.cannot.map((s) => (
          <li key={s}>{s}</li>
        ))}
      </ul>
    </Panel>
  );
}

/**
 * A real report, pasted and read.
 *
 * This is the half the dossier was missing: the triage could be read but not
 * used, because the only profile the record carried was a declared example.
 * The box sends text to the local API and gets back the same three-state
 * reading — with the parser's own lines, warnings and unread text kept on
 * screen, so a line it could not understand is visible rather than silently
 * absent from the answer.
 *
 * The flags are checkboxes, not text inference: "new CNS symptoms" is a
 * clinical assessment, and reading it out of a pathology sentence would put a
 * same-week flag on a patient because of a phrase.
 */
function IntakeFlag({
  label, checked, onChange, hint,
}: { label: string; checked: boolean; onChange: (v: boolean) => void; hint: string }) {
  return (
    <label className="dossier-intake-flag" title={hint}>
      <input type="checkbox" checked={checked} onChange={(e) => onChange(e.target.checked)} />
      {label}
    </label>
  );
}

function ReportIntake({ onResult }: { onResult: (r: ReportTriageResponse | null) => void }) {
  const [text, setText] = useState('');
  const [prior3g, setPrior3g] = useState(false);
  const [cns, setCns] = useState(false);
  const [rapid, setRapid] = useState(false);
  const [lm, setLm] = useState(false);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<ReportTriageResponse | null>(null);

  const tooShort = text.trim().length < 20;

  const read = async () => {
    setBusy(true);
    setError(null);
    try {
      const res = await fetch('/api/dossier/triage', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          report_text: text,
          prior_third_generation_tki: prior3g,
          new_cns_symptoms: cns,
          rapid_progression: rapid,
          leptomeningeal_suspected: lm,
        }),
      });
      if (!res.ok) throw new Error((await res.text()).slice(0, 300) || `HTTP ${res.status}`);
      const payload: ReportTriageResponse = await res.json();
      setResult(payload);
      onResult(payload);
    } catch (e: any) {
      setResult(null);
      onResult(null);
      setError(e?.message || 'the intake endpoint did not answer');
    } finally {
      setBusy(false);
    }
  };

  const clear = () => {
    setResult(null);
    setError(null);
    onResult(null);
  };

  return (
    <Panel
      title="Read a real report — paste the molecular result"
      sub="The triage below is a declared example until you put text here. This box reads an actual NGS, FISH or ctDNA report and returns the triage for THAT text. Nothing is uploaded or stored: the parser runs in the local API, in memory, and keeps no copy."
    >
      <div className="input-group">
        <label htmlFor="report-text">molecular report text</label>
        <textarea
          id="report-text"
          value={text}
          onChange={(e) => setText(e.target.value)}
          placeholder={'EGFR exon 19 deletion detected.\nMET amplification: detected (MET/CEP7 3.4).\nT790M not detected.\nC797S: not tested.'}
          style={{ minHeight: 130 }}
        />
      </div>

      <div className="dossier-intake-flags">
        <IntakeFlag
          label="prior third-generation TKI"
          checked={prior3g}
          onChange={setPrior3g}
          hint="Changes one urgent flag: rapid progression on a third-generation TKI implies an untested on-target escape or a lineage change."
        />
        <IntakeFlag
          label="new CNS symptoms"
          checked={cns}
          onChange={setCns}
          hint="Not inferred from the text. Adds the same-week 'contrast MRI before any systemic change' flag."
        />
        <IntakeFlag
          label="rapid progression"
          checked={rapid}
          onChange={setRapid}
          hint="Used only with the prior-line flag, to raise the repeat-biopsy action."
        />
        <IntakeFlag
          label="suspected leptomeningeal disease"
          checked={lm}
          onChange={setLm}
          hint="Changes the route as well as the drug; raises the brain-and-spine imaging flag."
        />
      </div>

      <div className="dossier-intake-actions">
        <button className="btn btn-run" disabled={busy || tooShort} onClick={read}>
          {busy ? 'reading…' : 'Read this report'}
        </button>
        {result && (
          <button className="btn btn-outline" onClick={clear}>
            Back to the recorded example
          </button>
        )}
      </div>

      {error && (
        <div className="dossier-intake-error">
          <strong>The parser runs in the local API.</strong> Without it this screen keeps the
          recorded example rather than guessing at the text: start it with{' '}
          <code>uvicorn api_server:app --port 8000</code> and paste again.
          <div className="dossier-note" style={{ marginTop: 6, color: 'var(--warning)' }}>
            {error}
          </div>
        </div>
      )}

      {result && !result.recognized && (
        <div className="dossier-example">
          <strong>Not read as a report.</strong> {result.refusal}
        </div>
      )}

      {result && result.recognized && (
        <>
          {result.driver_mentions.length > 0 && (
            <div className="dossier-chips" style={{ marginBottom: 10 }}>
              <span className="dossier-kicker">driver seen</span>
              {result.driver_mentions.map((d) => (
                <span key={d} className="chip chip-real">{d}</span>
              ))}
            </div>
          )}

          <div className="dossier-kicker" style={{ marginTop: 12 }}>
            what the text says, mechanism by mechanism
          </div>
          <DataTable
            minWidth={880}
            head={['mechanism', 'the text says', 'the line it came from', 'why']}
            rows={result.readings.map((r) => [
              r.mechanism,
              <span
                key={`s-${r.mechanism}`}
                className={`dossier-status ${TRIAGE_STATUS[r.status].cls}`}
              >
                {TRIAGE_STATUS[r.status].label}
              </span>,
              <span
                key={`e-${r.mechanism}`}
                style={{ color: 'var(--text2)', fontSize: 11, textAlign: 'left', display: 'block' }}
              >
                {r.evidence || '—'}
              </span>,
              <span
                key={`w-${r.mechanism}`}
                style={{ color: 'var(--text3)', fontSize: 11, textAlign: 'left', display: 'block' }}
              >
                {r.reason}
              </span>,
            ])}
          />

          {result.audit && <AuditTrailPanel audit={result.audit} />}

          {result.assayed_but_unreported.length > 0 && (
            <div className="dossier-note" style={{ marginTop: 10 }}>
              <b>Named as assayed with no result beside it — a gap, not a negative:</b>{' '}
              {result.assayed_but_unreported.join('; ')}
            </div>
          )}

          {result.warnings.length > 0 && (
            <ul className="dossier-flags" style={{ marginTop: 10 }}>
              {result.warnings.map((w) => (
                <li key={w}>{w}</li>
              ))}
            </ul>
          )}

          {result.unread_lines.length > 0 && (
            <div className="dossier-intake-unread">
              <div className="dossier-kicker">
                not understood — read these lines yourself, they were NOT dropped
              </div>
              <ul className="dossier-flags">
                {result.unread_lines.map((l) => (
                  <li key={l}>{l}</li>
                ))}
              </ul>
            </div>
          )}
        </>
      )}
    </Panel>
  );
}

/**
 * Every verdict, and the line of the pasted text it came from.
 *
 * This is the screen's actual contribution, so it is not a debug view: a
 * `detected` verdict opens against the phrase that produced it, and a
 * `not_assessed` verdict opens against the insufficiency phrasing — or against
 * the statement that no line mentioned the mechanism at all, which is a
 * different thing from a negative result and is labeled as such.
 *
 * The chain head is shown because the trail is tamper-EVIDENT, not true. The
 * browser cannot recompute a SHA-256 chain over Python's canonical JSON, and a
 * client-side re-implementation would be a second definition of the seal, so
 * the screen prints the digest and names the command that verifies it instead
 * of showing a checkmark it did not earn.
 */
function AuditTrailPanel({ audit }: { audit: ReportAudit }) {
  const s = audit.summary;
  return (
    <div style={{ marginTop: 16 }}>
      <div className="dossier-kicker">
        audit trail — every verdict, the line it came from, and the words that decided it
      </div>
      <DataTable
        minWidth={960}
        head={['mechanism', 'verdict', 'line', 'the words that decided it', 'basis']}
        rows={audit.entries.map((e) => [
          e.mechanism,
          <span
            key={`v-${e.mechanism}`}
            className={`dossier-status ${TRIAGE_STATUS[e.status].cls}`}
          >
            {TRIAGE_STATUS[e.status].label}
          </span>,
          <span key={`l-${e.mechanism}`} className="mono" style={{ fontSize: 11 }}>
            {e.line_number > 0 ? e.line_number : '—'}
          </span>,
          <span
            key={`m-${e.mechanism}`}
            style={{ color: 'var(--text2)', fontSize: 11, textAlign: 'left', display: 'block' }}
          >
            {e.matched_text ? `“${e.matched_text}”` : 'no line mentions it — a gap because nothing was said'}
          </span>,
          <span
            key={`b-${e.mechanism}`}
            style={{ color: 'var(--text3)', fontSize: 11, textAlign: 'left', display: 'block' }}
          >
            {e.rule}
          </span>,
        ])}
      />

      <div className="dossier-note" style={{ marginTop: 8 }}>
        {s.n_mechanisms} verdicts over {s.n_lines} line(s) of the text you pasted.{' '}
        <span className={s.every_settled_verdict_is_traced ? 'chip chip-real' : 'chip chip-warn'}>
          {s.every_settled_verdict_is_traced
            ? 'every settled verdict traces to a line'
            : 'a settled verdict has NO line behind it'}
        </span>{' '}
        <span className={s.every_gap_states_its_basis ? 'chip chip-real' : 'chip chip-warn'}>
          {s.every_gap_states_its_basis
            ? 'every gap states its basis'
            : 'a gap states no basis'}
        </span>{' '}
        Gaps: {s.gap_bases.insufficiency ?? 0} insufficiency phrasing,{' '}
        {s.gap_bases.panel_listing ?? 0} panel listing,{' '}
        {s.gap_bases.never_mentioned ?? 0} never mentioned.
      </div>

      <details className="dossier-sources">
        <summary>
          sealed chain — head <code>{audit.head.slice(0, 16)}…</code> over report{' '}
          <code>{audit.report_sha256.slice(0, 16)}…</code>
        </summary>
        <div className="dossier-note" style={{ marginTop: 6 }}>
          {audit.seal_algorithm}. Re-verify with{' '}
          <code>python -m danon.audit_trail --verify</code>. A seal makes the trail
          tamper-evident; it does not make it true — {audit.cannot_prove[0]}
        </div>
      </details>
    </div>
  );
}

/** The external check, rendered as what it is: a coverage measurement on real
 *  tumours, not a prevalence estimate and not an efficacy result. The residual
 *  is drawn in the warning colour because it is the part the map still misses. */
function CohortPanel({ e }: { e: DossierExternalCohort }) {
  if (e.status !== 'recorded') {
    return (
      <Panel title="External check — not recorded" sub={e.why}>
        <div className="dossier-note">
          The cohort record is not committed, so this screen shows no external numbers
          rather than a plausible substitute.
        </div>
      </Panel>
    );
  }

  const named = e.map_named_events ?? 0;
  const unnamed = e.map_unnamed_events ?? 0;
  const total = named + unnamed || 1;
  const pct = ((e.map_coverage_fraction ?? 0) * 100).toFixed(1);

  return (
    <Panel
      title="External check — this map against real patient sequencing"
      sub={e.reading}
    >
      <div className="dossier-coverage">
        <span className="dossier-coverage-named" style={{ width: `${(named / total) * 100}%` }} />
        <span className="dossier-coverage-gap" style={{ width: `${(unnamed / total) * 100}%` }} />
      </div>
      <div className="dossier-note" style={{ marginBottom: 12 }}>
        {pct}% of the observed EGFR-mutant bypass events map to a mechanism this dossier
        names; {unnamed} do not. The ratio is measured on these cohorts, not in the disease.
      </div>

      <DataTable
        minWidth={760}
        head={['cohort', 'samples', 'EGFR-mutant', 'T790M', 'C797S', 'map coverage']}
        rows={(e.cohorts ?? []).map((c) => [
          <div key={c.study_id}>
            <div>{c.study_id}</div>
            <div style={{ color: 'var(--text3)', fontSize: 11 }}>{c.label}</div>
          </div>,
          c.n_samples,
          c.n_egfr_mutant_samples,
          c.resistance_variants.T790M?.samples ?? 0,
          c.resistance_variants.C797S?.samples ?? 0,
          c.map_coverage_fraction === null
            ? '—'
            : `${(c.map_coverage_fraction * 100).toFixed(1)}%`,
        ])}
      />

      {e.unnamed_by_gene && Object.keys(e.unnamed_by_gene).length > 0 && (
        <div style={{ marginTop: 12 }}>
          <div className="dossier-kicker">still unnamed — a measured gap, not rounded away</div>
          <div className="dossier-chips">
            {Object.entries(e.unnamed_by_gene).map(([gene, n]) => (
              <span key={gene} className="chip chip-warn">{gene} · {n}</span>
            ))}
          </div>
        </div>
      )}

      {(e.mechanism_rows ?? []).length > 0 && (
        <div style={{ marginTop: 16 }}>
          <div className="dossier-kicker">
            each mechanism: what the cohorts showed, what the literature says, and
            whether the map names it at all
          </div>
          <DataTable
            minWidth={820}
            head={['mechanism', 'in cohort', 'published tier', 'in map', 'countermeasure in the map']}
            rows={(e.mechanism_rows ?? []).map((m) => [
              <div key={m.mechanism}>
                <div>{m.mechanism}</div>
                {m.note && (
                  <div style={{ color: 'var(--text3)', fontSize: 11 }}>{m.note}</div>
                )}
              </div>,
              m.cohort_samples_observed,
              <TierChip key={`${m.mechanism}-tier`} tier={m.evidence} />,
              m.named_by_map ? (
                <span key={`${m.mechanism}-map`} className="chip">named</span>
              ) : (
                <span key={`${m.mechanism}-map`} className="chip chip-warn">
                  NOT named
                </span>
              ),
              m.countermeasure || (
                <span key={`${m.mechanism}-cm`} style={{ color: 'var(--text3)' }}>
                  none attached
                </span>
              ),
            ])}
          />
          <div className="dossier-note" style={{ marginTop: 8 }}>
            The three columns are three different questions. “in cohort” is a count in
            the selected series above, not a prevalence. “published tier” is the
            literature vocabulary, not a finding of this repository. “NOT named” rows
            are the measured gap: the event occurs and the map has no mechanism for it.
          </div>
        </div>
      )}

      {e.pipeline && <PipelineSources p={e.pipeline} />}

      <ul className="dossier-flags" style={{ marginTop: 14 }}>
        {(e.limits ?? []).map((s) => (
          <li key={s}>{s}</li>
        ))}
        {(e.cannot_show ?? []).map((s) => (
          <li key={s}>{s}</li>
        ))}
      </ul>
    </Panel>
  );
}

/** Where the cohort numbers came from. The record names the source of every
 *  answer, so a cache replay cannot pass for a fetch, and the reproduced / not
 *  reproduced verdict is shown rather than the run replacing the committed
 *  record by being newer. */
function PipelineSources({ p }: { p: CohortPipelineRecord }) {
  if (p.status !== 'recorded') {
    return (
      <div className="dossier-note" style={{ marginTop: 14 }}>
        No pipeline record is committed, so these numbers rest on one undated JSON
        with no response digests behind it. {p.why}
      </div>
    );
  }

  const verdict =
    p.reproduces_committed_record === null
      ? 'the committed record was not compared'
      : p.reproduces_committed_record
        ? 'reproduces the committed record field for field'
        : `DOES NOT reproduce the committed record: ${(p.disagreements ?? []).join('; ')}`;

  return (
    <div style={{ marginTop: 14 }}>
      <div className="dossier-kicker">where these numbers came from</div>
      <div className="dossier-note">
        Re-derived {p.generated_utc} from {p.n_requests} cBioPortal responses —{' '}
        {p.n_from_network} from the network, {p.n_from_cache} from cache,{' '}
        {p.n_cache_fallback} from cache after a failed fetch. The run {verdict}.
      </div>
      <details className="dossier-sources">
        <summary>{p.n_requests} digested responses</summary>
        <ul className="dossier-flags">
          {(p.requests ?? []).map((r) => (
            <li key={r.payload_sha256}>
              <code>{r.url.replace('https://www.cbioportal.org/api/', '')}</code>{' '}
              — {r.source}, {r.n_records ?? '—'} record(s), sha256{' '}
              {r.payload_sha256.slice(0, 12)}…
            </li>
          ))}
        </ul>
      </details>
    </div>
  );
}

function RefusalCard({ r }: { r: DossierRefusal }) {
  return (
    <div className="dossier-refusal">
      <div className="dossier-refusal-field">{r.field}</div>
      <p className="dossier-refusal-why">{r.why_refused}</p>
      <div className="dossier-refusal-meta">
        would come from: {r.would_come_from}
      </div>
      <div className="dossier-refusal-meta">
        recorded instead: {r.what_is_recorded_instead}
      </div>
    </div>
  );
}

export default function CandidateDossier() {
  const { artifact, loading, error } = useArtifact<DossierData>('dossier');
  const [selected, setSelected] = useState<string | null>(null);
  // Set only by a successful read of a pasted report. Null means the screen is
  // showing the recorded declared example, which it says out loud.
  const [live, setLive] = useState<ReportTriageResponse | null>(null);

  const data = artifact?.data ?? null;
  const candidates = data?.design_candidates ?? [];
  const active = useMemo(
    () => candidates.find((c) => c.id === selected) ?? candidates[0] ?? null,
    [candidates, selected],
  );

  if (loading) {
    return <div className="panel glass">Loading the recorded dossier…</div>;
  }
  if (error || !data) {
    return (
      <div className="panel glass">
        <div className="panel-title">No dossier artifact</div>
        <p style={{ color: 'var(--text2)', lineHeight: 1.6 }}>
          {error ?? 'The dossier artifact is missing.'}
        </p>
      </div>
    );
  }

  const summary = data.readiness_summary;

  return (
    <div className="dossier">
      {/* The verdict, before any candidate is read: what this file is, and the
          two facts that bound every card below it. */}
      <section className="panel glass dossier-verdict">
        <div className="dossier-verdict-main">
          <div className="dossier-kicker">indication</div>
          <h3 className="dossier-verdict-title">{data.indication.label}</h3>
          <div className="dossier-verdict-driver">{data.indication.driver}</div>
          <div className="dossier-verdict-soc">{data.indication.standard_of_care_note}</div>
        </div>
        <div className="dossier-verdict-facts">
          <div>
            <div className="dossier-kicker">readiness</div>
            <div className="dossier-fact">{summary.stage}</div>
          </div>
          <div>
            <div className="dossier-kicker">verified gates</div>
            <div className="dossier-fact" title={summary.gate_inventory_note}>
              {summary.verified_gates} of {summary.total_gates}
            </div>
          </div>
          <div>
            <div className="dossier-kicker">clinical trial eligibility</div>
            <div className="dossier-fact dossier-fact-stop">
              {summary.clinical_trial_eligibility ? 'true' : 'FALSE'}
            </div>
          </div>
          <div className="dossier-fact-note">{summary.reason}</div>
        </div>
      </section>

      {data.indication.cns_involvement && (
        <section className="panel glass dossier-cns">
          <div className="panel-title">The compartment that defines this indication</div>
          <p className="dossier-cns-text">{data.indication.cns_note}</p>
          <p className="dossier-note">
            Every candidate below is scored on whether it reaches that compartment, and a
            design with no CNS coverage carries the flag rather than a clean sheet.
          </p>
        </section>
      )}

      <Panel
        title="Design candidates — compared on fit, reach and evidence"
        sub="Not ranked. These differ in modality, manufacturing and regulatory class, so a single ordering would invent a scale that does not exist. Select one to read its construct, its flags and the assay that would move it."
      >
        <DataTable
          minWidth={720}
          head={['candidate', 'class', 'payload fits', 'CNS coverage', 'evidence', 'for these constraints']}
          rows={candidates.map((c) => [
            <button
              key={c.id}
              className={`dossier-link ${active?.id === c.id ? 'active' : ''}`}
              onClick={() => setSelected(c.id)}
            >
              {c.name}
            </button>,
            c.modality,
            c.capacity_kb > 0 ? (
              c.fits_vector_capacity ? (
                <span className="chip chip-real">fits</span>
              ) : (
                <span className="chip chip-warn">exceeds</span>
              )
            ) : (
              <span className="chip">n/a</span>
            ),
            <span className="dossier-clip" title={c.cns_coverage}>
              {c.cns_coverage.split('—')[0].trim()}
            </span>,
            <TierChip key={`${c.id}-tier`} tier={c.evidence} />,
            c.usable_under_these_constraints ? (
              <span className="chip">open</span>
            ) : (
              <span className="chip chip-warn">blocked</span>
            ),
          ])}
        />
        <div className="dossier-note" style={{ marginTop: 10 }}>
          “open” means the construct fits its vector and no constraint blocks it. It does not
          mean the candidate works, or that it is the one to build.
        </div>
      </Panel>

      {active && (
        <section className="panel glass">
          <div className="dossier-card-head">
            <div>
              <div className="dossier-kicker">{active.modality}</div>
              <h3 className="dossier-card-title">{active.name}</h3>
            </div>
            <div className="dossier-card-chips">
              <TierChip tier={active.evidence} />
              {active.capacity_kb > 0 && (
                <span className={`chip ${active.fits_vector_capacity ? 'chip-real' : 'chip-warn'}`}>
                  {active.fits_vector_capacity ? 'payload fits' : 'payload exceeds capacity'}
                </span>
              )}
              {!active.usable_under_these_constraints && (
                <span className="chip chip-warn">blocked by constraints</span>
              )}
            </div>
          </div>

          <p className="dossier-card-mechanism">{active.mechanism}</p>
          <div className="dossier-note" style={{ marginBottom: 14 }}>
            evidence: {active.evidence_source}
          </div>

          <div className="dossier-field-grid">
            <div>
              <div className="dossier-kicker">payload</div>
              <div className="dossier-field">{active.payload}</div>
              <FitMeter c={active} />
            </div>
            <div>
              <div className="dossier-kicker">promoter</div>
              <div className="dossier-field">{active.promoter}</div>
            </div>
            <div>
              <div className="dossier-kicker">delivery route</div>
              <div className="dossier-field">{active.delivery_route}</div>
            </div>
            <div>
              <div className="dossier-kicker">CNS coverage</div>
              <div className="dossier-field">{active.cns_coverage}</div>
            </div>
            <div>
              <div className="dossier-kicker">targets</div>
              <div className="dossier-chips">
                {active.targets.map((t) => (
                  <span key={t} className="chip">{t}</span>
                ))}
              </div>
            </div>
            <div>
              <div className="dossier-kicker">resistance addressed</div>
              <div className="dossier-chips">
                {active.addresses_resistance.map((r) => (
                  <span key={r} className="chip chip-tier-neutral">{r}</span>
                ))}
              </div>
            </div>
          </div>

          <div className="dossier-two">
            <div>
              <div className="dossier-kicker">safety flags — risks to test, not risks cleared</div>
              <FlagList flags={active.safety_flags} empty="no class-level flag recorded" />
            </div>
            <div>
              <div className="dossier-kicker">what these constraints change</div>
              <FlagList
                flags={active.personalisation_flags}
                empty="no constraint in this record changes this candidate"
              />
            </div>
          </div>

          <div className="dossier-next">
            <div className="dossier-kicker">the one assay that would change this</div>
            <div className="dossier-next-name">{active.next_experiment.name}</div>
            <div className="dossier-next-assay">{active.next_experiment.assay}</div>
            <div className="dossier-note">would establish: {active.next_experiment.establishes}</div>
          </div>

          <div className="dossier-kicker" style={{ marginTop: 18 }}>
            readiness — {active.readiness.verified_gates} of {active.readiness.total_gates} gates
            verified
          </div>
          <div className="dossier-note" style={{ marginBottom: 10 }}>
            {active.readiness.stage} · clinical trial eligibility:{' '}
            {active.readiness.clinical_trial_eligibility ? 'true' : 'false'} —{' '}
            {active.readiness.why_not_higher}
          </div>
          <DataTable
            minWidth={720}
            head={['tier', 'gate', 'assay', 'what it establishes']}
            rows={active.required_experiments.map((e) => [
              e.tier,
              e.name,
              e.assay,
              e.establishes,
            ])}
          />
        </section>
      )}

      <ReportIntake onResult={setLive} />

      <TriagePanel t={live?.triage ?? data.triage} live={live !== null} />

      <Panel
        title="Resistance-aware sequence"
        sub={`${data.sequencing_note}. Each line names the escape it is chosen against and the escape it invites; a line with no anticipated escape would be a durability claim this repository cannot make.`}
      >
        <DataTable
          minWidth={860}
          head={['line', 'mechanism class', 'meets', 'anticipates', 'evidence']}
          rows={data.sequencing.map((s) => [
            <span style={{ fontVariantNumeric: 'tabular-nums' }}>{s.line}</span>,
            <div>
              <div style={{ color: 'var(--text)' }}>{s.agent_or_design}</div>
              <div style={{ color: 'var(--text3)', fontSize: 11 }}>{s.source}</div>
            </div>,
            s.meets,
            s.anticipates,
            <TierChip key={`seq-${s.line}`} tier={s.evidence} />,
          ])}
        />
      </Panel>

      <Panel
        title="Targets — and the assay each one needs"
        sub={`${data.indication.target_expression_is_per_patient} The prevalence column is a published cohort range, never a measurement of one patient.`}
      >
        <DataTable
          minWidth={860}
          head={['target', 'surface', 'evidence', 'prevalence', 'assay that settles it']}
          rows={data.targets.map((t) => [
            <div>
              <div>{t.symbol}</div>
              <div style={{ color: 'var(--text3)', fontSize: 11 }}>{t.evidence_source}</div>
            </div>,
            t.surface ? 'yes' : 'intracellular',
            <TierChip key={`t-${t.symbol}`} tier={t.evidence} />,
            <div style={{ textAlign: 'right' }}>
              <div>{t.prevalence_note}</div>
              <div style={{ color: 'var(--text3)', fontSize: 11 }}>{t.prevalence_status}</div>
            </div>,
            t.assay_that_would_settle_it,
          ])}
        />
      </Panel>

      <CohortPanel e={data.external_cohort} />

      <Panel
        title="Resistance map"
        sub={`${data.indication.resistance_map_note} A mechanism that is missing from this table is missing from the list, not absent from the disease.`}
      >
        <DataTable
          minWidth={820}
          head={['mechanism', 'evidence', 'detected by', 'countermeasure']}
          rows={data.resistance.map((r) => [
            <div>
              <div>{r.name}</div>
              <div style={{ color: 'var(--text3)', fontSize: 11 }}>{r.frequency_note}</div>
            </div>,
            <TierChip key={`r-${r.name}`} tier={r.evidence} />,
            r.detected_by,
            r.countermeasure,
          ])}
        />
      </Panel>

      <div className="dossier-two">
        <Panel
          title="Refused — fields with no source in this repository"
          sub="Each refusal names the study that would produce the number. A dossier that filled these in would be a fabrication with a patient at the end of it."
        >
          {data.refusals.map((r) => (
            <RefusalCard key={r.field} r={r} />
          ))}
        </Panel>

        <div>
          <Panel title="What no dossier can establish">
            <ul className="overview-list">
              {data.cannot_establish.map((s) => (
                <li key={s}>{s}</li>
              ))}
            </ul>
          </Panel>
          <Panel title="What this file must never be used for">
            <ul className="overview-list">
              {data.cannot_be_used_for.map((s) => (
                <li key={s}>{s}</li>
              ))}
            </ul>
            <div className="dossier-note" style={{ marginTop: 10 }}>
              The boundary is enforced in code: the build fails if a dose field or a cure
              phrase ever enters the payload.
            </div>
          </Panel>
        </div>
      </div>

      <Panel title="How these constraints were applied">
        <div className="dossier-note" style={{ marginBottom: 10 }}>
          {data.personalisation.note}
        </div>
        <div className="dossier-field-grid">
          {Object.entries(data.personalisation.inputs_used).map(([k, v]) => (
            <div key={k}>
              <div className="dossier-kicker">{k.replace(/_/g, ' ')}</div>
              <div className="dossier-field">
                {v === null || (Array.isArray(v) && v.length === 0)
                  ? 'not supplied'
                  : String(v)}
              </div>
            </div>
          ))}
        </div>
        <div className="dossier-two" style={{ marginTop: 16 }}>
          <div>
            <div className="dossier-kicker">what changed</div>
            <FlagList
              flags={data.personalisation.what_changed}
              empty="these defaults change no candidate"
            />
          </div>
          <div>
            <div className="dossier-kicker">what these inputs cannot do</div>
            <ul className="dossier-flags">
              {data.personalisation.what_these_inputs_cannot_do.map((s) => (
                <li key={s}>{s}</li>
              ))}
            </ul>
          </div>
        </div>
      </Panel>

      {artifact && <div className="overview-stamp">{artifactStamp(artifact)}</div>}
    </div>
  );
}
