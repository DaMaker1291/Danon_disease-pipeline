import React from 'react';
import { GROUPS, TABS, OVERVIEW_REFUSALS, OVERVIEW_RESULTS } from '../nav';
import type { TabId } from '../nav';
import { useArtifact, artifactStamp } from '../utils/artifacts';
import type { ClaimsArtifactData, ClaimRow } from '../types/artifacts';
import type { TumorBoardData } from '../types/tumorboard';
import ErrorBoundary from './ErrorBoundary';
import { tierInfo, TIER_VOCABULARY_NOTE } from '../utils/evidenceTier';

interface Props {
  onNavigate: (id: TabId) => void;
}

/**
 * The landing page.
 *
 * Its job is to stop a visitor from reading "recorded engine output" as
 * "measured in patients". Every number that appears here comes from the
 * bound-claim audit, not from prose: if a claim stops passing, this page says
 * so.
 */
export default function Overview({ onNavigate }: Props) {
  const { artifact, loading, error } = useArtifact<ClaimsArtifactData>('claims');
  // The objective block reads the tumour-board artifact (28 KB): the same
  // recorded run the board screen shows, not a second computation. Nothing is
  // fetched here that the engine did not already produce.
  const board = useArtifact<TumorBoardData>('tumorboard');
  const dosing = board.artifact?.data.dosing_panel;
  const kinetics = board.artifact?.data.kinetics_panel;

  const mine = (artifact?.data.claims ?? []).filter((c) => c.study !== 'vector_design');
  const byId = new Map<string, ClaimRow>(mine.map((c) => [c.id, c]));
  const rows = (ids: string[]) => ids.map((id) => byId.get(id)).filter(Boolean) as ClaimRow[];

  return (
    <div className="overview">
      <section className="panel glass overview-intro">
        <h3>Objective: keep a glioblastoma controllable by slowing resistance</h3>
        <p>
          Resistance — not raw tumour size — is what decides whether a schedule keeps working. The
          engine models one patient's tumour as a voxel grid: drug moves by a discretised diffusion
          PDE, each voxel grows logistically, a sensitive and a resistant clone compete by
          Lotka–Volterra dynamics, and killing follows saturating (EC50) kinetics. It then runs two
          policies over the same 365-day horizon on the same geometry and seed — continuous
          maximum-tolerated dosing, and a schedule that switches drug when the simulated resistant
          fraction crosses a threshold — and scores which one delays the resistant clone longer.
        </p>
        {/* Derived from the recorded run, not typed here: the tipping day is the
            artifact's own crossing of the switch threshold, the burden figure is
            the ratio the artifact records, and the PFS medians are its arm
            medians. If the artifact is missing the whole block is absent rather
            than replaced by a placeholder. */}
        {dosing && kinetics && (
          <div className="objective-grid">
            <div className="objective-cell">
              <span className="objective-label">resistance crosses the action threshold</span>
              <strong className="objective-value">{kinetics.tipping_day.mtd ?? '—'} d</strong>
              <span className="objective-sub">
                under continuous MTD, versus{' '}
                <b>{kinetics.tipping_day.policy ?? '—'} d</b> under the switching schedule
              </span>
            </div>
            <div className="objective-cell">
              <span className="objective-label">day-365 tumour burden</span>
              <strong className="objective-value">
                {(dosing.day_365.burden_reduction_vs_mtd * 100).toFixed(1)}%
              </strong>
              <span className="objective-sub">lower under switching than under MTD</span>
            </div>
            <div className="objective-cell">
              <span className="objective-label">median progression-free survival</span>
              <strong className="objective-value">
                {dosing.arms.policy.median_pfs_days} d
              </strong>
              <span className="objective-sub">
                versus {dosing.arms.mtd.median_pfs_days} d under MTD •{' '}
                {dosing.arms.policy.n_progressed} of {dosing.arms.policy.n_replicates} progressed
              </span>
            </div>
          </div>
        )}
        <p className="overview-warn">
          It simulates a patient's course; it does not predict one, and it does not cure one. There
          is no dataset in this repository that pairs a baseline scan, the treatment actually given,
          and the observed outcome for the same patient, so no patient-level C-index is reported from
          the engine. The resistant fraction is an engine state, not an assay this repository can
          observe; the starting resistant fraction is an assumed input, and with it set to zero both
          arms eradicate the tumour. The growth and kill constants are declared assumptions.
        </p>
        {/*
          The claim ledger: the page's one loud element, because it carries the
          finding instead of decorating it. One mark per claim in registry order,
          green only when that claim's own check was passing at audit time -- an
          amber mark IS a failing check, left visible rather than filtered out.
          Everything rendered here comes from the same claims artifact as the
          sections below; no count is written into this file. The strip is
          pointer-only by design (70 individually tabbable marks would be a wall
          of tab stops); the caption carries the counts and the keyboard path to
          the full list, so nothing is hidden from a keyboard or screen-reader
          user by making the marks presentational.
        */}
        {artifact && (
          <div className="ledger">
            <div
              className="ledger-strip"
              aria-hidden="true"
              onClick={() => onNavigate('verification')}
              title="Open the verification screen"
            >
              {mine.map((c) => (
                <span
                  key={c.id}
                  className={`ledger-tick ${c.supported ? 'pass' : 'fail'}`}
                  title={`${c.id} — ${c.sentence}`}
                />
              ))}
            </div>
            <div className="ledger-caption">
              One mark per claim this project may publish, in registry order:{' '}
              <b>
                {mine.filter((c) => c.supported).length} of {mine.length}
              </b>{' '}
              checks were passing when the audit last ran. Amber marks are failing checks — listed,
              not dropped. A pass means the code agrees with the sentence, not that the biology is
              right.
              <button className="chip chip-btn" onClick={() => onNavigate('verification')}>
                Read every claim
              </button>
            </div>
          </div>
        )}
      </section>

      <section className="panel glass">
        <div className="panel-title">How to read any screen here</div>
        <div className="overview-legend">
          <div className="legend-row">
            <span className="chip chip-real">measured real data</span>
            <span>Read from a real file: a BraTS-2021 volume, a GDC export, a TCGA cohort, a published paper's table.</span>
          </div>
          <div className="legend-row">
            <span className="chip">recorded engine output</span>
            <span>A run of a model in this repository, recorded to JSON so the deployed site works without a backend. Not an experiment.</span>
          </div>
          <div className="legend-row">
            <span className="chip chip-warn">refused / unmet</span>
            <span>Something the project cannot show, printed with the live count that refuses it rather than omitted.</span>
          </div>
        </div>
      </section>

      <ErrorBoundary label="ClaimHighlights">
        {loading && <div className="panel glass seq-empty">Loading the claim audit…</div>}
        {error && (
          <div className="panel glass">
            <div className="panel-title">Claim audit unavailable</div>
            <div className="seq-empty">{error}</div>
          </div>
        )}
        {artifact && (
          <>
            <section className="panel glass">
              <div className="panel-title">
                What this project refuses to claim
                <span className="overview-counter">
                  {mine.filter((c) => !c.supported).length} of {mine.length} checks failing
                </span>
              </div>
              <div className="claim-list">
                {rows(OVERVIEW_REFUSALS).map((c) => {
                  const tier = tierInfo(c.tier);
                  return (
                    <div
                      key={c.id}
                      className={`claim-row${c.supported ? '' : ' claim-row-fail'}`}
                    >
                      {/* The chip names the evidence tier of the mechanism being
                          refused -- all three of these are `proven failed` or
                          `unknown`, never `established`, so colouring them by the
                          audit result painted refusals in the green reserved for
                          measured real data. The audit result now has its own
                          chip below, and appears only when it is bad news. */}
                      <span className={`chip chip-tier-${tier.tone}`} title={tier.source}>
                        {tier.label}
                      </span>
                      <div>
                        <div className="claim-sentence">{c.sentence}</div>
                        <div className="claim-meta">
                          {c.substantiated_by} · checked by {c.check}
                          {!c.supported && (
                            <span className="chip chip-warn overview-fail-chip">check failing</span>
                          )}
                        </div>
                      </div>
                    </div>
                  );
                })}
              </div>
              <div className="overview-note">{TIER_VOCABULARY_NOTE}</div>
            </section>

            <section className="panel glass">
              <div className="panel-title">What is actually measured</div>
              <div className="claim-list">
                {rows(OVERVIEW_RESULTS).map((c) => {
                  const tier = tierInfo(c.tier);
                  return (
                    <div key={c.id} className={`claim-row${c.supported ? '' : ' claim-row-fail'}`}>
                      <span className={`chip ${c.supported ? 'chip-real' : 'chip-warn'}`}>
                        {c.supported ? 'verified' : 'not verified'}
                      </span>
                      <div>
                        {/* The check's own wording is the claim; the sentence is the
                            lengthier published form, kept underneath. */}
                        <div className="claim-sentence">{c.sentence}</div>
                        <div className="claim-detail">{c.detail}</div>
                        {/* "verified" means our check passes against this repo. It is
                            not a statement about the strength of the underlying human
                            evidence, so the tier is printed next to it. */}
                        <div className="claim-meta">
                          evidence tier{' '}
                          <span className="overview-tier" title={tier.source}>
                            {tier.label}
                          </span>{' '}
                          · {c.substantiated_by}
                        </div>
                      </div>
                    </div>
                  );
                })}
              </div>
              <div className="overview-stamp">{artifactStamp(artifact)}</div>
            </section>

            <section className="panel glass">
              <div className="panel-title">What no result here can establish</div>
              <ul className="overview-list">
                {artifact.data.cannot_establish.map((s, i) => <li key={i}>{s}</li>)}
              </ul>
            </section>
          </>
        )}
      </ErrorBoundary>

      <section className="panel glass">
        <div className="panel-title">Where to go</div>
        {GROUPS.filter((g) => g !== 'Start here').map((g) => (
          <div key={g} className="overview-group">
            <div className="overview-group-label">{g}</div>
            <div className="overview-cards">
              {TABS.filter((t) => t.group === g).map((t) => (
                <button key={t.id} className="overview-card" onClick={() => onNavigate(t.id)}>
                  <span className="overview-card-title">{t.label}</span>
                  <span className="overview-card-desc">{t.desc}</span>
                  <span className="chip">{t.status}</span>
                </button>
              ))}
            </div>
          </div>
        ))}
      </section>
    </div>
  );
}
