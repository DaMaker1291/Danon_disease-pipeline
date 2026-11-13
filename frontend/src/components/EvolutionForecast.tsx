import { useArtifact, artifactStamp } from '../utils/artifacts';
import type {
  EvolutionForecastCalibratedChange,
  EvolutionForecastCensus,
  EvolutionForecastContextSkill,
  EvolutionForecastCrossValidated,
  EvolutionForecastData,
  EvolutionForecastIntervalEffect,
  EvolutionForecastIntervalRecord,
  EvolutionForecastPhaseRecord,
  EvolutionForecastPooledEffect,
  EvolutionForecastTask,
  EvolutionForecastTransport,
} from '../types/artifacts';

/**
 * The one screen in this app whose numbers are measured in real patients.
 *
 * The page is organised around a single question -- is this interval clear of
 * the nothing it has to beat? -- and everything else is subordinate to that.
 * Each task shows one range strip: the cross-validated estimate, its
 * patient-clustered interval as a band, and the null marked on the same axis. The
 * strip is the page's one bold element because it encodes the finding rather
 * than decorating it; a reader who looks at nothing else sees whether the band
 * sits to one side of the marker or across it.
 *
 * Two estimators are shown for each task, never one. The single seeded split
 * came first and is kept because it shows what one split is worth: on task A its
 * interval swallowed the null, and on task B its positive advantage reversed
 * across folds. Dropping either number would hide the fragility the record was
 * built to expose.
 *
 * Nothing is computed here. The record is read, and the artifact's own verdict
 * sentence is rendered verbatim -- a UI that paraphrased these could only soften
 * them.
 */

const NULL_MARK = 0.5;

function num(x: number | boolean | null | undefined, d = 3): string {
  if (x === null || x === undefined || typeof x === 'boolean') return '—';
  if (Number.isNaN(x)) return '—';
  return x.toFixed(d);
}

function pct(x: number | boolean | null | undefined, d = 1): string {
  if (x === null || x === undefined || typeof x === 'boolean') return '—';
  if (Number.isNaN(x)) return '—';
  return `${(x * 100).toFixed(d)}%`;
}

/**
 * The interval against the null, on one axis.
 *
 * `low`/`high` are the patient-level interval; `point` is the estimate. The
 * marker is where the estimate would have to be for the claim to be nothing (0.5
 * for an AUC, 0 for a difference). When the band crosses the marker the model is
 * not shown to beat its baseline, and the band is drawn as such -- the styling
 * follows the numbers, never the other way round.
 */
function IntervalStrip({
  point,
  low,
  high,
  nullAt,
  floor,
  ceiling,
  resolved,
  caption,
}: {
  point: number;
  low: number;
  high: number;
  nullAt: number;
  floor: number;
  ceiling: number;
  resolved: boolean;
  caption: string;
}) {
  const span = ceiling - floor || 1;
  const at = (v: number) =>
    `${Math.max(0, Math.min(100, ((v - floor) / span) * 100))}%`;
  return (
    <div className="fc-strip">
      <div className="fc-strip-track">
        <span className="fc-strip-null" style={{ left: at(nullAt) }} />
        <span
          className={resolved ? 'fc-strip-band is-resolved' : 'fc-strip-band'}
          style={{ left: at(low), width: `${Math.max(1.2, ((high - low) / span) * 100)}%` }}
        />
        <span className="fc-strip-point" style={{ left: at(point) }} />
      </div>
      <div className="fc-strip-caption">{caption}</div>
    </div>
  );
}

/**
 * Does adding the specimen's own context buy measurable skill?
 *
 * The honest answer has to be able to come out "no", so nothing here is styled
 * as a win by default: the delta is drawn against zero, the permutation count
 * sits beside it, and the verdict sentence is the record's own -- derived in
 * `danon.evolution_forecast.feature_set_comparison` from the numbers shown, so
 * a reader cannot be told a gain the figures do not carry.
 */
function SkillPanel({
  title,
  intro,
  skills,
}: {
  title: string;
  intro: React.ReactNode;
  skills: EvolutionForecastContextSkill[];
}) {
  const present = skills.filter(Boolean);
  if (!present.length) return null;
  return (
    <div className="panel glass">
      <div className="panel-title">{title}</div>
      <p className="fc-question">{intro}</p>
      {present.map((s) => {
        const m = s.metrics;
        const isAuc = s.unit === 'AUC';
        const point = isAuc ? m.delta_auc : m.delta_mae;
        const lo = isAuc ? m.delta_auc_ci_low : m.delta_mae_ci_low;
        const hi = isAuc ? m.delta_auc_ci_high : m.delta_mae_ci_high;
        const resolved = isAuc
          ? m.delta_auc_resolvable === true
          : m.delta_mae_resolvable === true;
        // A resolvable interval can point EITHER way. A loss is styled as a
        // loss: "clears zero" painted green would read as a win regardless of
        // which side of zero the band landed on.
        const direction = (isAuc ? m.delta_auc_direction : m.delta_mae_direction) as
          | string
          | null
          | undefined;
        const verdict =
          direction === 'gain'
            ? { tone: 'chip-real', text: 'gain — interval clears zero' }
            : direction === 'loss'
              ? { tone: 'chip-warn', text: 'loss — interval clears zero' }
              : { tone: 'chip-warn', text: 'interval includes zero' };
        return (
          <div key={s.task} className="fc-context-block">
            <div className="fc-kicker">
              {s.task === 'detection' ? 're-detection at the later draw' : 'allele-fraction change'}
            </div>
            <dl className="fc-figures">
              <div>
                <dt>baseline</dt>
                <dd className="mono">
                  {isAuc ? num(m.oof_auc_baseline) : num(m.mae_baseline, 4)}
                </dd>
              </div>
              <div>
                <dt>with context</dt>
                <dd className="mono">
                  {isAuc ? num(m.oof_auc_extended) : num(m.mae_extended, 4)}
                </dd>
              </div>
              <div>
                <dt>{isAuc ? 'Δ AUC' : 'Δ MAE'}</dt>
                <dd className="mono">
                  {num(point, 3)}{' '}
                  <span style={{ color: 'var(--text3)' }}>
                    [{num(lo, 3)}, {num(hi, 3)}]
                  </span>
                </dd>
              </div>
              <div>
                <dt>shuffled null</dt>
                <dd className="mono">
                  p={num(m.p_value, 3)} · 95th {num(m.null_95th, 3)}
                </dd>
              </div>
            </dl>
            <p className="fc-question">
              <span className={`chip ${verdict.tone}`}>{verdict.text}</span>{' '}
              {s.reading}
            </p>
          </div>
        );
      })}
    </div>
  );
}

/**
 * The change task, calibrated.
 *
 * Kept apart from the two task blocks because it answers a different question:
 * not "can the line beat persistence" (it cannot) but "once the line admits how
 * much it over-predicts, is the SIZE of the move predictable at all?". The
 * calibration factor is shown because it is the finding -- a median of 0.4 of
 * the fitted magnitude, chosen inside every training fold, is the record saying
 * the line was four tenths signal and six tenths over-confidence.
 */
function CalibrationPanel({ r }: { r: EvolutionForecastCalibratedChange }) {
  const m = r.metrics;
  const num = (v: unknown, d = 4) =>
    typeof v === 'number' ? v.toFixed(d) : '—';
  const resolved = m.beats_persistence_resolvably === true;
  return (
    <div className="panel glass">
      <div className="panel-title">Is the size of the change predictable at all?</div>
      <p className="fc-question">
        The fitted line over-predicts how far a fraction moves, which is why it has never beaten
        persistence here. Inside each of the {r.n_folds} outer training folds an inner{' '}
        {r.inner_folds}-fold patient-level split chooses how much of the fitted magnitude to keep,
        and only that number — never the held-out fold — is applied to the test data. Zero is on the
        grid, so if the line carried nothing the calibration would select it and collapse back to
        persistence.
      </p>
      <dl className="fc-figures">
        <div>
          <dt>persistence MAE</dt>
          <dd className="mono">{num(m.persistence_mae_per_patient)}</dd>
        </div>
        <div>
          <dt>calibrated MAE</dt>
          <dd className="mono">{num(m.calibrated_mae_per_patient)}</dd>
        </div>
        <div>
          <dt>uncalibrated MAE</dt>
          <dd className="mono">{num(m.uncalibrated_mae_per_patient)}</dd>
        </div>
        <div>
          <dt>gain, over patients</dt>
          <dd className="mono">
            {num(m.gain_over_persistence, 4)}{' '}
            <span style={{ color: 'var(--text3)' }}>
              [{num(m.gain_ci_low, 4)}, {num(m.gain_ci_high, 4)}]
            </span>
          </dd>
        </div>
        <div>
          <dt>median shrinkage kept</dt>
          <dd className="mono">
            {num(m.median_shrink, 2)} · {String(m.folds_calibrated_below_one ?? '—')} of{' '}
            {String(m.n_folds ?? '—')} folds below 1
          </dd>
        </div>
      </dl>
      <p className="fc-question">
        <span className={resolved ? 'chip chip-real' : 'chip chip-warn'}>
          {resolved ? 'beats persistence, interval clears zero' : 'interval includes zero'}
        </span>{' '}
        {r.reading}
      </p>
    </div>
  );
}

/** One task: the cross-validated estimate first, the single split beside it. */
function TaskBlock({
  title,
  question,
  cv,
  single,
  verdict,
  resolved,
  unit,
}: {
  title: string;
  question: string;
  cv: EvolutionForecastCrossValidated;
  single: EvolutionForecastTask;
  verdict: string;
  resolved: boolean;
  unit: 'auc' | 'mae';
}) {
  const m = cv.metrics;
  const isAuc = unit === 'auc';

  const point = isAuc ? Number(m.oof_auc) : Number(m.oof_mae_advantage);
  const low = isAuc ? Number(m.oof_auc_ci_low) : Number(m.oof_mae_advantage_ci_low);
  const high = isAuc ? Number(m.oof_auc_ci_high) : Number(m.oof_mae_advantage_ci_high);

  const singleResolved = isAuc
    ? typeof single.metrics.auc_fitted_logistic_ci_low === 'number' &&
      single.metrics.auc_fitted_logistic_ci_low > NULL_MARK
    : single.metrics.mae_advantage_resolvable === true;
  const singlePoint = isAuc
    ? Number(single.metrics.auc_fitted_logistic)
    : Number(single.metrics.mae_advantage_over_persistence);
  const singleLow = isAuc
    ? Number(single.metrics.auc_fitted_logistic_ci_low)
    : Number(single.metrics.mae_advantage_ci_low);
  const singleHigh = isAuc
    ? Number(single.metrics.auc_fitted_logistic_ci_high)
    : Number(single.metrics.mae_advantage_ci_high);

  const foldsAbove = isAuc
    ? Number(m.folds_above_chance)
    : Number(m.folds_beating_persistence);
  const foldTotal = Number(m.n_folds_scored);

  const floorAuc = Math.min(0.4, low - 0.05);
  const floor = isAuc ? floorAuc : Math.min(0, low, singleLow) - 0.004;
  const ceiling = isAuc ? Math.max(0.9, high + 0.05) : Math.max(0.02, high, singleHigh) + 0.004;

  return (
    <section className="fc-task glass">
      <h3 className="fc-task-title">{title}</h3>
      <p className="fc-question">{question}</p>

      <IntervalStrip
        point={point}
        low={low}
        high={high}
        nullAt={isAuc ? NULL_MARK : 0}
        floor={floor}
        ceiling={ceiling}
        resolved={resolved}
        caption={
          isAuc
            ? `pooled out-of-fold AUC ${num(point)} over ${Number(m.pooled_rows)} rows · interval [${num(low)}, ${num(high)}], resampled by patient · the marker is chance`
            : `per-patient advantage ${num(point, 5)} · interval [${num(low, 5)}, ${num(high, 5)}] · the marker is no advantage`
        }
      />

      <dl className="fc-figures">
        <div>
          <dt>{isAuc ? 'majority class' : 'no-change persistence'}</dt>
          <dd className="mono">
            {isAuc
              ? pct(m.baseline_majority_accuracy)
              : num(m.persistence_mae_per_patient, 4)}
          </dd>
        </div>
        <div>
          <dt>{isAuc ? 'the model, pooled out-of-fold' : 'the model, per patient'}</dt>
          <dd className="mono">
            {isAuc ? num(m.oof_auc) : num(m.model_mae_per_patient, 4)}
          </dd>
        </div>
        {isAuc && (
          <div>
            <dt>the pooled unit — one score per</dt>
            <dd className="mono">{Number(m.pooled_rows)} rows</dd>
          </div>
        )}
        {isAuc && (
          <div>
            <dt>the patient endpoint, declared separately</dt>
            <dd className="mono">
              {num(m.patient_endpoint_auc)} · [{num(m.patient_endpoint_ci_low)},{' '}
              {num(m.patient_endpoint_ci_high)}]
            </dd>
          </div>
        )}
        <div>
          <dt>
            folds {isAuc ? 'above chance' : 'beating persistence'} of {foldTotal}
          </dt>
          <dd className="mono">
            {foldsAbove}
            <span> / {foldTotal}</span>
          </dd>
        </div>
      </dl>

      <div className={resolved ? 'fc-verdict is-resolved' : 'fc-verdict'}>{verdict}</div>

      {cv.calibration && (
        <div className="fc-calibration">
          <div className="fc-calibration-head">
            Above, whether the ranking separates. Here, whether a probability from this model can
            be read at all — the probability it gave against the rate that actually followed, over
            equal-count bins of the same rows the ranking was measured on.
          </div>
          <table className="fc-reliability">
            <thead>
              <tr>
                <th>rows</th>
                <th>predicted</th>
                <th>observed</th>
                <th>difference</th>
              </tr>
            </thead>
            <tbody>
              {cv.calibration.bins.map((b) => (
                <tr key={b.bin}>
                  <td>{b.n}</td>
                  <td>{num(b.mean_predicted)}</td>
                  <td>{num(b.observed_rate)}</td>
                  <td>{num(b.difference)}</td>
                </tr>
              ))}
            </tbody>
          </table>
          <div className="fc-calibration-head">
            Brier {num(cv.calibration.summary.brier_score, 4)} against a constant predictor&rsquo;s{' '}
            {num(cv.calibration.summary.brier_score_constant_prevalence, 4)} — skill{' '}
            {num(cv.calibration.summary.brier_skill_score, 4)} · curve slope{' '}
            {num(cv.calibration.summary.calibration_slope)} (ideal 1) · intercept{' '}
            {num(cv.calibration.summary.calibration_intercept)} (ideal 0)
          </div>
          <p className="fc-calibration-reading">{cv.calibration.reading}</p>
        </div>
      )}

      {cv.clinical_use && (
        <div className="fc-clinical fc-pooling">
          <div className="fc-pooling-head">
            <strong>Clinical report</strong> — the same out-of-fold scores, read as a decision
            instead of a ranking: one call at a threshold declared before this cohort was ever
            read, counted against the rows it finds and the rows it burns. Nothing here is computed
            in the browser; every figure and every sentence below comes from the record.
          </div>
          <p className="fc-calibration-reading">{cv.clinical_use.intended_use}</p>

          <table className="fc-reliability">
            <thead>
              <tr>
                <th>threshold</th>
                <th>sensitivity</th>
                <th>specificity</th>
                <th>PPV</th>
                <th>NPV</th>
                <th>missed</th>
                <th>false alarms</th>
              </tr>
            </thead>
            <tbody>
              <tr>
                <td>{num(cv.clinical_use.operating_point.threshold)}</td>
                <td>{pct(cv.clinical_use.operating_point.sensitivity)}</td>
                <td>{pct(cv.clinical_use.operating_point.specificity)}</td>
                <td>{pct(cv.clinical_use.operating_point.ppv)}</td>
                <td>{pct(cv.clinical_use.operating_point.npv)}</td>
                <td>{cv.clinical_use.operating_point.fn}</td>
                <td>{cv.clinical_use.operating_point.fp}</td>
              </tr>
            </tbody>
          </table>
          <p className="fc-calibration-reading">
            {cv.clinical_use.operating_point.reading}
          </p>

          <div className="fc-pooling-head">
            Is acting on the call better than the two options a clinician already has? Net benefit
            over thresholds, against treating every row and treating none — {cv.clinical_use.decision_curve.axis}.
          </div>
          <table className="fc-reliability">
            <thead>
              <tr>
                <th>threshold</th>
                <th>the model</th>
                <th>treat all</th>
                <th>treat none</th>
                <th>beats both</th>
              </tr>
            </thead>
            <tbody>
              {cv.clinical_use.decision_curve.rows.map((r) => (
                <tr
                  key={r.threshold}
                  style={r.beats_both ? { color: 'var(--success, #7ee787)' } : undefined}
                >
                  <td>{num(r.threshold, 2)}</td>
                  <td className="mono">{num(r.model)}</td>
                  <td className="mono">{num(r.treat_all)}</td>
                  <td className="mono">{num(r.treat_none)}</td>
                  <td>{r.beats_both ? 'yes' : 'no'}</td>
                </tr>
              ))}
            </tbody>
          </table>
          <p className="fc-pooling-reading">{cv.clinical_use.decision_curve.reading}</p>

          <div className="fc-pooling-head">On whose authority this is used</div>
          <ul className="fc-notes">
            {cv.clinical_use.conditions.map((c) => (
              <li key={c}>{c}</li>
            ))}
          </ul>
        </div>
      )}

      {cv.pooling && (
        <div className="fc-pooling">
          <div className="fc-pooling-head">
            What a pooled score is on this page — the unit and the label, counted rather than
            asserted. It is stated here because an earlier version of this estimator got it wrong,
            and the numbers below are what that cost.
          </div>
          <dl className="fc-figures">
            <div>
              <dt>pooled unit</dt>
              <dd className="mono">{cv.pooling.unit}</dd>
            </div>
            <div>
              <dt>pooled rows</dt>
              <dd className="mono">{cv.pooling.n_pooled_rows}</dd>
            </div>
            <div>
              <dt>patients contributing them</dt>
              <dd className="mono">{cv.pooling.n_patients}</dd>
            </div>
            <div>
              <dt>patients holding both labels</dt>
              <dd className="mono">{cv.pooling.mixed_label_patients}</dd>
            </div>
            <div>
              <dt>positives by “last row wins”</dt>
              <dd className="mono">{cv.pooling.patients_positive_last_row}</dd>
            </div>
            <div>
              <dt>positives by “a re-detection anywhere”</dt>
              <dd className="mono">{cv.pooling.patients_positive_any_row}</dd>
            </div>
          </dl>
          <p className="fc-pooling-reading">{cv.pooling.reading}</p>
        </div>
      )}

      <div className="fc-crosscheck">
        <div className="fc-crosscheck-head">
          the same task on one seeded split — kept as the check on what one split is worth
        </div>
        <IntervalStrip
          point={singlePoint}
          low={singleLow}
          high={singleHigh}
          nullAt={isAuc ? NULL_MARK : 0}
          floor={floor}
          ceiling={ceiling}
          resolved={singleResolved}
          caption={
            isAuc
              ? `single split AUC ${num(singlePoint)} · interval [${num(singleLow)}, ${num(singleHigh)}] — it crosses chance`
              : `single split advantage ${num(singlePoint, 5)} · interval [${num(singleLow, 5)}, ${num(singleHigh, 5)}] — it crosses zero`
          }
        />
      </div>

      <p className="fc-meta">
        {cv.n_repeats} repeats of {cv.n_folds}-fold, split by patient · {cv.n_patients} patients,{' '}
        {cv.n_rows} rows, each carrying its own measured label · every patient tested once per
        repeat by a model that never saw it
      </p>
    </section>
  );
}

/**
/**
 * The one variable the study above cannot supply, tested where it exists.
 *
 * The GLASS release publishes no specimen date, so the gap between two draws is
 * not a feature there. That is a fact about one cohort, and this panel is what
 * keeps it from becoming a claim about the public record: every cBioPortal study
 * is scanned for a SAMPLE-level collection time, each cohort that carries a
 * numeric one is scored with the SAME procedure the page above uses, and two
 * questions are asked of the same pairs -- how far a shared locus moves, and
 * which loci persist.
 *
 * The verdicts are shown as they came out. On this record both tasks come back
 * unresolved in every cohort, and the change summary sits below zero, so the
 * panel states that rather than looking for a cohort that flatters the idea. The
 * scan's attrition is shown for the same reason: 551 studies, 58 with a date, 14
 * that could carry an interval at all.
 */
function pooledClass(effect: EvolutionForecastPooledEffect): string {
  if (!effect.clears_zero) return 'fc-verdict';
  // A resolved NEGATIVE is not a win: the added column made the forecast worse.
  return (effect.estimate ?? 0) > 0 ? 'fc-verdict is-resolved' : 'fc-verdict is-negative';
}

function pooledLabel(effect: EvolutionForecastPooledEffect): string {
  if (!effect.clears_zero) return 'includes zero';
  return (effect.estimate ?? 0) > 0 ? 'adds skill' : 'worse, resolved';
}

function IntervalPanel({ record }: { record: EvolutionForecastIntervalRecord }) {
  const { coverage } = record;
  const scored = record.cohorts.filter((c) => c.scored);
  const rejected = record.cohorts.filter((c) => !c.scored);
  const pooledChange = record.pooled_change;
  const pooledDetection = record.pooled_detection;
  const attempted = (coverage as { n_cohorts_attempted?: number }).n_cohorts_attempted;

  const effectLine = (label: string, effect?: EvolutionForecastIntervalEffect) => {
    if (!effect) return null;
    const m = effect.metrics;
    // The record names its columns after the comparison it made: an interval
    // block says `gain_over_no_interval`, a copy-number block says
    // `gain_over_no_copy_number`, and a re-detection block says `delta_auc`.
    // Read whichever the block published and never fall back to an invented
    // zero -- a missing figure renders as an em dash, the same refusal a
    // missing field gets everywhere else on this screen.
    const pick = (...keys: string[]): number | null => {
      for (const k of keys) {
        const v = m[k];
        if (typeof v === 'number' && Number.isFinite(v)) return v;
      }
      return null;
    };
    const isAuc = effect.unit.startsWith('AUC');
    const point = isAuc
      ? pick('delta_auc')
      : pick('gain_over_no_interval', 'gain_over_no_copy_number');
    const lo = isAuc ? pick('delta_auc_ci_low') : pick('gain_ci_low');
    const hi = isAuc ? pick('delta_auc_ci_high') : pick('gain_ci_high');
    const resolved =
      m.interval_adds_resolvable_skill === true || m.adds_resolvable_skill === true;
    const before = isAuc
      ? pick('auc_without_interval', 'auc_without_copy_number')
      : pick('mae_without_interval', 'mae_without_copy_number');
    const after = isAuc
      ? pick('auc_with_interval', 'auc_with_copy_number')
      : pick('mae_with_interval', 'mae_with_copy_number');
    return (
      <div className="fc-interval-row">
        <span className="fc-interval-label">{label}</span>
        <span className="mono fc-interval-figures">
          {isAuc
            ? `AUC ${num(before, 3)} → ${num(after, 3)}`
            : `MAE ${num(before, 4)} → ${num(after, 4)}`}
        </span>
        <span className={resolved ? 'fc-verdict is-resolved' : 'fc-verdict'}>
          {point === null || point === undefined
            ? 'not estimable'
            : `${point >= 0 ? '+' : ''}${point.toFixed(4)} [${num(lo, 4)}, ${num(hi, 4)}]`}
        </span>
      </div>
    );
  };

  return (
    <section className="fc-task glass">
      <h3 className="fc-task-title">The gap between the draws — measured where a date exists</h3>
      <p className="fc-question">
        {record.why_this_cohort_and_not_glass} The record was then scanned rather than assumed: all{' '}
        <b>{(coverage.n_studies_scanned ?? 0).toLocaleString()}</b> cBioPortal studies were
        enumerated,{' '}
        <b>
          {(coverage.n_studies_with_a_sample_level_collection_time ?? 0).toLocaleString()}
        </b>{' '}
        publish a sample-level collection time, and{' '}
        <b>{(coverage.n_studies_that_can_carry_an_interval ?? 0).toLocaleString()}</b> also carry more
        than one specimen per patient with mutation read counts — the three things an interval needs.
        A categorical timepoint (“Pre-treatment”/“Post-treatment”) does not qualify: it is a label,
        not an elapsed time, and reading it as days would invent the variable under test.
      </p>

      <dl className="fc-figures fc-figures-cohort">
        <div>
          <dt>cohorts scored · attempted</dt>
          <dd className="mono">
            {record.n_cohorts_scored} · {attempted ?? '—'}
          </dd>
        </div>
        <div>
          <dt>change patients · loci</dt>
          <dd className="mono">
            {record.n_patients.toLocaleString()} · {record.n_rows.toLocaleString()}
          </dd>
        </div>
        <div>
          <dt>re-detection patients · loci</dt>
          <dd className="mono">
            {(record.n_detection_patients ?? 0).toLocaleString()} ·{' '}
            {(record.n_detection_rows ?? 0).toLocaleString()}
          </dd>
        </div>
        <div>
          <dt>cohorts where the gap helps</dt>
          <dd className="mono">
            {record.n_cohorts_where_the_interval_adds_change_skill ?? 0} change ·{' '}
            {record.n_cohorts_where_the_interval_adds_detection_skill ?? 0} re-detection
          </dd>
        </div>
        <div>
          <dt>publishing purity · with copy number</dt>
          <dd className="mono">
            {record.n_cohorts_publishing_purity ?? 0} · {record.n_cohorts_with_copy_number ?? 0}
          </dd>
        </div>
      </dl>

      {pooledChange && (
        <div className="fc-pooling">
          <div className="fc-pooling-head">
            summary across cohorts — inverse variance, so a wide cohort speaks less loudly
          </div>
          <div className="fc-interval-row">
            <span className="fc-interval-label">change</span>
            <span className="mono fc-interval-figures">
              {num(pooledChange.estimate, 4)} [{num(pooledChange.ci_low, 4)},{' '}
              {num(pooledChange.ci_high, 4)}]
            </span>
            <span className={pooledClass(pooledChange)}>{pooledLabel(pooledChange)}</span>
          </div>
          {pooledDetection && (
            <div className="fc-interval-row">
              <span className="fc-interval-label">re-detection</span>
              <span className="mono fc-interval-figures">
                {num(pooledDetection.estimate, 4)} [{num(pooledDetection.ci_low, 4)},{' '}
                {num(pooledDetection.ci_high, 4)}]
              </span>
              <span className={pooledClass(pooledDetection)}>{pooledLabel(pooledDetection)}</span>
            </div>
          )}
          <p className="fc-pooling-reading">{pooledChange.reading}</p>
        </div>
      )}

      {scored.map((c) => (
        <div key={c.study_id} className="fc-calibration">
          <div className="fc-calibration-head">
            <span className="mono">{c.study_id}</span>
            {c.name ? ` · ${c.name}` : ''}
            {c.cancer_type ? ` · ${c.cancer_type}` : ''}
          </div>
          <p className="fc-meta">
            {c.census.n_patients} patients · {c.census.n_examples.toLocaleString()} shared loci ·
            median gap{' '}
            {c.census.median_interval_days === null
              ? '—'
              : `${Math.round(c.census.median_interval_days)} d`}
            {c.detection_census
              ? ` · ${c.detection_census.n_examples.toLocaleString()} loci scored for persistence`
              : ''}
          </p>
          {effectLine('change', c as unknown as EvolutionForecastIntervalEffect)}
          {effectLine('re-detection', c.detection)}
          <p className="fc-meta">
            purity{' '}
            {c.purity?.is_published
              ? `published for ${c.purity.n_rows_with_purity} specimens`
              : 'not published in this study'}{' '}
            · copy number{' '}
            {c.copy_number_census
              ? `${c.copy_number_census.n_rows_with_copy_number} of ${c.copy_number_census.n_rows} rows`
              : 'not available'}
          </p>
          {c.copy_number && effectLine('copy number', c.copy_number)}
          {c.copy_number_detection && effectLine('copy number · re-detection', c.copy_number_detection)}
          {c.change_with_copy_number && (
            <p className="fc-meta">
              with copy number already in, the gap{' '}
              {c.change_with_copy_number.verdict === 'adds_skill'
                ? 'still clears zero'
                : 'still adds no resolvable skill'}
            </p>
          )}
          {c.depth_5_sensitivity && (
            <p className="fc-meta">
              at a depth of 5 instead of 10: {c.depth_5_sensitivity.verdict.replace(/_/g, ' ')} on{' '}
              {c.depth_5_sensitivity.census.n_patients} patients (
              {c.depth_5_sensitivity.census.n_examples.toLocaleString()} loci) —{' '}
              {c.depth_5_sensitivity.verdict === c.verdict
                ? 'the verdict does not depend on the depth screen'
                : 'the verdict CHANGES with the depth screen, so it is not published as a property of time'}
            </p>
          )}
          {c.reading && <p className="fc-calibration-reading">{c.reading}</p>}
        </div>
      ))}

      <p className="fc-meta">
        not scored:{' '}
        {rejected
          .map((c) => `${c.study_id} — ${c.reason || c.change_reason || 'no usable pairs'}`)
          .join(' · ')}
      </p>
      {record.transport && (
        <TransportPanel
          transport={record.transport}
          shared={record.transport_shared_genes ?? null}
        />
      )}
      {record.phase && <PhasePanel record={record.phase} />}

      <ul className="fc-notes">
        {record.limits.map((l) => (
          <li key={l}>{l}</li>
        ))}
      </ul>
    </section>
  );
}

/**
 * The hardest question this record can ask its own model, and the one a reader
 * asks first: does it work on the next cohort?
 *
 * Every number above is within-cohort cross-validation -- the line is refitted
 * inside the cohort on that cohort's own patients. Here the line is fitted on
 * the OTHER cohorts and applied without refitting, so the three columns are
 * the price of transport, the floor it has to clear, and what a refit buys.
 * A transport that loses to the floor is rendered as losing; nothing is
 * reordered or filtered to make the shipped model look better.
 */
function TransportPanel({
  transport,
  shared,
}: {
  transport: EvolutionForecastTransport;
  shared?: EvolutionForecastTransport | null;
}) {
  return (
    <div className="fc-transport">
      <div className="fc-pooling-head">
        the harder test — fit on the other cohorts, predict this one, no refitting
      </div>
      <p className="fc-question">
        {transport.reading} The shrinkage and the gene prior are learned on the
        training cohorts: a gene the held-out cohort shares but the training cohort
        never saw falls back to the training prior rather than to its own mean, so
        this is transport rather than a refit with a shared prior.
      </p>
      <TransportArm arm={transport} />
      {shared && <TransportArm arm={shared} shared />}
      <ul className="fc-notes">
        {[...transport.notes, ...(shared?.notes ?? [])]
          .filter((n, i, all) => all.indexOf(n) === i)
          .map((n) => (
            <li key={n}>{n}</li>
          ))}
      </ul>
    </div>
  );
}

/** One transport arm: the figures, then the per-cohort rows they summarise. */
function TransportArm({ arm, shared = false }: { arm: EvolutionForecastTransport; shared?: boolean }) {
  const pooled = arm.pooled_gain_over_persistence;
  const scored = arm.cohorts.filter((c) => c.scored);
  const rejected = arm.cohorts.filter((c) => !c.scored);
  return (
    <div className={shared ? 'fc-transport-arm is-shared' : 'fc-transport-arm'}>
      {shared && (
        <div className="fc-pooling-head">
          the same test with the panel-mismatch explanation removed —{' '}
          {arm.n_shared_genes ?? 0} genes measured by every cohort,{' '}
          {arm.rows_retained_share === null || arm.rows_retained_share === undefined
            ? 'share of rows not recorded'
            : `${(arm.rows_retained_share * 100).toFixed(1)}% of rows retained`}
        </div>
      )}
      <dl className="fc-figures fc-figures-cohort">
        <div>
          <dt>cohorts transported</dt>
          <dd className="mono">{arm.n_cohorts}</dd>
        </div>
        <div>
          <dt>beats “no change”</dt>
          <dd className="mono">
            {arm.n_cohorts_beating_persistence} · {arm.n_cohorts}
          </dd>
        </div>
        <div>
          <dt>refit inside beats transport</dt>
          <dd className="mono">
            {arm.n_cohorts_where_refitting_wins} · {arm.n_cohorts}
          </dd>
        </div>
        <div>
          <dt>ranks patients positively</dt>
          <dd className="mono">
            {arm.n_cohorts_ranking_positively ?? 0} · {arm.n_cohorts}
          </dd>
        </div>
        {pooled && (
          <div>
            <dt>summary gain over “no change”</dt>
            <dd className="mono">
              {num(pooled.estimate, 4)} [{num(pooled.ci_low, 4)}, {num(pooled.ci_high, 4)}]
            </dd>
          </div>
        )}
      </dl>
      <table className="fc-reliability">
        <thead>
          <tr>
            <th>cohort</th>
            <th>patients</th>
            <th>transported MAE</th>
            <th>“no change” MAE</th>
            <th>refit in cohort</th>
            <th>vs refit</th>
            <th>rank ρ</th>
          </tr>
        </thead>
        <tbody>
          {scored.map((c) => {
            const m = c.metrics!;
            const delta = m.transport_minus_within;
            return (
              <tr key={c.study_id}>
                <td>{c.study_id}</td>
                <td>{c.n_patients}</td>
                <td>{num(m.mae_transport, 4)}</td>
                <td>{num(m.mae_persistence, 4)}</td>
                <td>{num(m.mae_within_cohort, 4)}</td>
                <td>
                  <span className={delta <= 0 ? 'chip chip-real' : 'chip chip-warn'}>
                    {delta >= 0 ? '+' : ''}
                    {num(delta, 4)}
                  </span>
                </td>
                <td>
                  {num(m.spearman_predicted_vs_actual, 3)}
                  {m.spearman_ci_low !== null && m.spearman_ci_low !== undefined ? (
                    <span className="fc-rank-ci">
                      {' '}
                      [{num(m.spearman_ci_low, 2)}, {num(m.spearman_ci_high, 2)}]
                    </span>
                  ) : null}
                </td>
              </tr>
            );
          })}
        </tbody>
      </table>
      <p className="fc-meta">
        “vs refit” is transported MAE minus the MAE of the same feature set refitted
        inside that cohort: positive means the cohort's own patients carry something
        the other cohorts do not, negative means the transported line was the better
        one. “rank ρ” is the Spearman correlation between the transported prediction
        and what actually happened, per patient — scale-free, and reported beside the
        MAE because a line can order patients correctly and still be wrong in absolute
        terms. A failure here cannot separate a panel mismatch from a difference in
        clonal dynamics; the shared-panel arm exists to remove the first explanation.
      </p>
      {rejected.length > 0 && (
        <p className="fc-meta">
          not transported:{' '}
          {rejected.map((c) => `${c.study_id} — ${c.reason ?? 'no usable rows'}`).join(' · ')}
        </p>
      )}
    </div>
  );
}

/**
 * The sixth-cohort question, answered with a counted refusal.
 *
 * Eleven of the fourteen qualified studies publish no usable day count. Three
 * publish a treatment PHASE instead, and a phase orders the draws without
 * measuring the gap: enough to ask a different question -- does the earlier draw
 * predict the later one ACROSS therapy? -- and not enough to ask the interval
 * question. The arm exists and is re-derived on every build, and on the public
 * cohorts this record can reach it publishes a refusal with the count behind it.
 * A refusal printed beside its count is a stronger result than a cohort that
 * quietly disappeared from a table.
 */
function PhasePanel({ record }: { record: EvolutionForecastPhaseRecord }) {
  return (
    <div className="fc-transport">
      <div className="fc-pooling-head">
        where a treatment phase is published and no day count is —{' '}
        {record.n_cohorts_scored} of {record.n_cohorts_attempted} reached the floors
      </div>
      <p className="fc-question">{record.reading}</p>
      <dl className="fc-figures fc-figures-cohort">
        <div>
          <dt>phase cohorts attempted</dt>
          <dd className="mono">{record.n_cohorts_attempted}</dd>
        </div>
        <div>
          <dt>beats “no change”</dt>
          <dd className="mono">
            {record.n_cohorts_where_the_model_beats_no_change} · {record.n_cohorts_scored}
          </dd>
        </div>
        <div>
          <dt>re-detection beats chance</dt>
          <dd className="mono">
            {record.n_cohorts_where_re_detection_ranks_persistence} · {record.n_cohorts_scored}
          </dd>
        </div>
        <div>
          <dt>day count published</dt>
          <dd className="mono">{record.interval_days_published ? 'yes' : 'no'}</dd>
        </div>
      </dl>
      <table className="fc-reliability">
        <thead>
          <tr>
            <th>cohort</th>
            <th>phases</th>
            <th>declared pairs</th>
            <th>measurable pairs</th>
            <th>patients</th>
            <th>rows</th>
            <th>outcome</th>
          </tr>
        </thead>
        <tbody>
          {record.cohorts.map((c) => {
            const pairs = Object.entries(c.census.phase_order ?? {})
              .sort((a, b) => a[1] - b[1])
              .map(([label]) => label);
            return (
              <tr key={c.study_id}>
                <td>{c.study_id}</td>
                <td className="fc-rank-ci">{pairs.join(' → ')}</td>
                <td>{c.census.n_pairs_declared}</td>
                <td>{c.census.n_pairs}</td>
                <td>{c.census.n_patients}</td>
                <td>{c.census.n_examples}</td>
                <td>
                  <span
                    className={
                      c.scored && c.change?.verdict === 'beats_persistence'
                        ? 'chip chip-real'
                        : 'chip chip-warn'
                    }
                  >
                    {c.scored
                      ? (c.change?.verdict ?? c.detection?.verdict ?? 'scored').replace(/_/g, ' ')
                      : (c.refusal ?? 'refused').replace(/_/g, ' ')}
                  </span>
                  {!c.scored && c.reason ? (
                    <p className="fc-meta">{c.reason}</p>
                  ) : null}
                </td>
              </tr>
            );
          })}
        </tbody>
      </table>
      <p className="fc-meta">
        A pair is formed from the specimens the study DECLARES, and only pairs with
        a measured allele fraction on both sides enter a model. That distinction is
        the point of the census: the later draw of a cfDNA pair exists for every
        patient, it simply carries no tumour/reference read counts, so its silence is
        unmeasured rather than a locus that was lost — reading it the other way would
        have produced a clean-looking zero that no specimen measured.
      </p>
      <ul className="fc-notes">
        {record.limits.map((l) => (
          <li key={l}>{l}</li>
        ))}
      </ul>
    </div>
  );
}

/** The assumption underneath every pair: counted, with what it cannot prove. */
function PairingBasis({ census }: { census: EvolutionForecastCensus }) {
  const declared = Object.entries(census.declared_types);
  return (
    <section className="fc-task glass">
      <h3 className="fc-task-title">What a “recurrence” is, and what proves it</h3>
      <p className="fc-question">
        Every pair on this page joins a primary specimen to a later draw from the same patient. The
        release declares{' '}
        <strong>
          {census.n_specimen_rows.toLocaleString()} specimen rows, all of them “
          {declared.map(([label]) => label).join('”, “')}”
        </strong>{' '}
        — one declared kind, so its own specimen-type column carries no timepoint at all and cannot
        be the basis for the pairing. The basis is {census.basis}.{' '}
        {census.n_excluded_by_suffix} specimen with an unrecognised suffix is excluded rather than
        guessed into a fold.
      </p>
      <p className="fc-question fc-question-strong">{census.cannot_establish}</p>
      <p className="fc-meta">
        declared kinds: {declared.map(([label, n]) => `${label} ×${n}`).join(', ')} · {' '}
        {census.declared_type_carries_timepoint
          ? 'the release now declares more than one kind, so the pairing must be re-derived from it'
          : 'a single declared kind, counted here rather than assumed away'}
      </p>
    </section>
  );
}

export default function EvolutionForecast() {
  const { artifact, loading, error } = useArtifact<EvolutionForecastData>(
    'evolution_forecast',
    'artifacts',
  );

  if (loading) return <div className="panel glass">loading the forecast record…</div>;
  if (error)
    return (
      <div className="panel glass">
        <strong>The forecast record is absent.</strong>
        <p className="fc-question">
          {error} — rebuild it with <code>_glass_forecast_cohort.py</code> over the cached GLASS
          records. This screen will not draw a forecast it does not have.
        </p>
      </div>
    );
  if (!artifact) return null;

  const d = artifact.data;
  const ex = d.worked_example;

  return (
    <div className="content-grid" style={{ gridTemplateColumns: '1fr' }}>
      <div className="panel glass">
        <div className="panel-title">
          Cancer evolution, measured in real patient specimens
        </div>
        <p className="fc-question">
          Every allele fraction here is computed from reads in the public GLASS release — the tumour
          allele counts beside the reference counts, in a primary tumour and in a later draw from the
          same patient. Two questions are asked of them, each scored against the dumbest honest
          competitor it has to beat, and each reported with the patient-level interval that decides
          whether beating it is resolvable at all.
        </p>
        <dl className="fc-figures fc-figures-cohort">
          <div>
            <dt>mutation rows</dt>
            <dd className="mono">{d.source.records_used.toLocaleString()}</dd>
          </div>
          <div>
            <dt>patients</dt>
            <dd className="mono">{d.source.patients.toLocaleString()}</dd>
          </div>
          <div>
            <dt>specimens</dt>
            <dd className="mono">{d.source.spectra.toLocaleString()}</dd>
          </div>
          <div>
            <dt>primary → later pairs</dt>
            <dd className="mono">{d.source.paired_specimen_pairs.toLocaleString()}</dd>
          </div>
          <div>
            <dt>dropped for missing counts</dt>
            <dd className="mono">{d.source.records_dropped.toLocaleString()}</dd>
          </div>
        </dl>
      </div>

      <TaskBlock
        title="Is a variant measured in the primary seen again later?"
        question="Rows are the variants the PRIMARY specimen itself measured, split into those found again in the later draw and those that are not, with the primary's own reading as the only input — nothing that could carry the future. Variants seen only later are excluded, because a variant is 'gained' precisely by not appearing in the primary, and scoring those rows would let a model read the construction instead of the measurement."
        cv={d.task_a_cross_validated}
        single={d.task_a_detection_at_recurrence}
        verdict={d.verdict.task_a}
        resolved={d.verdict.task_a_resolved}
        unit="auc"
      />

      <TaskBlock
        title="How far does a variant's fraction move between the two draws?"
        question="Rows are the variants found in both specimens, with the primary's own fraction and depth as the only inputs. The competitor is persistence — the fraction does not move — and the comparison is reported per patient as well as per variant, because the many variants of one specimen are not independent draws."
        cv={d.task_b_cross_validated}
        single={d.task_b_allele_fraction_change}
        verdict={d.verdict.task_b}
        resolved={d.verdict.task_b_resolved}
        unit="mae"
      />

      {d.task_b_calibrated && <CalibrationPanel r={d.task_b_calibrated} />}

      <SkillPanel
        title="Does the earlier specimen's own context add skill?"
        intro={
          <>
            The baseline reads two numbers from that draw — the variant's allele fraction and the
            depth it was measured at. The extended model adds three more from the SAME draw: this
            variant's fraction relative to the most abundant variant of its specimen (a
            truncal-versus-branch proxy that cancels purity), how many variants that specimen held,
            and a gene-level prior fitted on the training folds only. Both are scored on the same
            patient-level folds, the difference is resampled over patients, and the null refits the
            larger model on shuffled context — because a model that grows without earning it must
            be caught, not credited.
          </>
        }
        skills={[d.task_a_context_skill, d.task_b_context_skill].filter(
          (s): s is EvolutionForecastContextSkill => Boolean(s),
        )}
      />

      <SkillPanel
        title="Does the patient's treatment exposure add skill beyond that?"
        intro={
          <>
            Two covariates would plausibly move a forecast more than anything the specimen itself
            measures: how long the gap was, and what treatment the tumour was under. The clinical
            side of the same study was read to answer both.{' '}
            {d.exposure_census && !d.exposure_census.interval_is_published && (
              <>
                <b>
                  The interval cannot be a feature: the study publishes no date, day or interval
                  column at all — {d.exposure_census.date_like_attributes.length} of its{' '}
                  {d.exposure_census.n_declared_attributes} declared attributes are date-like.
                </b>{' '}
              </>
            )}
            {d.exposure_census?.attribute_coverage?.TREATMENT_TMZ && (
              <>
                Temozolomide status <i>is</i> published, at specimen level, for{' '}
                {pct(d.exposure_census.attribute_coverage.TREATMENT_TMZ.share_of_cohort, 0)} of the
                cohort; IDH status for{' '}
                {pct(d.exposure_census.attribute_coverage.IDH_STATUS?.share_of_cohort, 0)}. So the
                exposure comparison below is read as: with everything the earlier specimen measured
                already in, does knowing the patient's treatment improve the forecast? Exposure is
                not randomised, and the null shuffles it between patients rather than between
                variants of one patient.
              </>
            )}
          </>
        }
        skills={[d.task_a_exposure_skill, d.task_b_exposure_skill].filter(
          (s): s is EvolutionForecastContextSkill => Boolean(s),
        )}
      />

      <SkillPanel
        title="Does the earlier specimen's tumour purity add skill?"
        intro={
          <>
            Purity is the dilution factor behind every allele fraction: 40% of reads from a 20%-pure
            tumour mean something different from 40% of a 90%-pure one, and two draws of one patient
            are rarely equally pure. Only the primary specimen's value is used here — the later
            draw's purity is not known when the forecast is made, and putting it in would be reading
            the future. The null shuffles purity between SPECIMENS, because every variant of one
            specimen shares the same value.{' '}
            {d.purity_coverage && (
              <>
                <b>
                  Coverage is thin: purity is published for{' '}
                  {d.purity_coverage.n_rows_with_primary_purity.toLocaleString()} of{' '}
                  {d.purity_coverage.n_rows.toLocaleString()} rows (
                  {pct(d.purity_coverage.share, 0)}).
                </b>{' '}
                A non-resolvable result under that coverage is a weak test, not evidence that purity
                does not matter.
              </>
            )}
          </>
        }
        skills={[d.task_a_purity_skill, d.task_b_purity_skill].filter(
          (s): s is EvolutionForecastContextSkill => Boolean(s),
        )}
      />

      {d.interval_cohort && <IntervalPanel record={d.interval_cohort} />}

      <PairingBasis census={d.timepoint_census} />

      {ex && (
        <div className="panel glass">
          <div className="panel-title">One worked example, checkable by hand</div>
          <p className="fc-question">
            {ex.patient_id} — <span className="mono">{ex.variant}</span>, read at depth{' '}
            {ex.primary_depth.toLocaleString()}. Its fraction in the primary was{' '}
            <span className="mono">{num(ex.primary_af, 4)}</span> and it moved by{' '}
            <span className="mono">{num(ex.delta_af, 4)}</span> to the later draw.
          </p>
          <p className="fc-question">
            Because variant copies can never exceed total copies, that fraction is a provable LOWER
            bound on the share of tumour cells carrying the variant:{' '}
            <span className="mono">
              {num(ex.lower_bound_primary, 4)} → {num(ex.lower_bound_recurrence, 4)}
            </span>
            . No purity and no copy number is needed for a bound, which is why a bound is what this
            repository publishes and never a clone size.
          </p>
        </div>
      )}

      <div className="panel glass">
        <div className="panel-title">What this screen cannot say</div>
        <p className="fc-question">{d.cannot_say}</p>
        <ul className="fc-notes">
          {d.limitations.map((l) => (
            <li key={l}>{l}</li>
          ))}
        </ul>
        <div className="fc-meta">{artifactStamp(artifact)}</div>
      </div>
    </div>
  );
}
