# Quarantine

Code kept for reproducibility, deliberately outside the active tree.

`cardio/` is the ischaemic-heart-disease study that used to live at
`danon/cardio/`. It is moved here, not deleted:

- `import danon` no longer imports it;
- the app does not route it;
- pytest under `tests/` no longer collects it;
- CI does not run it.

Its own tests moved with it under `cardio/tests/`. To run them by hand from the
repository root:

```bash
python -m pytest quarantine/cardio/tests -q
python -m pytest quarantine/cardio/multiagent/test_multiagent.py -q
```

A quarantined test is not part of the 2,262-test active-suite evidence, and
passing it is not a clinical result. Nothing here is evidence for the tumour
twin, and no path here is imported by the active package.
