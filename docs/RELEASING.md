# Public release checklist

## Repository files

- [ ] Run `uv run ruff check .`, `uv run pytest`, and `uv build`.
- [ ] Run the public-repository audit and resolve or consciously document warnings.
- [ ] Check local Markdown links, YAML/CFF, media dimensions, and package contents.
- [ ] Scan tracked files and pending history for tokens, private paths, raw logs, and model
      checkpoints.
- [ ] Confirm sample-media attribution and the third-party license boundary.
- [ ] Revalidate public media against the current UI and update its provenance record.

## Empirical claims

- [ ] Retain machine-readable reports for published measurements.
- [ ] Record hardware, runtime versions, model ID, quantization/dtype, context, and warm/cold
      policy.
- [ ] Label smoke tests, frame-sampled video reasoning, and experimental surfaces honestly.

## Maintainer-owned GitHub settings

These are not changed by repository preparation:

- [ ] Choose public/private visibility.
- [ ] Set the repository description, topics, and 1280×640 social preview.
- [ ] Enable private vulnerability reporting.
- [ ] Configure branch protection and required quality checks.
- [ ] Confirm Actions permissions, then run the quality workflow.
- [ ] Create a tagged release and attach/refer to the relevant result reports.
