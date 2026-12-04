# Trajectory viewer

Turns each MLGym run folder into one HTML page you can open in a browser.

## Build the pages

Run from the repository root, with the `mlgym` environment's Python:

```bash
/opt/anaconda3/envs/mlgym/bin/python -m mlgym.viewer.build_view --all
```

This builds a page for every run under `trajectories/`. To build only some runs, pass their folders instead of `--all`:

```bash
/opt/anaconda3/envs/mlgym/bin/python -m mlgym.viewer.build_view trajectories/<user>/<...>/<run_folder>
```

A run that is still going can be built at any time. Rebuild to see new steps.

## Open the pages

- One run: `<run_folder>/view.html`
- All runs: `trajectories/index.html`

Open either file in a browser. No server is needed.

## Notes

- Scores, baseline and task description come from the run's own record (`.traj`, `args.yaml`, `versions/`), so a page shows the data split that run used.
- A task needs a config in `mlgym/viewer/tasks/<task_id>.yaml` (metric and scored object). There are configs for `housePriceHeldout` and `regressionKaggleHousePrice`.
