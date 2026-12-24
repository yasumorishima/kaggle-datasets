# CLAUDE.md — kaggle-datasets

Working rules for Claude Code (cloud or local). This file is the source of truth for this repo; the owner's local notes and the Raspberry Pi are not visible to cloud sessions.

## Session protocol (cloud)
This repo is worked on in Claude Code cloud. The owner starts a session with just 「続き」/「つづきから」 in the environment 「クラウド許可1」 (full network).
1. Read this file first, then continue from the first unfinished item in **Next tasks**. The active research (pitch shape x swing shape) lives on branch `matchup-diag`, not `main`: read `pitch-swing-matchup/PLAN.md` and `README.md` there before touching it.
2. Before ending, update "Next tasks" and add a dated line to "Progress log" **in this file**. It is the only memory that survives between cloud sessions.
3. Cloud can push only its session branch: open a PR to `main` and merge it yourself (own repo). Use a **merge commit (not squash)** when the PR contains a frozen pre-registration commit (`FREEZE_*.md`, an `AMENDMENT`, or the code it pins), so the frozen hash stays in `main`'s history. Report the merged commit.
4. GitHub from cloud: `gh api` REST only. `workflow_dispatch` returns **403** from cloud. Startable by a merged change on `main` (a pull request only checks): `update-wbc-dataset.yml` (`wbc-2026-scouting/request.json`) and `push-notebook.yml` (`requests/notebook.json`). The other two are `workflow_dispatch`-only (Next task 1).
5. Reply to the owner in Japanese (です/ます). Never claim anything not run in that session; say where each number was measured (cloud / GitHub Actions / Kaggle). Numbers recorded up to 2026-10-18 were measured on Kaggle kernels, GitHub Actions and the owner's Raspberry Pi.
6. Anything that publishes (a new dataset version, `create`, a public notebook, a subtitle/tag change) needs the owner's approval first. Private development kernels (`"is_private": "true"`) do not.

## Progress log
- 2026-09-27..28: Savant Leaderboards, Pitcher Arsenal, Japanese MLB, ABS Challenges rebuilt in GitHub Actions with publish gates (`*/build.py`, `build.sh`); `update-dataset.yml` gained the build step, `dry_run`, `create`/`public`.
- 2026-10-10: Statcast + Bat Tracking 2024-2026 (version 2) published; hitter anomaly study (`FREEZE_anomaly.md`) not supported; Triple-A replication (`FREEZE_aaa.md` + 2 amendments) not supported.
- 2026-10-11..14: six pre-registered pitcher families (anomaly, in-outing, mix, command + amendment 1, reach-back, spin-axis gap) all NOT SUPPORTED; MLB 2021-2023 spin-axis confirmation NOT SUPPORTED. README updated per family.
- 2026-10-14..16: last-outing study `FREEZE_pitch_after.md` (`5bbe6ed`): P1 SUPPORTED (AUC 0.606), P2 not; independent check `41d840c`; confirmation on unseen MLB 2021-2023 `FREEZE_pitch_after_confirm.md` (`db13c49`, run once, GHA `38905732627`): SUPPORTED, README `e0b15e5`. The pitcher-injury series is closed.
- 2026-10-17 (branch `matchup-diag`): pitch shape x swing shape study: label-free D0, development D1/D1c/D1d/D2/D3 on Kaggle (2024 -> 2025 only), PLAN v0-v2 and results README `5b324c7`. D3: against the quality rival Q+, the shape x shape gain is not separable from zero. D3b (fixed donor floor and plants) passed its planted-defect test off-repo but has **not run**.
- 2026-10-18: ABS carry-over notebook published (`72dfaea`); frozen Triple-A 2026 -> MLB 2027 predictions committed (`b2a41c0`, md5 `90e2625b697ad91096bdc06ca584fd20`); ABS subtitle/tags synced (`5aa0b16`).
- 2026-11-01 (cloud): reachability measured (section below): Kaggle REST via `www.kaggle.com` 200 (11 datasets), `kaggle` CLI 2.2.5 fails with "Authentication required"; Savant and Stats API 200.
- 2026-11-23 (cloud): added "Evaluation practice" (report unchanged strata; independent condition dimensions), from Anthropic's safety-evaluation article, owner-approved.
- 2026-12-22 (cloud, owner: 「はい」 to publishing a corrected version): WBC 2026 Scouting held spring training and postseason pitches (Ohtani 119 home runs for 2024 and 2025, official 109). `generate.py` now stops unless every player's hits, home runs, strikeouts and hit by pitch equal the official totals (`wbc-scouting/data/mlb_official.json`); exit velocity without foul balls (it was about 6 mph low), official OBP / OPS; same columns. 3 planted defects caught in cloud.
- 2026-12-22 (cloud, owner: 「はい」 to running the notebook again): `wbc-2026-scouting-eda-statcast-analysis` run again on the corrected data; two false sentences fixed (Brazil has five MLB-affiliated players; fastball medians by country run from about 90 to 96 mph), number of players in the chart labels, the velocity chart no longer cuts off the top. `push-notebook.yml` can be started from cloud: a change of `requests/notebook.json` on `main` pushes that notebook and keeps its log and files as the artifact `kernel-output`; a PR shows the difference from the live notebook. The copy of the notebook inside the dataset follows with its next version.
- 2026-12-22 (cloud, owner: 「はい」): the notebook `mlb-statcast-spray-charts-for-wbc-2026-players` corrected and run again on the corrected data. Its texts did not match the charts ("center and right-center", a legend for things not drawn, a 6'7" strike zone with a lower bottom, home runs beyond 400 ft cut off) and it linked a caffeine.xyz page whose links are the deleted Streamlit apps; every number in the new texts is printed by the notebook. The first version of the comparison step in `push-notebook.yml` listed the account's notebooks in a public log (run 51165382167; the owner was asked to delete that log): never print `kernels list --mine` in a workflow.
- 2026-12-23 (PC, owner: 「はい」): WBC dataset `stadiums.csv` now holds all 30 parks (it held 2 while its text said 30). The file and its MIT license text live in `wbc-2026-scouting/`, no longer read from `wbc-scouting`; `generate.py` stops unless there are 30 complete parks. The live EDA notebook still says 1,002 rows (not run again).

## Cloud reachability (measured 2026-11-01, cloud session)
| Check | Result | Proof |
|---|---|---|
| `curl --max-time 60 "https://www.kaggle.com/api/v1/datasets/list?user=yasunorim"` (no key handled; the environment's network secret is attached by the proxy) | 200, 0.28 s | JSON list of 11 datasets, incl. `yasunorim/mlb-statcast-bat-tracking-2024-2025` |
| `pip install kaggle` (2.2.5, kagglesdk 0.1.38) → `kaggle datasets list --user yasunorim` | **fails** | "Authentication required to call the Kaggle API." (no `~/.kaggle`, no `KAGGLE_*` variable in the session) |
| Same with a dummy `KAGGLE_API_TOKEN` (not a real key) | **fails**, same message | CLI 2.x first checks the token by sending it in the request *body* to `api.kaggle.com` (`introspect_token`), so the proxy's header injection cannot help; its endpoint is fixed by `KAGGLE_API_ENVIRONMENT` (prod = `api.kaggle.com`), no way to point it at `www.kaggle.com` |
| `curl --max-time 60 "https://baseballsavant.mlb.com/leaderboard/sprint_speed?year=2025&position=&team=&min=10&csv=true"` | 200, 0.18 s, 36,204 B | 579 CSV lines (header + 578 players), first row Trea Turner 30.3 |
| `curl --max-time 60 "https://statsapi.mlb.com/api/v1/teams?sportId=1"` | 200, 0.20 s | 30 teams |

## What this is
Baseball datasets the owner publishes on Kaggle (user `yasunorim`), each built in GitHub Actions and published only if its gates pass, plus the Kaggle notebooks that use them and pre-registered studies run as Kaggle kernels. Dataset list, links and every study result: `README.md` (main). Pre-registrations: `ohtani-2026-early-warning/FREEZE_*.md`; confirmation plan `pitcher-after-confirm/PLAN_after_confirm.md`.

## Non-negotiable discipline
1. **Pre-register, freeze, run once.** A `FREEZE_*.md` (or `PLAN.md` version) is committed before any outcome is read. A gap found before the run goes into an `AMENDMENT` before any parameter meets a label. Never change code, definitions or the target after seeing results; never sweep windows/thresholds/variants looking for a pass.
2. **Gates must be shown to fail.** Every gate gets a planted defect that stops at *that* gate (check the mutant's log came from the current version, and that a mutant is not stopped by an earlier gate). Planted values must differ from the real ones. A floor must keep its level under null labels: redraw labels many times and count the rejection rate (one seed is not enough). An assert that is true by construction checks nothing.
3. **Matchup study:** the 2026 pitch file is never opened before the freeze (a file-access gate enforces it). The subject is pitch quality/shape x swing shape; handedness and player quality are controls only (owner, 2026-10-16). Quality x pitch shape (A - Q+) is large but is **not** to be promoted to the primary hypothesis. Nulls are recorded as facts; do not write "ceiling"/"impossible".
4. **Test code against Kaggle's library versions** (e.g. pandas 2.3.3 on Kaggle broke the command study, which a pandas 3 test missed). Notebooks run with `enable_internet: false`.
5. Code that produces a result gets an independent review (opus subagent) before it runs; verify every review claim against the code/data before accepting it.
6. **Kaggle limits learned the hard way:** tags max 5 (more = version created but CLI errors and later steps stop); subtitle 20-80 and title 6-50 characters (checked by `update-dataset.yml` before the build); `kaggle datasets version` does not change the title; a new version shifts old column descriptions **by position**, so all of them must be re-entered from `settings.json`; Parquet files with ~115 columns cannot get column descriptions even in the UI (preview times out).
7. **Column descriptions, cover images, title, tags: browser only.** README: "Column descriptions are not accepted through the API". Cloud has no browser on Kaggle, so cloud prepares `settings.json` / metadata and tells the owner what to enter; it must not report these as done.
8. Never name the club whose job posting the owner uses as a career yardstick, in commits, files or PRs (data-source credits are fine).

## Evaluation practice (評価の作法, 2026-11 addendum)
Lessons from Anthropic's "Building strong safety evaluations" (2026-11-13), approved by the owner on 2026-11-23. Only what the rules above do not already cover (pre-registration, floors, planted defects, multiple-comparison correction). From the next study on:
1. **Report the strata that did not move.** Every result table lists all pre-registered strata (MLB / Triple-A, role, each study in a family), including those where nothing changed or the sign flipped. Do not show only the strata that passed.
2. **Build condition dimensions independently.** Before freezing, check that the conditions being compared do not move together in the data. If two dimensions are correlated, their contributions cannot be separated. Example: in the Ohtani series, pitch location and days until the next outing were entangled. Either cross them in a balanced design, or state in the FREEZE which one is held fixed and report the correlation.

## Next tasks (in order)
1. **Make GitHub Actions reachable from cloud: `update-dataset.yml` is left** (`push-notebook.yml`, with the kernel's output as an artifact, and `update-wbc-dataset.yml` were done on 2026-12-22; cloud can push workflow files). Use the same pattern (`requests/*.json`, a PR checks only).
2. **Matchup study: rebuild and run D3b** (branch `matchup-diag`). The D3b code is not in the repo (see "Not in the repo yet"); rebuild it from `pitch-swing-matchup-d3/matchup_d3.py` (md5 `c92acc87`) with the D3b changes described in `pitch-swing-matchup/README.md`: donors matched in event time (receiver's k-th tracked swing <-> donor's k-th), strata = prior-whiff tercile x career-swing tercile x first season, gate that donor shapes are finite on every row and come from >= 0.9 x NB swings, quality score rebuilt in each donor world, quality score cross-fitted over 3 batter folds, residual model cross-fitted over date halves, no-shape plant = per-batter height slope, 19-world plant floor with p <= 0.05. Re-run the planted-defect suite on fake data (8 defects must stop at their gates; large attack-angle x VAA plant PASS, large no-shape plant FAIL) before pushing the kernel (`pitch-swing-matchup-d3b/`, private, dataset `yasunorim/mlb-statcast-bat-tracking-2024-2025`). Read only: the donor floor (19 worlds) for Q+ - S and the default-size plant (power).
3. **After D3b, decide before any freeze** whether "shape x shape" stays the primary hypothesis. If power is too low, write PLAN v3 that changes how shape is measured (per-swing distribution, shape by location) or the target (launch angle, spray direction) — no sweeping. Then: the two-stage final run (fit on 2024+2025 without opening 2026 -> md5 -> predict on 2026), FREEZE, full planted-defect suite, opus code audit, run once.
4. **Dataset upkeep (needs the owner's browser):** Statcast + Bat Tracking cover image still reads 2024-2025 (owner's notes; not visible in the repo). Any new dataset version needs all column descriptions re-entered from `settings.json` in the browser.
5. **Scheduled, not before the MLB 2027 regular season ends:** score `abs-challenges-carryover/frozen/abs_frozen_2027.csv` with the rule stated in the ABS carry-over notebook (do not edit the frozen file).

## How to run
All Kaggle work runs in GitHub Actions (secrets `KAGGLE_USERNAME`, `KAGGLE_KEY`) or on Kaggle itself; nothing needs a local Kaggle download.
- `Push Notebook to Kaggle` (`push-notebook.yml`): inputs `notebook_dir`, optional `kernel_id`. Converts `<dir>/<name>.py` to `.ipynb` with jupytext if needed, `kaggle kernels push`, polls status up to 320 min, then keeps the log and files as the artifact `kernel-output`. From cloud: change `requests/notebook.json` in a PR and merge it.
- `Update Kaggle Dataset` (`update-dataset.yml`): inputs `dataset_dir`, `version_notes`, `dry_run`, `create`, `public`. Checks title/subtitle length, runs `<dir>/build.sh` into `<dir>/_build` (stops on any gate), then `kaggle datasets version` (or `create`) and fails on CLI error text. Always `dry_run=true` first.
- `Update Kaggle Metadata` (`update-metadata.yml` + `scripts/update_metadata.py`): sends file/column descriptions, update frequency and sources from `settings.json` without a new version. The owner's notes say column descriptions sent through the API do not show on the dataset page; treat its result as unverified until checked in the browser.
- `Update WBC 2026 Kaggle Dataset`: rebuilds the WBC dataset from the `wbc-scouting` repo; stops unless the counts equal the official totals. Publishes on a change of `wbc-2026-scouting/request.json` on `main`.
- `update-dataset.yml` and `update-metadata.yml` are `workflow_dispatch` only (403 from cloud) — see Next task 1.
- Local checks in cloud: build scripts and study code can be run on fake data with `python`; `dataset4_statcast_bat_tracking/build.sh` pins `pandas==3.0.6`, `pyarrow==25.0.1`; dataset builds pin `savant-extras==0.6.0`.

## Data access (cloud network)
`baseballsavant.mlb.com`, `statsapi.mlb.com`, `pypi.org` / `files.pythonhosted.org`, `github.com`, `www.kaggle.com`. A Kaggle credential for `www.kaggle.com` is configured in the cloud environment: authenticated `GET https://www.kaggle.com/api/v1/...` with curl works, but the **`kaggle` CLI does not work in cloud** (measured 2026-11-01, see "Cloud reachability"). So cloud can read Kaggle through `curl https://www.kaggle.com/api/v1/...`; pushing kernels / dataset versions stays on GitHub Actions (Next task 1 still needed). Do not commit raw pitch data; datasets are rebuilt by their `build.sh` in Actions.

## Not in the repo yet (owner to decide)
- Matchup harness used up to 2026-10-18: `matchup_d3b.py` (md5 `e7e41d91`), the part files it was concatenated from (`matchup_core.py`, `_part2*.py`, `_part3*.py`, `_part4.py`, `_part5.py`, `_part6b.py`, `d3b_head.txt`), fake-data generator `mk_fake2.py`, planted-defect drivers `mut_d1/d2/d3/d3b.py`, `fetch_kernel.sh`, and the kernel logs of D0-D3. They lived on the Raspberry Pi (`~/claude-scratch/matchup/`) and a local scratchpad; as of 2026-11-01 neither location exists, so they must be rebuilt (the committed `matchup_d*.py` files are the concatenated kernels). The D0-D3 outputs may still be downloadable from the private Kaggle kernels `yasunorim/pitch-shape-x-swing-shape-development-*`.

## Credits (keep in README)
Data from Baseball Savant and the MLB Stats API (MLBAM); built with pybaseball and savant-extras.

## 一時ファイルの置き方（2026-12-20）

- 一時ファイル（確認用スクリプト・画面写真・ログ・PR の本文の下書き）はリポジトリに置かず、セッションの一時フォルダ（クラウドは scratchpad、ローカルは決めた作業用フォルダ）に置く。
- 一時フォルダの直下にはファイルを置かない。`tasks/<作業名>/` を作り、その中だけに置く。何度も使う道具は `bin/`、終わった作業は `archive/` に移す。
- 一時フォルダの `README.md` にこの決まりを書いておき、作業の前に読む。

## 確認の量とレビュー（2026-12-23）

- このリポジトリに別の決まりがあるときは、そちらを優先する。
- 変えた所のテストを 1 回、最後に全体を 1 回。通ったテストの走らせ直しや、頼まれていない新旧の速度比較はしない。再現しにくいバグ、DB の移行、本番・認証が絡む変更、研究の測定は、必要なだけ確かめる。
- レビュー（サブエージェント・ほかのセッション・CodeRabbit）の意見は、実コード・実データで確かめてから採るか決める。反対されただけで止まらない。
- 人に見せる図・ページ・動画は、作っていないサブエージェントに厳しく見てもらって直す（最大 2 回）。渡すときに、弱い所と確かめられなかった所を書く。

## 頼み方と確かめ方（2026-12-24）

- このリポジトリに別の決まりがあるときは、そちらを優先する。凍結した研究のコードや事前登録の手順は変えない。
- サブエージェントや定期実行に頼むときは、結果・範囲・根拠にするデータ・終わりの条件を書く。細かい手順は、外すと壊れるものだけ書く。
- 画面やアプリを変えたら、テストだけで済ませず、実際に動かして結果を見る。起動や確認に手間がかかるなら、動かして確かめた手順・操作の流れ・合格の条件・証拠の出し方を `.claude/skills/verify/SKILL.md` に残す（鍵や個人情報は書かない）。
- 速さや大きさを直すときは、先に数値の目標を決め、測って直すのを繰り返す。
- 判断を誤ったら、何を知っていれば正しくできたかを考え、このリポジトリの文書に足す。
