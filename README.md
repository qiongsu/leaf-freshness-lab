# Leaf Freshness Lab

A Streamlit research prototype for evaluating postharvest leaf freshness from images and optional weight-retention data. JPEG, PNG, TIFF, HEIC/HEIF, and ZIP archives are supported.

The app detects the 10.8 x 6.3 cm ColorChecker, rectifies perspective from its four corners, fits a full 24-patch 3 x 3 sRGB color transformation using CIEDE2000 loss, excludes it from the leaf mask, and estimates projected leaf area in square centimeters from its known 68.04 cm2 physical area. Neutral-patch white balance remains as a safe fallback.

## Run locally

```powershell
python -m pip install -r requirements.txt
streamlit run app.py
```

Upload images named like `D1_S1_1_C.jpg` or `D1_S1_1_N.jpg`. The tokens represent storage day, system, sample number, and coated (`C`) or non-coated (`N`) treatment.

## Built-in research demos

- **S1 complete 21-day demo:** eight S1 leaves per day from D1 through D21 (168 images).
- **Compact multi-system demo:** 18 images across S1, S2, and S6 at D2, D10, and D21.

## Analysis

The app provides individual image results, longitudinal freshness and relative-weight trajectories, projected leaf area, six-treatment summaries, confidence intervals, ANOVA and Kruskal-Wallis tests, Holm-adjusted pairwise comparisons, coating effects, Hedges' g effect sizes, and CSV/Excel exports.

D1 weight is used as the 100% baseline. By default, D1 is excluded from descriptive and inferential statistical analysis while remaining available for normalization.

## Weight data

Optional CSV/Excel weight data should include a filename field and either:

- daily `weight` or `weight_g` values including a D1 record for each leaf,
- `weight_retention`/relative weight (0-1 or 0-100), or
- both current and initial weight.

The template is available at `templates/weight_data_template.xlsx`.

## Deploy with Streamlit Community Cloud

1. Push this repository to GitHub.
2. Sign in to [Streamlit Community Cloud](https://share.streamlit.io/).
3. Select **Create app** and choose this repository.
4. Set the main file path to `app.py`.
5. Deploy. No secrets are required.

The repository includes a 500 MB upload limit in `.streamlit/config.toml`. The first analysis of a large HEIC archive can take several minutes; subsequent interactions reuse the Streamlit cache.

## Research note

The freshness score is a transparent screening index. Calibrate the segmentation thresholds and index coefficients against crop-specific expert or physiological measurements before confirmatory scientific use.
