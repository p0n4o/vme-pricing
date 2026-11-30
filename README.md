# Value and Momentum Everywhere

## Что проверяем

Насколько хорошо AQR Value и Momentum объясняют различия в средних excess returns между 48 портфелями? Сохраняется ли преимущество, если forecast должен использовать risk premia с других рынков и только информацию из прошлых месяцев?

**Начать с [результатов](results/summary.md).** В отчёте есть estimates, confidence intervals, сравнение моделей и три исследовательских графика. Monthly forecasts и spreads с realized returns записываются в `results/` при локальном запуске.

## Воспроизведение

Нужен Python 3.10+. После клонирования создай папку `data/` и положи в неё три файла из раздела [«Данные»](#данные).

- `Value-and-Momentum-Everywhere-Factors-Monthly.xlsx`
- `Value-and-Momentum-Everywhere-Portfolios-Monthly.xlsx`
- `Developed_3_Factors_CSV.zip`

После загрузки файлов и установки зависимостей проект запускается офлайн.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python run.py
python -m unittest discover -s tests -v
```

`python run.py --bootstrap 99 --output /tmp/vme-quick` даёт быстрый прогон. По умолчанию 1 999 bootstrap replications и фиксированный seed. `--data-dir` позволяет использовать другую папку с исходными файлами той же структуры.

## Данные

- **AQR Factors, Monthly.** Основные факторы — опубликованные AQR Everywhere `VAL` и `MOM`. Региональные и asset-class long–short factors используются для построения foreign baskets. [AQR Factors, Monthly](https://www.aqr.com/Insights/Datasets/Value-and-Momentum-Everywhere-Factors-Monthly)
- **AQR Portfolios, Monthly.** 48 long-only test portfolios: по три value terciles и три momentum terciles в каждом из восьми рынков. AQR уже публикует excess returns относительно U.S. Treasury bill. Значения из двух AQR workbooks читаются как decimal returns. [AQR Portfolios, Monthly](https://www.aqr.com/Insights/Datasets/Value-and-Momentum-Everywhere-Portfolios-Monthly)
- **MKT.** Developed Markets `Mkt-RF` из Kenneth French Data Library, global developed-equity market proxy. Исходные percentage points делятся на 100. Это другой market proxy по сравнению с MSCI World в статье. [Описание ряда](https://mba.tuck.dartmouth.edu/pages/faculty/Ken.french/Data_Library/f-f_3developed.html), [исходный архив](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/Developed_3_Factors_CSV.zip)

Локальные книги AQR получены из [зафиксированной архивной копии](https://github.com/scotty-jackson/AQRFactorX/tree/3e695a485e201841e1c0bb0dd25e91f8b32095b2/data/aqr_raw/Value_and_Momentum_Everywhere) после тайм-аута официального файлового сервера. Их строки дат доходят до сентября 2025 года. Commodities имеют пропуски после января 2025 года, поэтому общая панель заканчивается январём. MKT определяет начало общей панели в июле 1990 года. Все сравнения используют одинаковые даты и test portfolios. Первые и последние доступные даты для каждой series — в [coverage.csv](results/coverage.csv), контрольные суммы входов — в [run.json](results/run.json).

## Пункты 1–4 задания

1. **Test assets.** 48 AQR portfolios по US, UK, Continental Europe, Japan, Equity Indices, Currencies, Fixed Income и Commodities.
2. **Specifications.** MKT, VAL, MOM, MKT + VAL, MKT + MOM, MKT + VAL + MOM.
3. **First pass.** Для каждого portfolio \(i\) и каждой specification отдельно оценивается OLS \(r^e_{it} = \alpha_i + \beta_i^\top f_t + \varepsilon_{it}\). Экспортируются alphas, betas, Newey–West HAC inference с 6 lags, \(R^2\), adjusted \(R^2\) и pairwise return–factor correlations. Monotonicity измеряется по двум шагам между terciles. Для high-minus-low beta отдельная regression того же spread учитывает covariance между low и high returns. Holm correction применяется к 16 spread tests и отдельно к 48 individual tests внутри каждого model–sample–term.
4. **Second pass.** Для каждого месяца той же specification оценивается cross-sectional OLS \(r^e_{it}=\lambda_{0,t}+\widehat\beta_i^\top \lambda_t+u_{it}\). Risk premium — среднее соответствующего \(\lambda_{k,t}\). Показаны IID Fama–MacBeth и HAC standard errors, а также 95% percentile intervals с 12-месячным circular block bootstrap, где обе стадии re-fit на общих для всех returns и factors блоках. \(\lambda_0\) — zero-beta excess return, а ошибка каждого portfolio — разность между его realized mean и Fama–MacBeth fitted mean.

Cross-sectional \(R^2\) и RMSE сравнивают realized mean и fitted mean на 48 портфелях. Time-series RMS alpha и GRS относятся к first pass. GRS — совместный тест нулевых alphas при классических IID normal assumptions. FX terciles дают точную linear dependence на полной выборке, а после публикации дополнительно зависимы некоторые EQ и CM terciles. Для GRS из исходных series выбирается spanning basis через pivoted QR. Остальные расчёты используют все 48 портфелей. HAC inference для обычного Fama–MacBeth условен на estimated betas, а block bootstrap включает их sampling variation. Проблемы errors-in-variables могут влиять и на сами estimates. Пересчёт static Fama–MacBeth на июле 2013 — январе 2025 использует весь этот отрезок для оценки betas. Это отдельная in-sample проверка устойчивости.

## Расширение задания

В § IV.A исходной работы авторы уже строят Value и Momentum без рынка, доходности которого объясняют в time-series regression. Здесь добавлена проверка **переноса risk premia на исключённый рынок и на будущие месяцы**. [Asness, Moskowitz & Pedersen, рабочая версия, § IV.A](https://spinup-000d1a-wp-offload-media.s3.amazonaws.com/faculty/wp-content/uploads/sites/3/2018/11/Value-and-Momentum-Everywhere_000.pdf)

1. Для каждого из восьми target markets есть два disjoint набора. Foreign factors — equal-weight averages AQR VAL и MOM из другой asset family. Equity family включает четыре stock selection markets и Equity Indices. Non-equity family включает Fixed Income, Currencies и Commodities. Risk premia оцениваются на остальных рынках семьи target. Например, для U.S. equities source portfolios приходят из UK, EU, JP и EQ, а foreign factors — из FI, FX и CM.
2. Для месяца \(t\) target и source betas оцениваются на \([t-120,t-1]\). Cross-sectional regression с source portfolios даёт realized \(\lambda_s\) для каждого прошедшего месяца \(s\). Для forecast на \(t\) усредняются минимум 36 таких \(\lambda_s\) при \(s<t\), включая constant. Forecast имеет вид \(\widehat r^e_{i,t|t-1}=\overline\lambda_{0,<t}+\widehat\beta_{i,t-1}^\top\overline\lambda_{<t}\).
3. Forecasts оцениваются с июля 2013 года, после выпуска журнала. Benchmarks — MKT с теми же held-out folds и expanding mean каждого target portfolio. Global comparator включает equal-weight VAL и MOM из всех восьми рынков. Foreign VAL и foreign MOM также проверяются по одному в дополнение к MKT. Чувствительность проверена с 60-месячными betas и с risk premia, замороженными на июнь 2013 года при rolling 120-month betas.
4. Метрики используют одинаковые forecast months и portfolios. Levels отражают ошибку прогноза excess return, а high-minus-low spreads выделяют разницу внутри sort и убирают общий для пары intercept. Primary comparison — RMSE модели с обоими foreign factors против MKT по 16 spreads, остальные сравнения диагностические. 95% paired intervals используют 12-месячный block bootstrap синхронно по всем рынкам и обоим моделям на готовых forecast loss series.

Датировка защищает от использования будущих строк, но AQR пересчитывает всю историю при обновлении. Этот walk-forward на одной современной выгрузке является pseudo-out-of-sample. MKT сохраняется во всех спецификациях и может включать часть equity targets. При прогнозе для non-equity targets премии оцениваются по 12 source portfolios, а для equity targets по 24. Смена basket меняет и рынки, и diversification, поэтому разница между global и foreign моделями сама по себе не идентифицирует причинный эффект overlap. 48 портфелей также имеют общие holdings внутри рынков. Inference и resampling ведутся по месяцам с сохранением cross-sectional dependence.

## Файлы результатов

| Файл | Что в нём |
|---|---|
| [summary.md](results/summary.md) | Сравнение моделей, risk premia, monotonicity и held-out forecasts |
| [model_comparison.csv](results/model_comparison.csv) | First-pass fit, GRS и cross-sectional pricing errors |
| [time_series_estimates.csv](results/time_series_estimates.csv), [beta_monotonicity.csv](results/beta_monotonicity.csv) | Alphas, betas, HAC и отдельные spread tests |
| [fmb_premia.csv](results/fmb_premia.csv), [fmb_monthly.csv](results/fmb_monthly.csv) | Estimates, standard errors, confidence intervals и monthly coefficients |
| [transfer_metrics.csv](results/transfer_metrics.csv), [transfer_folds.csv](results/transfer_folds.csv) | Forecast errors по endpoints, markets и variants и состав каждого fold |
| `transfer_forecasts.csv`, `transfer_spreads.csv`, [transfer_source_prices.csv](results/transfer_source_prices.csv) | Monthly inputs для проверки forecast metrics. Первые два файла генерируются локально |

В таблицах returns, alphas и premia в decimal per month, если название column не заканчивается на `_bp`. Один basis point равен 0.0001. Betas и \(R^2\) безразмерны.

## References

- Asness, Moskowitz & Pedersen (2013). *Value and Momentum Everywhere*. [Journal of Finance](https://doi.org/10.1111/jofi.12021)
- Fama & MacBeth (1973). *Risk, Return, and Equilibrium: Empirical Tests*. [Journal of Political Economy](https://doi.org/10.1086/260061)
- Newey & West (1987). *A Simple, Positive Semi-definite, Heteroskedasticity and Autocorrelation Consistent Covariance Matrix*. [Econometrica](https://doi.org/10.2307/1913610)
- Gibbons, Ross & Shanken (1989). *A Test of the Efficiency of a Given Portfolio*. [Econometrica](https://doi.org/10.2307/1913625)
- Politis & Romano (1992). *A Circular Block-Resampling Procedure for Stationary Data*. [Stanford working paper](https://statistics.stanford.edu/technical-reports/circular-block-resampling-procedure-stationary-data)
