import unittest

import numpy as np
import statsmodels.api as sm

from vme.data import MARKETS
from vme.models import HAC_LAGS, design, grs, mean_inference, ols, spanning_portfolios, two_pass
from vme.transfer import lagged_estimation, lagged_prices, market_roles


class EstimationTests(unittest.TestCase):
    def test_two_pass_uses_specification_betas_and_monthly_cross_sections(self):
        rng = np.random.default_rng(12)
        factors = rng.normal(0.01, 0.04, size=(200, 2))
        beta = rng.normal(size=(2, 12))
        returns = 0.004 + factors @ beta
        first, x, monthly = two_pass(factors, returns)
        np.testing.assert_allclose(first[1:], beta, atol=1e-12)
        np.testing.assert_allclose(monthly[:, 0], 0.004, atol=1e-12)
        np.testing.assert_allclose(monthly[:, 1:], factors, atol=1e-12)
        np.testing.assert_allclose(x @ monthly.mean(axis=0), returns.mean(axis=0), atol=1e-12)

    def test_newey_west_matches_statsmodels(self):
        rng = np.random.default_rng(12)
        x = rng.normal(size=100).cumsum()
        results = mean_inference(x.reshape(-1, 1))
        ref = sm.OLS(x, design(np.empty((len(x), 0)))).fit(
            cov_type="HAC", cov_kwds={"maxlags": HAC_LAGS, "use_correction": True}, use_t=True,
        )
        np.testing.assert_allclose(results["hac_se"], ref.bse)
        np.testing.assert_allclose(results["hac_p"], ref.pvalues)

    def test_grs_checks_same_span_after_redundant_portfolio(self):
        rng = np.random.default_rng(15)
        factors = rng.normal(size=(80, 2))
        x = design(factors)
        returns = 0.03 + x @ rng.normal(size=(3, 5)) + rng.normal(size=(80, 5))
        redundant = np.column_stack([returns, returns[:, 0] + 2 * returns[:, 3]])
        basis = spanning_portfolios(redundant)
        self.assertEqual(len(basis), 5)
        coefficients = ols(x, returns)
        basis_returns = redundant[:, basis]
        basis_coefficients = ols(x, basis_returns)
        reference = grs(factors, returns - x @ coefficients, coefficients[0])
        checked = grs(factors, basis_returns - x @ basis_coefficients, basis_coefficients[0])
        np.testing.assert_allclose(checked, reference)

    def test_target_return_never_enters_training_premia(self):
        rng = np.random.default_rng(31)
        factors = rng.normal(size=(110, 2))
        returns = factors @ rng.normal(size=(2, 8)) + rng.normal(size=(110, 8))
        sources = np.arange(2, 8)
        date, window = 80, 24
        betas, prices, _ = lagged_estimation(factors, returns, sources, window)
        perturbed = returns.copy()
        perturbed[date:, :2] *= 10
        perturbed_betas, perturbed_prices, _ = lagged_estimation(factors, perturbed, sources, window)
        np.testing.assert_allclose(perturbed_betas[date], betas[date])
        np.testing.assert_allclose(perturbed_prices, prices)
        self.assertFalse(np.allclose(perturbed_betas[date + 1, :2], betas[date + 1, :2]))

    def test_current_source_price_waits_one_month(self):
        prices = np.arange(200, dtype=float).reshape(100, 2)
        modified = prices.copy()
        modified[60] += 100
        lagged = lagged_prices(prices, split_position=60, frozen=False)
        after = lagged_prices(modified, split_position=60, frozen=False)
        frozen = lagged_prices(modified, split_position=60, frozen=True)
        np.testing.assert_allclose(after[60], lagged[60])
        self.assertFalse(np.allclose(after[61], lagged[61]))
        np.testing.assert_allclose(frozen[60:], np.repeat(lagged[[60]], 40, axis=0))

    def test_foreign_factor_source_and_target_markets_are_disjoint(self):
        for target in MARKETS:
            source, foreign = map(set, market_roles(target))
            self.assertFalse(source & foreign)
            self.assertNotIn(target, source | foreign)
            self.assertEqual(source | foreign | {target}, set(MARKETS))


if __name__ == "__main__":
    unittest.main()
